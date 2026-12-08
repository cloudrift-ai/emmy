//! The pager: the owner of a paged buffer's pages and tables.
//!
//! A paged buffer declared with fewer slots than pages keeps its pages where the host put them —
//! its first pages, the resident ones, in device memory for good, and the rest in pinned, mapped
//! host memory — and a pool of device slots the host pages move into as launches touch them. The
//! move is the paging program's (`emmy/compiler/backend/paging.py`), spliced into the plan ahead
//! of every launch that touches the buffer; the pager allocates what that program reads and
//! writes, fills the tables for a buffer nothing has touched, and binds them to an executor's
//! plan: the tables as the inputs named after the buffer, the page table under the name the
//! kernels take it by. A resident page sits in no slot (its `page_slot` entry is -1): the program
//! counts it a hit, which refreshes only the spare slot's age, so it is never copied or evicted
//! and needs no host copy. Nothing here runs on the device; the tables change only through the
//! program, on the stream, so a captured graph records every move. A buffer with no slots has no
//! paging program, since nothing can move: its page table points every page at its home, and the
//! kernels read each page there. A program that declares no slots for a buffer held in some reads
//! nearly every page in a run: its pages are staged ([`Pager::stage`]).

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};

use crate::artifact::{Launch, Paging, Program};
use crate::cuda::{Device, DeviceMemory, Executor, Stage};

/// The tables, by the suffix their plan buffer takes after the paged buffer's name.
pub const TABLES: [&str; 8] = [
    "table",
    "slot_page",
    "page_slot",
    "age",
    "host",
    "slot_address",
    "clock",
    "slots",
];

/// The alignment of a staged buffer's first page, past any load a kernel makes.
const STAGE_ALIGNMENT: usize = 256;

/// A paged buffer's tables, each with its byte length: the entries the paging program takes it
/// with. A buffer with no slots holds only its page table.
struct Buffer {
    tables: BTreeMap<&'static str, (DeviceMemory, usize)>,
    /// Each page's home, the bytes of one, and how many of the first pages are resident.
    home: Vec<i64>,
    page_bytes: usize,
    resident: usize,
}

/// The launches of one program that read a set of staged buffers, first and last.
struct Span {
    first: usize,
    last: usize,
    names: Vec<String>,
}

/// The spans of `names` in `program`, in launch order: buffers whose launches overlap share one, so
/// each span's launches end before the next one's begin.
fn spans(program: &Program, names: &[String]) -> Result<Vec<Span>> {
    let mut each = Vec::new();
    for name in names {
        let table = Paging::table(name);
        let reads = |launch: &Launch| launch.args.contains(&table);
        let first = program.launches.iter().position(reads);
        let last = program.launches.iter().rposition(reads);
        let (first, last) = first
            .zip(last)
            .with_context(|| format!("nothing reads {name}"))?;
        let names = vec![name.clone()];
        each.push(Span { first, last, names });
    }
    Ok(merge(each))
}

/// `spans` in launch order, those whose launches overlap as one.
fn merge(mut spans: Vec<Span>) -> Vec<Span> {
    spans.sort_by_key(|span| span.first);
    let mut merged: Vec<Span> = Vec::new();
    for span in spans {
        match merged.last_mut().filter(|open| span.first <= open.last) {
            Some(open) => {
                open.last = open.last.max(span.last);
                open.names.extend(span.names);
            }
            None => merged.push(span),
        }
    }
    merged
}

#[derive(Default)]
pub struct Pager {
    buffers: BTreeMap<String, Buffer>,
    /// The memory staged pages are copied into, and each program's page tables over it.
    staged: Vec<DeviceMemory>,
}

fn i64s(values: impl IntoIterator<Item = i64>) -> Vec<u8> {
    values.into_iter().flat_map(i64::to_le_bytes).collect()
}

impl Pager {
    /// Declare `name`: the geometry `(pages, page_bytes, slots, resident)` — that many pages of
    /// that many bytes, the first `resident` of them living at `homes.0` (device memory, page after
    /// page) and the rest at `homes.1` (pinned, mapped host memory, page after page), with that
    /// many device slots for the host pages. Every table starts as a buffer nothing has touched:
    /// each page at its home, every slot empty, the clock at one. One spare slot past the last
    /// takes the stores the paging program points past the end. With no slots there is only the
    /// page table.
    pub fn declare(
        &mut self,
        device: &Device,
        name: &str,
        homes: (u64, u64),
        geometry: (usize, usize, usize, usize),
    ) -> Result<()> {
        let (pages, page_bytes, slots, resident) = geometry;
        ensure!(
            pages > 0 && page_bytes > 0,
            "{name}: a paged buffer has pages and bytes"
        );
        ensure!(
            resident <= pages,
            "{name}: {resident} resident pages of {pages}"
        );
        ensure!(
            !self.buffers.contains_key(name),
            "{name} is already declared"
        );
        let home: Vec<i64> = (0..pages)
            .map(|page| match page.checked_sub(resident) {
                None => (homes.0 + (page * page_bytes) as u64) as i64,
                Some(hosted) => (homes.1 + (hosted * page_bytes) as u64) as i64,
            })
            .collect();
        let mut tables = BTreeMap::new();
        let contents: Vec<(&'static str, Vec<u8>)> = if slots == 0 {
            vec![("table", i64s(home.iter().copied()))]
        } else {
            let slot_memory = DeviceMemory::zeroed(device, (slots + 1) * page_bytes)?;
            let slot_address: Vec<i64> = (0..slots)
                .map(|slot| (slot_memory.ptr() + (slot * page_bytes) as u64) as i64)
                .collect();
            let spare = (slot_memory.ptr() + (slots * page_bytes) as u64) as i64;
            tables.insert("slots", (slot_memory, (slots + 1) * page_bytes));
            vec![
                ("table", i64s(home.iter().copied().chain([spare]))),
                (
                    "slot_page",
                    i64s(std::iter::repeat_n(pages as i64, slots + 1)),
                ),
                (
                    "page_slot",
                    i64s((0..=pages).map(|page| if page < resident { -1 } else { slots as i64 })),
                ),
                ("age", i64s(std::iter::repeat_n(0, slots + 1))),
                ("host", i64s(home.iter().copied().chain([spare]))),
                ("slot_address", i64s(slot_address)),
                ("clock", i64s([1])),
            ]
        };
        for (table, bytes) in contents {
            let memory = DeviceMemory::zeroed(device, bytes.len())?;
            memory.write(0, &bytes)?;
            tables.insert(table, (memory, bytes.len()));
        }
        let buffer = Buffer {
            tables,
            home,
            page_bytes,
            resident,
        };
        self.buffers.insert(name.to_owned(), buffer);
        Ok(())
    }

    /// A table's device address and byte length.
    pub fn table(&self, name: &str, table: &str) -> Result<(u64, usize)> {
        let (memory, len) = self
            .buffer(name)?
            .tables
            .get(table)
            .with_context(|| format!("{name} has no table {table}"))?;
        Ok((memory.ptr(), *len))
    }

    /// `name`'s tables as the regions of the inputs a plan names after the buffer, for a host that
    /// lends them to an executor as it loads. A buffer with no slots has none: no paging program
    /// takes its tables.
    pub fn regions(&self, name: &str) -> Result<BTreeMap<String, (u64, usize)>> {
        if !self.buffer(name)?.tables.contains_key("slots") {
            return Ok(BTreeMap::new());
        }
        TABLES
            .iter()
            .map(|table| Ok((format!("input:{name}__{table}"), self.table(name, table)?)))
            .collect()
    }

    /// Bind `name`'s tables into `executor`: each as the input the plan names after the buffer,
    /// the page table as what the kernels read the buffer through, and the host table as the page
    /// table of the pages' view the copy reads each page at its home through.
    pub fn bind(&self, executor: &mut Executor, name: &str) -> Result<()> {
        for (region, (ptr, len)) in self.regions(name)? {
            executor.set_region(&region, ptr, len, true)?;
        }
        let (table, len) = self.table(name, "table")?;
        executor.set_external(&Paging::table(name), table, len)?;
        if let Some((host, len)) = self.buffer(name)?.tables.get("host") {
            executor.set_external(&Paging::table(&format!("{name}__view")), host.ptr(), *len)?;
        }
        Ok(())
    }

    /// Stage the pages of the buffers each program of `programs` names: the pages off the device are
    /// copied whole into staging memory ahead of the launches that read them, with no list of which
    /// are read, so a captured graph records the copies. Each span of launches reads one half of the
    /// memory and the next span the other, so a span's pages are copied while the one before it
    /// runs; the programs run one at a time and share both halves. Resident pages are read at home.
    pub fn stage(
        &mut self,
        device: &Device,
        programs: &mut [(&mut Executor, Vec<String>)],
    ) -> Result<()> {
        if programs.is_empty() {
            return Ok(());
        }
        let spans = programs
            .iter()
            .map(|(program, names)| spans(program.program(), names))
            .collect::<Result<Vec<_>>>()?;
        let mut halves = [0, 0];
        for (at, span) in spans.iter().flat_map(|spans| spans.iter().enumerate()) {
            let bytes = span
                .names
                .iter()
                .map(|name| self.staged_bytes(name))
                .sum::<Result<usize>>()?;
            halves[at % 2] = bytes.max(halves[at % 2]);
        }
        let halves = [
            DeviceMemory::zeroed(device, halves[0])?,
            DeviceMemory::zeroed(device, halves[1])?,
        ];
        let mut tables = Vec::new();
        for ((program, _), spans) in programs.iter_mut().zip(spans) {
            let mut stages = Vec::new();
            for (at, Span { first, last, names }) in spans.into_iter().enumerate() {
                let (mut to, mut copies) = (halves[at % 2].ptr(), Vec::new());
                for name in &names {
                    let (buffer, bytes) = (self.buffer(name)?, self.staged_bytes(name)?);
                    let (resident, off) = buffer.home.split_at(buffer.resident);
                    let copied =
                        (0..off.len()).map(|page| (to + (page * buffer.page_bytes) as u64) as i64);
                    let table = i64s(resident.iter().copied().chain(copied));
                    let memory = DeviceMemory::zeroed(device, table.len())?;
                    memory.write(0, &table)?;
                    program.set_external(&Paging::table(name), memory.ptr(), table.len())?;
                    tables.push(memory);
                    copies.push((to, off[0] as u64, off.len() * buffer.page_bytes));
                    to += bytes as u64;
                }
                stages.push(Stage {
                    first,
                    last,
                    copies,
                });
            }
            program.set_stages(stages)?;
        }
        self.staged.extend(halves.into_iter().chain(tables));
        Ok(())
    }

    /// The staging memory `name`'s pages off the device take.
    fn staged_bytes(&self, name: &str) -> Result<usize> {
        let buffer = self.buffer(name)?;
        let bytes = (buffer.home.len() - buffer.resident) * buffer.page_bytes;
        Ok(bytes.next_multiple_of(STAGE_ALIGNMENT))
    }

    fn buffer(&self, name: &str) -> Result<&Buffer> {
        self.buffers
            .get(name)
            .with_context(|| format!("{name} is not a paged buffer the pager declared"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_spans_share_a_stage_and_the_rest_follow_in_launch_order() {
        let span = |first, last, name: &str| Span {
            first,
            last,
            names: vec![name.to_owned()],
        };
        let spans = merge(vec![
            span(9, 9, "down"),
            span(3, 7, "gate_up"),
            span(5, 8, "gate_up_scale"),
            span(9, 9, "down_scale"),
        ]);
        let found: Vec<_> = spans
            .iter()
            .map(|span| (span.first, span.last, span.names.join(" ")))
            .collect();
        assert_eq!(
            found,
            [
                (3, 8, "gate_up gate_up_scale".to_owned()),
                (9, 9, "down down_scale".to_owned()),
            ]
        );
    }
}
