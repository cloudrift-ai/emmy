//! The request memory: one device allocation, made at load, that holds every admitted request's
//! cache and Gated DeltaNet state. A request takes one *region* of it at admission: its positions
//! of every cache buffer, then its state blocks, each block one copy of every state buffer. The
//! regions are host bookkeeping, first fit over the free runs and coalesced on return, and a region
//! is zeroed when it is taken, since its bytes may hold another request's: an FP32 state's bytes
//! read as an FP8 key can be NaN, which attention's additive mask passes into the row. Nothing on
//! the device knows a region: every program reaches the cache and state through one-page tables
//! the host writes with a step's inputs (`generation.rs`).

use anyhow::{Context, Result, ensure};

use crate::cuda::{Device, DeviceMemory};

/// The alignment of every buffer in a region: past any load a kernel makes of its first element.
const ALIGNMENT: usize = 256;

/// What a region holds: the bytes a position takes in each cache buffer, and the bytes each state
/// buffer takes in a block, in the order the region lays them out.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub cache: Vec<(String, usize)>,
    pub state: Vec<(String, usize)>,
}

impl Layout {
    /// The bytes of one block: every state buffer once.
    pub fn block_bytes(&self) -> usize {
        self.state
            .iter()
            .map(|(_, bytes)| bytes.next_multiple_of(ALIGNMENT))
            .sum()
    }

    /// The bytes of a region of `positions` positions and `blocks` blocks.
    pub fn region_bytes(&self, positions: usize, blocks: usize) -> usize {
        let cache: usize = self
            .cache
            .iter()
            .map(|(_, bytes)| (positions * bytes).next_multiple_of(ALIGNMENT))
            .sum();
        cache + blocks * self.block_bytes()
    }
}

/// One request's part of the request memory.
#[derive(Debug)]
pub struct Region {
    pub(crate) offset: usize,
    bytes: usize,
    pub positions: usize,
    pub blocks: usize,
}

/// The free runs of the request memory, `(offset, bytes)` in address order; two never touch.
#[derive(Debug, PartialEq)]
struct Runs(Vec<(usize, usize)>);

impl Runs {
    /// The offset of `bytes` taken from the first run that holds them.
    fn take(&mut self, bytes: usize) -> Option<usize> {
        let at = self.0.iter().position(|&(_, run)| run >= bytes)?;
        let (offset, run) = self.0[at];
        if run == bytes {
            self.0.remove(at);
        } else {
            self.0[at] = (offset + bytes, run - bytes);
        }
        Some(offset)
    }

    /// Return `bytes` at `offset`, joined to the runs they touch.
    fn give(&mut self, offset: usize, bytes: usize) {
        let runs = &mut self.0;
        let at = runs.partition_point(|&(start, _)| start < offset);
        runs.insert(at, (offset, bytes));
        if at + 1 < runs.len() && offset + bytes == runs[at + 1].0 {
            runs[at].1 += runs.remove(at + 1).1;
        }
        if at > 0 && runs[at - 1].0 + runs[at - 1].1 == offset {
            runs[at - 1].1 += runs.remove(at).1;
        }
    }
}

pub struct RequestMemory {
    memory: DeviceMemory,
    layout: Layout,
    free: Runs,
}

impl RequestMemory {
    /// Allocate `bytes` of device memory for regions laid out as `layout`.
    pub fn new(device: &Device, layout: Layout, bytes: usize) -> Result<Self> {
        let memory = DeviceMemory::zeroed(device, bytes.max(1))?;
        Ok(Self {
            memory,
            layout,
            free: Runs(vec![(0, bytes)]),
        })
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Whether a free run holds a region of `positions` positions and `blocks` state blocks.
    pub fn fits(&self, positions: usize, blocks: usize) -> bool {
        let bytes = self.layout.region_bytes(positions, blocks).max(ALIGNMENT);
        self.free.0.iter().any(|&(_, run)| run >= bytes)
    }

    /// Take a region of `positions` positions and `blocks` state blocks from the first free run
    /// that holds it, zeroed.
    pub fn admit(&mut self, positions: usize, blocks: usize) -> Result<Region> {
        let bytes = self.layout.region_bytes(positions, blocks).max(ALIGNMENT);
        let offset = self.free.take(bytes).with_context(|| {
            format!("the request memory has no free run of {bytes} bytes for a region")
        })?;
        self.memory.zero(offset, bytes)?;
        Ok(Region {
            offset,
            bytes,
            positions,
            blocks,
        })
    }

    /// Return `region`'s memory, joined to the free runs it touches.
    pub fn retire(&mut self, region: Region) {
        self.free.give(region.offset, region.bytes);
    }

    /// The free bytes and the runs they lie in.
    pub fn free(&self) -> (usize, usize) {
        let runs = &self.free.0;
        (runs.iter().map(|&(_, bytes)| bytes).sum(), runs.len())
    }

    /// The address of cache buffer `name`'s first position in `region`.
    pub fn cache(&self, region: &Region, name: &str) -> Result<u64> {
        let mut offset = region.offset;
        for (cache, bytes) in &self.layout.cache {
            if cache == name {
                return Ok(self.memory.ptr() + offset as u64);
            }
            offset += (region.positions * bytes).next_multiple_of(ALIGNMENT);
        }
        anyhow::bail!("{name} is no cache buffer of the request memory")
    }

    /// The address of state buffer `name` in block `block` of `region`.
    pub fn state(&self, region: &Region, block: usize, name: &str) -> Result<u64> {
        ensure!(block < region.blocks, "a region has no block {block}");
        let cache: usize = self
            .layout
            .cache
            .iter()
            .map(|(_, bytes)| (region.positions * bytes).next_multiple_of(ALIGNMENT))
            .sum();
        let mut offset = region.offset + cache + block * self.layout.block_bytes();
        for (state, bytes) in &self.layout.state {
            if state == name {
                return Ok(self.memory.ptr() + offset as u64);
            }
            offset += bytes.next_multiple_of(ALIGNMENT);
        }
        anyhow::bail!("{name} is no state buffer of the request memory")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_take_the_first_run_that_fits_and_return_joined() {
        let mut runs = Runs(vec![(0, 100)]);
        let (a, b, c) = (runs.take(30), runs.take(30), runs.take(30));
        assert_eq!((a, b, c), (Some(0), Some(30), Some(60)));
        assert_eq!(runs.take(20), None);
        // A run between two taken regions is the first that fits a small one.
        runs.give(30, 30);
        assert_eq!(runs, Runs(vec![(30, 30), (90, 10)]));
        assert_eq!(runs.take(10), Some(30));
        runs.give(30, 10);
        // Returned in any order, the regions coalesce into the one run they came from.
        runs.give(60, 30);
        assert_eq!(runs, Runs(vec![(30, 70)]));
        runs.give(0, 30);
        assert_eq!(runs, Runs(vec![(0, 100)]));
    }

    #[test]
    fn a_region_lays_out_its_cache_then_its_blocks() {
        let layout = Layout {
            cache: vec![("k".into(), 8), ("v".into(), 8)],
            state: vec![("s".into(), 300), ("h".into(), 10)],
        };
        assert_eq!(layout.block_bytes(), 512 + 256);
        assert_eq!(layout.region_bytes(64, 2), 2 * 512 + 2 * 768);
        assert_eq!(layout.region_bytes(1, 0), 2 * 256);
    }
}
