//! The fingerprint of a kernel: one number for what it stores, whatever way it is written.
//!
//! The kernel is run on hash values ([`run`]). Every load gets a value made of its buffer and its cell, every
//! operation is replaced by one on such values that has the laws of the operation ([`model`]), and each stored cell
//! ends with the value of what it holds. The fingerprint is the sum, over the stored cells, of a hash of the cell
//! and its value. No form is taken: two kernels that store equal terms in equal cells have one fingerprint, since
//! equal terms have one value. Two that differ have two, but for a collision of the hash.
//!
//! No compile calls this yet. What the run does not cover it refuses by name, as [`Error::NotTold`]: a load ahead of
//! the store of its cell, a cell stored twice, a store at a loaded index, an operation that
//! rounds, a spelled infinity, a named size, a minimum, a loop over a window, and the statements of a launched kernel.
//! A buffer is told by the seed its name is given, so two kernels over other names have two fingerprints here.

mod fold;
mod model;
mod nest;
mod order;
pub mod probe;
mod run;
mod sizes;
mod symbol;
mod walk;

pub use fold::Rules;
pub use symbol::Size;

pub use nest::in_digits;
pub use walk::{Walked, shape_of, walk};

use std::collections::HashMap;

use crate::body::Body;
use crate::dtype::DType;
use crate::{Error, Name, Result};
use symbol::Colours;

/// The type each buffer of a kernel is declared at. A buffer it does not hold is read at the type its loads state,
/// and stored as the value stands.
pub type Buffers = HashMap<Name, DType>;

/// A kernel as it is asked for its fingerprint: its body, the types of its buffers, how many statements a run may
/// take, and the cells a run takes.
#[derive(Clone, Copy)]
pub struct Kernel<'a> {
    pub body: &'a Body,
    pub buffers: &'a Buffers,
    pub limit: u64,
    pub cells: Cells,
    /// The place of each named size of the body among them: the column of the table its numbers come from. Empty
    /// as a caller gives a kernel; the fingerprint and the key place the sizes themselves.
    pub places: &'a [(Name, usize)],
}

impl<'a> Kernel<'a> {
    /// A kernel as a caller asks for it, its sizes not placed yet.
    pub fn of(body: &'a Body, buffers: &'a Buffers, limit: u64, cells: Cells) -> Kernel<'a> {
        Kernel {
            body,
            buffers,
            limit,
            cells,
            places: &[],
        }
    }

    /// The run the labels of buffers and sizes are taken in: the first, or with a named size the first whose
    /// sizes are large.
    fn labels_run(&self) -> u64 {
        match self.places.is_empty() {
            true => 0,
            false => sizes::LABELS as u64,
        }
    }
}

/// The named sizes of `body`: the names it reads, by itself or by a subroutine it reaches, that nothing binds.
/// In the order of their names, which a key does not go by.
///
/// A size is read as a place: in an index, in an argument of a call, or in an end or the extent of a loop. A name
/// nothing binds that is read as a value alone is refused. It would be a number of one or more in every run, so a
/// choice by it would never take its other side, and a product with it would be what no float is held to.
pub fn named_sizes(body: &Body) -> Result<Vec<Name>> {
    use crate::statement::Statement;
    use std::collections::HashSet;
    #[derive(Default)]
    struct Read {
        subs: Vec<usize>,
        places: Vec<Name>,
        values: Vec<Name>,
        bound: HashSet<Name>,
    }
    fn read(body: &Body, found: &mut Read) {
        found.bound.extend(body.defined().iter().copied());
        found.bound.extend(body.defined_states().iter().copied());
        found.bound.extend(body.axis_names().iter().copied());
        for stmt in body.iter_stmts() {
            let reads = |of: &[crate::expr::Expression]| -> Vec<Name> {
                of.iter().flat_map(|place| place.free_vars()).collect()
            };
            match &*stmt {
                Statement::Load(load) => found.places.extend(reads(&load.index)),
                Statement::Write(write) => {
                    found.places.extend(reads(&write.index));
                    found.values.extend(stmt.deps());
                }
                Statement::Recur(recur) => found.places.extend(reads(&recur.args)),
                // The ends of a loop are places, as its extent is.
                Statement::Loop(l) => {
                    found.places.extend(l.axis.extent.expression.free_vars());
                    for end in l.range.iter().flat_map(|(first, last)| [first, last]) {
                        found.places.extend(end.free_vars());
                    }
                }
                Statement::Call(call) => {
                    found.places.extend(reads(&call.args));
                    let mut sub = Some(call.target.0.clone());
                    while let Some(held) = sub.take() {
                        let at = std::sync::Arc::as_ptr(&held) as usize;
                        if found.subs.contains(&at) {
                            break;
                        }
                        found.subs.push(at);
                        found.bound.extend(held.params());
                        read(&held.body, found);
                        sub = held
                            .seed
                            .as_ref()
                            .and_then(crate::body::Seed::value)
                            .cloned();
                    }
                }
                other => {
                    found.values.extend(other.deps());
                    for expression in other.own_expressions() {
                        found.values.extend(expression.free_vars());
                    }
                }
            }
        }
    }
    let mut found = Read::default();
    read(body, &mut found);
    let unbound = |names: &mut Vec<Name>| {
        names.retain(|name| !found.bound.contains(name));
        names.sort_by_key(|name| name.to_string());
        names.dedup();
    };
    let (mut places, mut values) = (
        std::mem::take(&mut found.places),
        std::mem::take(&mut found.values),
    );
    unbound(&mut places);
    unbound(&mut values);
    match values.iter().find(|name| !places.contains(name)) {
        Some(name) => Err(Error::NotTold(format!(
            "the fingerprint is not told: a name nothing binds that is read as a value: {name}"
        ))),
        None => Ok(places),
    }
}

/// The buffers `body` loads and stores, by itself or in a subroutine it reaches, in the order they are met in.
fn buffers_of(body: &Body) -> Vec<Name> {
    buffers_met(body, true)
}

/// [`buffers_of`], or those it loads alone.
fn buffers_met(body: &Body, stored: bool) -> Vec<Name> {
    use crate::statement::Statement;
    fn read(body: &Body, stored: bool, subs: &mut Vec<usize>, out: &mut Vec<Name>) {
        for stmt in body.iter_stmts() {
            let buffer = match &*stmt {
                Statement::Load(load) => Some(load.input),
                Statement::Write(write) if stored => Some(write.output),
                Statement::Call(call) => {
                    let mut sub = Some(call.target.0.clone());
                    while let Some(held) = sub.take() {
                        let at = std::sync::Arc::as_ptr(&held) as usize;
                        if subs.contains(&at) {
                            break;
                        }
                        subs.push(at);
                        read(&held.body, stored, subs, out);
                        sub = held
                            .seed
                            .as_ref()
                            .and_then(crate::body::Seed::value)
                            .cloned();
                    }
                    None
                }
                _ => None,
            };
            if let Some(buffer) = buffer.filter(|buffer| !out.contains(buffer)) {
                out.push(buffer);
            }
        }
    }
    let mut out = Vec::new();
    read(body, stored, &mut Vec::new(), &mut out);
    out
}

/// More named sizes than the table has columns for.
fn too_many_sizes<T>() -> Result<T> {
    Err(Error::NotTold(format!(
        "the fingerprint is not told: more than {} named sizes",
        sizes::PLACES
    )))
}

/// What a kernel stores, as one number, and how many cells that is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    pub key: u128,
    pub cells: usize,
    /// Whether a run met a test on loaded values or a loaded whole number: what one run answers one way only.
    pub tested: bool,
}

impl Fingerprint {
    pub fn text(&self) -> String {
        format!("{:032x}", self.key)
    }
}

/// Which cells of a kernel a run takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cells {
    /// Every cell the kernel stores, at every trip of every loop.
    Every,
    /// The kept cells: the corners of the cells a buffer is stored at and the cells one apart from a corner, and
    /// of a fold the first two and the last two trips. Told for a box that one statement stores; every other shape
    /// is refused by name. A fingerprint of the kept cells is no fingerprint of every cell: the two never meet.
    Kept,
    /// PROTOTYPE. One random number in place of each trip, the body once for each stretch and each end of a loop.
    Free,
}

/// What `told` gives for the kernel of `body` over every cell, and over the kept cells where a run of every cell
/// is past its limit.
pub fn or_kept(
    body: &Body,
    buffers: &Buffers,
    limit: u64,
    told: &dyn Fn(Kernel) -> Result<Fingerprint>,
) -> Result<Fingerprint> {
    let over = |cells| Kernel::of(body, buffers, limit, cells);
    // A run at a large size ends on its kept cells alone.
    if !named_sizes(body)?.is_empty() {
        return told(over(Cells::Kept));
    }
    if probe::settings().skip && at_least(body) > limit {
        return told(over(Cells::Kept));
    }
    match told(over(Cells::Every)) {
        Err(Error::NotTold(why)) if why.ends_with(run::TOO_LONG) => told(over(Cells::Kept)),
        other => other,
    }
}

/// PROTOTYPE. The fewest statements a run over every cell of `body` takes: the trips of its loops with a number of
/// them, times their statements. What a call runs, and what a test picks, counts for nothing.
pub fn at_least(body: &Body) -> u64 {
    use crate::statement::Statement;
    let of = |stmt: &std::sync::Arc<Statement>| match &**stmt {
        Statement::Loop(l) if l.range.is_none() => {
            let trips = l.axis.extent.as_static().unwrap_or(0).max(0) as u64;
            trips.saturating_mul(at_least(&l.body)).saturating_add(1)
        }
        _ => 1,
    };
    body.stmts().iter().map(of).fold(0, u64::saturating_add)
}

/// What `told` gives for each of `bodies`, all over the same cells: every cell where every run ends, else the kept
/// cells. Two kernels are compared over the same cells: one whose run of every cell ends and one whose run does
/// not would else differ, though they are one kernel.
pub fn alike(
    bodies: &[&Body],
    buffers: &Buffers,
    limit: u64,
    told: &dyn Fn(Kernel) -> Result<Fingerprint>,
) -> Vec<Result<Fingerprint>> {
    let over = |cells| {
        let each = (bodies.iter()).map(|body| told(Kernel::of(body, buffers, limit, cells)));
        each.collect::<Vec<_>>()
    };
    let sized = |body: &&Body| named_sizes(body).is_ok_and(|sizes| !sizes.is_empty());
    if bodies.iter().any(sized) {
        return over(Cells::Kept);
    }
    let every = over(Cells::Every);
    let long = |found: &Result<Fingerprint>| matches!(found, Err(Error::NotTold(why)) if why.ends_with(run::TOO_LONG));
    match every.iter().any(long) {
        true => over(Cells::Kept),
        false => every,
    }
}

/// The seed of a buffer by its name.
pub fn by_name(buffer: Name) -> u64 {
    let words: Vec<u64> = buffer.as_str().bytes().map(u64::from).collect();
    model::mix(700, &words)
}

/// What the run `number` of `body` stores, as one number: the sum, over the stored cells, of a hash of the cell and
/// its value. Each buffer is under the seed `seed` gives it, and the run takes at most `limit` statements.
///
/// Two kernels that are one computation agree in every run. So two kernels are compared on the first run, and on
/// the further ones only where they agree there and one of them is `tested`: a kernel that meets no test on a
/// loaded value and no loaded whole number is told by one run.
pub fn of_run(kernel: Kernel, seed: &dyn Fn(Name) -> u64, number: u64) -> Result<Fingerprint> {
    if kernel.cells == Cells::Free {
        if probe::settings().symbols_order && !symbol::on() {
            return symbol::with(|| of_run(kernel, seed, number));
        }
        let run = timed(kernel, seed, number, true)?;
        let items = run::Item::all_joined(run.free.map(|free| free.out).unwrap_or_default());
        let start = u128::from(model::mix(604, &[3])) << 64 | u128::from(model::mix(604, &[2]));
        let key = items.iter().fold(start, |sum, item: &run::Item| {
            let words = item.words(seed(item.output));
            let (low, high) = (model::mix(600, &words), model::mix(601, &words));
            sum.wrapping_add(u128::from(high) << 64 | u128::from(low))
        });
        return Ok(Fingerprint {
            key,
            cells: items.len(),
            tested: true,
        });
    }
    let run = timed(kernel, seed, number, false)?;
    // A sum over the kept cells starts from a number of its own, so it is no sum over every cell.
    let start = match kernel.cells {
        Cells::Every => 0u128,
        _ => u128::from(model::mix(604, &[1])) << 64 | u128::from(model::mix(604, &[0])),
    };
    let (cells, tested) = (run.stored.len(), run.tested.get());
    // A run that met a test on a loaded value answered it one way, so what it stored says nothing of the other
    // side. A second run takes no side, and each cell goes into the sum with what it holds in both. A run that
    // met no such test is its own second run.
    let second = match tested {
        true => Some(timed(kernel, seed, number, true)?),
        false => None,
    };
    let twice = second.is_some();
    let second = second.as_ref().map_or(&run.stored, |second| &second.stored);
    let key = second.iter().fold(start, |sum, (cell, value)| {
        let (buffer, place) = cell;
        // A run that is its own second run holds the cell already.
        let first = if twice {
            run.stored.get(cell)
        } else {
            Some(value)
        };
        let words = std::iter::once(seed(*buffer))
            .chain(place.iter().map(|at| *at as u64))
            .chain(first.map_or([0; 4], |first| first.word))
            .chain(value.word);
        let (low, high) = (model::mixed(600, words.clone()), model::mixed(601, words));
        sum.wrapping_add(u128::from(high) << 64 | u128::from(low))
    });
    Ok(Fingerprint { key, cells, tested })
}

/// A run, with what it cost told to the probe.
fn timed<'a>(
    kernel: Kernel<'a>,
    seed: &'a dyn Fn(Name) -> u64,
    number: u64,
    no_side: bool,
) -> Result<run::Run<'a>> {
    let start = std::time::Instant::now();
    let run = run::Run::of(kernel, seed, number, no_side);
    probe::ran(probe::Ran {
        purpose: probe::purpose(),
        number,
        every: kernel.cells == Cells::Every,
        second: no_side,
        seconds: start.elapsed().as_secs_f64(),
        statements: run
            .as_ref()
            .map_or(kernel.limit, |run| run.statements(kernel.limit)),
        cells: run.as_ref().map_or(0, |run| run.stored.len()),
        passes: run.as_ref().map_or(0, |run| run.passes),
        told: run.is_ok(),
    });
    run
}

/// The fingerprint of `body` as the list of all its runs, in one number: what a test that groups many kernels
/// compares, since all of them then have the same list.
///
/// It is taken over every cell, and over the kept cells where that run is past its limit.
pub fn fingerprint(body: &Body, seed: &dyn Fn(Name) -> u64, limit: u64) -> Result<Fingerprint> {
    or_kept(body, &Buffers::new(), limit, &|kernel| {
        fingerprint_of(kernel, seed)
    })
}

/// The fingerprint of `kernel` over the cells it asks for.
pub fn fingerprint_of(kernel: Kernel, seed: &dyn Fn(Name) -> u64) -> Result<Fingerprint> {
    // Sizes a caller did not place stand in the order of their names, as buffers under `seed` go by theirs.
    let named = named_sizes(kernel.body)?;
    if kernel.places.is_empty() && !named.is_empty() {
        if named.len() > sizes::PLACES {
            return too_many_sizes();
        }
        let places: Vec<(Name, usize)> = named.into_iter().zip(0..).collect();
        let placed = Kernel {
            places: &places,
            ..kernel
        };
        return fingerprint_of(placed, seed);
    }
    let runs = runs_of(&kernel);
    let (mut key, mut cells, mut tested) = (0u128, 0, false);
    for number in runs {
        let run = of_run(kernel, seed, number)?;
        let words = [
            key as u64,
            (key >> 64) as u64,
            run.key as u64,
            (run.key >> 64) as u64,
        ];
        key = u128::from(model::mix(603, &words)) << 64 | u128::from(model::mix(602, &words));
        cells = cells.max(run.cells);
        tested |= run.tested;
    }
    if cells == 0 {
        return Err(Error::NotTold(
            "the fingerprint is not told: a kernel that stores no cell".into(),
        ));
    }
    Ok(Fingerprint { key, cells, tested })
}

/// The runs that make the number of `kernel`, its sizes placed.
fn runs_of(kernel: &Kernel) -> Vec<u64> {
    let settings = probe::settings();
    if kernel.cells == Cells::Free && settings.free_sizes {
        return vec![0];
    }
    match kernel.places.is_empty() {
        true => (0..settings.plain).collect(),
        false => settings.rows,
    }
}

/// How many runs make a fingerprint of a kernel with no named size. A run answers each test on loaded values one
/// way, so several are taken; no number of them tells every two kernels apart, and the exact comparison of two
/// bodies is what decides. A kernel with a named size takes the runs of the table of sizes.
const RUNS: u64 = 3;

/// The fingerprint of `body` that does not follow the names of its buffers: its key.
///
/// A buffer is told by a label, and all start under one. The label of a buffer is the fingerprint with that buffer
/// marked and the others under theirs, taken again until no more buffers are told apart. Where buffers still tie,
/// each of the least tied label in turn gets a label of its own, and the key is the least fingerprint of them: a
/// renaming that keeps the kernel gives one fingerprint in every such numbering, so a tie needs no care.
///
/// It is taken over every cell, and over the kept cells where that run is past its limit.
pub fn key(body: &Body, limit: u64) -> Result<Fingerprint> {
    or_kept(body, &Buffers::new(), limit, &key_of)
}

/// The key of `kernel` over the cells it asks for.
pub fn key_of(kernel: Kernel) -> Result<Fingerprint> {
    if kernel.cells == Cells::Free && probe::settings().symbols {
        return symbolic(kernel).map(|told| told.key);
    }
    run::holding(kernel.body, || key_held(kernel))
}

/// PROTOTYPE. A key of symbols: the text of what a kernel stores, which is the key, and a hash of it to look it up by.
#[derive(Clone, Debug)]
pub struct Symbolic {
    pub text: String,
    pub key: Fingerprint,
    /// The size of each run.
    pub sizes: Vec<Size>,
    /// What the order of the buffers took, the reading under it, the text, and the hash of the text.
    pub seconds: [f64; 4],
    /// How often the kernel was read, how many rounds of colours that took, and how many labels tied behind them.
    pub reads: [usize; 3],
    /// The buffers and the sizes in the order of their numbers.
    pub order: [Vec<Name>; 2],
}

/// The buffers under their last labels, and the named sizes under their places.
type Order = (Vec<(Name, u64)>, Vec<(Name, usize)>);

thread_local! {
    /// The labels the last numeric key was least under.
    static ORDER: std::cell::RefCell<Order> = std::cell::RefCell::default();
}

/// The key of `kernel` with symbols for values. The buffers and the sizes are numbered as the numeric key numbers
/// them: a hash settles their order and nothing else, so an accident of it loses a match and joins nothing.
pub fn symbolic(kernel: Kernel) -> Result<Symbolic> {
    let settings = probe::settings();
    if settings.symbols_roles {
        return run::holding(kernel.body, || by_roles(kernel));
    }
    let start = std::time::Instant::now();
    probe::set(probe::Settings {
        symbols: false,
        ..settings.clone()
    });
    let key = key_of(kernel);
    probe::set(settings.clone());
    key?;
    let (labels, places) = ORDER.take();
    let mut order: Vec<(u64, Name)> = labels.iter().map(|(name, label)| (*label, *name)).collect();
    order.sort_by_key(|(label, _)| *label);
    let mut names: Vec<Name> = order.into_iter().map(|(_, name)| name).collect();
    names.extend(
        buffers_of(kernel.body)
            .into_iter()
            .filter(|name| !labels.iter().any(|(held, _)| held == name)),
    );
    let numbering = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let seed = |buffer: Name| {
        names
            .iter()
            .position(|held| *held == buffer)
            .map_or(0, |at| at as u64 + 1)
    };
    let placed = Kernel {
        places: &places,
        ..kernel
    };
    // What is declared of a buffer is part of the key. One that no stored cell reaches has no label, and is left out.
    let mut text = String::new();
    for (name, _) in &labels {
        let dtype = kernel
            .buffers
            .get(name)
            .map_or("?".to_string(), |dtype| dtype.to_string());
        let shape = settings.shapes.get(name).cloned().unwrap_or_default();
        text += &format!("b{} {dtype} {shape}\n", seed(*name));
    }
    let mut lines: Vec<&str> = text.lines().collect();
    lines.sort_unstable();
    let head = lines.join("\n");
    let mut told = symbols_under(placed, &seed, head)?;
    told.seconds[0] = numbering;
    told.seconds[1] += start.elapsed().as_secs_f64() - told.seconds[1..].iter().sum::<f64>();
    Ok(told)
}

/// The text of `kernel` behind `head`, its buffers under the numbers `seed` gives them and its sizes placed.
pub fn symbols_under(kernel: Kernel, seed: &dyn Fn(Name) -> u64, head: String) -> Result<Symbolic> {
    let mut told_in = 0.0;
    let mut text = head;
    let mut sizes = Vec::new();
    let mut cells = 0;
    for number in runs_of(&kernel) {
        let (own, size, count) = run::holding(kernel.body, || {
            symbol::with(|| {
                let run = timed(kernel, seed, number, true)?;
                told_exactly()?;
                let flags = run.flags();
                let items =
                    run::Item::all_joined(run.free.map(|free| free.out).unwrap_or_default());
                let told: Vec<_> = items
                    .iter()
                    .map(|item: &run::Item| item.told(seed(item.output)))
                    .collect();
                let count = told.len();
                let start = std::time::Instant::now();
                let (text, size) =
                    symbol::text(told, flags.into_iter(), model::Code::of("sum over trips").0);
                told_in += start.elapsed().as_secs_f64();
                Ok::<_, Error>((text, size, count))
            })
        })?;
        text += &format!("\nrun {number}\n{own}");
        sizes.push(size);
        cells = cells.max(count);
    }
    if cells == 0 {
        return Err(Error::NotTold(
            "the fingerprint is not told: a kernel that stores no cell".into(),
        ));
    }
    let start = std::time::Instant::now();
    let words: Vec<u64> = text
        .as_bytes()
        .chunks(8)
        .map(|held| {
            held.iter()
                .fold(0, |word, byte| word << 8 | u64::from(*byte))
        })
        .collect();
    let key = u128::from(model::mix(610, &words)) << 64 | u128::from(model::mix(611, &words));
    let hashed_in = start.elapsed().as_secs_f64();
    Ok(Symbolic {
        text,
        key: Fingerprint {
            key,
            cells,
            tested: true,
        },
        sizes,
        seconds: [0.0, 0.0, told_in, hashed_in],
        reads: [0; 3],
        order: Default::default(),
    })
}

/// What a kernel stores, read with symbols.
struct Symbols<'a> {
    kernel: Kernel<'a>,
    /// Each buffer and size under a label of any kind.
    buffers: Vec<Name>,
    places: Vec<(Name, usize)>,
    reads: usize,
    rounds: usize,
    ties: usize,
}

impl Symbols<'_> {
    /// The kernel read under `colours`, and the colours that this reading gives.
    fn read(&mut self, colours: &Colours) -> Result<(Colours, bool)> {
        self.reads += 1;
        let label = |buffer: Name| {
            let at = self.buffers.iter().position(|held| *held == buffer);
            at.expect("a buffer of the kernel") as u64
        };
        let kernel = Kernel {
            places: &self.places,
            ..self.kernel
        };
        let (next, rounds, doubt) = symbol::with_colours(colours.clone(), || {
            let run = timed(kernel, &label, 0, true)?;
            told_exactly()?;
            let items = run::Item::all_joined(run.free.map(|free| free.out).unwrap_or_default());
            let stored: Vec<order::Stored> = (items.iter())
                .map(|item: &run::Item| {
                    let (values, text) = item.told(0);
                    order::Stored {
                        label: label(item.output),
                        values,
                        text,
                    }
                })
                .collect();
            let (next, rounds) = order::refined(colours, &stored);
            Ok::<_, Error>((next, rounds, symbol::doubt()))
        })?;
        self.rounds += rounds;
        Ok((next, doubt))
    }

    /// The text under colours that all differ: the buffers and the sizes numbered in the order of those.
    fn last(&mut self, colours: &Colours) -> Result<Symbolic> {
        self.reads += 1;
        let ranked = |held: &HashMap<u64, u64>| {
            let mut order: Vec<(u64, u64)> = held.iter().map(|(label, of)| (*of, *label)).collect();
            order.sort_unstable();
            order.into_iter().map(|(_, label)| label as usize).collect()
        };
        let buffers: Vec<usize> = ranked(&colours.buffers);
        let sizes: Vec<usize> = ranked(&colours.sizes);
        let order = [
            buffers
                .iter()
                .map(|at| self.buffers[*at])
                .collect::<Vec<Name>>(),
            sizes.iter().map(|at| self.places[*at].0).collect(),
        ];
        // A size that no stored value reaches takes a place behind the others.
        let dead = (self.places.iter()).filter(|(name, _)| !order[1].contains(name));
        let placed: Vec<(Name, usize)> = (order[1].iter().copied())
            .chain(dead.map(|(name, _)| *name))
            .zip(0..)
            .collect();
        let seed = |buffer: Name| {
            let at = order[0].iter().position(|held| *held == buffer);
            at.map_or(0, |at| at as u64 + 1)
        };
        let kernel = Kernel {
            places: &placed,
            ..self.kernel
        };
        let start = std::time::Instant::now();
        let mut told = symbols_under(kernel, &seed, declared(kernel, &order[0]))?;
        told.seconds[1] = start.elapsed().as_secs_f64() - told.seconds[2] - told.seconds[3];
        told.order = order;
        Ok(told)
    }

    /// What an order of the buffers and the sizes says of `colours`: the colour at each place.
    fn coloured(&self, order: &[Vec<Name>; 2], colours: &Colours) -> Vec<Option<u64>> {
        let buffers = (order[0].iter()).map(|name| {
            let at = self.buffers.iter().position(|held| held == name);
            at.and_then(|at| colours.buffers.get(&(at as u64)).copied())
        });
        let sizes = (order[1].iter()).map(|name| {
            let at = self.places.iter().position(|(held, _)| held == name);
            at.and_then(|at| colours.sizes.get(&(at as u64)).copied())
        });
        buffers.chain(sizes).collect()
    }

    /// The least text over the orders of what ties. Where two that tie give one text, and its places have the same
    /// colours in both, one is the other under a renaming, so one of them is enough.
    fn least(&mut self, colours: Colours, first: bool) -> Result<Vec<Symbolic>> {
        let (mut held, doubt) = self.read(&colours)?;
        let whole = |held: &Colours| held.buffers.len() + held.sizes.len();
        // Where the shape of a value was a choice between two of one colour, its colours say nothing but the first.
        if doubt {
            held.buffers = kept(&held.buffers, &colours.buffers);
            held.sizes = kept(&held.sizes, &colours.sizes);
        }
        loop {
            let count = order::distinct(&held);
            if count == whole(&held) {
                return Ok(vec![self.last(&held)?]);
            }
            if count == order::distinct(&colours) || doubt {
                break;
            }
            let (next, again) = self.read(&held)?;
            if again || order::distinct(&next) == count {
                break;
            }
            held = next;
        }
        let tied = |of: &HashMap<u64, u64>, buffer: bool| -> Vec<(u64, bool, u64)> {
            (of.iter())
                .filter(|(_, colour)| of.values().filter(|other| other == colour).count() >= 2)
                .map(|(label, colour)| (*colour, buffer, *label))
                .collect()
        };
        let mut all = [tied(&held.buffers, true), tied(&held.sizes, false)].concat();
        all.sort_unstable();
        self.ties = self.ties.max(all.len());
        let class = (all[0].0, all[0].1);
        let mut found: Vec<Symbolic> = Vec::new();
        let mut seen: Vec<(String, Vec<Option<u64>>)> = Vec::new();
        for (_, buffer, label) in all.iter().filter(|one| (one.0, one.1) == class) {
            let mut own = held.clone();
            let of = if *buffer {
                &mut own.buffers
            } else {
                &mut own.sizes
            };
            of.insert(*label, model::mix(801, &[class.0]));
            if first {
                return self.least(own, true);
            }
            if !found.is_empty() {
                let one = self.least(own.clone(), true)?;
                let coloured = self.coloured(&one[0].order, &own);
                if (seen.iter()).any(|(text, of)| *text == one[0].text && *of == coloured) {
                    continue;
                }
            }
            for told in self.least(own.clone(), false)? {
                seen.push((told.text.clone(), self.coloured(&told.order, &own)));
                found.push(told);
            }
        }
        Ok(found)
    }
}

/// The colours `old` of the labels that `new` holds.
fn kept(new: &HashMap<u64, u64>, old: &HashMap<u64, u64>) -> HashMap<u64, u64> {
    new.keys().map(|label| (*label, old[label])).collect()
}

fn told_exactly() -> Result<()> {
    match symbol::past() {
        true => Err(Error::NotTold(
            "the fingerprint is not told: a value too large to be held exactly".into(),
        )),
        false => Ok(()),
    }
}

/// What is declared of the buffers `order`, by their numbers.
fn declared(kernel: Kernel, order: &[Name]) -> String {
    let shapes = probe::settings().shapes;
    let lines: Vec<String> = (order.iter().zip(1..))
        .map(|(name, at)| {
            let dtype = kernel
                .buffers
                .get(name)
                .map_or("?".to_string(), |dtype| dtype.to_string());
            format!(
                "b{at} {dtype} {}",
                shapes.get(name).cloned().unwrap_or_default()
            )
        })
        .collect();
    lines.join("\n")
}

/// The key of symbols, the buffers and the sizes in the order of where they stand in them ([`order`]).
fn by_roles(kernel: Kernel) -> Result<Symbolic> {
    let start = std::time::Instant::now();
    let mut buffers = buffers_of(kernel.body);
    let mut names = named_sizes(kernel.body)?;
    // The labels of a kernel are of any kind, and an experiment gives it others.
    let turn = probe::settings().symbols_turn;
    if turn != 0 {
        buffers.sort_by_key(|name| {
            model::mix(
                turn,
                &name.to_string().bytes().map(u64::from).collect::<Vec<_>>(),
            )
        });
        names.sort_by_key(|name| {
            model::mix(
                turn,
                &name.to_string().bytes().map(u64::from).collect::<Vec<_>>(),
            )
        });
    }
    let shapes = probe::settings().shapes;
    let writes = kernel.body.writes();
    let stored: Vec<Name> = (writes.iter())
        .filter_map(|held| match &**held.stmt() {
            crate::statement::Statement::Write(write) => Some(write.output),
            _ => None,
        })
        .collect();
    let first = |buffer: Name| {
        let dtype = kernel
            .buffers
            .get(&buffer)
            .map_or(String::new(), |dtype| dtype.to_string());
        let shape = shapes.get(&buffer).cloned().unwrap_or_default();
        let words = format!("{dtype} {shape} {}", stored.contains(&buffer));
        model::mix(703, &words.bytes().map(u64::from).collect::<Vec<_>>())
    };
    let colours = Colours {
        buffers: (0..)
            .zip(buffers.iter().map(|buffer| first(*buffer)))
            .collect(),
        sizes: (0..names.len() as u64).map(|at| (at, 704)).collect(),
    };
    let mut symbols = Symbols {
        kernel,
        buffers,
        places: names.into_iter().zip(0..).collect(),
        reads: 0,
        rounds: 0,
        ties: 0,
    };
    let found = symbols.least(colours, false)?;
    let mut least = (found.into_iter())
        .min_by(|one, two| one.text.cmp(&two.text))
        .expect("an order of the buffers");
    least.reads = [symbols.reads, symbols.rounds, symbols.ties];
    let all = start.elapsed().as_secs_f64();
    let own: f64 = least.seconds[1..].iter().sum();
    least.seconds[0] = all - own;
    Ok(least)
}

/// The number of the least of [`least`], with its labels held for the symbols.
fn numbered(
    kernel: Kernel,
    labels: Vec<(Name, u64)>,
    known: Option<Vec<Fingerprint>>,
) -> Result<Fingerprint> {
    let (found, labels) = least(kernel, labels.len(), labels, known)?;
    ORDER.set((labels, kernel.places.to_vec()));
    Ok(found)
}

fn key_held(kernel: Kernel) -> Result<Fingerprint> {
    let named = named_sizes(kernel.body)?;
    if kernel.places.is_empty() && !named.is_empty() {
        return key_of_sized(kernel, &named);
    }
    let settings = probe::settings();
    // The labels come from the first run alone: they are part of how a body is written, and one run tells them.
    let first = |seed: &dyn Fn(Name) -> u64| of_run(kernel, seed, kernel.labels_run());
    // The buffers, as the body names them: a run reads only those its trips and its tests reach.
    let seen = buffers_of(kernel.body);
    // A buffer that no stored cell depends on is no buffer of the kernel: marking it moves nothing. Under one
    // label for all, `(A - B) * (C - D)` is nought whichever buffer is marked, and all four would look like such
    // buffers. So a buffer that does not move under one label is asked again with the buffers told apart: the
    // ones that moved by what marking them gave, which follows no order, and the others by their place among
    // themselves. It is asked of every run then: a buffer that only another run reads is no dead one.
    // The label a buffer starts under: the type it is declared at and whether the kernel stores it, so two
    // buffers of two types are apart before any run. A buffer with no type declared starts under the one label.
    let stored: Vec<Name> = (kernel.body.writes().iter())
        .filter_map(|held| match &**held.stmt() {
            crate::statement::Statement::Write(write) => Some(write.output),
            _ => None,
        })
        .collect();
    let start = |buffer: Name| match kernel.buffers.get(&buffer) {
        Some(dtype) => {
            let mut words: Vec<u64> = dtype.to_string().bytes().map(u64::from).collect();
            words.push(u64::from(stored.contains(&buffer)));
            words.extend(
                settings
                    .shapes
                    .get(&buffer)
                    .iter()
                    .flat_map(|shape| shape.bytes())
                    .map(u64::from),
            );
            model::mix(703, &words)
        }
        // With every trip free, two stretches are one where they give the same, and buffers under one label do.
        None if kernel.cells == Cells::Free => u64::from(stored.contains(&buffer)),
        None => 0,
    };
    if settings.labels == probe::Labels::Place {
        let place = |buffer: Name| seen.iter().position(|held| *held == buffer).unwrap_or(0) as u64;
        return fingerprint_of(kernel, &|buffer| {
            model::mix(704, &[start(buffer), place(buffer)])
        });
    }
    let plain = probe::counted(probe::Purpose::Plain, || {
        first(&|other| model::mix(700, &[start(other), 0]))
    })?;
    let mut moved: Vec<(Name, u64)> = Vec::new();
    let mut still: Vec<Name> = Vec::new();
    let mut marks: Vec<Fingerprint> = Vec::new();
    for buffer in &seen {
        // A buffer alone under its first label needs no run: if it is dead, its label reaches no number.
        let alone = || {
            seen.iter()
                .filter(|other| start(**other) == start(*buffer))
                .count()
                == 1
        };
        if settings.labels == probe::Labels::Tied && alone() {
            moved.push((*buffer, start(*buffer)));
            continue;
        }
        let marked = probe::counted(probe::Purpose::Mark, || {
            first(&|other| model::mix(700, &[start(other), u64::from(other == *buffer)]))
        })?;
        marks.push(marked);
        match marked != plain {
            true => {
                let told = model::mix(701, &[0, marked.key as u64, (marked.key >> 64) as u64]);
                moved.push((*buffer, told));
            }
            false => still.push(*buffer),
        }
    }
    let mut labels: Vec<(Name, u64)> = (moved.iter())
        .map(|(buffer, _)| (*buffer, start(*buffer)))
        .collect();
    if !still.is_empty() {
        let apart = |buffer: Name| match moved.iter().find(|(held, _)| *held == buffer) {
            Some((_, told)) => *told,
            None => {
                let place = still.iter().position(|held| *held == buffer);
                model::mix(702, &[place.map_or(0, |at| at as u64 + 1)])
            }
        };
        // Run by run, up to the first that tells: the buffer is live then, and no further run says more.
        let mut plains: Vec<Fingerprint> = Vec::new();
        let mut live = |marked: &dyn Fn(Name) -> u64| -> Result<bool> {
            for (at, number) in runs_of(&kernel).into_iter().enumerate() {
                if plains.len() == at {
                    plains.push(of_run(
                        kernel,
                        &|other| model::mix(700, &[apart(other), 0]),
                        number,
                    )?);
                }
                if of_run(kernel, marked, number)?.key != plains[at].key {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        for buffer in still.iter().filter(|_| settings.reuse) {
            let marked =
                |other: Name| model::mix(700, &[apart(other), u64::from(other == *buffer)]);
            if probe::counted(probe::Purpose::Still, || live(&marked))? {
                labels.push((*buffer, start(*buffer)));
            }
        }
        let old: &[Name] = if settings.reuse { &[] } else { &still };
        if old.is_empty() {
            return numbered(kernel, labels, None);
        }
        let plain = probe::counted(probe::Purpose::Still, || {
            fingerprint_of(kernel, &|other| model::mix(700, &[apart(other), 0]))
        })?;
        for buffer in old {
            let marked =
                |other: Name| model::mix(700, &[apart(other), u64::from(other == *buffer)]);
            if probe::counted(probe::Purpose::Still, || fingerprint_of(kernel, &marked))? != plain {
                labels.push((*buffer, start(*buffer)));
            }
        }
    }
    // The least fingerprint over the numberings of the tied buffers is the key.
    let marks =
        (settings.reuse && still.is_empty() && marks.len() == labels.len()).then_some(marks);
    numbered(kernel, labels, marks)
}

/// The key of a kernel with the named sizes `named`. A size is labelled as a buffer is: by the fingerprint with its
/// number another than the others', all buffers under one label. The sizes take their places in the order of their
/// labels, and where labels tie, every order of those is tried and the least key is the key: a renaming of the
/// sizes that keeps the kernel gives the same keys in another order.
fn key_of_sized(kernel: Kernel, named: &[Name]) -> Result<Fingerprint> {
    if named.len() > sizes::PLACES {
        return too_many_sizes();
    }
    let role = probe::settings().labels == probe::Labels::Place;
    if role || (named.len() == 1 && probe::settings().reuse) {
        // One size has one order. By the place, the sizes stand as they are given.
        let places: Vec<(Name, usize)> = named.iter().copied().zip(0..).collect();
        return key_of(Kernel {
            places: &places,
            ..kernel
        });
    }
    let mut labelled: Vec<(u128, Name)> = Vec::with_capacity(named.len());
    for size in named {
        let places: Vec<(Name, usize)> = (named.iter())
            .map(|other| (*other, usize::from(other == size)))
            .collect();
        let marked = Kernel {
            places: &places,
            ..kernel
        };
        // A labelling that is refused, as a quotient by a difference of two sizes at one number is, is a label
        // of its own: the size then ties with the others like it, and their orders are tried.
        let label = probe::counted(probe::Purpose::Size, || {
            of_run(marked, &|_| 0, marked.labels_run())
        });
        labelled.push((label.map_or(0, |found| found.key), *size));
    }
    labelled.sort_by_key(|(label, size)| (*label, size.to_string()));
    // The orders: the sizes by their labels, those of one label in every order.
    let mut orders: Vec<Vec<Name>> = vec![Vec::new()];
    let mut at = 0;
    while at < labelled.len() {
        let tied: Vec<Name> = (labelled[at..].iter())
            .take_while(|(label, _)| *label == labelled[at].0)
            .map(|(_, size)| *size)
            .collect();
        at += tied.len();
        let mut next = Vec::new();
        for order in &orders {
            for turned in every_order(&tied) {
                next.push(order.iter().copied().chain(turned).collect());
            }
        }
        orders = next;
    }
    let mut best: Option<Fingerprint> = None;
    let mut held = Order::default();
    for order in orders {
        let places: Vec<(Name, usize)> = order.into_iter().zip(0..).collect();
        let found = key_of(Kernel {
            places: &places,
            ..kernel
        })?;
        if best.is_none_or(|best| found.key < best.key) {
            best = Some(found);
            held = ORDER.take();
        }
    }
    ORDER.set(held);
    Ok(best.expect("a kernel with a named size has an order of its sizes"))
}

/// Every order of `names`.
fn every_order(names: &[Name]) -> Vec<Vec<Name>> {
    match names {
        [] => vec![Vec::new()],
        _ => (0..names.len())
            .flat_map(|first| {
                let rest: Vec<Name> = (names.iter().enumerate())
                    .filter(|(at, _)| *at != first)
                    .map(|(_, name)| *name)
                    .collect();
                every_order(&rest).into_iter().map(move |mut order| {
                    order.insert(0, names[first]);
                    order
                })
            })
            .collect(),
    }
}

fn under(labels: &[(Name, u64)], buffer: Name) -> u64 {
    (labels.iter().find(|(held, _)| *held == buffer)).map_or(0, |(_, label)| *label)
}

fn distinct(labels: &[(Name, u64)]) -> usize {
    let found: std::collections::BTreeSet<u64> = labels.iter().map(|(_, label)| *label).collect();
    found.len()
}

/// `labels` with each buffer under the fingerprint that marks it, until that tells no more buffers apart.
///
/// `known` are the runs of the first round, where they were taken already.
fn refined(
    kernel: Kernel,
    labels: Vec<(Name, u64)>,
    known: Option<Vec<Fingerprint>>,
) -> Result<Vec<(Name, u64)>> {
    let settings = probe::settings();
    let tied_only = settings.labels == probe::Labels::Tied;
    let mut labels = labels;
    let mut known = known;
    for _ in 0..labels.len() {
        // Where no two labels are one, a round splits nothing, and its labels would be thrown away.
        if (settings.reuse || tied_only) && distinct(&labels) == labels.len() {
            break;
        }
        let first = known.take();
        let mut next = Vec::with_capacity(labels.len());
        for (at, (buffer, held)) in labels.iter().enumerate() {
            if tied_only && labels.iter().filter(|(_, other)| other == held).count() == 1 {
                next.push((*buffer, *held));
                continue;
            }
            let marked = |other: Name| {
                model::mix(700, &[under(&labels, other), u64::from(other == *buffer)])
            };
            let found = match &first {
                Some(known) => known[at],
                None => probe::counted(probe::Purpose::Round, || {
                    of_run(kernel, &marked, kernel.labels_run())
                })?,
            };
            // The label it had is part of the new one, or a round could give two buffers told apart one label.
            next.push((
                *buffer,
                model::mix(701, &[*held, found.key as u64, (found.key >> 64) as u64]),
            ));
        }
        if distinct(&next) == distinct(&labels) {
            break;
        }
        labels = next;
    }
    Ok(labels)
}

/// The least fingerprint of the first run over the numberings of the buffers that tie, at most `depth` buffers
/// deep, with the labels that give it.
type Labelled = (Fingerprint, Vec<(Name, u64)>);

fn least(
    kernel: Kernel,
    depth: usize,
    labels: Vec<(Name, u64)>,
    known: Option<Vec<Fingerprint>>,
) -> Result<Labelled> {
    // What picks among tied buffers is the key itself, over every run, and not one run of it.
    let plain = |labels: &[(Name, u64)]| fingerprint_of(kernel, &|buffer| under(labels, buffer));
    if depth == 0 {
        return Ok((plain(&labels)?, labels));
    }
    let labels = refined(kernel, labels, known)?;
    let tied = (labels.iter())
        .map(|(_, label)| *label)
        .filter(|label| labels.iter().filter(|(_, other)| other == label).count() >= 2)
        .min();
    let Some(tied) = tied else {
        return Ok((plain(&labels)?, labels));
    };
    let mut best: Option<Labelled> = None;
    for (buffer, _) in labels.iter().filter(|(_, label)| *label == tied) {
        let own: Vec<(Name, u64)> = (labels.iter())
            .map(|(other, label)| match other == buffer {
                true => (*other, model::mix(800, &[*label])),
                false => (*other, *label),
            })
            .collect();
        let found = least(kernel, depth - 1, own, None)?;
        if best.as_ref().is_none_or(|best| found.0.key < best.0.key) {
            best = Some(found);
        }
    }
    Ok(best.expect("a tied buffer"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    fn of(text: &str) -> Result<String> {
        fingerprint(&parse_body(text)?, &by_name, 1_000_000).map(|found| found.text())
    }

    fn refused(text: &str) -> String {
        match of(text) {
            Err(Error::NotTold(why)) => why,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// A kernel with no types declared for its buffers.
    fn asked(body: &Body, limit: u64, cells: Cells) -> Kernel<'_> {
        static NONE: std::sync::LazyLock<Buffers> = std::sync::LazyLock::new(Buffers::new);
        Kernel::of(body, &NONE, limit, cells)
    }

    fn kept(text: &str) -> Result<Fingerprint> {
        fingerprint_of(asked(&parse_body(text)?, 1_000_000, Cells::Kept), &by_name)
    }

    fn kept_refused(text: &str) -> String {
        match kept(text) {
            Err(Error::NotTold(why)) => why,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// The kept cells of a box are the first two and the last two along each coordinate: sixteen of a box of
    /// eight by six, whatever order its loops stand in, and a kernel that differs at a corner alone is another.
    #[test]
    fn the_kept_cells_of_a_box_are_its_ends_along_each_coordinate() {
        let rows = "for i in 0..16:\n  for j in 0..12:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let columns = "for j in 0..12:\n  for i in 0..16:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let turned =
            "for i in 0..16:\n  for j in 0..12:\n    x = load X[15 - i, j]\n    O[15 - i, j] = x\n";
        let found = kept(rows).unwrap();
        assert_eq!(found.cells, 16);
        assert_eq!(found, kept(columns).unwrap());
        assert_eq!(found, kept(turned).unwrap());
        let other =
            "for i in 0..16:\n  for j in 0..12:\n    x = load X[i, 11 - j]\n    O[i, j] = x\n";
        assert_ne!(found.key, kept(other).unwrap().key);
        // No fingerprint of the kept cells is one of every cell.
        assert_ne!(found.text(), of(rows).unwrap());
        // A loop of eight trips or fewer is kept whole: two at each end tell too little of a short range.
        let small = "for i in 0..8:\n  for j in 0..3:\n    x = load X[i, j]\n    O[i, j] = x\n";
        assert_eq!(kept(small).unwrap().cells, 24);
    }

    /// A coordinate that two loops give in digits keeps the two cells at each end of it, as the same coordinate
    /// under one loop does.
    #[test]
    fn a_coordinate_in_digits_keeps_the_cells_at_its_ends() {
        let digits = "for i in 0..16:\n  for q in 0..8:\n    for r in 0..4:\n      x = load X[i, 4 * q + r]\n      O[i, 4 * q + r] = x\n";
        let whole = "for i in 0..16:\n  for j in 0..32:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let found = kept(digits).unwrap();
        assert_eq!(found.cells, 16);
        assert_eq!(found, kept(whole).unwrap());
        // A digit that is no whole block of the one before leaves cells out, and is refused.
        let gaps = digits.replace("4 * q + r", "5 * q + r");
        assert!(kept_refused(&gaps).ends_with("not one loop a coordinate"));
    }

    /// A fold takes the first two and the last two trips of its range, and is no sum of four terms written out.
    #[test]
    fn a_fold_over_its_kept_trips_is_no_sum_of_those_terms_written_out() {
        let folded = "for i in 0..4:\n  for k in 0..16:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let spelled = "for i in 0..4:\n  a = load X[i, 0]\n  b = load X[i, 1]\n  c = load X[i, 14]\n  d = load X[i, 15]\n  s = a + b + c + d\n  O[i] = s\n";
        let longer = folded.replace("0..16", "0..17");
        let found = kept(folded).unwrap();
        assert_ne!(found.key, kept(spelled).unwrap().key);
        assert_ne!(found.key, kept(&longer).unwrap().key);
        // The order of the trips of a sum is no part of it.
        let turned = folded.replace("X[i, k]", "X[i, 15 - k]");
        assert_eq!(found, kept(&turned).unwrap());
        // The count of trips is told where the term does not read the trip.
        let still = |range: &str| {
            let text = folded.replace("X[i, k]", "X[i, 0]").replace("0..16", range);
            kept(&text).unwrap().key
        };
        assert_ne!(still("0..16"), still("0..100"));
    }

    /// A range is cut where a test of its trip changes its answer, and each stretch keeps its own ends and its own
    /// count: a comparison, a clamp, a quotient and a remainder of the trip are such tests. The proofs' session
    /// ran each pair on the sample as first built, which joined it.
    #[test]
    fn a_range_is_cut_at_the_tests_of_its_trip() {
        let folded = "for i in 0..4:\n  for k in 0..80:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let key = |text: &str| kept(text).unwrap().key;
        let with = |index: &str| key(&folded.replace("X[i, k]", index));
        // An index that bends in the middle of the range, where no end of the whole range looks.
        assert_ne!(with("X[i, min(k, 5)]"), with("X[i, min(k, 7)]"));
        assert_ne!(with("X[i, k % 7]"), with("X[i, k % 11]"));
        assert_ne!(with("X[i, k / 40]"), with("X[i, k / 41]"));
        assert_ne!(with("X[i, k < 18 ? k : 0]"), with("X[i, k < 20 ? k : 0]"));
        // A value chosen by the trip: another buffer in the middle, and a cut at another trip.
        let chosen = |test: &str| {
            let term = format!("y = load Y[i, k]\n    v = {test} ? x : y\n    s <- add(s, v)");
            key(&folded.replace("s <- add(s, x)", &term))
        };
        assert_ne!(chosen("k < 18"), key(folded));
        assert_ne!(chosen("k < 18"), chosen("k < 20"));
        // The loop turned, and the loop written as two, are the same kernel.
        let still =
            "y = load Y[i, 0]\n    z = load Z[i, 0]\n    v = k < 18 ? y : z\n    s <- add(s, v)";
        let turned = "y = load Y[i, 0]\n    z = load Z[i, 0]\n    v = 79 - k < 18 ? y : z\n    s <- add(s, v)";
        let one = key(&folded.replace("x = load X[i, k]\n    s <- add(s, x)", still));
        assert_eq!(
            one,
            key(&folded.replace("x = load X[i, k]\n    s <- add(s, x)", turned))
        );
        let two = "for i in 0..4:\n  for k in 0..18:\n    y = load Y[i, 0]\n    s <- add(s, y) over k\n  for k in 18..80 seed=false:\n    z = load Z[i, 0]\n    s <- add(s, z) over k\n  O[i] = s\n";
        assert_eq!(one, key(two));
        // A test of the trip against another loop that takes its kept trips is refused, and so is a range cut
        // into more stretches than the limit.
        let against = "for i in 0..80:\n  for k in 0..80:\n    x = load X[i, k]\n    y = load Y[i, k]\n    v = k < i ? x : y\n    s <- add(s, v) over k\n  O[i] = s\n";
        assert!(kept_refused(against).ends_with("a test that reads two loops"));
        let many = folded
            .replace("0..80", "0..800")
            .replace("X[i, k]", "X[i, k % 7]");
        assert!(kept_refused(&many).ends_with("more than 64 stretches"));
    }

    /// Each kept trip is told with its place in its stretch, counted from both ends. The trips of a sum have no
    /// order, so without its place one trip of a kernel stands in for another trip of another: the proofs'
    /// session found these pairs with one key on this code.
    #[test]
    fn a_kept_trip_is_told_with_its_place() {
        let key = |text: &str| kept(text).unwrap().key;
        let folded = |first: &str, second: &str| {
            let text = format!(
                "for a in 0..12:\n  x = load X[{first}]\n  y = load X[{second}]\n  v = x * y\n  s <- add(s, v) over a\nO[0] = s\n"
            );
            key(&text)
        };
        assert_ne!(folded("a", "111 - a"), folded("10 * a", "111 - 10 * a"));
        // The loop turned is the same kernel.
        assert_eq!(folded("a", "111 - a"), folded("11 - a", "100 + a"));
        // Through a subroutine called twice in a trip, and through a short inner loop.
        let called = |first: &str, second: &str| {
            let text = format!(
                "sub f(p in 0..200) -> x:\n  x = load X[p]\nfor a in 0..12:\n  x = call f[X]({first})\n  y = call f[X]({second})\n  v = x * y\n  s <- add(s, v) over a\nO[0] = s\n"
            );
            key(&text)
        };
        assert_ne!(called("10 * a", "10 * a + 1"), called("a", "a + 100"));
        let inner = |index: &str| {
            let text = format!(
                "for a in 0..12:\n  for j in 0..2 seed=false:\n    x = load X[{index}]\n    s <- add(s, x) over a, j\nO[0] = s\n"
            );
            key(&text)
        };
        assert_ne!(inner("10 * a + j"), inner("a + 100 * j"));
    }

    /// Two more ways one key stood for two kernels, found by the proofs' session on this code. A range that follows
    /// a kept loop slides past the cut of its own test, so the kept trips of the outer loop all lie on one side of
    /// two different cuts. And an index with a product of two loops is no sum of either.
    #[test]
    fn a_range_that_slides_past_its_own_cut_and_a_product_of_two_loops_are_refused() {
        let slides = |cut: usize| {
            format!(
                "for a in 0..80:\n  for b in a..a + 20:\n    x = load X[b]\n    y = load Y[b]\n    \
                 v = b < {cut} ? x : y\n    s <- add(s, v) over b\n  O[a] = s\n"
            )
        };
        for cut in [40, 50] {
            let refused = kept_refused(&slides(cut));
            assert!(
                refused.ends_with("a range that follows a kept loop, with a test of its own"),
                "{refused}"
            );
        }
        // A range that follows a kept loop and has no test of its own is read as before.
        kept("for a in 0..80:\n  for b in a..a + 20:\n    x = load X[b]\n    s <- add(s, x) over b\n  O[a] = s\n")
            .unwrap();
        let product = |index: &str| {
            format!(
                "for a in 0..12:\n  for b in 0..12:\n    x = load X[{index}]\n    O[a, b] = x\n"
            )
        };
        for index in ["11 * a + (111 - 2 * a) * b", "110 * a + (111 - 20 * a) * b"] {
            let refused = kept_refused(&product(index));
            assert!(
                refused.ends_with("a product of two loops in an index"),
                "{refused}"
            );
        }
    }

    /// Between the cuts of its tests a loop reads its trip as a whole-number sum in an index, or is refused by
    /// name: the trip as a number in the value or times itself, and more than three loads of one buffer that
    /// move by different steps.
    #[test]
    fn a_loop_that_does_not_read_its_trip_as_a_sum_is_refused_by_name() {
        let folded = "for i in 0..4:\n  for k in 0..80:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let refused = kept_refused(&folded.replace("X[i, k]", "X[i, k * k]"));
        assert!(
            refused.ends_with("its trip through what is no sum"),
            "{refused}"
        );
        let refused = kept_refused(&folded.replace("X[i, k]", "X[i, min(k / 4, 5)]"));
        assert!(refused.ends_with("a test of what a test cuts"), "{refused}");
        let number = folded.replace("s <- add(s, x)", "v = k * x\n    s <- add(s, v)");
        assert!(kept_refused(&number).ends_with("a number in a value or a test"));
        // Loads of one buffer that move by one step are told at any number; more than three that move by
        // different steps are not.
        let alike = "y = load X[i, k + 1]\n    z = load X[i, k + 2]\n    w = load X[i, k + 3]\n    v = x * y * z * w\n    s <- add(s, v)";
        assert!(kept(&folded.replace("s <- add(s, x)", alike)).is_ok());
        let four = "y = load X[i, 79 - k]\n    z = load X[i, k + 1]\n    w = load X[i, k + 2]\n    v = x * y * z * w\n    s <- add(s, v)";
        let refused = kept_refused(&folded.replace("s <- add(s, x)", four));
        assert!(
            refused.ends_with("more than three times, by different steps"),
            "{refused}"
        );
        // Eight trips run whole, whatever they read.
        let short = folded
            .replace("0..80", "0..8")
            .replace("X[i, k]", "X[i, k * k]");
        assert!(kept(&short).is_ok());
    }

    /// What the kept cells are not told for is refused by name, and never sampled another way.
    #[test]
    fn a_shape_the_kept_cells_are_not_told_for_is_refused_by_name() {
        let halves = "for i in 0..4:\n  x = load X[i]\n  O[i] = x\nfor i in 4..8:\n  x = load X[i]\n  O[i] = x\n";
        assert!(kept_refused(halves).ends_with("a buffer that several statements store"));
        let strided = "for i in 0..8:\n  x = load X[i]\n  O[2 * i] = x\n";
        assert!(kept_refused(strided).ends_with("not one loop a coordinate"));
        let slanted =
            "for i in 0..8:\n  for j in 0..8:\n    x = load X[i, j]\n    O[i + j, j] = x\n";
        assert!(kept_refused(slanted).ends_with("not one loop a coordinate"));
        let triangle =
            "for i in 0..8:\n  for j in 0..i + 1:\n    x = load X[i, j]\n    O[i, j] = x\n";
        assert!(kept_refused(triangle).ends_with("a range that follows an outer loop"));
        let state = "for i in 0..8:\n  x = load X[i]\n  S[i] = x\nfor i in 0..8:\n  y = load S[7 - i]\n  O[i] = y\n";
        assert!(kept_refused(state).ends_with("load a cell the kernel stores"));
        let running = "for i in 0..8:\n  x = load X[i]\n  s <- add(s, x) over i\n  O[i] = s\n";
        assert!(kept_refused(running).ends_with("a loop that stores and folds"));
    }

    /// A choice on a loaded value is told with both its arms and its test, whichever side the runs took: it is no
    /// copy of the arm they took, and a choice by a loop is no such choice.
    #[test]
    fn a_choice_on_a_loaded_value_is_told_with_both_arms_and_its_test() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let head =
            "i64 r = load R[0]\nbool t = TEST\nfor a in 0..4:\n  x = load X[a]\n  y = load Y[a]\n";
        let copied = "for a in 0..4:\n  x = load X[a]\n  O[a] = x\n";
        // Tests no draw answers both ways: the number is never that large.
        for test in ["0 <= r", "r < 100000", "r != 77777"] {
            let head = head.replace("TEST", test);
            let chosen = format!("{head}  v = where(t, x, y)\n  O[a] = v\n");
            assert_ne!(key(&chosen), key(copied), "{test}");
            let under = format!("{head}  if t:\n    O[a] = x\n  else:\n    O[a] = y\n");
            assert_ne!(key(&under), key(copied), "{test}");
        }
        // A choice by a loop is no choice on a loaded value: its other arm is another trip.
        let halves = "for a in 0..4:\n  x = load X[a]\n  y = load Y[a]\n  v = where(a < 2, x, y)\n  O[a] = v\n";
        let spelled = "for a in 0..2:\n  x = load X[a]\n  O[a] = x\nfor a in 2..4:\n  y = load Y[a]\n  O[a] = y\n";
        assert_eq!(key(halves), key(spelled));
    }

    /// Three pairs of kernels that differ only in what a choice holds, where every test holds in every run: which
    /// choice an arm belongs to, where the choice is used, and which test it is.
    #[test]
    fn kernels_that_differ_in_a_choice_no_run_takes_the_other_side_of_are_two() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let head = "i64 r = load R[0]\ni64 s = load S[0]\nbool p = r < 100000\nbool q = s < 100000\na = load A[0]\nb = load B[0]\nc = load C[0]\nd = load D[0]\n";
        let pairs = [
            (
                "u = where(p, a, b)\nv = where(q, c, d)\nw = a * b\nO[0] = u\nO[1] = v\nO[2] = w\n",
                "u = where(p, a, d)\nv = where(q, c, b)\nw = a * b\nO[0] = u\nO[1] = v\nO[2] = w\n",
            ),
            (
                "u = where(p, a, b)\nv = u * c\nO[0] = v\nO[1] = a\n",
                "u = where(p, a, b)\nv = a * c\nO[0] = v\nO[1] = u\n",
            ),
            (
                "bool t = r < 100\nu = where(t, a, b)\nO[0] = u\n",
                "bool t = r < 200\nu = where(t, a, b)\nO[0] = u\n",
            ),
        ];
        for (one, other) in pairs {
            let (first, second) = (format!("{head}{one}"), format!("{head}{other}"));
            assert_ne!(key(&first), key(&second), "{one}");
        }
    }

    /// Six pairs the second run joined wrongly while something in it was a number of the run and no hash: the
    /// side of a flag, a loaded mask, a maximum of loaded whole numbers, a number used as a test, `<=` of floats
    /// read as one less `<`, and a choice at the type of its first arm. Found by the proofs' session on this code.
    #[test]
    fn the_second_run_takes_no_side_of_anything_loaded() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let head = "i32 r = load R[0]\nbool p = r < 100000\nx = load X[0]\ny = load Y[0]\na = load A[0]\nb = load B[0]\n";
        let pairs = [
            (
                "i32 m = minimum(r, 100000)\nbool t = m < 200000\nv = where(t, a, b)\nO[0] = v\n",
                "bool t = r < 200000\nv = where(t, a, b)\nO[0] = v\n",
            ),
            (
                "bool m = load M[7]\nv = where(m, a, b)\nO[0] = v\n",
                "O[0] = a\n",
            ),
            (
                "for i in 0..4:\n  i32 e = load R[i]\n  m <- maximum(m, e) over i\nbool t = m < 100000\nv = where(t, a, b)\nO[0] = v\n",
                "O[0] = a\n",
            ),
            (
                "w = where(r, a, b)\nv = where(p, b, w)\nO[0] = v\n",
                "w = b + r * (a - b)\nv = where(p, b, w)\nO[0] = v\n",
            ),
            (
                "w = where(x, a, b)\nv = where(p, b, w)\nO[0] = v\n",
                "w = b + x * (a - b)\nv = where(p, b, w)\nO[0] = v\n",
            ),
            (
                "s = sqrt(x)\nbool t = s <= y\nw = where(t, a, b)\nv = where(p, a, w)\nO[0] = v\n",
                "s = sqrt(x)\nbool u = y < s\ni32 g = 1 - u\nw = where(g, a, b)\nv = where(p, a, w)\nO[0] = v\n",
            ),
            (
                "f16 h = load H[0]\nf32 w = where(p, h, a)\nO[0] = w\n",
                "f16 h = load H[0]\nf16 w = where(p, h, a)\nO[0] = w\n",
            ),
        ];
        for (one, other) in pairs {
            let (first, second) = (format!("{head}{one}"), format!("{head}{other}"));
            assert_ne!(key(&first), key(&second), "{one}");
        }
        // The opposite test with the arms swapped is the same choice, and so are the two sides of a test.
        let chosen = format!("{head}v = where(p, a, b)\nO[0] = v\n");
        let turned = format!("{head}bool q = r >= 100000\nv = where(q, b, a)\nO[0] = v\n");
        assert_eq!(key(&chosen), key(&turned));
        let sides = format!("{head}if p:\n  O[0] = a\nelse:\n  O[0] = b\n");
        assert_eq!(key(&chosen), key(&sides));
    }

    /// A store rounds to the type its buffer is declared at, written in the body or not: a sum stored in an f16
    /// buffer is one kernel with the conversion written ahead of the store and without it.
    #[test]
    fn a_store_rounds_to_the_type_of_its_buffer_written_or_not() {
        let head = "for i in 0..4:\n  for k in 0..4:\n    f16 a = load A[i, k]\n    f16 b = load B[k]\n    f32 v = a * b\n    s <- add(s, v) over k\n";
        let plain = parse_body(&format!("{head}  O[i] = s\n")).unwrap();
        let written = parse_body(&format!("{head}  f16 w = s\n  O[i] = w\n")).unwrap();
        let buffers: Buffers = ["A", "B", "O"]
            .map(|name| (Name::from(name), DType::F16))
            .into();
        let key = |body: &Body| {
            key_of(Kernel::of(body, &buffers, 1_000_000, Cells::Every))
                .unwrap()
                .key
        };
        assert_eq!(key(&plain), key(&written));
    }

    /// A product the body states no type for is computed at the type of its buffers. At f16 buffers it rounds
    /// where the same product stated at f32 does not, so the two are two kernels; at f32 buffers they are one.
    #[test]
    fn a_product_rounds_at_the_type_its_buffers_are_declared_at() {
        let plain = "for i in 0..4:\n  a = load A[i]\n  b = load B[i]\n  v = a * b\n  O[i] = v\n";
        let widened =
            "for i in 0..4:\n  a = load A[i]\n  b = load B[i]\n  f32 v = a * b\n  O[i] = v\n";
        let (plain, widened) = (parse_body(plain).unwrap(), parse_body(widened).unwrap());
        let key = |body: &Body, operands: DType| {
            let buffers: Buffers = [("A", operands), ("B", operands), ("O", DType::F32)]
                .map(|(name, dtype)| (Name::from(name), dtype))
                .into();
            key_of(Kernel::of(body, &buffers, 1_000_000, Cells::Every))
                .unwrap()
                .key
        };
        assert_eq!(key(&plain, DType::F32), key(&widened, DType::F32));
        assert_ne!(key(&plain, DType::F16), key(&widened, DType::F16));
        // The type of a buffer is part of the kernel.
        assert_ne!(key(&plain, DType::F32), key(&plain, DType::F16));
    }

    /// A kernel with a named size is told at the sizes of the table, by its kept cells. Its key follows no name of
    /// a size, and tells apart what reads the size another way.
    #[test]
    fn a_kernel_with_a_named_size_is_told_and_its_key_follows_no_name() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let copy = "for i in 0..N:\n  x = load X[i]\n  O[i] = x\n";
        assert_eq!(key(copy), key(&copy.replace('N', "M")));
        // Read from its other end.
        let turned = "for i in 0..N:\n  x = load X[N - 1 - i]\n  O[i] = x\n";
        assert_ne!(key(copy), key(turned));
        // Read through a clamp that the small sizes do not show.
        assert_ne!(
            key(copy),
            key("for i in 0..N:\n  x = load X[min(i, N - 3)]\n  O[i] = x\n")
        );
        assert_ne!(
            key(copy),
            key("for i in 0..N:\n  x = load X[min(i, 5)]\n  O[i] = x\n")
        );
        // A size that is a number is another kernel.
        assert_ne!(key(copy), key(&copy.replace('N', "8")));
        // Two sizes are told by where they stand: their names may be swapped, and one size for both is another.
        let two = "for i in 0..N:\n  for j in 0..M:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let swapped = "for i in 0..M:\n  for j in 0..N:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let square = "for i in 0..N:\n  for j in 0..N:\n    x = load X[i, j]\n    O[i, j] = x\n";
        assert_eq!(key(two), key(swapped));
        assert_ne!(key(two), key(square));
        // The smaller of two sizes is no one of them: each is the larger in some run.
        let least = "for i in 0..min(N, M):\n  x = load X[i]\n  O[i] = x\n";
        assert_ne!(key(least), key(&least.replace("min(N, M)", "N")));
        assert_eq!(key(least), key(&least.replace("min(N, M)", "min(M, N)")));
        // A sum over a size.
        let summed = "for i in 0..4:\n  for k in 0..N:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        assert_ne!(key(summed), key(&summed.replace("0..N", "0..N - 1")));
    }

    /// A buffer is dead only if marking it moves no run. One that only some runs read, behind a test of a size or
    /// of a loaded whole number, is a buffer of the kernel: taken for dead it had the label of every other such
    /// buffer, and the pairs below had one key. Found by the proofs' session on this code.
    #[test]
    fn a_buffer_that_only_some_runs_read_is_no_dead_buffer() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let head = "for i in 0..N:\n  a = load A[i]\n  b = load B[i]\n";
        let chosen = |value: &str| {
            key(&format!(
                "{head}  v = N % 2 == 0 ? {value} : 0.0\n  O[i] = v\n"
            ))
        };
        assert_ne!(chosen("a - b"), chosen("a - a"));
        assert_ne!(chosen("a * b"), chosen("a * a"));
        let summed = |term: &str| {
            let text = format!(
                "z = load Z[0]\nfor k in M..N:\n  a = load A[k]\n  b = load B[k]\n  v = {term}\n  s <- add(s, v) over k\nw = z + s\nO[0] = w\n"
            );
            key(&text)
        };
        assert_ne!(summed("a - b"), summed("a - a"));
        // With no size: a loaded whole number that is a multiple of five in one run and not in the next.
        let loaded = "i32 j = load J[0]\na = load A[0]\nb = load B[0]\n";
        let by = |difference: &str| {
            key(&format!(
                "{loaded}i32 q = (j % 5) // 4\nd = {difference}\nv = d * q\nO[0] = v\n"
            ))
        };
        assert_ne!(by("a - b"), by("a - a"));
        // Two buffers that tie in one run are told by the others: the key follows no order of their loads.
        let tied = |first: &str, second: &str| {
            let text = format!(
                "for i in 0..N:\n  {first} = load {}[i]\n  {second} = load {}[i]\n  c = N % 2 == 0 ? a : 0.0\n  v = a + b + c\n  O[i] = v\n",
                first.to_uppercase(),
                second.to_uppercase()
            );
            key(&text)
        };
        assert_eq!(tied("a", "b"), tied("b", "a"));
        // A kernel that divides by the difference of two sizes has no key: one run takes every size equal.
        let divides = "for i in 0..K:\n  x = load X[i + 100 // (N - M)]\n  O[i] = x\n";
        assert!(super::key(&parse_body(divides).unwrap(), 1_000_000).is_err());
    }

    /// A name nothing binds is a size where a place reads it. Read as a value alone it is refused: it would be
    /// one or more in every run, so a choice by it would never take its other side.
    #[test]
    fn a_name_nothing_binds_that_is_read_as_a_value_is_refused() {
        let refused = |text: &str| match key(&parse_body(text).unwrap(), 1_000_000) {
            Err(Error::NotTold(why)) => why,
            other => panic!("not refused: {other:?}"),
        };
        let chosen = "a = load A[0]\nb = load B[0]\nv = p ? a : b\nO[0] = v\n";
        assert!(refused(chosen).ends_with("read as a value: p"));
        let scaled = "x = load X[0]\nv = x * S\nO[0] = v\n";
        assert!(refused(scaled).ends_with("read as a value: S"));
        // A size that a place reads may be read as a value too.
        let mean =
            "for i in 0..N:\n  x = load X[i]\n  s <- add(s, x) over i\nv = s / N\nO[0] = v\n";
        assert!(key(&parse_body(mean).unwrap(), 1_000_000).is_ok());
    }

    /// A kernel with a named size whose shape the kept cells are not told for is refused by name, and so is one
    /// with more sizes than the table has columns.
    #[test]
    fn a_named_size_is_refused_where_the_kept_cells_are() {
        let refused = |text: &str| match key(&parse_body(text).unwrap(), 1_000_000) {
            Err(Error::NotTold(why)) => why,
            other => panic!("not refused: {other:?}"),
        };
        let halves = "for i in 0..N:\n  x = load X[i]\n  O[i] = x\nfor i in N..2 * N:\n  x = load X[i]\n  O[i] = x\n";
        assert!(refused(halves).ends_with("a buffer that several statements store"));
        let many = "for i in 0..A + B + C + D + E + F + G:\n  x = load X[i]\n  O[i] = x\n";
        assert!(refused(many).ends_with("more than 6 named sizes"));
    }

    /// Two kernels are compared over the same cells: where one of them is too long for every cell, both are told
    /// by their kept cells.
    #[test]
    fn two_kernels_are_compared_over_the_same_cells() {
        let long = "for i in 0..64:\n  for k in 0..64:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let short = "sub row(i in 0..64) -> s:\n  for k in 0..64:\n    x = load X[i, k]\n    s <- add(s, x) over k\nfor i in 0..64:\n  for j in 0..1:\n    v = call row[X](i)\n    P[i, j] = v\n";
        let (long, short) = (parse_body(long).unwrap(), parse_body(short).unwrap());
        let none = Buffers::new();
        let told = alike(&[&long, &long], &none, 1_000_000, &key_of);
        assert_eq!(told[0], key_of(asked(&long, 1_000_000, Cells::Every)));
        let told = alike(&[&long, &short], &none, 5_000, &key_of);
        assert_eq!(told[0], key_of(asked(&long, 5_000, Cells::Kept)));
        assert_eq!(told[1], key_of(asked(&short, 5_000, Cells::Kept)));
    }

    /// A kernel whose run of every cell is past its limit is told by its kept cells, and one within it by every
    /// cell as before.
    #[test]
    fn a_kernel_too_long_for_every_cell_is_told_by_its_kept_cells() {
        let long = "for i in 0..512:\n  for k in 0..512:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let body = parse_body(long).unwrap();
        let told = key(&body, 10_000).unwrap();
        assert_eq!(told, key_of(asked(&body, 10_000, Cells::Kept)).unwrap());
        assert_eq!(told.cells, 4);
        let short = "for i in 0..4:\n  x = load X[i]\n  O[i] = x\n";
        let body = parse_body(short).unwrap();
        assert_eq!(
            key(&body, 10_000).unwrap(),
            key_of(asked(&body, 10_000, Cells::Every)).unwrap()
        );
    }

    /// Under one label for all its buffers a product of two differences is nought whichever buffer is marked: it
    /// keeps its four buffers, and has no key of a kernel that stores nought.
    #[test]
    fn a_product_of_differences_keeps_its_buffers() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let head =
            "for i in 0..4:\n  a = load A[i]\n  b = load B[i]\n  c = load C[i]\n  d = load D[i]\n";
        let product = key(&format!(
            "{head}  x = a - b\n  y = c - d\n  v = x * y\n  O[i] = v\n"
        ));
        let nought = key(&format!("{head}  x = a - a\n  O[i] = x\n"));
        let other = key(&format!(
            "{head}  x = a - b\n  y = c - d\n  v = x + y\n  O[i] = v\n"
        ));
        assert_ne!(product, nought);
        assert_ne!(product, other);
        // And the same kernel under other names for its buffers has its key.
        let renamed = "for i in 0..4:\n  a = load P[i]\n  b = load Q[i]\n  c = load R[i]\n  d = load S[i]\n  x = c - d\n  y = a - b\n  v = y * x\n  O[i] = v\n";
        assert_eq!(product, key(renamed));
    }

    /// Loops the other way round, one split in two, one walked backwards, and a literal on either side.
    #[test]
    fn one_computation_has_one_fingerprint_however_its_loops_are_written() {
        let plain = of("for a in 0..2:\n  for b in 0..4:\n    x = load K[a, b]\n    y = 2 * x\n    O[a, b] = y\n").unwrap();
        let spellings = [
            "for b in 0..4:\n  for a in 0..2:\n    x = load K[a, b]\n    y = x * 2\n    O[a, b] = y\n",
            "for a in 0..2:\n  for b in 0..1:\n    x = load K[a, b]\n    y = x + x\n    O[a, b] = y\n  for b in 0..3:\n    x = load K[a, b + 1]\n    y = 2.0 * x\n    O[a, b + 1] = y\n",
            "for a in 0..2:\n  for b in 0..4:\n    x = load K[1 - a, 3 - b]\n    y = 4 * x\n    z = y / 2\n    O[1 - a, 3 - b] = z\n",
            "for c in 0..8:\n  x = load K[c / 4, c % 4]\n  y = x + x\n  O[c / 4, c % 4] = y\n",
        ];
        for spelling in spellings {
            assert_eq!(of(spelling).unwrap(), plain, "{spelling}");
        }
        let other = of("for a in 0..2:\n  for b in 0..4:\n    x = load K[a, b]\n    y = 3 * x\n    O[a, b] = y\n").unwrap();
        assert_ne!(other, plain);
    }

    /// A sum in two parts and in the other order is the sum, and a maximum holds its start.
    #[test]
    fn a_reduction_is_its_operation_over_its_trips() {
        let sum = "for i in 0..2:\n  for k in 0..4:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let parts = "for i in 0..2:\n  for k in 0..1:\n    x = load X[i, 3 - k]\n    s <- add(s, x) over k\n  for k in 0..3:\n    y = load X[i, k]\n    t <- add(t, y) over k\n  u = t + s\n  O[i] = u\n";
        assert_eq!(of(sum).unwrap(), of(parts).unwrap());
        let most = "for i in 0..2:\n  for k in 0..4:\n    x = load X[i, k]\n    m <- maximum(m, x) over k\n  O[i] = m\n";
        let backwards = "for i in 0..2:\n  for k in 0..4:\n    x = load X[i, 3 - k]\n    m <- maximum(m, x) over k\n  O[i] = m\n";
        let one_less = "for i in 0..2:\n  for k in 0..3:\n    x = load X[i, k]\n    m <- maximum(m, x) over k\n  O[i] = m\n";
        assert_eq!(of(most).unwrap(), of(backwards).unwrap());
        assert_ne!(of(most).unwrap(), of(one_less).unwrap());
        assert_ne!(of(most).unwrap(), of(sum).unwrap());
    }

    /// A product does not distribute, and the hexagon of six products is no pair of triangles.
    #[test]
    fn what_the_laws_tell_apart_has_two_fingerprints() {
        let scalar = |value: &str| {
            of(&format!(
                "x = load X[0]\ny = load Y[0]\nz = load Z[0]\n{value}\nO[0] = v\n"
            ))
            .unwrap()
        };
        assert_ne!(
            scalar("s = y + z\nv = x * s"),
            scalar("a = x * y\nb = x * z\nv = a + b")
        );
        assert_eq!(
            scalar("a = x * y\nv = a * z"),
            scalar("a = z * y\nv = x * a")
        );
        let pairs = |pairs: &[(usize, usize)]| {
            let loads: String = (0..6).map(|n| format!("x{n} = load X{n}[0]\n")).collect();
            let products: String = (pairs.iter().enumerate())
                .map(|(n, (a, b))| format!("p{n} = x{a} * x{b}\n"))
                .collect();
            let sum = (0..pairs.len())
                .map(|n| format!("p{n}"))
                .collect::<Vec<_>>()
                .join(" + ");
            of(&format!("{loads}{products}v = {sum}\nO[0] = v\n")).unwrap()
        };
        let hexagon = pairs(&[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)]);
        assert_eq!(
            hexagon,
            pairs(&[(5, 0), (3, 2), (1, 0), (4, 5), (2, 1), (4, 3)])
        );
        assert_ne!(
            hexagon,
            pairs(&[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
        );
    }

    /// The key does not follow the names of the buffers, and still tells two kernels apart.
    #[test]
    fn the_key_does_not_follow_names() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().text();
        let pairs = |names: [&str; 6], pairs: &[(usize, usize)]| {
            let loads: String = (0..6)
                .map(|n| format!("x{n} = load {}[0]\n", names[n]))
                .collect();
            let products: String = (pairs.iter().enumerate())
                .map(|(n, (a, b))| format!("p{n} = x{a} * x{b}\n"))
                .collect();
            let sum = (0..pairs.len())
                .map(|n| format!("p{n}"))
                .collect::<Vec<_>>()
                .join(" + ");
            key(&format!("{loads}{products}v = {sum}\nO[0] = v\n"))
        };
        let (plain, other) = (
            ["A", "B", "C", "D", "E", "F"],
            ["q", "Zed", "a", "M", "B", "k9"],
        );
        let hexagon = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)];
        let triangles = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)];
        assert_eq!(pairs(plain, &hexagon), pairs(other, &hexagon));
        assert_eq!(
            pairs(plain, &hexagon),
            pairs(plain, &[(3, 0), (0, 4), (4, 1), (1, 5), (5, 2), (2, 3)])
        );
        assert_ne!(pairs(plain, &hexagon), pairs(plain, &triangles));
        // Two outputs exchanged are one kernel under other names, and two kernels under their names.
        let two = |p: &str, q: &str| {
            format!(
                "a = load A[0]\nb = load B[0]\nx = exp(a)\ny = sin(b)\n{p}[0] = x\n{q}[0] = y\n"
            )
        };
        assert_eq!(key(&two("P", "Q")), key(&two("Q", "P")));
        assert_ne!(of(&two("P", "Q")).unwrap(), of(&two("Q", "P")).unwrap());
        assert_ne!(
            key(&two("P", "Q")),
            key("a = load A[0]\nb = load B[0]\nx = exp(a)\ny = exp(b)\nP[0] = x\nQ[0] = y\n")
        );
    }

    /// A buffer that is loaded and that no stored value depends on does not move the key.
    #[test]
    fn a_buffer_nothing_stored_depends_on_is_no_buffer_of_the_kernel() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().text();
        let read = "for i in 0..8:\n  v = load x[i]\n  s = load y[i]\n  z = s - s\n  u = exp(z)\n  O[i] = u\n";
        assert_eq!(
            key(read),
            key("let f32 one = 1.0\nfor i in 0..8:\n  O[i] = one\n")
        );
    }

    /// What the run does not cover is refused by name.
    #[test]
    fn what_is_not_covered_is_refused_by_name() {
        let twice = "for i in 0..4:\n  x = load X[i]\n  O[0] = x\n";
        assert!(refused(twice).ends_with("a cell stored twice"));
        let scattered = "for i in 0..4:\n  i32 at = load I[i]\n  x = load X[i]\n  O[at] = x\n";
        assert!(refused(scattered).ends_with("a store at a loaded index"));
        let long = "for i in 0..4096:\n  x = load X[i]\n  O[i] = x\n";
        let long = parse_body(long).unwrap();
        let every = fingerprint_of(asked(&long, 100, Cells::Every), &by_name);
        assert!(every.is_err());
    }

    /// A load reads what the kernel stores at its cell, wherever the store stands: the order of two nests, and of
    /// the trips of a loop, is no part of what is stored.
    #[test]
    fn a_load_reads_what_the_kernel_stores_wherever_the_store_stands() {
        let total = "for i in 0..4:\n  for k in 0..3:\n    s = load S[i, k]\n    acc <- add(acc, s) over k\n  T[i] = acc\n";
        let reader = "for i in 0..4:\n  for k in 0..3:\n    s = load S[i, k]\n    t = load T[i]\n    r = s / t\n    R[i, k] = r\n";
        assert_eq!(
            of(&format!("{total}{reader}")).unwrap(),
            of(&format!("{reader}{total}")).unwrap()
        );
        // A state whose steps are written last to first is the state.
        let seed = "for i in 0..2:\n  x = load X[i]\n  S[0, i] = x\n";
        let step = |t: &str| {
            format!(
                "for t in 0..3:\n  for i in 0..2:\n    s = load S[{t}, i]\n    v = exp(s)\n    S[{t} + 1, i] = v\n"
            )
        };
        assert_eq!(
            of(&format!("{seed}{}", step("t"))).unwrap(),
            of(&format!("{}{seed}", step("2 - t"))).unwrap()
        );
    }

    /// A cell that depends on itself is read in the order written: what came in while its store has not run.
    #[test]
    fn a_cell_that_depends_on_itself_is_read_in_the_order_written() {
        // A cell updated in place reads what came in, whichever way its loop runs.
        let in_place = |at: &str| {
            let text = format!(
                "for i in 0..4:\n  b = load B[{at}]\n  x = load X[{at}]\n  v = b + x\n  B[{at}] = v\n"
            );
            of(&text).unwrap()
        };
        assert_eq!(in_place("i"), in_place("3 - i"));
        // Every trip reads the first cell as it came in, and the same turned round reads it as stored: two
        // computations. The first is what the kernel gives with the load of the first cell taken once, ahead.
        let from_the_end =
            "for i in 0..4:\n  b = load B[0]\n  x = load X[3 - i]\n  v = b + x\n  B[3 - i] = v\n";
        let from_the_start =
            "for i in 0..4:\n  b = load B[0]\n  x = load X[i]\n  v = b + x\n  B[i] = v\n";
        assert_ne!(of(from_the_end).unwrap(), of(from_the_start).unwrap());
        let once =
            "b = load B[0]\nfor i in 0..4:\n  x = load X[3 - i]\n  v = b + x\n  B[3 - i] = v\n";
        assert_eq!(of(from_the_end).unwrap(), of(once).unwrap());
        // A cell that leads to a cycle is read in the order written too: the reader given ahead reads what came
        // in, and the one given behind what was stored.
        let update = "a = load A[0]\nx = load X[0]\nv = a + x\nA[0] = v\n";
        let reader = "e = load A[0]\nE[0] = e\n";
        assert_ne!(
            of(&format!("{reader}{update}")).unwrap(),
            of(&format!("{update}{reader}")).unwrap()
        );
        // Where nothing depends on itself, the order still says nothing.
        let total = "for k in 0..3:\n  s = load S[k]\n  acc <- add(acc, s) over k\nT[0] = acc\n";
        let read = "t = load T[0]\nR[0] = t\n";
        assert_eq!(
            of(&format!("{read}{total}")).unwrap(),
            of(&format!("{total}{read}")).unwrap()
        );
    }

    /// A type is a rounding: one to a type that already holds the value does nothing, and any other is kept.
    #[test]
    fn a_rounding_to_a_type_that_holds_the_value_does_nothing() {
        let halves = |value: &str| {
            let text = format!(
                "for i in 0..4:\n  f16 x = load X[i]\n  f16 y = load Y[i]\n  f16 z = load Z[i]\n  f32 a = load A[i]\n{value}\n  O[i] = v\n"
            );
            of(&text).unwrap()
        };
        let plain = halves("  f16 v = copy(x)");
        // A conversion to the type a value has, a widening, a widening and the narrowing back.
        assert_eq!(halves("  f32 v = copy(x)"), plain);
        assert_eq!(halves("  f32 w = copy(x)\n  f16 v = copy(w)"), plain);
        // Rounding twice is rounding once, and a narrowing with the widening back is no copy.
        let narrowed = halves("  f16 v = copy(a)");
        assert_eq!(halves("  f16 r = copy(a)\n  f16 v = copy(r)"), narrowed);
        assert_eq!(halves("  f16 r = copy(a)\n  f32 v = copy(r)"), narrowed);
        assert_ne!(narrowed, halves("  f32 v = copy(a)"));
        // One operation at two types is two computations.
        let narrow = halves("  f16 s = x + y\n  f32 v = copy(s)");
        assert_ne!(
            narrow,
            halves("  f32 p = copy(x)\n  f32 q = copy(y)\n  f32 v = p + q")
        );
        // A sum at one type is one collection in any order, rounded once, and an operand of a sum at another.
        let sum = halves("  f16 s = x + y\n  f16 v = s + z");
        assert_eq!(halves("  f16 s = z + y\n  f16 v = x + s"), sum);
        assert_ne!(
            halves("  f16 s = x + y\n  f32 v = s + a"),
            halves("  f32 p = copy(x)\n  f32 s = p + y\n  f32 v = s + a")
        );
        let folded = |ty: &str| {
            let text = format!(
                "for i in 0..2:\n  for k in 0..4:\n    f16 x = load X[i, k]\n    {ty} s <- add(s, x) over k\n  O[i] = s\n"
            );
            of(&text).unwrap()
        };
        let backwards = "for i in 0..2:\n  for k in 0..4:\n    f16 x = load X[i, 3 - k]\n    f16 s <- add(s, x) over k\n  O[i] = s\n";
        assert_eq!(folded("f16"), of(backwards).unwrap());
        assert_ne!(folded("f16"), folded("f32"));
    }

    /// A minimum is the maximum through a minus, and a product at a type that rounds is one collection.
    #[test]
    fn a_minimum_is_a_maximum_and_a_product_is_rounded_once() {
        let scalar = |value: &str| {
            of(&format!(
                "x = load X[0]\ny = load Y[0]\nz = load Z[0]\n{value}\nO[0] = v\n"
            ))
            .unwrap()
        };
        let least = scalar("v = minimum(x, y)");
        assert_eq!(scalar("v = minimum(y, x)"), least);
        assert_eq!(scalar("a = -x\nb = -y\nm = maximum(a, b)\nv = -m"), least);
        assert_ne!(scalar("v = maximum(x, y)"), least);
        let fold = |op: &str| {
            let text = format!(
                "for i in 0..2:\n  for k in 0..4:\n    x = load X[i, 3 - k]\n    m <- {op}(m, x) over k\n  O[i] = m\n"
            );
            of(&text).unwrap()
        };
        let forwards = "for i in 0..2:\n  for k in 0..4:\n    x = load X[i, k]\n    m <- minimum(m, x) over k\n  O[i] = m\n";
        assert_eq!(fold("minimum"), of(forwards).unwrap());
        assert_ne!(fold("minimum"), fold("maximum"));
        let halves = |value: &str| {
            let text = format!(
                "for i in 0..4:\n  f16 x = load X[i]\n  f16 y = load Y[i]\n  f16 z = load Z[i]\n{value}\n  O[i] = v\n"
            );
            of(&text).unwrap()
        };
        let product = halves("  f16 p = x * y\n  f16 v = p * z");
        assert_eq!(halves("  f16 p = z * y\n  f16 v = x * p"), product);
        assert_ne!(
            halves("  f16 p = x * y\n  f32 q = copy(p)\n  f32 v = q * z"),
            product
        );
        // A negation rounds nothing.
        assert_eq!(
            halves("  f16 n = -x\n  f16 v = -n"),
            halves("  f16 v = copy(x)")
        );
    }

    /// A name one statement binds is that value wherever it is read, and one bound twice is read where it stands.
    #[test]
    fn a_name_bound_once_is_its_value_wherever_it_is_read() {
        let behind = "for i in 0..4:\n  for k in 0..3:\n    x = load X[i, k]\n    m <- maximum(m, x) over k\n  O[i] = m\n";
        let ahead = "for i in 0..4:\n  O[i] = m\n  for k in 0..3:\n    x = load X[i, k]\n    m <- maximum(m, x) over k\n";
        assert_eq!(of(ahead).unwrap(), of(behind).unwrap());
        // A running sum read ahead of its update is the sum before the update.
        let before =
            "for i in 0..4:\n  x = load X[i]\n  p = copy(s)\n  s <- add(s, x) over i\n  O[i] = p\n";
        let after =
            "for i in 0..4:\n  x = load X[i]\n  s <- add(s, x) over i\n  p = copy(s)\n  O[i] = p\n";
        assert_ne!(of(before).unwrap(), of(after).unwrap());
        let twice =
            "for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  O[i] = y\n  y = -y\n  P[i] = y\n";
        let named =
            "for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  O[i] = y\n  z = -y\n  P[i] = z\n";
        assert_eq!(of(twice).unwrap(), of(named).unwrap());
        // A read ahead of every binding of a name bound twice reads the first, and stays ahead of the second.
        let first = "w = y + z\ny = load A[0]\ny = -y\nz = load B[0]\nO[0] = w\nQ[0] = y\n";
        let spelled = "a = load A[0]\nz = load B[0]\nw = a + z\ny = -a\nO[0] = w\nQ[0] = y\n";
        assert_eq!(of(first).unwrap(), of(spelled).unwrap());
    }

    /// A whole number is computed: a loaded one is a number in the run, and an index of it is a cell.
    #[test]
    fn a_whole_number_is_computed() {
        let gather = |index: &str| {
            let text =
                format!("for a in 0..8:\n  i32 i = load I[a]\n  x = load X[{index}]\n  O[a] = x\n");
            of(&text).unwrap()
        };
        // A quotient of a loaded whole number has no law where the run takes no side, so `(i // 4) // 8` is not
        // told to be `i // 32`: it is another kernel or it is not, and here it is another.
        assert_ne!(gather("0, i // 2"), gather("0, i"));
        assert_eq!(gather("0, i + 1 + 1"), gather("0, 2 + i"));
        // A byte sum wraps.
        let bytes = |value: &str| {
            let text = format!(
                "for a in 0..64:\n  u8 p = load P[a]\n  u8 q = load Q[a]\n{value}\n  O[a] = v\n"
            );
            of(&text).unwrap()
        };
        assert_eq!(
            bytes("  u8 s = p + q\n  u8 v = s + q"),
            bytes("  u8 s = q + q\n  u8 v = p + s")
        );
        assert_ne!(
            bytes("  u8 v = p + q"),
            bytes("  i32 w = copy(p)\n  i32 v = w + q")
        );
    }

    /// A test on loaded values has an answer in every run, and the laws of a choice hold run by run.
    #[test]
    fn a_test_on_loaded_values_is_answered_in_every_run() {
        let of_value = |value: &str| {
            let text = format!(
                "for i in 0..8:\n  x = load X[i]\n  y = load Y[i]\n  a = load A[i]\n  b = load B[i]\n{value}\n  O[i] = v\n"
            );
            of(&text).unwrap()
        };
        // An operation every branch has may stand outside the choice.
        let outside = of_value("  c = x < y ? a : b\n  v = c + 1.0");
        assert_eq!(
            of_value("  p = a + 1.0\n  q = b + 1.0\n  v = x < y ? p : q"),
            outside
        );
        // `y > x` is `x < y`, a choice of one value on both sides is that value, and another test is another.
        assert_eq!(of_value("  c = y > x ? a : b\n  v = c + 1.0"), outside);
        assert_eq!(of_value("  v = x < y ? a : a"), of_value("  v = copy(a)"));
        assert_ne!(of_value("  c = x <= y ? a : b\n  v = c + 1.0"), outside);
        assert_ne!(of_value("  c = x < y ? b : a\n  v = c + 1.0"), outside);
        // A comparison used as a value is the choice between one and nought.
        assert_eq!(
            of_value("  m = x < y\n  v = m * a"),
            of_value("  v = x < y ? a : 0.0")
        );
        // A store under a test is the store in the runs where the test holds.
        let under =
            "for i in 0..8:\n  x = load X[i]\n  a = load A[i]\n  if x < 0.0:\n    O[i] = a\n";
        let turned = "for i in 0..8:\n  x = load X[7 - i]\n  a = load A[7 - i]\n  if 0.0 > x:\n    O[7 - i] = a\n";
        assert_eq!(of(under).unwrap(), of(turned).unwrap());
    }

    /// A run says whether it met what one run answers one way only.
    #[test]
    fn a_run_says_whether_it_met_a_test() {
        let met = |text: &str| {
            let body = parse_body(text).unwrap();
            of_run(asked(&body, 100_000, Cells::Every), &by_name, 0)
                .unwrap()
                .tested
        };
        assert!(!met(
            "for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  O[i] = y\n"
        ));
        assert!(met(
            "for i in 0..4:\n  x = load X[i]\n  y = x < 0.0 ? 0.0 : x\n  O[i] = y\n"
        ));
        assert!(met(
            "for i in 0..4:\n  i32 at = load I[i]\n  x = load X[at]\n  O[i] = x\n"
        ));
        // A test on the loops alone is no such test.
        assert!(!met(
            "for i in 0..4:\n  x = load X[i]\n  y = i < 2 ? 0.0 : x\n  O[i] = y\n"
        ));
    }

    /// A state read a step back is what the step before stored.
    #[test]
    fn a_load_behind_the_store_of_its_cell_reads_what_was_stored() {
        let state = "for i in 0..4:\n  x = load X[i]\n  S[0, i] = x\nfor t in 0..3:\n  for i in 0..4:\n    s = load S[t, i]\n    w = load W[i]\n    v = s * w\n    S[t + 1, i] = v\n";
        let other = "for i in 0..4:\n  x = load X[i]\n  S[0, i] = x\nfor t in 0..3:\n  for i in 0..4:\n    s = load S[t, i]\n    w = load W[i]\n    v = w * s\n    S[t + 1, 3 - i + 2 * i - 3] = v\n";
        assert_eq!(of(state).unwrap(), of(other).unwrap());
    }
}
