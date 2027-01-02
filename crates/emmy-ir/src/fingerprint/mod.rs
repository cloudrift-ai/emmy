//! The key of a kernel: what it stores, whatever way it is written.
//!
//! The kernel is run once with a symbol in place of every value ([`symbol`]). A trip and a named size are symbols that
//! nothing is said of but their ranges, a load is one of its buffer and its place, and every operation is taken by its laws
//! and no others. So each value the kernel stores ends as one form, held exactly, and equal terms have one form. What a loop
//! makes of its terms has one too, wherever the loop starts, whichever way it runs and cut in two or not ([`fold`]). The key is the text of the stored values, their buffers in an order that follows no name
//! ([`order`]). Two kernels with one text are one kernel. A hash of the text finds one that may have it, and the texts
//! decide.
//!
//! The body is read in its digits first ([`nest`]), so a loop that is read by quotients and the nest it stands for are one
//! kernel. Ahead of that a nest that a fold runs on across is read as the one loop it stands for. No body is written for
//! a key beyond that: each rule on a loop is a law about values.
//!
//! A run over every cell ([`Cells::Every`]) is the plain reading of the same laws, for a short kernel: every trip of every
//! loop is taken, on numbers in place of symbols ([`every`], [`model`]). It shares the reading of the statements with the
//! key and none of its values, and it is what the key is held to.
//!
//! A run may take the laws of real numbers too ([`under_real_laws`]). What it gives then is no key: it says that two
//! kernels store the same numbers where nothing rounds, which is what a rewriting that changes a rounding keeps, and
//! it joins no evidence. A product is multiplied out, `exp` of a sum is a product, a quotient is a product by a
//! reciprocal, a factor that a loop does not move leaves its sum, a float type rounds nothing, and 8-bit float bits
//! decode to the number a load of them is. Where a product would be long it is left as it is, so a match may be
//! lost and none is made.
//!
//! A key decides whether two kernels are one, and says which buffer and which size of one is which of the other
//! ([`labelled`]). What the run does not cover it refuses by name, as [`Error::NotTold`]. With its trips
//! free that is a load of a buffer the kernel stores, two stores that may meet in one cell, an infinity that may give
//! no number, a loop that steps, and the statements of a launched kernel.

mod every;
mod fold;
pub mod memo;
mod model;
mod nest;
mod order;
mod ratio;
mod run;
#[cfg(test)]
mod search;
mod sizes;
mod symbol;

use std::collections::HashMap;
use std::rc::Rc;

use crate::body::Body;
use crate::dtype::DType;
use crate::normalize::distinct_names;
use crate::{Error, Name, Result};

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
    /// The row of the table of sizes the run takes, and the size in each of its columns. A key takes none: each named
    /// size is a symbol then ([`at_row`]).
    row: Option<(usize, &'a [Name])>,
    /// What the runs of one key read off the body, held from run to run.
    known: Option<&'a Rc<run::Known>>,
    /// The most trips a loop takes whole. A key has one number for it; a test asks for less, to keep the trips of a small
    /// loop free.
    whole: i64,
}

impl<'a> Kernel<'a> {
    /// A kernel as a caller asks for it.
    pub fn of(body: &'a Body, buffers: &'a Buffers, limit: u64, cells: Cells) -> Kernel<'a> {
        Kernel {
            body,
            buffers,
            limit,
            cells,
            row: None,
            known: None,
            whole: run::WHOLE,
        }
    }

    /// The kernel as its runs read it. Every way to ask for a number starts here.
    ///
    /// With its trips free the body is read in its digits, or as it stands where it has no such reading. The two mix:
    /// each is a body that stores what the kernel stores, so one key for a body in digits and for one that stands as it
    /// was given still says that the two kernels store the same.
    fn read(&self) -> Result<Rc<run::Known>> {
        if let Some(known) = self.known {
            return Ok(known.clone());
        }
        let sizes = named_sizes(self.body)?;
        let given = nest::loads_typed(&distinct_names(self.body)?, self.buffers)?;
        let body = match self.cells {
            Cells::Free => {
                run::bound_once(&given, &mut Default::default())?;
                let given = nest::running_as_loops(&given)?;
                let named = nest::one_by_one(&nest::own_names(&given)?)?;
                nest::in_digits(&named).unwrap_or(named)
            }
            Cells::Every => given,
        };
        Ok(Rc::new(run::Known::of(body, sizes, slices_of(self.body)?)))
    }

    /// The kernel as it stands, its names distinct and its loads typed: its loops are the ones it was given, none
    /// joined, taken apart or cut in digits. What a reader that keeps the loops of a kernel asks the run of.
    fn read_as_given(&self) -> Result<Rc<run::Known>> {
        let sizes = named_sizes(self.body)?;
        let given = nest::loads_typed(&distinct_names(self.body)?, self.buffers)?;
        run::bound_once(&given, &mut Default::default())?;
        Ok(Rc::new(run::Known::of(given, sizes, slices_of(self.body)?)))
    }

    /// The kernel as `known` read it.
    fn with(self, known: &'a Rc<run::Known>) -> Kernel<'a> {
        Kernel {
            body: &known.body,
            known: Some(known),
            ..self
        }
    }
}

/// The slices that the loops of `body` walk, its subroutines' too, each once: the extent of the axis a slice is of, and whether
/// a split over workgroups made it. A window says nothing of a value. But a kernel that is one block of a split is offered no
/// second one, whichever of its loops has the window, so it is another kernel than one with the same ranges of its own.
fn slices_of(body: &Body) -> Result<Vec<String>> {
    let mut found = std::collections::BTreeSet::new();
    let mut read = |body: &Body| {
        for stmt in body.iter_stmts() {
            let crate::statement::Statement::Loop(l) = &*stmt else {
                continue;
            };
            let Some(window) = &l.axis.window else {
                continue;
            };
            let extent = window
                .parent
                .as_ref()
                .and_then(|axis| axis.extent.as_static());
            // The name of a size is no part of a kernel.
            let extent = extent.map_or("a size".to_string(), |extent| extent.to_string());
            let split = if window.partition { ", split" } else { "" };
            found.insert(format!("a slice of {extent}{split}"));
        }
    };
    body.map_reached(&mut |sub| {
        read(&sub.body);
        Ok::<_, Error>(sub)
    })?;
    read(body);
    Ok(found.into_iter().collect())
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
    use crate::statement::Statement;
    fn read(body: &Body, subs: &mut Vec<usize>, out: &mut Vec<Name>) {
        for stmt in body.iter_stmts() {
            let buffer = match &*stmt {
                Statement::Load(load) => Some(load.input),
                Statement::Write(write) => Some(write.output),
                Statement::Call(call) => {
                    let mut sub = Some(call.target.0.clone());
                    while let Some(held) = sub.take() {
                        let at = std::sync::Arc::as_ptr(&held) as usize;
                        if subs.contains(&at) {
                            break;
                        }
                        subs.push(at);
                        read(&held.body, subs, out);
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
    read(body, &mut Vec::new(), &mut out);
    out
}

/// The name a size is told by where a buffer is told by its own. No buffer has it, and a buffer and a size of one kernel
/// may be spelled alike.
fn as_size(size: Name) -> Name {
    Name::new(&format!("size {size}"))
}

/// What a kernel stores, as one number, and how many cells or stores that is.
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
    /// A symbol in place of each trip, and the body of a loop once.
    Free,
}

/// What `told` gives for each of `bodies`, as a key is taken: with every trip free.
pub fn alike(
    bodies: &[&Body],
    buffers: &Buffers,
    limit: u64,
    told: &dyn Fn(Kernel) -> Result<Fingerprint>,
) -> Vec<Result<Fingerprint>> {
    let each = (bodies.iter()).map(|body| told(Kernel::of(body, buffers, limit, Cells::Free)));
    each.collect()
}

/// The seed of a buffer by its name.
pub fn by_name(buffer: Name) -> u64 {
    let words: Vec<u64> = buffer.as_str().bytes().map(u64::from).collect();
    model::mix(700, &words)
}

/// The answer for a kernel that stores nothing.
fn no_cell<T>() -> Result<T> {
    Err(Error::NotTold(
        "the fingerprint is not told: a kernel that stores no cell".into(),
    ))
}

/// Reads `kernel` with symbols for its values and gives what it stores to `work`. Each buffer and each size is under the
/// label `seed` gives it, and hashed by the colour `colours` gives that. The symbols are gone behind it.
fn read_symbols(
    kernel: Kernel,
    seed: &dyn Fn(Name) -> u64,
    colours: &symbol::Colours,
    work: &mut dyn FnMut(Vec<order::Stored>),
) -> Result<()> {
    symbol::with(colours, || {
        let run = run::Run::of(kernel, seed, 0, true)?;
        let slices: String = (run.slices().iter())
            .map(|slice| format!(" [{slice}]"))
            .collect();
        let items = run.free.map(|free| free.out).unwrap_or_default();
        if items.is_empty() {
            return no_cell();
        }
        let told = items.iter().map(|item| {
            let mut told = item.told();
            told.cells += &slices;
            told
        });
        work(told.collect());
        match symbol::past() {
            true => Err(Error::NotTold(
                "the fingerprint is not told: a value too large to be held exactly".into(),
            )),
            false => Ok(()),
        }
    })
}

/// The hash that a kernel of `stores` stores is looked up by, of the text that says what it stores.
fn of_text(text: &str, stores: usize) -> Fingerprint {
    let hash = blake3::hash(text.as_bytes());
    let bytes = hash.as_bytes().first_chunk().expect("sixteen bytes");
    Fingerprint {
        key: u128::from_be_bytes(*bytes),
        cells: stores,
        tested: true,
    }
}

/// The hash of what `kernel` stores by symbols, its buffers and sizes under the labels of `seed`.
fn under_labels(kernel: Kernel, seed: &dyn Fn(Name) -> u64) -> Result<Fingerprint> {
    let mut found = None;
    read_symbols(kernel, seed, &Default::default(), &mut |stored| {
        let stores = stored.len();
        let text = order::text(stored, seed, &|label| format!("{label:x}"));
        found = Some(of_text(&text, stores));
    })?;
    Ok(found.expect("what was read"))
}

/// `work` with every run of a key in it under the laws of real numbers too (the module's doc). What such a run gives
/// is the same for two kernels that differ in a rounding alone. It is no identity of a kernel.
pub fn under_real_laws<T>(work: impl FnOnce() -> T) -> T {
    symbol::with_real_laws(work)
}

/// The fingerprint of `body`, its trips free and its buffers told by the labels of `seed`.
pub fn fingerprint(body: &Body, seed: &dyn Fn(Name) -> u64, limit: u64) -> Result<Fingerprint> {
    fingerprint_of(Kernel::of(body, &Buffers::new(), limit, Cells::Free), seed)
}

/// The fingerprint of `kernel` over the cells it asks for, its buffers told by the labels of `seed`.
pub fn fingerprint_of(kernel: Kernel, seed: &dyn Fn(Name) -> u64) -> Result<Fingerprint> {
    let known = kernel.read()?;
    let kernel = kernel.with(&known);
    match kernel.cells {
        Cells::Free => under_labels(kernel, seed),
        Cells::Every => every::fingerprint_of(kernel, seed),
    }
}

/// What `kernel` stores where its named sizes are the numbers of the row `row` of the table of sizes, `sizes` in its
/// columns. No key reads it: it is what a test holds the key to. Two kernels with one key agree in every row, or the
/// key settled a test by the bounds of a size that some size does not.
pub fn at_row(
    kernel: Kernel,
    seed: &dyn Fn(Name) -> u64,
    row: usize,
    sizes: &[Name],
) -> Result<Fingerprint> {
    let known = kernel.read()?;
    let kernel = Kernel {
        row: Some((row, sizes)),
        ..kernel.with(&known)
    };
    match kernel.cells {
        Cells::Free => under_labels(kernel, seed),
        Cells::Every => every::of_answers(kernel, seed),
    }
}

/// A kernel, the seed of its buffers and its sizes.
#[cfg(test)]
type Told<'a> = (Kernel<'a>, &'a dyn Fn(Name) -> u64, &'a [Name]);

/// Whether two kernels store the same over every cell at the row `row`, each with the seed of its buffers and its sizes, and
/// how that was asked ([`every::agree`]). Beside it stands whether they agree in a run that takes no side of a test too.
#[cfg(test)]
fn agree_at_row(kernels: [Told; 2], row: usize) -> Result<(bool, every::Taken, bool)> {
    let [(one, ones, one_sizes), (other, others, other_sizes)] = kernels;
    let known = [one.read()?, other.read()?];
    let one = Kernel {
        row: Some((row, one_sizes)),
        ..one.with(&known[0])
    };
    let other = Kernel {
        row: Some((row, other_sizes)),
        ..other.with(&known[1])
    };
    let (same, taken) = every::agree([(one, ones), (other, others)])?;
    let no_side = [
        every::of_run(one, ones, 0)?,
        every::of_run(other, others, 0)?,
    ];
    let apart = no_side[0].tested == no_side[1].tested && no_side[0].key != no_side[1].key;
    Ok((same, taken, !apart))
}

/// The key of `body`: a fingerprint that does not follow the names of its buffers and its sizes.
pub fn key(body: &Body, limit: u64) -> Result<Fingerprint> {
    key_of(Kernel::of(body, &Buffers::new(), limit, Cells::Free))
}

/// The key of `kernel` over the cells it asks for.
pub fn key_of(kernel: Kernel) -> Result<Fingerprint> {
    match kernel.cells {
        Cells::Free => Ok(labelled(kernel)?.found),
        Cells::Every => every::key_of(kernel),
    }
}

/// A kernel's key with the numbering of its buffers and sizes that gives it. Two kernels with one text are one kernel
/// with its buffers and sizes renamed: a buffer of one is the buffer of the other under the same label, and a size of
/// one is the size of the other at the same place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Labelled {
    /// The hash of the text. Two kernels with two hashes are not told to be one, and of two with one the texts decide.
    pub found: Fingerprint,
    /// What the kernel stores, each buffer and size under its number: the key itself.
    pub text: String,
    /// Each buffer the body names, in the order it is met in, with its number in the text. A buffer that no stored cell
    /// depends on has none: the key says nothing of it.
    pub buffers: Vec<(Name, Option<u64>)>,
    /// The named sizes in the order of their numbers, and behind them those that no stored cell depends on.
    pub sizes: Vec<Name>,
}

/// The key of `kernel`, its trips free, with the labels and the order of sizes behind it. Where several numberings give
/// the least text, any of them does: a renaming that keeps the kernel takes one to the other.
pub fn labelled(kernel: Kernel) -> Result<Labelled> {
    let known = kernel.read()?;
    let buffers = buffers_of(kernel.body);
    let kernel = kernel.with(&known);
    let stored: Vec<Name> = (kernel.body.writes().iter())
        .filter_map(|held| match &**held.stmt() {
            crate::statement::Statement::Write(write) => Some(write.output),
            _ => None,
        })
        .collect();
    let declared = |buffer: Name| match kernel.buffers.get(&buffer) {
        Some(dtype) => dtype.to_string(),
        None => "?".to_string(),
    };
    let start = |buffer: &Name| {
        let mut words: Vec<u64> = declared(*buffer).bytes().map(u64::from).collect();
        words.push(stored.contains(buffer).into());
        model::mix(703, &words)
    };
    let sizes = known
        .sizes
        .iter()
        .map(|size| (as_size(*size), model::mix(704, &[])));
    let starts = buffers.iter().map(|buffer| (*buffer, start(buffer)));
    let (names, starts): (Vec<Name>, Vec<u64>) = starts.chain(sizes).unzip();
    let orders = order::Orders {
        taken: Default::default(),
        reader: &|seed, colours, work| read_symbols(kernel, seed, colours, work),
        names,
        buffers: buffers.len(),
        declared: &declared,
    };
    let order = orders.least((0..).zip(starts).collect())?;
    let label = |buffer: Name| (order.buffers.iter().zip(1..)).find(|(held, _)| **held == buffer);
    let mut sizes = known.sizes.clone();
    sizes.sort_by_key(|size| {
        let place = order.sizes.iter().position(|held| *held == as_size(*size));
        (place.is_none(), place)
    });
    Ok(Labelled {
        found: of_text(&order.text, order.stores),
        buffers: (buffers.iter())
            .map(|buffer| (*buffer, label(*buffer).map(|(_, at)| at)))
            .collect(),
        text: order.text,
        sizes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    /// The fingerprint of `text` over every cell, its buffers told by their names.
    fn every(text: &str) -> String {
        let body = parse_body(text).unwrap();
        let found = fingerprint_of(asked(&body, 1_000_000, Cells::Every), &by_name);
        found.unwrap().text()
    }

    /// Whether the kernels `one` and `other` store the same by the key's own laws, and by those of real numbers too.
    fn one_kernel(one: &str, other: &str) -> (bool, bool) {
        let told = |text: &str| {
            fingerprint(&parse_body(text).unwrap(), &by_name, 1_000_000)
                .unwrap()
                .text()
        };
        let real = |text: &str| under_real_laws(|| told(text));
        (told(one) == told(other), real(one) == real(other))
    }

    /// Under the laws of real numbers two kernels that differ in a rounding alone store the same: a product of sums
    /// multiplied out, `exp` of a sum as a product, a factor that a loop does not move behind its sum, and so two
    /// loops where the second reads the result of the first as plain sums in one loop. The key's own laws keep each
    /// pair apart, and the real ones keep apart what is another number.
    #[test]
    fn the_laws_of_real_numbers_join_what_differs_in_a_rounding_alone() {
        let rows = "for i in 0..8:\n";
        let softmax = format!(
            "{rows}  for k in 0..64:\n    f32 s = load x[i, k]\n    m <- maximum(m, s) over k\n  for j in 0..64:\n    f32 t = load x[i, j]\n    u = t - m\n    e = exp(u)\n    d <- add(d, e) over j\n  out[i] = d"
        );
        let plain_sum = format!(
            "{rows}  for k in 0..64:\n    f32 s = load x[i, k]\n    m <- maximum(m, s) over k\n    e = exp(s)\n    D <- add(D, e) over k\n  f = exp(m)\n  d = D / f\n  out[i] = d"
        );
        let variance = format!(
            "{rows}  for k in 0..64:\n    f32 a = load x[i, k]\n    s <- add(s, a) over k\n  mean = s * 0.015625\n  for j in 0..64:\n    f32 b = load x[i, j]\n    c = b - mean\n    q = c * c\n    v <- add(v, q) over j\n  out[i] = v"
        );
        let plain_sums = format!(
            "{rows}  for k in 0..64:\n    f32 a = load x[i, k]\n    s <- add(s, a) over k\n    q = a * a\n    t <- add(t, q) over k\n  mean = s * 0.015625\n  mm = mean * mean\n  v = t - 64 * mm\n  out[i] = v"
        );
        let inside = format!(
            "{rows}  f32 c = load w[i]\n  for k in 0..64:\n    f32 a = load x[i, k]\n    p = c * a\n    s <- add(s, p) over k\n  out[i] = s"
        );
        let behind = format!(
            "{rows}  f32 c = load w[i]\n  for k in 0..64:\n    f32 a = load x[i, k]\n    s <- add(s, a) over k\n  p = c * s\n  out[i] = p"
        );
        let each = format!(
            "{rows}  f32 c = load w[i]\n  f32 a = load x[i]\n  f32 b = load y[i]\n  p = c * a\n  q = c * b\n  r = p + q\n  out[i] = r"
        );
        let once = format!(
            "{rows}  f32 c = load w[i]\n  f32 a = load x[i]\n  f32 b = load y[i]\n  t = a + b\n  r = c * t\n  out[i] = r"
        );
        let narrow = format!(
            "{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  f16 p = a * b\n  f32 r = p + a\n  out[i] = r"
        );
        let wide = format!(
            "{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  f32 p = a * b\n  f32 r = p + a\n  out[i] = r"
        );
        for (one, other) in [
            (&softmax, &plain_sum),
            (&variance, &plain_sums),
            (&inside, &behind),
            (&each, &once),
            (&narrow, &wide),
        ] {
            assert_eq!(one_kernel(one, other), (false, true), "{one}\n{other}");
        }
        // Other numbers stay two: a quotient turned over, `exp` of a product, and a sum of distances from a mean.
        let over =
            format!("{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  r = a / b\n  out[i] = r");
        let under =
            format!("{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  r = b / a\n  out[i] = r");
        let of_product = format!(
            "{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  t = a * b\n  r = exp(t)\n  out[i] = r"
        );
        let product_of = format!(
            "{rows}  f32 a = load x[i]\n  f32 b = load y[i]\n  p = exp(a)\n  q = exp(b)\n  r = p * q\n  out[i] = r"
        );
        let distances = variance.replace("q = c * c", "q = abs(c)");
        let no_split = plain_sums
            .replace("q = a * a", "q = abs(a)")
            .replace("mm = mean * mean", "mm = abs(mean)");
        for (one, other) in [
            (&over, &under),
            (&of_product, &product_of),
            (&distances, &no_split),
        ] {
            assert_eq!(one_kernel(one, other), (false, false), "{one}\n{other}");
        }
    }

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

    /// The key of `text`.
    fn told(text: &str) -> u128 {
        let found = key(&parse_body(text).unwrap(), 1_000_000);
        found.unwrap_or_else(|why| panic!("{why}:\n{text}")).key
    }

    /// Why `text` has no key.
    fn untold(text: &str) -> String {
        match key(&parse_body(text).unwrap(), 1_000_000) {
            Err(Error::NotTold(why)) => why,
            other => panic!("not refused: {other:?}"),
        }
    }

    /// The labels of a key match the buffers of one kernel in two spellings, a size is matched by its place, and a
    /// buffer nothing stored depends on has no label, whether another buffer is like it or not.
    #[test]
    fn a_key_gives_the_label_of_each_buffer_and_the_order_of_the_sizes() {
        let of = |text: &str, types: &[(&str, &str)]| {
            let buffers = types
                .iter()
                .map(|(name, dtype)| (Name::new(name), dtype.parse().unwrap()));
            let buffers: Buffers = buffers.collect();
            labelled(Kernel::of(
                &parse_body(text).unwrap(),
                &buffers,
                1_000_000,
                Cells::Free,
            ))
            .unwrap()
        };
        let one = of(
            "for i in 0..N:\n  for j in 0..M:\n    a = load A[i, j]\n    b = load B[i]\n    v = a - b\n    O[i, j] = v\n",
            &[],
        );
        let other = of(
            "for p in 0..A:\n  for q in 0..Z:\n    b = load X[p]\n    a = load Y[p, q]\n    v = a - b\n    B[p, q] = v\n",
            &[],
        );
        assert_eq!(one.found.key, other.found.key);
        let label = |of: &Labelled, name: &str| {
            let held = of
                .buffers
                .iter()
                .find(|(buffer, _)| *buffer == Name::new(name));
            held.unwrap().1.unwrap()
        };
        for (mine, its) in [("A", "Y"), ("B", "X"), ("O", "B")] {
            assert_eq!(label(&one, mine), label(&other, its), "{mine} {its}");
        }
        let place =
            |of: &Labelled, size: &str| of.sizes.iter().position(|held| *held == Name::new(size));
        assert_eq!(place(&one, "N"), place(&other, "A"));
        assert_eq!(place(&one, "M"), place(&other, "Z"));
        // The load of D reaches nothing: alone under its type, and beside a buffer of its type.
        let dead = "for i in 0..4:\n  a = load A[i]\n  d = load D[i]\n  O[i] = a\n";
        for dtype in ["f32", "i32"] {
            let found = of(dead, &[("A", "f32"), ("D", dtype), ("O", "f32")]);
            let without: Vec<&str> = (found.buffers.iter())
                .filter(|(_, label)| label.is_none())
                .map(|(buffer, _)| buffer.as_str())
                .collect();
            assert_eq!(without, ["D"], "{dtype}");
        }
    }

    /// The loops of a box may stand in any order and be turned, and one coordinate may be one loop or the loops of
    /// its digits. What is read at a cell is part of the kernel.
    #[test]
    fn a_box_of_cells_is_one_however_its_loops_give_it() {
        let rows = "for i in 0..16:\n  for j in 0..12:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let columns = "for j in 0..12:\n  for i in 0..16:\n    x = load X[i, j]\n    O[i, j] = x\n";
        let turned =
            "for i in 0..16:\n  for j in 0..12:\n    x = load X[15 - i, j]\n    O[15 - i, j] = x\n";
        let digits = "for i in 0..16:\n  for q in 0..3:\n    for r in 0..4:\n      x = load X[i, 4 * q + r]\n      O[i, 4 * q + r] = x\n";
        for spelling in [columns, turned, digits] {
            assert_eq!(told(rows), told(spelling), "{spelling}");
        }
        let other =
            "for i in 0..16:\n  for j in 0..12:\n    x = load X[i, 11 - j]\n    O[i, j] = x\n";
        assert_ne!(told(rows), told(other));
        // A run over every cell is another number.
        assert_ne!(of(rows).unwrap(), every(rows));
        // A digit that is no whole block of the one before leaves cells out, and is refused.
        let gaps = digits.replace("4 * q + r", "5 * q + r");
        assert!(untold(&gaps).ends_with("loops that are no digits"));
        // Two halves of a range that store one buffer are told, and so is a store with gaps, each as itself.
        let halves = "for i in 0..40:\n  x = load X[i]\n  O[i] = x\nfor i in 40..80:\n  x = load X[i]\n  O[i] = x\n";
        assert_ne!(
            told(halves),
            told(&halves.replace("X[i]", "Y[i]").replacen("Y[i]", "X[i]", 1))
        );
        let strided = "for i in 0..80:\n  x = load X[i]\n  O[2 * i] = x\n";
        assert_ne!(told(strided), told(&strided.replace("2 * i", "i")));
        // A box whose rows grow, and one whose rows are one longer.
        let triangle =
            "for i in 0..80:\n  for j in 0..i + 1:\n    x = load X[i, j]\n    O[i, j] = x\n";
        assert_ne!(told(triangle), told(&triangle.replace("i + 1", "i + 2")));
    }

    /// A fold is told with the count of its trips, and is no sum of its first and last terms written out.
    #[test]
    fn a_fold_is_told_with_the_count_of_its_trips() {
        let folded = "for i in 0..4:\n  for k in 0..16:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let spelled = "for i in 0..4:\n  a = load X[i, 0]\n  b = load X[i, 1]\n  c = load X[i, 14]\n  d = load X[i, 15]\n  s = a + b + c + d\n  O[i] = s\n";
        assert_ne!(told(folded), told(spelled));
        assert_ne!(told(folded), told(&folded.replace("0..16", "0..17")));
        // The loop turned is the same fold.
        assert_eq!(
            told(folded),
            told(&folded.replace("X[i, k]", "X[i, 15 - k]"))
        );
        // The count of trips is told where the term does not read the trip.
        let still = folded.replace("X[i, k]", "X[i, 0]");
        assert_ne!(told(&still), told(&still.replace("0..16", "0..100")));
    }

    /// A test of the trip, a clamp, a quotient and a remainder are each a value of what they read. The loop written as two,
    /// one for each answer, is the same kernel.
    #[test]
    fn a_range_is_told_with_the_tests_of_its_trip() {
        let folded = "for i in 0..4:\n  for k in 0..80:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        let with = |index: &str| told(&folded.replace("X[i, k]", index));
        for (one, other) in [
            ("X[i, min(k, 5)]", "X[i, min(k, 7)]"),
            ("X[i, k % 7]", "X[i, k % 11]"),
            ("X[i, k / 40]", "X[i, k / 41]"),
            ("X[i, k < 18 ? k : 0]", "X[i, k < 20 ? k : 0]"),
            ("X[i, k * k]", "X[i, k]"),
            ("X[i, min(k / 4, 5)]", "X[i, min(k / 4, 6)]"),
        ] {
            assert_ne!(with(one), with(other), "{one} {other}");
        }
        // A value chosen by the trip: another buffer in the middle, and a cut at another trip.
        let chosen = |test: &str| {
            let term = format!("y = load Y[i, k]\n    v = {test} ? x : y\n    s <- add(s, v)");
            told(&folded.replace("s <- add(s, x)", &term))
        };
        assert_ne!(chosen("k < 18"), told(folded));
        assert_ne!(chosen("k < 18"), chosen("k < 20"));
        // The trip as a number in the value.
        let number = folded.replace("s <- add(s, x)", "v = k * x\n    s <- add(s, v)");
        assert_ne!(told(&number), told(folded));
        let either = "for i in 0..4:\n  for k in 0..80:\n    y = load Y[i, 0]\n    z = load Z[i, 0]\n    v = k < 18 ? y : z\n    s <- add(s, v) over k\n  O[i] = s\n";
        assert_ne!(told(either), told(&either.replace("k < 18", "k < 19")));
        let two = "for i in 0..4:\n  for k in 0..18:\n    y = load Y[i, 0]\n    s <- add(s, y) over k\n  for k in 18..80 seed=false:\n    z = load Z[i, 0]\n    s <- add(s, z) over k\n  O[i] = s\n";
        assert_eq!(told(either), told(two));
        assert_ne!(told(either), told(&two.replace("18", "19")));
        // A test of two loops, each longer than what runs whole.
        let against = "for i in 0..80:\n  for k in 0..80:\n    x = load X[i, k]\n    y = load Y[i, k]\n    v = k < i ? x : y\n    s <- add(s, v) over k\n  O[i] = s\n";
        assert_ne!(told(against), told(&against.replace("k < i", "k <= i")));
    }

    /// Two reads of one trip are told together: another pair of cells is another kernel, through a subroutine and
    /// through a short inner loop too. The proofs' session found these pairs with one key on a key that ran a few
    /// trips of each loop.
    #[test]
    fn what_one_trip_reads_is_told_together() {
        let folded = |first: &str, second: &str| {
            told(&format!(
                "for a in 0..12:\n  x = load X[{first}]\n  y = load X[{second}]\n  v = x * y\n  s <- add(s, v) over a\nO[0] = s\n"
            ))
        };
        assert_ne!(folded("a", "111 - a"), folded("10 * a", "111 - 10 * a"));
        // The loop turned is the same kernel.
        assert_eq!(folded("a", "111 - a"), folded("11 - a", "100 + a"));
        let called = |first: &str, second: &str| {
            told(&format!(
                "sub f(p in 0..200) -> x:\n  x = load X[p]\nfor a in 0..12:\n  x = call f[X]({first})\n  y = call f[X]({second})\n  v = x * y\n  s <- add(s, v) over a\nO[0] = s\n"
            ))
        };
        assert_ne!(called("10 * a", "10 * a + 1"), called("a", "a + 100"));
        let inner = |index: &str| {
            told(&format!(
                "for a in 0..12:\n  for j in 0..2 seed=false:\n    x = load X[{index}]\n    s <- add(s, x) over a, j\nO[0] = s\n"
            ))
        };
        assert_ne!(inner("10 * a + j"), inner("a + 100 * j"));
        // A range that follows a loop, with a test of its own, and an index with a product of two loops.
        let slides = |cut: usize| {
            told(&format!(
                "for a in 0..80:\n  for b in a..a + 20:\n    x = load X[b]\n    y = load Y[b]\n    \
                 v = b < {cut} ? x : y\n    s <- add(s, v) over b\n  O[a] = s\n"
            ))
        };
        assert_ne!(slides(40), slides(50));
        let product = |index: &str| {
            told(&format!(
                "for a in 0..12:\n  for b in 0..12:\n    x = load X[{index}]\n    O[a, b] = x\n"
            ))
        };
        assert_ne!(
            product("11 * a + (111 - 2 * a) * b"),
            product("110 * a + (111 - 20 * a) * b")
        );
    }

    /// Under one label for all, a square of a difference keeps the two buffers it holds from being told, and then
    /// hides every other buffer it is a factor of. Those are buffers of the kernel still.
    #[test]
    fn a_buffer_behind_a_square_of_a_difference_is_a_buffer_of_the_kernel() {
        let product = |last: &str| {
            told(&format!(
                "p = load P[0]\nq = load Q[0]\nb = load B[0]\nc = load {last}[1]\nd = p - q\ne = d * d\nf = b * c\nv = e * f\nO[0] = v\n"
            ))
        };
        assert_ne!(product("C"), product("B"));
        assert_eq!(product("C"), product("K"));
    }

    /// A test that some size does not settle is a test of the kernel, however large that size is and whether the
    /// test reads a trip or the size itself. One that every size settles is none.
    #[test]
    fn a_test_is_settled_only_where_every_size_settles_it() {
        let stored = |value: &str| {
            told(&format!(
                "for a in 0..N:\n  x = load X[a]\n  y = load Y[a]\n  v = {value}\n  O[a] = v\n"
            ))
        };
        assert_ne!(stored("a < 13000000 ? x : y"), stored("copy(x)"));
        assert_ne!(stored("N < 13000000 ? x : y"), stored("copy(x)"));
        // However far the number is, by whatever way the trip comes to it, and on either side of it.
        for far in [
            "a < 20000000000000",
            "N < 20000000000000",
            "2 * a < 40000000000000",
            "a / 2 < 10000000000000",
            "0 < a + 20000000000000 - 2 * N",
            "a * N < 20000000000000",
            "min(a, 30000000000000) < 20000000000000",
            // An end that is unknown stays so behind a sum and a quotient.
            "(2 * a - 5) // 1099511627776 < 8388608",
            "a // 4294967296 < 2147483648",
        ] {
            let chosen = stored(&format!("{far} ? x : y"));
            assert_ne!(chosen, stored("copy(x)"), "{far}");
        }
        // What the numbers settle, however large they are.
        for settled in [
            "0 - 20000000000000 < a",
            "min(a, 20000000000000) < 20000000000001",
            "a % 20000000000000 < 20000000000000",
        ] {
            assert_eq!(
                stored(&format!("{settled} ? x : y")),
                stored("copy(x)"),
                "{settled}"
            );
        }
        for settled in ["a < N", "0 <= a", "0 < N", "a < N + 1", "a < 2 * N"] {
            assert_eq!(
                stored(&format!("{settled} ? x : y")),
                stored("copy(x)"),
                "{settled}"
            );
        }
        assert_eq!(stored("N <= a ? x : y"), stored("copy(y)"));
        // A test of whole numbers has one spelling, whatever goes into its two sides.
        assert_eq!(stored("4 * a < 5 ? x : y"), stored("a < 2 ? x : y"));
        assert_ne!(stored("4 * a < 4 ? x : y"), stored("a < 2 ? x : y"));
        // A number past every index has no key.
        for test in ["a * 4000000000 * 4000000000 < 5", "a < 9000000000000000000"] {
            let past = format!(
                "for a in 0..N:\n  x = load X[a]\n  y = load Y[a]\n  v = {test} ? x : y\n  O[a] = v\n"
            );
            assert!(untold(&past).ends_with("a whole number past every index"));
        }
        // An inner range that follows the loop, in a sum and in a store.
        let inner = |test: &str| {
            told(&format!(
                "for a in 0..N:\n  for b in a..N:\n    x = load X[b]\n    y = load Y[b]\n    v = {test} ? x : y\n    s <- add(s, v) over b\n  O[a] = s\n"
            ))
        };
        let within = |test: &str| {
            told(&format!(
                "for a in 0..N:\n  for b in 0..a + 1:\n    x = load X[b]\n    y = load Y[b]\n    v = {test} ? x : y\n    O[a, b] = v\n"
            ))
        };
        assert_eq!(inner("a <= b"), inner("b < N"));
        assert_ne!(inner("a < b"), inner("b < N"));
        assert_eq!(within("b <= a"), within("b < N"));
        assert_ne!(within("b < a"), within("b < N"));
        // A range of numbers settles what it settles.
        let short = |value: &str| {
            told(&format!(
                "for a in 0..100:\n  x = load X[a]\n  y = load Y[a]\n  v = {value}\n  O[a] = v\n"
            ))
        };
        assert_eq!(short("a < 100 ? x : y"), short("copy(x)"));
        assert_ne!(short("a < 99 ? x : y"), short("copy(x)"));
    }

    /// Every load of a kernel stands behind the store of its cell. A kernel that loads a buffer it stores has no
    /// key, whichever of the two stands ahead: the run with its trips free does not say which trip stored a cell.
    #[test]
    fn a_kernel_that_loads_what_it_stores_has_no_key() {
        let why = "free trips of a kernel that loads a cell it stores";
        // The load ahead of the store of its cell: in a nest ahead, in the same trip, and of what a later trip stores.
        let ahead = [
            "for j in 0..8:\n  v = load B[j]\n  O[j] = v\nfor k in 0..8:\n  w = load X[k]\n  B[7 - k] = w\n",
            "for i in 0..8:\n  v = load B[i]\n  O[i] = v\n  x = load X[i]\n  B[i] = x\n",
            "for i in 0..70:\n  v = load B[i + 1]\n  B[i] = v\n",
            "e = load A[0]\nE[0] = e\nx = load X[0]\nA[0] = x\n",
        ];
        // An update in place, and a load behind the store: a step of a state, and a total that a later nest reads.
        let behind = [
            "for i in 0..4:\n  b = load B[i]\n  x = load X[i]\n  v = b + x\n  B[i] = v\n",
            "for i in 0..4:\n  x = load X[i]\n  S[0, i] = x\nfor t in 0..3:\n  for i in 0..4:\n    s = load S[t, i]\n    w = load W[i]\n    v = s * w\n    S[t + 1, i] = v\n",
            "for k in 0..3:\n  s = load S[k]\n  acc <- add(acc, s) over k\nT[0] = acc\nt = load T[0]\nR[0] = t\n",
        ];
        for text in ahead.iter().chain(&behind) {
            assert!(untold(text).ends_with(why), "{text}");
        }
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
            // A store on one side of the test. One cell stored on both sides is two stores that may meet, which is
            // refused: the choice of the two values is the store to write.
            let under = format!("{head}  if t:\n    O[a] = x\n");
            assert_ne!(key(&under), key(copied), "{test}");
            let sides = format!("{under}  else:\n    O[a] = y\n");
            assert!(untold(&sides).ends_with("two stores that may meet in one cell"));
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

    /// A kernel with a named size is told with the size a symbol. Its key follows no name of a size, and tells apart
    /// what reads the size another way.
    #[test]
    fn a_kernel_with_a_named_size_is_told_and_its_key_follows_no_name() {
        let key = |text: &str| key(&parse_body(text).unwrap(), 1_000_000).unwrap().key;
        let copy = "for i in 0..N:\n  x = load X[i]\n  O[i] = x\n";
        assert_eq!(key(copy), key(&copy.replace('N', "M")));
        // Read from its other end.
        let turned = "for i in 0..N:\n  x = load X[N - 1 - i]\n  O[i] = x\n";
        assert_ne!(key(copy), key(turned));
        // Read through a clamp that some size does not show.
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
        // Two ranges that store one buffer side by side are told, and two that may meet are refused.
        let halves = "for i in 0..N:\n  x = load X[i]\n  O[i] = x\nfor i in N..2 * N:\n  x = load X[i]\n  O[i] = x\n";
        assert_ne!(key(halves), key(&halves.replacen("X[i]", "Y[i]", 1)));
        let meeting = halves.replace("N..2 * N", "N - 1..2 * N");
        assert!(untold(&meeting).ends_with("two stores that may meet in one cell"));
        assert_ne!(key(two), key(square));
        // The smaller of two sizes is no one of them: either may be the larger.
        let least = "for i in 0..min(N, M):\n  x = load X[i]\n  O[i] = x\n";
        assert_ne!(key(least), key(&least.replace("min(N, M)", "N")));
        assert_eq!(key(least), key(&least.replace("min(N, M)", "min(M, N)")));
        // Two sizes are told by how often each goes into a product, whichever name it has.
        let of = |size: &str| key(&copy.replace('N', size));
        assert_eq!(of("N * N * M"), of("N * M * M"));
        assert_ne!(of("N * N * M"), of("N * M"));
        // A size and a buffer that are spelled alike are two.
        assert_eq!(key(copy), key(&copy.replace('N', "X")));
        // A sum over a size.
        let summed = "for i in 0..4:\n  for k in 0..N:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        assert_ne!(key(summed), key(&summed.replace("0..N", "0..N - 1")));
    }

    /// A buffer is dead only if marking it moves no run. One that is read behind a test of a size or of a loaded whole
    /// number is a buffer of the kernel: taken for dead it had the label of every other such
    /// buffer, and the pairs below had one key. Found by the proofs' session on this code.
    #[test]
    fn a_buffer_read_behind_a_test_is_no_dead_buffer() {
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
    }

    /// A kernel that divides by a whole number that is nought at some size, or at some trip, has no key, whether what it
    /// divides reaches the cell or falls out. One that no size makes nought has one.
    #[test]
    fn a_kernel_that_may_divide_by_nought_has_no_key() {
        let at = |place: &str| format!("for i in 0..N:\n  x = load X[{place}]\n  O[i] = x\n");
        for place in [
            "i + 100 // (N - M)",
            "i + 100 % (N - M)",
            "i + 0 * (100 // (N - M))",
            "i + 100 // (N // 4)",
            "i + 100 // i",
        ] {
            let why = untold(&at(place));
            assert!(why.ends_with("may be nought"), "{place}: {why}");
        }
        for place in [
            "100 // N",
            "i // (N + M - 1)",
            "100 // (N - i)",
            "i % (M * N)",
        ] {
            assert_ne!(told(&at(place)), told(&at("i")), "{place}");
        }
    }

    /// A name nothing binds is a size where a place reads it. Read as a value alone it is refused: it would be
    /// one or more, so a choice by it would never take its other side.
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

    /// A kernel may have any number of sizes: each is told by its label. Sizes that nothing stored depends on stand
    /// behind the others.
    #[test]
    fn a_kernel_has_a_key_however_many_sizes_it_names() {
        let of = |extent: &str| {
            let text = format!("for i in 0..{extent}:\n  x = load X[i]\n  O[i] = x\n");
            let found = labelled(asked(&parse_body(&text).unwrap(), 1_000_000, Cells::Free));
            found.unwrap()
        };
        let many = of("A + 2 * B + 3 * C + 4 * D + 5 * E + 6 * F + 7 * G");
        let other = of("7 * A + 6 * B + 5 * C + 4 * D + 3 * E + 2 * F + G");
        assert_eq!(many.found, other.found);
        let turned = other.sizes.iter().map(|size| match size.as_str() {
            "A" => "G",
            "B" => "F",
            "C" => "E",
            "E" => "C",
            "F" => "B",
            "G" => "A",
            same => same,
        });
        assert!(turned.eq(many.sizes.iter().map(Name::as_str)));
        // A clamp by a size that is never the smaller says nothing of it, on whichever side it stands.
        for clamp in ["min(N % 2, 2 * A)", "min(2 * A, N % 2)"] {
            let found = of(&format!("{clamp} + 1"));
            assert_eq!(found.found, of("N % 2 + 1").found, "{clamp}");
            assert_eq!(found.sizes, [Name::new("N"), Name::new("A")], "{clamp}");
        }
    }

    /// However long a loop is, its operation and what each index reads are told: a sum and a product of one loop, and
    /// a load whose first index is a quotient of the outer loop or of the inner one. A key that ran a few trips of a
    /// long loop gave each pair one key.
    #[test]
    fn two_kernels_too_long_for_every_cell_do_not_share_a_key() {
        let apart = |one: &str, other: &str| assert_ne!(told(one), told(other), "{one}");
        for trips in [4_000, 5_000, 3_000_000] {
            let sum = format!(
                "for a in 0..{trips}:\n  x = load X[a]\n  s <- add(s, x) over a\nO[0] = s\n"
            );
            apart(&sum, &sum.replace("add", "multiply"));
        }
        for side in [60, 80, 2_000] {
            let half = side / 2;
            let rows = format!(
                "for a in 0..{side}:\n  for b in 0..{side}:\n    x = load X[a / {half}, b / {half}]\n    O[{side} * b + a] = x\n"
            );
            apart(
                &rows,
                &rows.replace(&format!("a / {half}"), &format!("b / {half}")),
            );
        }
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
        let meeting = "for i in 0..80:\n  x = load X[i]\n  O[i] = x\n  O[i + 1] = x\n";
        assert!(refused(meeting).ends_with("two stores that may meet in one cell"));
        // A run takes no more statements than its limit, over every cell and with its trips free.
        let long = parse_body("for i in 0..4096:\n  x = load X[i]\n  O[i] = x\n").unwrap();
        for (limit, cells) in [(100, Cells::Every), (2, Cells::Free)] {
            let found = fingerprint_of(asked(&long, limit, cells), &by_name);
            assert!(matches!(found, Err(Error::NotTold(why)) if why.ends_with(run::TOO_LONG)));
        }
    }

    /// A loop of one trip is its body at that trip: it stores a cell once, whether an index reads the trip or not, and
    /// has the key of the kernel without it. A loop of two trips that no index reads stores the cell twice.
    #[test]
    fn a_loop_of_one_trip_is_its_body_at_that_trip() {
        let row = "for i in 0..80:\n  x = load X[i]\n  O[i] = x\n";
        let around = "for u in 0..1:\n  for i in 0..80:\n    x = load X[i]\n    O[i] = x\n";
        let within = "for i in 0..80:\n  x = load X[i]\n  for u in 0..1:\n    O[i] = x\n";
        let moved = "for u in 5..6:\n  for i in 0..80:\n    x = load X[i + u - 5]\n    O[i] = x\n";
        for one in [around, within, moved] {
            assert_eq!(told(one), told(row), "{one}");
        }
        assert_ne!(told(around), told(&around.replace("80", "81")));
        assert_ne!(told(moved), told(&moved.replace("5..6", "6..7")));
        assert_ne!(told(within), told(&within.replace("O[i]", "O[i + 1]")));
        // Two trips, or two stores in the one trip, store a cell twice.
        for one in [around, within] {
            assert!(untold(&one.replace("0..1:", "0..2:")).ends_with("a cell stored twice"));
        }
        let meeting = around.replace("    O[i] = x\n", "    O[i] = x\n    O[i + 1] = x\n");
        assert!(untold(&meeting).ends_with("two stores that may meet in one cell"));
        // The trip is no digit of the cell, and takes no number from the loops around it.
        let digits =
            "for i in 0..20:\n  for j in 0..30:\n    x = load X[j, i]\n    O[30 * i + j] = x\n";
        let unit = "for i in 0..20:\n  for u in 0..1:\n    for j in 0..30:\n      x = load X[j, i]\n      O[30 * i + 7 * u + j] = x\n";
        assert_eq!(told(unit), told(digits));
        assert_ne!(told(unit), told(&unit.replace("X[j, i]", "X[i, j]")));
        assert!(untold(&unit.replace("0..1:", "0..2:")).ends_with("loops that are no digits"));
        let scattered = "for i in 0..80:\n  i32 at = load I[i]\n  O[at] = at\n";
        let unit = "for i in 0..80:\n  i32 at = load I[i]\n  for u in 0..1:\n    O[at] = at\n";
        assert_eq!(told(unit), told(scattered));
        // A loop within it that has its name is another loop.
        let named = "for i in 0..20:\n  for u in 0..1:\n    for u in 0..30:\n      x = load X[u, i]\n      O[30 * i + u] = x\n";
        assert_ne!(told(named), told(&named.replace("X[u, i]", "X[0, i]")));
        // What it folds and what it stores beside that.
        let both =
            "for u in 0..1:\n  x = load X[u]\n  O[0] = x\n  s <- add(s, x) over u\nP[0] = s\n";
        assert_eq!(told(both), told("x = load X[0]\nO[0] = x\nP[0] = x\n"));
        assert_ne!(told(both), told(&both.replace("0..1", "1..2")));
    }

    /// A spelled infinity is a literal: a maximum and a sum take it as the card does.
    #[test]
    fn a_spelled_infinity_is_a_literal() {
        let of = |value: &str| format!("z = load X[0]\nv = {value}\nO[0] = v\n");
        let same = [
            ("maximum(z, -inf)", "1.0 * z"),
            ("minimum(z, inf)", "1.0 * z"),
            ("maximum(z, inf)", "inf"),
            ("minimum(z, -inf)", "-inf"),
            ("maximum(maximum(z, 2.0), -inf)", "maximum(z, 2.0)"),
            ("z + -inf", "-inf"),
            ("z - inf", "-inf"),
            ("-2.0 * inf", "-inf"),
            ("inf + inf", "inf"),
            ("inf / 3.0", "inf"),
            ("exp(-inf)", "0.0"),
            ("abs(-inf)", "inf"),
        ];
        for (one, other) in same {
            assert_eq!(told(&of(one)), told(&of(other)), "{one}");
            assert_eq!(every(&of(one)), every(&of(other)), "{one}");
        }
        let apart = [
            "inf",
            "-inf",
            "1e30",
            "-1e30",
            "1.0 * z",
            "maximum(z, -1e30)",
        ];
        for (at, one) in apart.iter().enumerate() {
            for other in &apart[..at] {
                assert_ne!(told(&of(one)), told(&of(other)), "{one}, {other}");
                assert_ne!(every(&of(one)), every(&of(other)), "{one}, {other}");
            }
        }
        // A fold of a maximum starts at the least number the card starts it at, and no infinity is below that.
        let most = |term: &str| {
            format!(
                "for i in 0..20:\n  x = load X[i]\n  t = {term}\n  s <- maximum(s, t) over i\nO[0] = s\n"
            )
        };
        assert_eq!(told(&most("maximum(x, -inf)")), told(&most("1.0 * x")));
        assert_ne!(told(&most("maximum(x, inf)")), told(&most("1.0 * x")));
        // A loop that may have no trip folds no infinity, and a size is one or more.
        let within = |trips: &str| {
            most("maximum(x, inf)")
                .replace("0..20:", trips)
                .replace("load X[i]", "load X[0]")
        };
        let endless = told("let f32 v = inf\nO[0] = v\n");
        assert_eq!(told(&within("0..N:")), endless);
        assert_ne!(told(&within("0..N - 1:")), endless);
        // A sum over trips of which one is an infinity is that infinity.
        let sum =
            "for i in 0..20:\n  x = load X[i]\n  t = x - inf\n  s <- add(s, t) over i\nO[0] = s\n";
        assert_eq!(told(sum), told("let f32 v = -inf\nO[0] = v\n"));
        assert_ne!(
            told(&sum.replace("0..20:", "0..N - 1:")),
            told("let f32 v = -inf\nO[0] = v\n")
        );
    }

    /// A maximum of one value is that value, with the number it is once what it was computed from cancels.
    #[test]
    fn a_maximum_of_one_value_keeps_its_number() {
        for one in ["maximum(y, y)", "maximum(y, -inf)", "minimum(inf, y)"] {
            let text = format!(
                "b = load B[0]\ny = 24.0 - b\nm = {one}\nt = b + m\nv = maximum(1.0, t)\nO[0] = v\n"
            );
            let number = "let f32 v = 24.0\nO[0] = v\n";
            assert_eq!(told(&text), told(number), "{one}");
            assert_eq!(every(&text), every(number), "{one}");
        }
    }

    /// A causal mask written with an infinity has a key, and another mask has another.
    #[test]
    fn a_mask_with_an_infinity_is_told_with_its_test_and_its_number() {
        let mask = |value: &str, rest: &str| {
            format!(
                "for i in 0..20:\n  for j in 0..20:\n    x = load X[i, j]\n    m = {value}\n    v = x + m\n{rest}"
            )
        };
        let plain = "    O[i, j] = v\n";
        // The weights of a softmax: the largest score, the sum behind it, and one weight.
        let soft = "    t <- maximum(t, v) over j\n  for k in 0..20:\n    y = load X[i, k]\n    n = k <= i ? 0.0 : -inf\n    w = y + n\n    e = exp(w - t)\n    s <- add(s, e) over k\n  O[i] = s\n";
        for rest in [plain, soft] {
            let of = |value: &str| told(&mask(value, rest));
            let causal = of("j <= i ? 0.0 : -inf");
            assert_eq!(causal, of("i < j ? -inf : 0.0"));
            for other in [
                "j < i ? 0.0 : -inf",
                "i <= j ? 0.0 : -inf",
                "j <= i ? 0.0 : -1e9",
                "j <= i ? 1.0 : -inf",
                "1.0 * x",
            ] {
                assert_ne!(causal, of(other), "{other}");
            }
        }
        let masked = "for i in 0..20:\n  for j in 0..20:\n    x = load X[i, j]\n    v = j <= i ? x : -inf\n    u = exp(v)\n    O[i, j] = u\n";
        assert_ne!(told(masked), told(&masked.replace("j <= i", "j < i")));
        assert_ne!(told(masked), told(&masked.replace("-inf", "0.0")));
        let narrow = masked.replace("    v =", "    bf16 v =");
        assert_ne!(told(&narrow), told(&narrow.replace("-inf", "-1.0")));
        // The run over every cell reads it too.
        let few = |test: &str, least: &str| {
            let text = mask(&format!("j {test} i ? 0.0 : {least}"), plain);
            every(&text.replace("0..20", "0..3"))
        };
        assert_ne!(few("<=", "-inf"), few("<", "-inf"));
        assert_ne!(few("<=", "-inf"), few("<=", "-1e9"));
    }

    /// Where the card may give no number for an infinity, there is no key: as values by the laws of numbers the two
    /// infinities would fall out, and a kernel that stores no number would have the key of one that does.
    #[test]
    fn an_infinity_that_may_give_no_number_has_no_key() {
        let of = |value: &str| {
            format!(
                "z = load X[0]\nb = load B[0]\nm = z < b ? 0.0 : -inf\nn = z < b ? inf : 0.0\nv = {value}\nO[0] = v\n"
            )
        };
        for value in [
            "inf - inf",
            "inf + -inf",
            "0.0 * inf",
            "z * inf",
            "m - m",
            "m + n",
            "m + inf",
            "m * z",
            "0.0 * m",
            "z / m",
            "m / z",
            "sin(m)",
            "exp(n)",
            "maximum(m, n) + m",
            "(m < z ? m : n) + m",
        ] {
            let why = untold(&of(value));
            assert!(
                why.ends_with("an infinity that may give no number"),
                "{value}: {why}"
            );
            let body = parse_body(&of(value)).unwrap();
            let every = fingerprint_of(asked(&body, 1_000, Cells::Every), &by_name);
            // A run over every cell may meet the numbers of one side alone, and only where no test is read.
            assert!(every.is_err(), "{value}");
        }
        // A maximum with a number is no infinity below it.
        told(&of("maximum(m, -5.0) - m"));
        for text in [
            "for i in 0..600:\n  let f32 z = inf\n  v = z - z\n  O[i / 30, i % 30] = v\n",
            "sub f(p in 0..600) -> z:\n  let f32 z = inf\nfor i in 0..600:\n  z = call f[](i)\n  v = z - z\n  O[i / 30, i % 30] = v\n",
            "for i in 0..20:\n  x = load X[i]\n  t = x < 0.0 ? -inf : inf\n  s <- add(s, t) over i\nO[0] = s\n",
            "for i in 0..600:\n  v = inf - inf\n  O[i / 30, i % 30] = v\n",
            "for i in 0..20:\n  x = load X[i]\n  t = x < 0.0 ? -inf : x\n  s <- add(s, t) over i\n  O[i] = t\nv = s + inf\nP[0] = v\n",
            "for i in 0..20:\n  x = load X[i]\n  t = x < 0.0 ? inf : x\n  s <- multiply(s, t) over i\nO[0] = s\n",
            "for i in 0..20:\n  x = load X[i]\n  t = x < 0.0 ? -inf : x\n  u = s - s\n  w = u + t\n  s <- add(s, w) over i\nO[0] = s\n",
            "let f32 x = inf\ni32 v = x\nO[0] = v\n",
        ] {
            assert!(
                untold(text).ends_with("an infinity that may give no number"),
                "{text}"
            );
        }
    }

    /// A store at a loaded place is told by the value that picks its cell.
    #[test]
    fn a_store_at_a_loaded_place_is_told_by_the_value_that_picks_it() {
        let scattered = "for i in 0..80:\n  i32 at = load I[i]\n  x = load X[i]\n  O[at] = x\n";
        assert_ne!(
            told(scattered),
            told(&scattered.replace("O[at]", "O[at + 1]"))
        );
        assert_ne!(
            told(scattered),
            told(&scattered.replace("I[i]", "I[79 - i]"))
        );
        assert_eq!(
            told(scattered),
            told(&scattered.replace("O[at]", "O[1 + at - 1]"))
        );
    }

    /// Over every cell a load reads what the kernel stores at its cell, wherever the store stands: the order of two nests, and of
    /// the trips of a loop, is no part of what is stored.
    #[test]
    fn a_load_reads_what_the_kernel_stores_wherever_the_store_stands() {
        let total = "for i in 0..4:\n  for k in 0..3:\n    s = load S[i, k]\n    acc <- add(acc, s) over k\n  T[i] = acc\n";
        let reader = "for i in 0..4:\n  for k in 0..3:\n    s = load S[i, k]\n    t = load T[i]\n    r = s / t\n    R[i, k] = r\n";
        assert_eq!(
            every(&format!("{total}{reader}")),
            every(&format!("{reader}{total}"))
        );
        // A state whose steps are written last to first is the state.
        let seed = "for i in 0..2:\n  x = load X[i]\n  S[0, i] = x\n";
        let step = |t: &str| {
            format!(
                "for t in 0..3:\n  for i in 0..2:\n    s = load S[{t}, i]\n    v = exp(s)\n    S[{t} + 1, i] = v\n"
            )
        };
        assert_eq!(
            every(&format!("{seed}{}", step("t"))),
            every(&format!("{}{seed}", step("2 - t")))
        );
    }

    /// Over every cell, a cell that depends on itself is read in the order written: what came in while its store has not run.
    #[test]
    fn a_cell_that_depends_on_itself_is_read_in_the_order_written() {
        // A cell updated in place reads what came in, whichever way its loop runs.
        let in_place = |at: &str| {
            let text = format!(
                "for i in 0..4:\n  b = load B[{at}]\n  x = load X[{at}]\n  v = b + x\n  B[{at}] = v\n"
            );
            every(&text)
        };
        assert_eq!(in_place("i"), in_place("3 - i"));
        // Every trip reads the first cell as it came in, and the same turned round reads it as stored: two
        // computations. The first is what the kernel gives with the load of the first cell taken once, ahead.
        let from_the_end =
            "for i in 0..4:\n  b = load B[0]\n  x = load X[3 - i]\n  v = b + x\n  B[3 - i] = v\n";
        let from_the_start =
            "for i in 0..4:\n  b = load B[0]\n  x = load X[i]\n  v = b + x\n  B[i] = v\n";
        assert_ne!(every(from_the_end), every(from_the_start));
        let once =
            "b = load B[0]\nfor i in 0..4:\n  x = load X[3 - i]\n  v = b + x\n  B[3 - i] = v\n";
        assert_eq!(every(from_the_end), every(once));
        // A cell that leads to a cycle is read in the order written too: the reader given ahead reads what came
        // in, and the one given behind what was stored.
        let update = "a = load A[0]\nx = load X[0]\nv = a + x\nA[0] = v\n";
        let reader = "e = load A[0]\nE[0] = e\n";
        assert_ne!(
            every(&format!("{reader}{update}")),
            every(&format!("{update}{reader}"))
        );
        // Where nothing depends on itself, the order still says nothing.
        let total = "for k in 0..3:\n  s = load S[k]\n  acc <- add(acc, s) over k\nT[0] = acc\n";
        let read = "t = load T[0]\nR[0] = t\n";
        assert_eq!(
            every(&format!("{read}{total}")),
            every(&format!("{total}{read}"))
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

    /// The type goes into the operation. A chain of products or of sums at `f16` is one collection in any order, and it is not
    /// the chain at `f32` brought to `f16` behind it. Nothing is computed at `bf16`: each step of such a chain is an operation
    /// at `f32` and a conversion, so its groupings are kernels of their own.
    #[test]
    fn a_chain_at_a_narrow_type_is_no_chain_rounded_once() {
        for cells in [Cells::Free, Cells::Every] {
            for op in ["*", "+"] {
                let chain = |dtype: &str, first: &str, second: &str, last: &str| {
                    let text = format!(
                        "for i in 0..16:\n  {dtype} x = load X[i]\n  {dtype} y = load Y[i]\n  {dtype} z = load Z[i]\n{first}{second}{last}  O[i] = w\n"
                    )
                    .replace('@', op);
                    let body = parse_body(&text).unwrap();
                    let seed = |name: Name| by_name(name);
                    fingerprint_of(asked(&body, 1_000_000, cells), &seed)
                        .unwrap()
                        .key
                };
                let half = chain("f16", "  f16 v = x @ y\n", "  f16 w = v @ z\n", "");
                let turned = chain("f16", "  f16 v = y @ z\n", "  f16 w = x @ v\n", "");
                let once = chain(
                    "f16",
                    "  f32 v = x @ y\n",
                    "  f32 u = v @ z\n",
                    "  f16 w = u\n",
                );
                let each = chain(
                    "f16",
                    "  f32 v = x @ y\n  f16 r = v\n",
                    "  f32 u = r @ z\n",
                    "  f16 w = u\n",
                );
                assert_eq!(half, turned, "{cells:?} {op}");
                assert_ne!(half, once, "{cells:?} {op}");
                assert_ne!(half, each, "{cells:?} {op}");
                assert_ne!(once, each, "{cells:?} {op}");
                let brain = chain("bf16", "  bf16 v = x @ y\n", "  bf16 w = v @ z\n", "");
                let other = chain("bf16", "  bf16 v = y @ z\n", "  bf16 w = x @ v\n", "");
                let steps = chain(
                    "bf16",
                    "  f32 v = x @ y\n  bf16 r = v\n",
                    "  f32 u = r @ z\n",
                    "  bf16 w = u\n",
                );
                assert_ne!(brain, other, "{cells:?} {op}");
                assert_eq!(brain, steps, "{cells:?} {op}");
                // Two halves whose product is a brain float: it is computed at f32 too.
                let mixed = chain("f16", "  bf16 w = x @ y\n", "", "");
                let spelled = chain("f16", "  f32 v = x @ y\n", "", "  bf16 w = v\n");
                assert_eq!(mixed, spelled, "{cells:?} {op}");
            }
        }
    }

    /// A product of a value with itself that states no type is at `f32` where the value is an `f16`, for it may pass what `f16`
    /// holds ([`crate::types::assigned`]), and so is what reads it. That is so of a value loaded from an `f16` buffer by a load
    /// that states no type. One that is said to be an `f16` is computed there and rounds.
    #[test]
    fn a_product_of_a_value_with_itself_is_at_its_own_type() {
        // How the value comes in, what the buffer is declared at, and the type of the value.
        let ways = [
            ("a = load X[i]\n  {t} x = a", "f32"),
            ("x = load X[i]", "{t}"),
            ("{t} x = load X[i]", "{t}"),
        ];
        // `T` stands for the type a line states.
        let powers = [
            "  T w = x * x\n",
            "  T v = x * x\n  T w = v * x\n",
            "  T v = x * x\n  T w = v * y\n",
            "  T v = x * x\n  T w = v + 0.25\n",
            "  T w = pow(x, 3.0)\n",
        ];
        for cells in [Cells::Free, Cells::Every] {
            for dtype in ["f16", "bf16"] {
                for (way, held) in ways {
                    for power in powers {
                        let told = |stated: &str| {
                            let text = format!(
                                "for i in 0..16:\n  {way}\n  y = load Y[i]\n{}  O[i] = w\n",
                                power.replace("T ", stated)
                            );
                            let body = parse_body(&text.replace("{t}", dtype)).unwrap();
                            let narrow = |of: &str| of.replace("{t}", dtype).parse().unwrap();
                            let buffers: Buffers =
                                [("X", narrow(held)), ("Y", narrow("{t}")), ("O", DType::F32)]
                                    .map(|(name, dtype)| (Name::from(name), dtype))
                                    .into();
                            let kernel = Kernel::of(&body, &buffers, 1_000_000, cells);
                            fingerprint_of(kernel, &by_name).unwrap().key
                        };
                        let why = format!("{cells:?} {dtype} {way} {power}");
                        let untyped = told("");
                        assert_eq!(untyped, told("f32 "), "{why}");
                        assert_ne!(untyped, told(&format!("{dtype} ")), "{why}");
                    }
                }
            }
        }
        // A sum of whole numbers is one of whole numbers though no load says so.
        let sum = |stated: &str| {
            let text = format!(
                "for i in 0..16:\n  for k in 0..12:\n    {stated}x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n"
            );
            let buffers: Buffers = ["X", "O"].map(|name| (Name::from(name), DType::I64)).into();
            let body = parse_body(&text).unwrap();
            fingerprint_of(
                Kernel::of(&body, &buffers, 1_000_000, Cells::Free),
                &by_name,
            )
            .unwrap()
            .key
        };
        assert_eq!(sum(""), sum("i64 "));
    }

    /// A loop over a slice of another axis is a plain range, and the kernel has a mark for it ("Windows inside", the owner): of
    /// which extent the slice is, and whether a split over workgroups made it. The name of the axis is no part, and neither
    /// is which of two loops that may be one has it.
    #[test]
    fn a_slice_of_an_axis_is_no_whole_axis() {
        let sum = |window: &str, trips: usize, op: &str| {
            format!(
                "for i in 0..16:\n  for k in 0..{trips}{window}:\n    x = load X[i, k]\n    y = load Y[i, k]\n    p = x * y\n    s <- {op}(s, p) over k\n  O[i] = s\n"
            )
        };
        let store = |window: &str, trips: usize, _: &str| {
            format!(
                "for i in 0..16:\n  for k in 0..{trips}{window}:\n    x = load X[i, k]\n    O[i, k] = x\n"
            )
        };
        let ways = [
            "",
            " window(parent=a in 0..64)",
            " window(parent=a in 0..128)",
            " window(parent=a in 0..64, partition=true)",
        ];
        for cells in [Cells::Free, Cells::Every] {
            for trips in [4, 32] {
                for (kernel, op) in [
                    (&sum as &dyn Fn(&str, usize, &str) -> String, "add"),
                    (&sum, "maximum"),
                    (&store, ""),
                ] {
                    let told = |text: &str| {
                        fingerprint_of(
                            asked(&parse_body(text).unwrap(), 1_000_000, cells),
                            &by_name,
                        )
                        .unwrap()
                        .key
                    };
                    let keys: Vec<u128> = ways.map(|way| told(&kernel(way, trips, op))).to_vec();
                    for (at, key) in keys.iter().enumerate() {
                        assert!(
                            !keys[..at].contains(key),
                            "{cells:?} {trips} {op} {}",
                            ways[at]
                        );
                        let named = kernel(ways[at], trips, op).replace("parent=a", "parent=b");
                        assert_eq!(*key, told(&named), "{cells:?} {trips} {op} {}", ways[at]);
                    }
                }
            }
            let two = |one: &str, other: &str| {
                let text = format!(
                    "for i in 0..32{one}:\n  x = load X[i]\n  O[i] = x\nfor k in 0..32{other}:\n  y = load Y[k]\n  P[k] = y\n"
                );
                fingerprint_of(
                    asked(&parse_body(&text).unwrap(), 1_000_000, cells),
                    &by_name,
                )
                .unwrap()
                .key
            };
            assert_eq!(two(ways[1], ""), two("", ways[1]), "{cells:?}");
            assert_eq!(two(ways[1], ways[1]), two("", ways[1]), "{cells:?}");
            assert_ne!(two(ways[1], ways[2]), two("", ways[1]), "{cells:?}");
        }
    }

    /// A sum over a loop holds f32 where its terms are narrow floats and it states no type, however few trips it has. So the
    /// conversion of what it holds rounds, and the loop with the conversion is not the loop without.
    #[test]
    fn a_sum_of_narrow_floats_is_rounded_where_it_is_converted() {
        for cells in [Cells::Free, Cells::Every] {
            for dtype in ["f16", "bf16"] {
                for trips in [2, 4, 12] {
                    let told = |stated: &str, last: &str| {
                        let text = format!(
                            "for i in 0..16:\n  for k in 0..{trips}:\n    {dtype} x = load X[i, k]\n    {stated}s <- add(s, x) over k\n{last}"
                        );
                        fingerprint_of(
                            asked(&parse_body(&text).unwrap(), 1_000_000, cells),
                            &by_name,
                        )
                        .unwrap()
                        .key
                    };
                    let converted = format!("  {dtype} v = s\n  O[i] = v\n");
                    let plain = told("", "  O[i] = s\n");
                    let why = format!("{cells:?} {dtype} {trips}");
                    assert_ne!(plain, told("", &converted), "{why}");
                    assert_eq!(plain, told("f32 ", "  O[i] = s\n"), "{why}");
                    if dtype == "f16" {
                        let narrow = told("f16 ", "  O[i] = s\n");
                        assert_ne!(narrow, told("", &converted), "{why}");
                        assert_ne!(narrow, plain, "{why}");
                    }
                    let loads: String = (0..trips)
                        .map(|k| format!("  {dtype} h{k} = load X[i, {k}]\n  f32 x{k} = h{k}\n"))
                        .collect();
                    let names: Vec<String> = (0..trips).map(|k| format!("x{k}")).collect();
                    let written = format!(
                        "for i in 0..16:\n{loads}  f32 s = {}\n{converted}",
                        names.join(" + ")
                    );
                    if trips <= 8 {
                        let written = fingerprint_of(
                            asked(&parse_body(&written).unwrap(), 1_000_000, cells),
                            &by_name,
                        );
                        assert_eq!(written.unwrap().key, told("", &converted), "{why}");
                    }
                }
            }
        }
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

    /// A quotient of two numbers is a float where a value is computed, as a kernel runs it, whatever it reads. One in an index
    /// and in a test is whole, and so is a floor quotient everywhere.
    #[test]
    fn a_quotient_of_two_numbers_in_a_value_is_a_float() {
        let every = |text: &str| {
            let body = parse_body(text).unwrap();
            let found = fingerprint_of(asked(&body, 1_000, Cells::Every), &by_name);
            found.unwrap().key
        };
        for told in [&told as &dyn Fn(&str) -> u128, &every] {
            let of = |w: &str| {
                told(&format!(
                    "x = load X[0]\nlet d = 0\ne = d - 1\nw = {w}\nv = x * w\nO[0] = v\n"
                ))
            };
            assert_eq!(of("e / 2"), of("-0.5"));
            assert_ne!(of("e / 2"), of("-1.0"));
            assert_eq!(of("e // 2"), of("-1.0"));
            assert_eq!(of("e / 2 < 0 ? x : 1.0"), of("1.0 * x"));
            // What divides may be a float or a whole number: the quotient is a float either way.
            let by = |two: &str| {
                told(&format!(
                    "let t = 6\nfor i in 0..5:\n  x = load X[i]\n  h = {two}\n  w = i / h\n  v = x * w\n  O[i] = v\n"
                ))
            };
            assert_eq!(by("t / 3"), by("2.0"));
            assert_eq!(by("t / 3"), by("t // 3"));
            for trips in [5, 20] {
                let trip = |v: &str| {
                    told(&format!(
                        "for i in 0..{trips}:\n  x = load X[i / 2]\n  h = i // 4\n  w = {v}\n  v = x * w\n  O[i] = v\n"
                    ))
                };
                // A value that a coordinate gave, and the coordinate itself.
                assert_eq!(trip("h / 2"), trip("0.5 * h"));
                assert_ne!(trip("h / 2"), trip("h // 2"));
                assert_ne!(trip("h / 2"), trip("i // 8"));
                assert_ne!(trip("i / 2"), trip("i // 2"));
                assert_eq!(trip("i / 2"), trip("0.5 * i"));
                assert_ne!(trip("i / 3"), trip("i // 3"));
                assert_ne!(trip("(i + 3 - i) / 2"), trip("1"));
                assert_eq!(trip("(i + 3 - i) / 2"), trip("1.5"));
                assert_eq!(trip("(i + 3 - i) // 2"), trip("1"));
                assert_eq!(trip("(8 * i + 1) // 8"), trip("copy(i)"));
                assert_eq!(trip("i // 3 // 2"), trip("i // 6"));
                // In a test and in an index it is whole.
                assert_eq!(
                    trip("i / 3 < 1 ? 2.0 : 4.0"),
                    trip("i // 3 < 1 ? 2.0 : 4.0")
                );
                assert_eq!(trip("i / 3 < 1"), trip("i // 3 < 1"));
                let read = |at: &str| {
                    told(&format!(
                        "for i in 0..{trips}:\n  x = load X[{at}]\n  O[i] = x\n"
                    ))
                };
                assert_eq!(read("i / 3"), read("i // 3"));
                // A fold of quotients.
                let sum = |term: &str| {
                    told(&format!(
                        "for i in 0..{trips}:\n  s <- add(s, {term}) over i\nO[0] = s\n"
                    ))
                };
                assert_ne!(sum("i / 3"), sum("i // 3"));
                // What is divided by it.
                let by = |by: &str| {
                    told(&format!(
                        "let t = 4\nfor i in 0..{trips}:\n  h = i % 4\n  g = {by}\n  c = g + 1\n  w = i / c\n  O[i] = w\n"
                    ))
                };
                assert_ne!(by("i / 3"), by("i // 3"));
                assert_eq!(by("t / 1"), by("t // 1"));
            }
        }
        // The numbers a run over every cell gives.
        for (trip, third) in [(1, "1.0 / 3.0"), (2, "2.0 / 3.0"), (4, "4.0 / 3.0")] {
            let at = |v: &str| {
                every(&format!(
                    "for i in {trip}..{}:\n  v = {v}\n  O[i] = v\n",
                    trip + 1
                ))
            };
            assert_eq!(at("i / 3"), at(third), "{trip}");
            assert_eq!(at("i // 3"), at(&(trip / 3).to_string()), "{trip}");
        }
        // A quotient by a trip that may be nought has no key.
        let by = "for i in 0..20:\n  v = 1 / i\n  O[i] = v\n";
        assert!(untold(by).ends_with("may be nought"));
        let loaded = |v: &str| told(&format!("i32 n = load N[0]\nv = {v}\nO[0] = v\n"));
        assert_ne!(loaded("n / 2"), loaded("n // 2"));
        let of = |w: &str| format!("x = load X[0]\nlet d = 0\nw = x * ({w})\nO[0] = w\n");
        assert!(untold(&of("1 / 2")).ends_with("a quotient of two whole literals"));
        assert!(untold(&of("1 / d")).ends_with("a quotient by zero"));
    }

    /// A choice between two whole numbers is a whole number, and one between a whole number and a float is a float, whichever
    /// arm is taken: so a quotient of it is the whole one, or no whole one. In an index, a test and a value, spelled `? :` or
    /// `where`, by the key and by the run over every cell.
    #[test]
    fn a_choice_has_the_type_of_both_its_arms() {
        let mut wrong: Vec<String> = Vec::new();
        let of = |body: &str| {
            let text = format!(
                "for a0 in 0..32:\n  for a1 in 0..32:\n    i32 k = load K[a1]\n    x = load X[a0, a1]\n    y = load Y[a0, a1]\n{body}    O[a0, a1] = v\n    P[a0, a1] = k\n"
            );
            let body = parse_body(&text).unwrap();
            [Cells::Free, Cells::Every].map(|cells| {
                let found = fingerprint_of(asked(&body, 100_000, cells), &by_name);
                found.unwrap_or_else(|why| panic!("{why}:\n{text}")).key
            })
        };
        // The choice by the trip, which the key leaves open, and by a loaded number, which both do.
        for test in ["a1 < 4", "k < 4"] {
            for chosen in [
                format!("({test} ? a0 : 0)"),
                format!("where({test}, a0, 0)"),
                format!("(k < 9 ? ({test} ? a0 : 0) : a0)"),
            ] {
                let at = |place: &str| of(&format!("    v = load b[{place}]\n"));
                let tested = |value: &str| of(&format!("    v = {value} <= 0 ? x : y\n"));
                let valued = |value: &str| of(&format!("    v = x * ({value})\n"));
                let half = format!("2 * ({chosen} / 2)");
                let pairs = [
                    (at(&half), at(&chosen)),
                    (tested(&half), tested(&chosen)),
                    (tested(&format!("{chosen} / 2")), tested(&chosen)),
                    (
                        valued(&format!("{chosen} // 2")),
                        valued(&format!("0.5 * {chosen}")),
                    ),
                    (valued(&format!("{chosen} % 2")), valued("0.0")),
                    (at(&format!("{chosen} % 2")), at("0")),
                ];
                for (place, (one, other)) in pairs.iter().enumerate() {
                    for (cells, (one, other)) in one.iter().zip(other).enumerate() {
                        if one == other {
                            wrong.push(format!("one key, {chosen}, pair {place}, cells {cells}"));
                        }
                    }
                }
                let same = [
                    (at(&format!("{chosen} / 32")), at("0")),
                    (at(&format!("{chosen} / 2")), at(&format!("{chosen} // 2"))),
                    (at(&format!("{chosen} % 32")), at(&chosen)),
                    (
                        tested(&format!("{chosen} / 2")),
                        tested(&format!("{chosen} // 2")),
                    ),
                    (
                        valued(&format!("{chosen} / 2")),
                        valued(&format!("0.5 * {chosen}")),
                    ),
                ];
                for (place, (one, other)) in same.iter().enumerate() {
                    if one[0] != other[0] {
                        wrong.push(format!("two keys, {chosen}, pair {place}"));
                    }
                }
            }
        }
        // An arm that no trip takes is an arm still, and so is a float beside whole numbers alone.
        let tested = |value: &str| of(&format!("    v = {value} / 2 <= 0 ? x : y\n"));
        for (choice, taken) in [
            ("(a0 < 32 ? a0 : 0.5)", "a0"),
            ("(32 <= a0 ? 0.5 : a0)", "a0"),
            ("where(a0 < 32, a0, 0.5)", "a0"),
        ] {
            for (cells, (one, other)) in tested(choice).iter().zip(tested(taken)).enumerate() {
                if *one == other {
                    wrong.push(format!("one key, {choice}, cells {cells}"));
                }
            }
        }
        // A quotient in the arm that is not taken is the whole one where the choice is no value.
        let at = |place: &str| of(&format!("    v = load b[{place}]\n"));
        let half = |by: &str| at(&format!("(a1 < 4 ? 2 * (a1 {by} 2) : a0) {by} 2"));
        if half("/") != half("//") {
            wrong.push("two keys, a quotient in an arm".into());
        }
        // A whole number of trips beside a float is a float.
        for one in [3, 5] {
            let float = |value: &str| of(&format!("    v = {value} / 2 <= a0 ? x : y\n"));
            let choice = float(&format!("(1 < 2 ? (a1 < 2 ? {one} : 0) : 0.5)"));
            for (cells, other) in float(&format!("(a1 < 2 ? {one} : 0)")).iter().enumerate() {
                if choice[cells] == *other {
                    wrong.push(format!("one key, {one} beside a float, cells {cells}"));
                }
            }
        }
        for test in ["a1 < 4", "k < 4"] {
            let (one, other) = (
                format!("({test} ? 1 : 2.5)"),
                format!("({test} ? 1.0 : 2.5)"),
            );
            if tested(&one) != tested(&other) {
                wrong.push(format!("two keys, {one}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// In a test, one that is itself a value too, a quotient of two whole numbers is whole, whether they are a coordinate, a
    /// size or loaded, and one of a float is a float.
    #[test]
    fn a_quotient_in_a_test_is_whole_by_the_types_of_its_sides() {
        let every = |text: &str| {
            let body = parse_body(text).unwrap();
            let found = fingerprint_of(asked(&body, 10_000, Cells::Every), &by_name);
            found.unwrap().key
        };
        for told in [&told as &dyn Fn(&str) -> u128, &every] {
            let forms = [
                "t = TEST\n  v = t * x",
                "v = TEST ? x : 0.0",
                "t = TEST\n  v = where(t, x, 0.0)",
                "v = where(TEST, x, 0.0)",
                "t = TEST || x < 0.0\n  v = t * x",
            ];
            for form in forms {
                for trips in ["0..5", "0..20"] {
                    let of = |ty: &str, test: &str| {
                        told(&format!(
                            "for i in {trips}:\n  {ty} n = load N[i]\n  f32 f = n\n  x = load X[i]\n  {}\n  O[i] = v\n",
                            form.replace("TEST", test)
                        ))
                    };
                    // A coordinate and a loaded whole number: `f` is the same number as a float.
                    for ty in ["i64", "i32"] {
                        assert_eq!(of(ty, "i / 3 < 2"), of(ty, "i // 3 < 2"), "{form}");
                        assert_eq!(of(ty, "n / 2 < 2"), of(ty, "n // 2 < 2"), "{form}");
                        assert_ne!(of(ty, "n / 2 < 2"), of(ty, "f / 2 < 2"), "{form}");
                        assert_eq!(of(ty, "n / 4 < 2"), of(ty, "n // 4 < 2"));
                    }
                    // A loaded float.
                    assert_eq!(of("f32", "n / 2 < 2"), of("f32", "0.5 * n < 2"), "{form}");
                    assert_ne!(of("f32", "n / 2 < 2"), of("f32", "n // 2 < 2"), "{form}");
                }
            }
            // The quotient bound to a name of its own is a value, and a float.
            let bound = |quotient: &str| {
                told(&format!(
                    "for i in 0..20:\n  i32 n = load N[i]\n  x = load X[i]\n  q = {quotient}\n  v = q < 1.5 ? x : 0.0\n  O[i] = v\n"
                ))
            };
            assert_ne!(bound("n / 2"), bound("n // 2"));
            assert_ne!(bound("i / 3"), bound("i // 3"));
        }
        // By a size, in a test and in an index.
        let sized = |line: &str| {
            told(&format!(
                "for i in 0..N:\n  x = load X[i]\n  {line}\n  O[i] = v\n"
            ))
        };
        assert_eq!(
            sized("v = N / 2 < 9 ? x : 0.0"),
            sized("v = N // 2 < 9 ? x : 0.0")
        );
        assert_eq!(
            sized("v = 9 / N < 2 ? x : 0.0"),
            sized("v = 9 // N < 2 ? x : 0.0")
        );
        let read = |at: &str| told(&format!("i32 n = load N[0]\nx = load X[{at}]\nO[0] = x\n"));
        assert_eq!(read("n / 2"), read("n // 2"));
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
            fingerprint_of(asked(&body, 100_000, Cells::Every), &by_name)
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

    /// Over every cell, a state read a step back is what the step before stored.
    #[test]
    fn a_load_behind_the_store_of_its_cell_reads_what_was_stored() {
        let state = "for i in 0..4:\n  x = load X[i]\n  S[0, i] = x\nfor t in 0..3:\n  for i in 0..4:\n    s = load S[t, i]\n    w = load W[i]\n    v = s * w\n    S[t + 1, i] = v\n";
        let other = "for i in 0..4:\n  x = load X[i]\n  S[0, i] = x\nfor t in 0..3:\n  for i in 0..4:\n    s = load S[t, i]\n    w = load W[i]\n    v = w * s\n    S[t + 1, 3 - i + 2 * i - 3] = v\n";
        assert_eq!(every(state), every(other));
    }
}
