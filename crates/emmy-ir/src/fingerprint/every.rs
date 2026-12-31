//! The run over every cell, on numbers, and the key it gives.
//!
//! Every load gets a value made of its buffer and its cell, every operation is one on such values that has the laws of
//! the operation ([`super::model`]), and each stored cell ends with the value of what it holds. The fingerprint is the
//! sum, over the stored cells, of a hash of the cell and its value.

use super::{Fingerprint, Kernel, buffers_of, model, no_cell, run};
use crate::{Name, Result};
use std::collections::BTreeMap;

/// What the run `number` of `body` stores, as one number: the sum, over the stored cells, of a hash of the cell and
/// its value. Each buffer is under the seed `seed` gives it, and the run takes at most `limit` statements.
///
/// Two kernels that are one computation agree in every run. So two kernels are compared on the first run, and on
/// the further ones only where they agree there and one of them is `tested`: a kernel that meets no test on a
/// loaded value and no loaded whole number is told by one run.
pub(super) fn of_run(
    kernel: Kernel,
    seed: &dyn Fn(Name) -> u64,
    number: u64,
) -> Result<Fingerprint> {
    let run = run::Run::of(kernel, seed, number, false)?;
    let (cells, tested) = (run.stored.len(), run.tested.get());
    // A run that met a test on a loaded value answered it one way, so what it stored says nothing of the other
    // side. A second run takes no side, and each cell goes into the sum with what it holds in both. A run that
    // met no such test is its own second run.
    let second = match tested {
        true => Some(run::Run::of(kernel, seed, number, true)?),
        false => None,
    };
    let second = second.as_ref().map_or(&run.stored, |second| &second.stored);
    let slices = slices_told(&run);
    let key = second.iter().fold(0u128, |sum, ((buffer, place), value)| {
        let first = run.stored.get(&(*buffer, place.clone()));
        let words: Vec<u64> = std::iter::once(seed(*buffer))
            .chain(place.iter().map(|at| *at as u64))
            .chain(slices)
            .chain(first.map_or([0; 4], |first| first.word))
            .chain(value.word)
            .collect();
        let (low, high) = (model::mix(600, &words), model::mix(601, &words));
        sum.wrapping_add(u128::from(high) << 64 | u128::from(low))
    });
    Ok(Fingerprint { key, cells, tested })
}

/// What a run stores where it answers every test on loaded values one way, as one number, and the run. A choice is its arm
/// there, so two kernels that are one agree however their choices are written: `f * (x - y)` and `f * x - f * y` are two
/// in a run that takes no side, whose products are of no sum.
fn answered(
    kernel: Kernel,
    seed: &dyn Fn(Name) -> u64,
    number: u64,
    said: &Said,
) -> Result<(Fingerprint, Said)> {
    let run = run::Run::answering(kernel, seed, [number, 0], false, said.clone())?;
    let slices = slices_told(&run);
    let key = run
        .stored
        .iter()
        .fold(0u128, |sum, ((buffer, place), value)| {
            let words: Vec<u64> = [number, seed(*buffer)]
                .into_iter()
                .chain(place.iter().map(|at| *at as u64))
                .chain(slices)
                .chain(value.word)
                .collect();
            let (low, high) = (model::mix(604, &words), model::mix(605, &words));
            sum.wrapping_add(u128::from(high) << 64 | u128::from(low))
        });
    let (cells, tested) = (run.stored.len(), run.tested.get());
    Ok((Fingerprint { key, cells, tested }, run.met()))
}

/// A hash of the slices that the loops of the kernel walk, where any is one.
fn slices_told(run: &run::Run) -> Option<u64> {
    let slices = run.slices().join(" ");
    let words: Vec<u64> = slices.bytes().map(u64::from).collect();
    (!words.is_empty()).then(|| model::mix(606, &words))
}

/// Answers to tests on loaded values.
type Said = BTreeMap<run::Test, bool>;

/// What `kernel` stores in [`DRAWS`] runs that each answer every test one way, as one number.
pub(super) fn of_answers(kernel: Kernel, seed: &dyn Fn(Name) -> u64) -> Result<Fingerprint> {
    let (mut held, _) = answered(kernel, seed, 0, &Said::new())?;
    for number in 1..DRAWS {
        let (found, _) = answered(kernel, seed, number, &Said::new())?;
        held.key = held.key.wrapping_add(found.key);
        held.tested |= found.tested;
    }
    Ok(held)
}

/// The least runs that draw their answers.
const DRAWS: u64 = 12;
/// The most of them, where some test has got one answer still.
#[cfg(test)]
const MOST: u64 = 40;
/// The most combinations of answers that are gone through one by one: those of four tests.
#[cfg(test)]
const COMBINATIONS: usize = 16;

/// How the runs of two kernels were taken: one, for they ask nothing of a loaded value; one for each combination of the answers;
/// drawn until each test had both answers; drawn, with a test that never had both.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Taken {
    One,
    Each,
    Drawn,
    Short,
}

/// Whether two kernels store one thing whatever is answered to the tests on loaded values that they ask, each with the seed
/// of its buffers, and how the runs were taken. A test is told by its two sides, so a test of the one is that test of the
/// other. The two take the same runs.
#[cfg(test)]
pub(super) fn agree(kernels: [(Kernel, &dyn Fn(Name) -> u64); 2]) -> Result<(bool, Taken)> {
    let both = |number: u64, said: &Said| -> Result<(bool, bool, Said)> {
        let [(one, ones), (other, others)] = kernels;
        let (one, mut met) = answered(one, ones, number, said)?;
        let (other, more) = answered(other, others, number, said)?;
        met.extend(more);
        Ok((one.key == other.key, one.tested || other.tested, met))
    };
    let (same, tested, met) = both(0, &Said::new())?;
    if !same || !tested {
        return Ok((same, Taken::One));
    }
    // One by one: a run says which tests it met, and each of them that was not settled ahead of it is turned in a run of its
    // own, with those met ahead of it held. So each combination is one run, those of a test that only one answer to
    // another brings about too.
    if !met.is_empty() && 1 << met.len().min(10) <= COMBINATIONS {
        let (mut open, mut runs) = (vec![Said::new()], 0);
        while let Some(mut said) = open.pop() {
            if runs == COMBINATIONS {
                break;
            }
            let (same, _, met) = both(0, &said)?;
            if !same {
                return Ok((false, Taken::Each));
            }
            runs += 1;
            for (test, answer) in met {
                if !said.contains_key(&test) {
                    let mut turned = said.clone();
                    turned.insert(test, !answer);
                    open.push(turned);
                    said.insert(test, answer);
                }
            }
        }
        if open.is_empty() {
            // A loaded whole number is a number of the run, so there are no fewer runs for it than where answers are drawn.
            for number in 1..DRAWS {
                if !both(number, &Said::new())?.0 {
                    return Ok((false, Taken::Each));
                }
            }
            return Ok((true, Taken::Each));
        }
    }
    let mut seen: BTreeMap<run::Test, [bool; 2]> = BTreeMap::new();
    let mut note = |met: Said| {
        for (test, answer) in met {
            seen.entry(test).or_default()[usize::from(answer)] = true;
        }
        seen.values().all(|answers| *answers == [true; 2])
    };
    note(met);
    for number in 1..MOST {
        let (same, _, met) = both(number, &Said::new())?;
        if !same {
            return Ok((false, Taken::Drawn));
        }
        if note(met) && number + 1 >= DRAWS {
            return Ok((true, Taken::Drawn));
        }
    }
    Ok((true, Taken::Short))
}

/// The fingerprint of `kernel` over every cell: the list of all its runs in one number.
pub(super) fn fingerprint_of(kernel: Kernel, seed: &dyn Fn(Name) -> u64) -> Result<Fingerprint> {
    let (mut key, mut cells, mut tested) = (0u128, 0, false);
    for number in 0..RUNS {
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
        return no_cell();
    }
    Ok(Fingerprint { key, cells, tested })
}

/// How many runs over every cell make a fingerprint. Such a run answers each test on loaded values one way, so several
/// are taken; no number of them tells every two kernels apart. The number is the
/// same for every kernel: a choice of one value on both sides is that value, so a kernel with a test on loaded values and
/// one with none can be one kernel, and they have one fingerprint only if they take the same runs.
const RUNS: u64 = 3;

/// Each buffer of a kernel under a label.
type Labels = Vec<(Name, u64)>;

/// The key of `kernel` over every cell.
///
/// A buffer is told by a label. It starts as its declared type and whether the kernel stores it. The next label of a buffer
/// is the fingerprint with that buffer marked and the others under theirs, taken again until no more buffers are told
/// apart. Where buffers still tie, each of the least tied label in turn gets a label of its own, and the key is the least
/// fingerprint of them: a renaming that keeps the kernel gives one fingerprint in every such numbering, so a tie needs no
/// care.
pub(super) fn key_of(kernel: Kernel) -> Result<Fingerprint> {
    let known = kernel.read()?;
    let kernel = kernel.with(&known);
    let seen = buffers_of(kernel.body);
    let stored: Vec<Name> = (kernel.body.writes().iter())
        .filter_map(|held| match &**held.stmt() {
            crate::statement::Statement::Write(write) => Some(write.output),
            _ => None,
        })
        .collect();
    let start = |buffer: Name| {
        let dtype = kernel.buffers.get(&buffer).map(|dtype| dtype.to_string());
        let mut words: Vec<u64> = dtype.unwrap_or_default().bytes().map(u64::from).collect();
        words.push(stored.contains(&buffer).into());
        model::mix(703, &words)
    };
    let one = |other: Name| model::mix(700, &[start(other), 0]);
    let plain = of_run(kernel, &one, 0)?;
    // A buffer that no stored cell depends on is no buffer of the kernel: marking it moves nothing. Where buffers share a
    // label, `(A - B) * (C - D)` is nought whichever buffer is marked, and all four would look like such buffers. So a
    // buffer that does not move is asked again with every buffer under a label of its own, by its place in the body: all
    // that is kept of that is whether it moved, which follows no order. It is asked of every run then: a buffer that only
    // another run reads is no dead one.
    let apart = |buffer: Name| {
        let place = seen.iter().position(|held| *held == buffer);
        model::mix(702, &[place.map_or(0, |at| at as u64 + 1)])
    };
    let mut told = None;
    let mut labels = Labels::new();
    for buffer in &seen {
        // One alone under its first label takes no run: a mark tells it from no other, and if no stored cell depends on it,
        // its label reaches no number.
        if seen
            .iter()
            .filter(|other| start(**other) == start(*buffer))
            .count()
            == 1
        {
            labels.push((*buffer, start(*buffer)));
            continue;
        }
        let mark = |other: Name| u64::from(other == *buffer);
        let marked = |other: Name| model::mix(700, &[start(other), mark(other)]);
        let mut moves = of_run(kernel, &marked, 0)? != plain;
        if !moves {
            let plain = match told {
                Some(plain) => plain,
                None => fingerprint_of(kernel, &|other| model::mix(700, &[apart(other), 0]))?,
            };
            told = Some(plain);
            let marked = |other: Name| model::mix(700, &[apart(other), mark(other)]);
            moves = fingerprint_of(kernel, &marked)? != plain;
        }
        if moves {
            labels.push((*buffer, start(*buffer)));
        }
    }
    least(kernel, labels.len(), labels)
}

fn under(labels: &[(Name, u64)], buffer: Name) -> u64 {
    (labels.iter().find(|(held, _)| *held == buffer)).map_or(0, |(_, label)| *label)
}

fn distinct(labels: &[(Name, u64)]) -> usize {
    let found: std::collections::BTreeSet<u64> = labels.iter().map(|(_, label)| *label).collect();
    found.len()
}

/// `labels` with each buffer that shares its label under the fingerprint that marks it, until that tells no more
/// buffers apart. A buffer alone under its label is told already and keeps it.
fn refined(kernel: Kernel, mut labels: Labels) -> Result<Labels> {
    // Where no two labels are one, a round tells no more buffers apart.
    while distinct(&labels) < labels.len() {
        let mut next = Labels::with_capacity(labels.len());
        for (buffer, held) in &labels {
            if labels.iter().filter(|(_, other)| other == held).count() == 1 {
                next.push((*buffer, *held));
                continue;
            }
            let marked = |other: Name| {
                model::mix(700, &[under(&labels, other), u64::from(other == *buffer)])
            };
            let found = of_run(kernel, &marked, 0)?.key;
            // The label it had is part of the new one, or a round could give two buffers told apart one label.
            let words = [*held, found as u64, (found >> 64) as u64];
            next.push((*buffer, model::mix(701, &words)));
        }
        if distinct(&next) == distinct(&labels) {
            break;
        }
        labels = next;
    }
    Ok(labels)
}

/// The least fingerprint over the numberings of the buffers that tie, at most `depth` buffers deep.
fn least(kernel: Kernel, depth: usize, labels: Labels) -> Result<Fingerprint> {
    let labels = if depth == 0 {
        labels
    } else {
        refined(kernel, labels)?
    };
    let ties = |label: &u64| labels.iter().filter(|(_, other)| other == label).count() >= 2;
    let tied = labels.iter().map(|(_, label)| *label).filter(ties).min();
    let (Some(tied), true) = (tied, depth > 0) else {
        // What picks among tied buffers is the key itself, over every run, and not one run of it.
        return fingerprint_of(kernel, &|buffer| under(&labels, buffer));
    };
    let mut best: Option<Fingerprint> = None;
    for (buffer, _) in labels.iter().filter(|(_, label)| *label == tied) {
        let own = labels.iter().map(|(other, label)| match other == buffer {
            true => (*other, model::mix(800, &[*label])),
            false => (*other, *label),
        });
        let found = least(kernel, depth - 1, own.collect())?;
        if best.is_none_or(|best| found.key < best.key) {
            best = Some(found);
        }
    }
    Ok(best.expect("a tied buffer"))
}
