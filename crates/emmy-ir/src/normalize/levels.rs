//! Which stores of a kernel share which loop, read off what it stores.
//!
//! Each store is a nest, a loop for each coordinate of its buffer that takes more than one trip
//! ([`nests_of_stores`]). Nests share a loop where it is the same loop on one level, outermost first. The level of a
//! nest is the least the loads allow: no lower than a nest whose cells it loads, and one higher where the load
//! forbids the loop, which it does unless it reads the cell of the same trip or of an earlier one. Inside a shared
//! loop the same is asked of the next coordinate, and the levels there are the order of a trip.
//!
//! No step of the normal form calls it. It is read beside the loops of the normal form ([`loops_of_form`]), on the
//! same kernels.

use std::collections::HashMap;

use super::stores::{StoreNest, sum};
use super::{loops_in_their_digits, nests_of_stores};
use crate::body::Body;
use crate::expr::{Affine, Expression};
use crate::statement::*;
use crate::{Name, Result};

/// A tree of loops with stores at its leaves.
enum Tree {
    Store(String),
    Loop(String, Vec<Tree>),
}

impl Tree {
    /// The tree as text, a loop by its range and a store by its buffer, the statements of one trip in the order of
    /// their text: which statements share which loop.
    fn text(trees: &[Tree], depth: usize, out: &mut Vec<String>) {
        let mut held: Vec<Vec<String>> = (trees.iter())
            .map(|tree| {
                let mut lines = Vec::new();
                let pad = "  ".repeat(depth);
                match tree {
                    Tree::Store(buffer) => lines.push(format!("{pad}{buffer}")),
                    Tree::Loop(range, inner) => {
                        lines.push(format!("{pad}for {range}:"));
                        Tree::text(inner, depth + 1, &mut lines);
                    }
                }
                lines
            })
            .collect();
        held.sort();
        out.extend(held.into_iter().flatten());
    }
}

/// One nest as the loops it takes: the range of each, over the loops around it by their depth (`d0`, `d1`, …), and
/// which coordinate of its buffer each loop is. A coordinate of one trip is no loop.
struct Item {
    buffer: Name,
    loops: Vec<(String, usize)>,
    /// What each coordinate of the buffer is over the loops.
    cell: Vec<Expression>,
    /// The cells its value loads, over the loops.
    loads: Vec<(Name, Vec<Expression>)>,
}

/// How many trips a loop from `start` to `end` takes, where the two are a number apart.
fn trips(start: &Expression, end: &Expression) -> Option<i64> {
    let apart = Affine::difference(end, start, &|_| true)?;
    apart.terms.is_empty().then_some(apart.constant)
}

/// A loop from `start` to `end` as it is written: from nought where it starts at a number, and what its coordinate
/// is of the loop `here` then.
fn from_nought(start: &Expression, end: &Expression, here: &str) -> (String, Expression) {
    match start.int_literal() {
        Some(first) if first != 0 => {
            let end = sum(&format!("({}) - {first}", end.text()));
            (
                format!("0..{}", end.text()),
                sum(&format!("{here} + {first}")),
            )
        }
        _ => (
            format!("{}..{}", start.text(), end.text()),
            Expression::var(here),
        ),
    }
}

fn item(nest: &StoreNest) -> Item {
    let mut given: HashMap<Name, Expression> = HashMap::new();
    let (mut loops, mut cell) = (Vec::new(), Vec::new());
    for (at, (start, end)) in nest.ranges.iter().enumerate() {
        let placed = |bound: &Expression, given: &HashMap<Name, Expression>| {
            sum(&bound.substitute(given).text())
        };
        let here = match nest.digits.get(at).and_then(Option::as_ref) {
            // A load reads the coordinate in digits: a loop for each, the one that steps furthest outermost.
            Some(made) => {
                let mut value = String::from("0");
                for (step, extent) in made {
                    let here = format!("d{}", loops.len());
                    loops.push((format!("0..{extent}"), at));
                    value.push_str(&format!(" + {step} * {here}"));
                }
                sum(&value)
            }
            None => {
                let (start, end) = (placed(start, &given), placed(end, &given));
                match trips(&start, &end) {
                    Some(1) => start,
                    _ => {
                        let (range, here) = from_nought(&start, &end, &format!("d{}", loops.len()));
                        loops.push((range, at));
                        here
                    }
                }
            }
        };
        given.insert(Name::new(&format!("c{at}")), here.clone());
        cell.push(here);
    }
    let loads = (nest.loads.iter())
        .map(|(buffer, index)| {
            let index = (index.iter()).map(|entry| sum(&entry.substitute(&given).text()));
            (*buffer, index.collect())
        })
        .collect();
    Item {
        buffer: nest.buffer,
        loops,
        cell,
        loads,
    }
}

/// The nests of one level that take one loop at a depth, or one that takes none there: the level and the loop's
/// range, and the nests.
type Group<'a> = ((usize, Option<&'a String>), Vec<&'a Item>);

/// The trees of `items` under `depth` shared loops.
fn shared(items: Vec<&Item>, depth: usize) -> Vec<Tree> {
    // Whether `reader` may share the loop at this depth with `writer`, whose cells it loads: every such load reads
    // the cell of the same trip, or of an earlier one.
    let allows = |reader: &Item, writer: &Item| {
        let Some((_, coordinate)) = writer.loops.get(depth) else {
            return false;
        };
        // The cell is compared by its whole coordinate, whichever digit of it the loop is.
        let stored = &writer.cell[*coordinate];
        (reader.loads.iter())
            .filter(|(buffer, _)| *buffer == writer.buffer)
            .all(|(_, index)| {
                let Some(entry) = index.get(*coordinate) else {
                    return false;
                };
                trips(entry, stored).is_some_and(|behind| behind >= 0)
            })
    };
    // The least levels the loads allow. A nest that loads its own cells, a state, waits on nothing for it, and
    // nests that load each other stand on one level.
    let mut level = vec![0usize; items.len()];
    for _ in 0..items.len() {
        for (at, reader) in items.iter().enumerate() {
            for (from, writer) in items.iter().enumerate() {
                let loads = reader
                    .loads
                    .iter()
                    .any(|(buffer, _)| *buffer == writer.buffer);
                if at != from && loads && level[from] <= items.len() {
                    let least = level[from] + usize::from(!allows(reader, writer));
                    level[at] = level[at].max(least.min(items.len()));
                }
            }
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    for (at, held) in items.iter().enumerate() {
        let key = (level[at], held.loops.get(depth).map(|(range, _)| range));
        match groups.iter_mut().find(|(known, _)| *known == key) {
            Some((_, group)) if key.1.is_some() => group.push(held),
            _ => groups.push((key, vec![held])),
        }
    }
    (groups.into_iter())
        .map(|((_, range), group)| match range {
            Some(range) => Tree::Loop(range.clone(), shared(group, depth + 1)),
            None => Tree::Store(group[0].buffer.to_string()),
        })
        .collect()
}

/// The loops the stores of `body` share, read off what it stores, as text: a line a loop, by its range, and a line a
/// store, by its buffer, under the loops it stands in. A store that is not read is a line of its own.
pub fn loops_of_stores(body: &Body) -> Result<String> {
    let stores = nests_of_stores(body, true)?;
    let items: Vec<Item> = stores.nests.iter().map(item).collect();
    let mut lines = Vec::new();
    Tree::text(&shared(items.iter().collect(), 0), 0, &mut lines);
    let mut untold: Vec<String> = (stores.untold.iter())
        .map(|(buffer, why)| format!("{buffer}: not read, {why}"))
        .collect();
    untold.sort();
    lines.extend(untold);
    Ok(lines.join("\n"))
}

/// The loops the stores of `body`, a normal form, stand in, in the text [`loops_of_stores`] gives: its loops in
/// their digits, a loop of one trip left out, and each range over the loops around it by their depth.
pub fn loops_of_form(body: &Body) -> Result<String> {
    fn trees(scope: &Body, around: &mut Vec<(Name, Expression)>, depth: usize) -> Vec<Tree> {
        let mut found = Vec::new();
        for stmt in scope.stmts() {
            if Body::new(vec![stmt.clone()]).writes().is_empty() {
                continue;
            }
            match &**stmt {
                Statement::Write(write) => found.push(Tree::Store(write.output.to_string())),
                Statement::Loop(l) => {
                    let given: HashMap<Name, Expression> = around.iter().cloned().collect();
                    let (start, end) = match &l.range {
                        Some((start, end)) => (start.clone(), end.clone()),
                        None => (Expression::int(0), l.axis.extent.expression.clone()),
                    };
                    let start = sum(&start.substitute(&given).text());
                    let end = sum(&end.substitute(&given).text());
                    if trips(&start, &end) == Some(1) {
                        // One trip: the statements stand where the loop does, at its one value.
                        around.push((l.axis.name, start));
                        found.extend(trees(&l.body, around, depth));
                        around.pop();
                        continue;
                    }
                    let (range, here) = from_nought(&start, &end, &format!("d{depth}"));
                    around.push((l.axis.name, here));
                    let inner = trees(&l.body, around, depth + 1);
                    around.pop();
                    found.push(Tree::Loop(range, inner));
                }
                _ => {
                    for inner in stmt.nested() {
                        found.extend(trees(&inner, around, depth));
                    }
                }
            }
        }
        found
    }
    let mut lines = Vec::new();
    let read = loops_in_their_digits(body)?;
    Tree::text(&trees(&read, &mut Vec::new(), 0), 0, &mut lines);
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    fn read(text: &str) -> String {
        loops_of_stores(&parse_body(text).unwrap()).unwrap()
    }

    #[test]
    fn stores_with_the_same_outer_loop_share_it() {
        let two = "for i in 0..4:\n  for j in 0..8:\n    x = load X[i, j]\n    O[i, j] = x\nfor i in 0..4:\n  y = load Y[i]\n  P[i] = y\n";
        assert_eq!(read(two), "for 0..4:\n  P\n  for 0..8:\n    O");
    }

    #[test]
    fn a_store_that_loads_every_row_of_another_waits_for_its_loop() {
        // `P` reads a row of `O` that a later trip stores: the two take the loop of 4 one after the other.
        let waits = "for i in 0..4:\n  x = load X[i]\n  O[i] = x\nfor i in 0..4:\n  y = load O[3 - i]\n  P[i] = y\n";
        assert_eq!(read(waits), "for 0..4:\n  O\nfor 0..4:\n  P");
        let behind = "for i in 0..4:\n  x = load X[i]\n  O[i] = x\nfor i in 0..4:\n  y = load O[i]\n  P[i] = y\n";
        assert_eq!(read(behind), "for 0..4:\n  O\n  P");
    }
}
