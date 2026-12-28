//! Which stores of a kernel share which loop, read off what it stores.
//!
//! Each store is a nest ([`nests_of_stores`]), and takes its loops in the one order of the kernel's axes ([`items`]):
//! a store's loops are not the coordinates of its buffer in their order, since the trips of a store may be taken in
//! any. An axis is a class of buffer coordinates the indexes tie, with a coordinate that is read in digits cut in
//! them, and loops no index ties are one axis where they take the same range. An axis stands outside another where
//! every nest that has the second has the first.
//!
//! Nests share a loop where it is the same loop on one level, outermost first. The level of a nest is the least the
//! loads allow: no lower than a nest whose cells it loads, and one higher where the load forbids the loop, which it
//! does unless it reads the cell of the same trip or of an earlier one. Inside a shared loop the same is asked of
//! the next loop, and the levels there are the order of a trip.
//!
//! No step of the normal form calls it. It is read beside the loops of the normal form ([`loops_of_form`]), on the
//! same kernels.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::stores::{StoreNest, sum};
use super::{loops_in_their_digits, nests_of_stores, written_out};
use crate::body::Body;
use crate::expr::{Affine, Expression, Interval, SimplifyCtx, affine_form};
use crate::identity::canonicalize_identity;
use crate::solver::digits::{cut, in_their_digits};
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

/// A coordinate of a buffer: the buffer and the place in its index.
type Place = (Name, usize);

/// One nest as the loops it takes, in the order of the kernel's axes: the axis and the range of each, over the loops
/// around it by their depth (`d0`, `d1`, …), and which coordinate of its buffer each loop is. A coordinate of one
/// trip is no loop.
struct Item {
    buffer: Name,
    loops: Vec<(usize, String, usize)>,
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

/// Sets of things that are one, joined two at a time: which one a thing is of is the least of its set.
struct Classes<T: Ord + Clone>(BTreeMap<T, T>);

impl<T: Ord + Clone> Classes<T> {
    fn of(&self, held: &T) -> T {
        let mut at = held.clone();
        while let Some(next) = self.0.get(&at).filter(|next| **next != at) {
            at = next.clone();
        }
        at
    }

    fn join(&mut self, one: &T, other: &T) {
        let (one, other) = (self.of(one), self.of(other));
        let (least, most) = if one <= other {
            (one, other)
        } else {
            (other, one)
        };
        self.0.insert(most, least);
    }
}

/// A loop of a nest ahead of the order of the axes: its axis, a place and what a digit of it is taken by, its range,
/// which coordinate of the buffer it is, and what the coordinate takes it by.
struct Walked {
    axis: (Place, i64),
    range: (Expression, Expression),
    coordinate: usize,
    by: i64,
}

/// The nests as the loops they take, each in the one order of the kernel's axes.
///
/// An axis is a class of buffer coordinates the indexes tie: a store that loads `A[c0, c1]` at its own cell ties its
/// first coordinate to the first of `A`. A coordinate a load divides by a number is cut in those digits, and so is
/// every coordinate of its class; a load at a sum that is the digits of one number, `A[c0, 128 * c1 + c2]`, cuts
/// the place it loads and ties each digit. The axes stand in one order: an axis outside another where every nest
/// that has the second has the first, and where a range of the second reads the first; else by the lesser
/// coordinate of a buffer in the order `roles`.
fn items(nests: &[StoreNest], roles: &HashMap<Name, usize>) -> Vec<Item> {
    let whole = |range: &(Expression, Expression)| {
        (range.1.int_literal()).filter(|_| range.0.int_literal() == Some(0))
    };
    // What ties a place: a place whole, or a digit of it by what it is taken by.
    type End = (Place, Option<i64>);
    let mut places: Classes<Place> = Classes(BTreeMap::new());
    let mut cuts: BTreeMap<Place, BTreeSet<i64>> = BTreeMap::new();
    let mut ties: Vec<(End, End, i64)> = Vec::new();
    for nest in nests {
        let mut ctx = SimplifyCtx::empty();
        for (at, range) in nest.ranges.iter().enumerate() {
            if let Some(extent) = whole(range) {
                let held = Interval::new(0, i128::from(extent) - 1);
                ctx = ctx.extend(&format!("c{at}"), held, Some(Expression::int(extent)));
            }
        }
        let loaded: Vec<(Place, Expression)> = (nest.loads.iter())
            .flat_map(|(buffer, index)| {
                let entries = index.iter().enumerate();
                entries.map(move |(place, entry)| ((*buffer, place), entry.clone()))
            })
            .collect();
        let row: Vec<Expression> = loaded.iter().map(|(_, entry)| entry.clone()).collect();
        let read = in_their_digits(&row, &ctx, false);
        // Each name the loads read: which coordinate it is of, what it is taken by, and how many values it takes.
        let mut names: HashMap<Name, (usize, Option<i64>, Option<i64>)> = HashMap::new();
        for (at, range) in nest.ranges.iter().enumerate() {
            let name = Name::new(&format!("c{at}"));
            match read.cut.get(&name) {
                Some(digits) => {
                    let own = cuts.entry((nest.buffer, at)).or_default();
                    for digit in digits.iter() {
                        names.insert(digit.name, (at, Some(digit.by), Some(digit.extent)));
                        own.extend((digit.by > 1).then_some(digit.by));
                    }
                }
                None => {
                    names.insert(name, (at, None, whole(range)));
                }
            }
        }
        for ((place, _), held) in loaded.iter().zip(&read.held) {
            let Some((_, taken)) = affine_form(held, &|name| names.contains_key(&name)) else {
                continue;
            };
            let mut terms: Vec<(i64, usize, Option<i64>, Option<i64>)> = (taken.iter())
                .map(|(name, by)| {
                    let (at, digit, extent) = names[name];
                    (*by, at, digit, extent)
                })
                .collect();
            terms.sort_by_key(|term| std::cmp::Reverse(term.0));
            match &terms[..] {
                [(1, at, digit, extent)] => match digit {
                    None => places.join(place, &(nest.buffer, *at)),
                    Some(by) => ties.push((
                        (*place, None),
                        ((nest.buffer, *at), Some(*by)),
                        extent.unwrap_or(0),
                    )),
                },
                [_, _, ..] => {
                    // The digits of one number: each takes as many values as the one above it steps by.
                    let digits = terms.windows(2).all(|pair| {
                        pair[1].0 > 0
                            && pair[1].3.and_then(|n| pair[1].0.checked_mul(n)) == Some(pair[0].0)
                    });
                    if !digits || terms.last().is_none_or(|last| last.0 != 1) {
                        continue;
                    }
                    for (by, at, digit, extent) in &terms {
                        cuts.entry(*place)
                            .or_default()
                            .extend((*by > 1).then_some(*by));
                        ties.push((
                            (*place, Some(*by)),
                            ((nest.buffer, *at), *digit),
                            extent.unwrap_or(0),
                        ));
                    }
                }
                _ => {}
            }
        }
    }
    // The digits of each class of places: every cut of a member cuts them all, over the values a store's coordinate
    // of the class takes.
    let mut divided: BTreeMap<Place, BTreeSet<i64>> = BTreeMap::new();
    for (place, by) in &cuts {
        divided.entry(places.of(place)).or_default().extend(by);
    }
    let mut extents: BTreeMap<Place, i64> = BTreeMap::new();
    for nest in nests {
        for (at, range) in nest.ranges.iter().enumerate() {
            if let Some(extent) = whole(range) {
                extents
                    .entry(places.of(&(nest.buffer, at)))
                    .or_insert(extent);
            }
        }
    }
    let digits_of = |class: &Place| -> Option<Vec<(i64, i64)>> {
        let cut = cut(
            Name::new("c"),
            *extents.get(class)?,
            divided.get(class)?,
            false,
        )?;
        Some(
            cut.iter()
                .rev()
                .map(|digit| (digit.by, digit.extent))
                .collect(),
        )
    };
    // The axes: a class whole, or a digit of it, and the ties of digits.
    let mut axes: Classes<(Place, i64)> = Classes(BTreeMap::new());
    let axis = |end: &End| -> Option<(Place, i64)> {
        let class = places.of(&end.0);
        match (digits_of(&class), end.1) {
            (None, None) => Some((class, 1)),
            (Some(digits), Some(by)) if digits.iter().any(|digit| digit.0 == by) => {
                Some((class, by))
            }
            // A place read whole that is cut, or a digit the class does not have: no one axis.
            _ => None,
        }
    };
    for (one, other, _) in &ties {
        if let (Some(one), Some(other)) = (axis(one), axis(other)) {
            axes.join(&one, &other);
        }
    }
    // The loops of each nest, a loop for each digit of a coordinate that is cut, none for a coordinate of one trip.
    let walked: Vec<Vec<Walked>> = (nests.iter())
        .map(|nest| {
            let mut loops = Vec::new();
            for (at, range) in nest.ranges.iter().enumerate() {
                let class = places.of(&(nest.buffer, at));
                match digits_of(&class).filter(|_| whole(range) == extents.get(&class).copied()) {
                    Some(digits) => {
                        for (by, extent) in digits {
                            loops.push(Walked {
                                axis: axes.of(&(class, by)),
                                range: (Expression::int(0), Expression::int(extent)),
                                coordinate: at,
                                by,
                            });
                        }
                    }
                    None if trips(&range.0, &range.1) == Some(1) => {}
                    None => loops.push(Walked {
                        axis: axes.of(&(class, 1)),
                        range: range.clone(),
                        coordinate: at,
                        by: 1,
                    }),
                }
            }
            loops
        })
        .collect();
    // Loops no index ties are one axis too where they take the same range: the nests are taken by the roles of
    // their buffers, and a loop of a nest is the first axis of its range that the nest does not have yet. A loop is
    // shared wherever it may be, so the order of the axes has to see the loops two nests can share.
    let mut walked = walked;
    let mut by_role: Vec<usize> = (0..nests.len()).collect();
    by_role.sort_by_key(|at| {
        (
            roles.get(&nests[*at].buffer).copied().unwrap_or(usize::MAX),
            *at,
        )
    });
    let mut slots: BTreeMap<String, Vec<(Place, i64)>> = BTreeMap::new();
    for at in by_role {
        let own: Vec<(Place, i64)> = walked[at].iter().map(|held| axes.of(&held.axis)).collect();
        for held in &walked[at] {
            let range = format!("{}..{}", held.range.0.text(), held.range.1.text());
            let axis = axes.of(&held.axis);
            let known = slots.entry(range).or_default();
            if known.iter().any(|slot| axes.of(slot) == axis) {
                continue;
            }
            match known.iter().find(|slot| !own.contains(&axes.of(slot))) {
                Some(slot) => axes.join(&axis, &slot.clone()),
                None => known.push(axis),
            }
        }
    }
    for loops in &mut walked {
        for held in loops {
            held.axis = axes.of(&held.axis);
        }
    }
    // The one order of the axes. An axis waits for every axis that stands outside it.
    let mut having: BTreeMap<(Place, i64), BTreeSet<usize>> = BTreeMap::new();
    let mut least: BTreeMap<(Place, i64), (usize, usize, i64)> = BTreeMap::new();
    let mut outside: BTreeMap<(Place, i64), BTreeSet<(Place, i64)>> = BTreeMap::new();
    for (at, (nest, loops)) in nests.iter().zip(&walked).enumerate() {
        let role = roles.get(&nest.buffer).copied().unwrap_or(usize::MAX);
        for held in loops {
            having.entry(held.axis).or_default().insert(at);
            let key = (role, held.coordinate, -held.by);
            let known = least.entry(held.axis).or_insert(key);
            *known = (*known).min(key);
            // A range that reads a coordinate stands inside every loop of that coordinate.
            let reads: Vec<Name> = [&held.range.0, &held.range.1]
                .iter()
                .flat_map(|bound| bound.free_vars())
                .collect();
            for other in loops {
                if reads.contains(&Name::new(&format!("c{}", other.coordinate))) {
                    outside.entry(held.axis).or_default().insert(other.axis);
                }
            }
        }
    }
    for (one, nests) in &having {
        for (other, those) in &having {
            if nests != those && nests.is_subset(those) {
                outside.entry(*one).or_default().insert(*other);
            }
        }
    }
    let mut order: Vec<(Place, i64)> = Vec::new();
    while order.len() < having.len() {
        let free = |axis: &&(Place, i64)| {
            let waits = outside.get(*axis);
            !order.contains(*axis)
                && waits.is_none_or(|waits| waits.iter().all(|held| order.contains(held)))
        };
        let left = |axis: &&(Place, i64)| !order.contains(*axis);
        // Axes that wait on each other, a range that reads a loop inside it, stand by their coordinates alone.
        let next = (having.keys().filter(free).min_by_key(|axis| least[*axis]))
            .or_else(|| having.keys().filter(left).min_by_key(|axis| least[*axis]));
        order.push(*next.expect("an axis is left"));
    }
    let place = |axis: &(Place, i64)| order.iter().position(|held| held == axis);
    (nests.iter().zip(walked))
        .map(|(nest, mut loops)| {
            loops.sort_by_key(|held| place(&held.axis));
            // What each coordinate is of the loops, then each range over them.
            let mut cell: Vec<String> = (nest.ranges.iter()).map(|range| range.0.text()).collect();
            let mut cut: HashSet<usize> = HashSet::new();
            for (depth, held) in loops.iter().enumerate() {
                let here = format!("d{depth}");
                let at = held.coordinate;
                if cut.insert(at) {
                    cell[at] = String::from("0");
                    if let Some(first) = held.range.0.int_literal().filter(|_| held.by == 1) {
                        cell[at] = first.to_string();
                    } else if held.by == 1 {
                        cell[at] = String::from("0");
                    }
                }
                cell[at].push_str(&format!(" + {} * {here}", held.by));
            }
            // A coordinate that starts at another reads it: taken in once the others stand.
            let mut given: HashMap<Name, Expression> = HashMap::new();
            for _ in 0..=cell.len() {
                for (at, held) in cell.iter().enumerate() {
                    let read = sum(held).substitute(&given);
                    given.insert(Name::new(&format!("c{at}")), sum(&read.text()));
                }
            }
            let placed = |bound: &Expression| sum(&bound.substitute(&given).text());
            let ranged = (loops.iter().enumerate())
                .map(|(depth, held)| {
                    let (start, end) = (placed(&held.range.0), placed(&held.range.1));
                    let (range, _) = from_nought(&start, &end, &format!("d{depth}"));
                    let axis = place(&held.axis).unwrap_or(usize::MAX);
                    (axis, range, held.coordinate)
                })
                .collect();
            let cell = (0..nest.ranges.len())
                .map(|at| given[&Name::new(&format!("c{at}"))].clone())
                .collect();
            let loads = (nest.loads.iter())
                .map(|(buffer, index)| (*buffer, index.iter().map(&placed).collect()))
                .collect();
            Item {
                buffer: nest.buffer,
                loops: ranged,
                cell,
                loads,
            }
        })
        .collect()
}

/// The nests of one level that take one loop at a depth, or one that takes none there: the level and the loop's
/// range, and the nests. The axes say in which order a nest takes its loops; the same range at one depth is the
/// same loop, tied by an index or not.
type Group<'a> = ((usize, Option<&'a String>), Vec<&'a Item>);

/// The trees of `items` under `depth` shared loops.
fn shared(items: Vec<&Item>, depth: usize) -> Vec<Tree> {
    // Whether `reader` may share the loop at this depth with `writer`, whose cells it loads: every such load reads
    // the cell of the same trip, or of an earlier one.
    let allows = |reader: &Item, writer: &Item| {
        let Some((_, _, coordinate)) = writer.loops.get(depth) else {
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
                let loads = (reader.loads.iter()).any(|(buffer, _)| *buffer == writer.buffer);
                if at != from && loads && level[from] <= items.len() {
                    let least = level[from] + usize::from(!allows(reader, writer));
                    level[at] = level[at].max(least.min(items.len()));
                }
            }
        }
    }
    let mut groups: Vec<Group> = Vec::new();
    for (at, held) in items.iter().enumerate() {
        let key = (level[at], held.loops.get(depth).map(|(_, range, _)| range));
        match groups.iter_mut().find(|(known, _)| *known == key) {
            Some((_, group)) if key.1.is_some() => group.push(held),
            _ => groups.push((key, vec![held])),
        }
    }
    (groups.into_iter())
        .map(|((_, taken), group)| match taken {
            Some(range) => Tree::Loop(range.clone(), shared(group, depth + 1)),
            None => Tree::Store(group[0].buffer.to_string()),
        })
        .collect()
}

/// The loops the stores of `body` share, read off what it stores, as text: a line a loop, by its range, and a line a
/// store, by its buffer, under the loops it stands in. A store that is not read is a line of its own.
pub fn loops_of_stores(body: &Body) -> Result<String> {
    let stores = nests_of_stores(body, true)?;
    let written = loops_in_their_digits(&written_out(body)?)?;
    let buffers = canonicalize_identity(&written, false, None)?.arguments;
    let roles: HashMap<Name, usize> = (buffers.iter().enumerate())
        .map(|(role, name)| (*name, role))
        .collect();
    let items = items(&stores.nests, &roles);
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
    fn stores_that_walk_one_buffer_in_two_orders_share_its_loops() {
        // The index of the load ties the second coordinate of `P` to the first of `O`: one axis, taken in one order.
        let turned = "for i in 0..4:\n  for j in 0..8:\n    x = load A[i, j]\n    y = exp(x)\n    O[i, j] = y\nfor j in 0..8:\n  for i in 0..4:\n    x = load A[i, j]\n    y = tanh(x)\n    P[j, i] = y\n";
        assert_eq!(read(turned), "for 0..4:\n  for 0..8:\n    O\n    P");
    }

    #[test]
    fn a_loop_two_stores_can_share_stands_outside_one_that_only_one_takes() {
        // Nothing ties the loops of 8: they are one axis by their range, and it stands outside the loop of 3.
        let wide = "for i in 0..4:\n  for h in 0..3:\n    for j in 0..8:\n      x = load A[i, h, j]\n      O[i, h, j] = x\nfor i in 0..4:\n  for j in 0..8:\n    y = load B[i, j]\n    P[i, j] = y\n";
        assert_eq!(
            read(wide),
            "for 0..4:\n  for 0..8:\n    P\n    for 0..3:\n      O"
        );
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
