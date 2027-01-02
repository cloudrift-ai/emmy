//! The exact box of a small set of cells, found by trying every one: a judge for tests.
//!
//! The cells of a computation are what its places read: one point for each value the coordinates of a place take,
//! with an entry for each argument. They are an exact box where they are one corner and, along each of some edges, a
//! whole number of steps: the edges independent, every such sum a cell, and no cell twice. A set of cells is an exact
//! box by one set of edges at most, which the search confirms of every set it is given.

use std::collections::{BTreeSet, HashMap};

use crate::Name;
use crate::elementwise::Operation;
use crate::expr::{Expression, Num, SimplifyCtx};

pub(super) type Point = Vec<i128>;
/// An edge of a box, and how many cells stand along it.
pub(super) type Edge = (Point, usize);

/// `read` with each least and each greatest in it, which the host does not evaluate, a name that `at` holds the
/// value of; `None` where one comes to no whole number.
fn without_bounds(read: &Expression, at: &mut HashMap<Name, Num>) -> Option<Expression> {
    if let Some((by @ (Operation::Minimum | Operation::Maximum), [one, other])) = read.operation() {
        let mut held = |side: &Expression| match without_bounds(side, at)?.eval(at) {
            Ok(Num::Int(value)) => Some(value),
            _ => None,
        };
        let (one, other) = (held(one)?, held(other)?);
        let name = Name::new(&format!("_bound{}", at.len()));
        let value = match by {
            Operation::Minimum => one.min(other),
            _ => one.max(other),
        };
        at.insert(name, Num::Int(value));
        return Some(Expression::var(&name));
    }
    let mut whole = true;
    let inner = read.map_children(&mut |child| {
        let held = without_bounds(child, at);
        whole &= held.is_some();
        held.unwrap_or_else(|| child.clone())
    });
    whole.then_some(inner)
}

/// What `read` comes to at the values `at` of what it reads; `None` where it comes to no whole number.
fn value(read: &Expression, at: &HashMap<Name, i128>) -> Option<i128> {
    let mut numbers: HashMap<Name, Num> = (at.iter())
        .map(|(name, value)| (*name, Num::Int(*value as i64)))
        .collect();
    let read = without_bounds(read, &mut numbers)?;
    if let Ok(Num::Int(value)) = read.eval(&numbers) {
        return Some(value as i128);
    }
    // What the host does not evaluate beside that, a number taken from nought, folds once the numbers are written.
    let written: HashMap<Name, Expression> = (numbers.iter())
        .filter_map(|(name, value)| Some((*name, Expression::int(value.int()?))))
        .collect();
    let folded = read.substitute(&written).simplify(&SimplifyCtx::empty());
    Some(folded.ok()?.as_literal()?.value.int()? as i128)
}

/// The most cells of one place the check goes through.
const MOST: usize = 1 << 14;

/// The values the coordinates `row` reads take under `ctx`, one map for each cell. `None` where one of them has no
/// range of its own, its values then following those of another, and where the cells are more than [`MOST`].
fn trips(row: &[Expression], ctx: &SimplifyCtx) -> Option<Vec<HashMap<Name, i128>>> {
    let read: BTreeSet<Name> = row.iter().flat_map(Expression::free_vars).collect();
    let mut held = vec![HashMap::new()];
    for name in read {
        // A bound that is a number says the range again; one that is of another coordinate makes the values of
        // this one follow that one's.
        if (ctx.bounds.get(&name)).is_some_and(|bound| bound.as_literal().is_none()) {
            return None;
        }
        let range = ctx.ranges.get(&name)?;
        let next = |at: &HashMap<Name, i128>| {
            let at = at.clone();
            (range.lo..=range.hi).map(move |value| {
                let mut at = at.clone();
                at.insert(name, value);
                at
            })
        };
        held = held.iter().flat_map(next).collect();
        if held.len() > MOST {
            return None;
        }
    }
    Some(held)
}

fn moved(cell: &Point, edge: &Point, steps: i128) -> Point {
    (cell.iter().zip(edge))
        .map(|(at, by)| at + steps * by)
        .collect()
}

/// Whether no edge of `edges` is a sum of multiples of the others.
fn independent(edges: &[Edge]) -> bool {
    let mut rows: Vec<Point> = edges.iter().map(|(edge, _)| edge.clone()).collect();
    let width = rows.first().map_or(0, Vec::len);
    let mut rank = 0;
    for column in 0..width {
        let Some(pivot) = (rank..rows.len()).find(|row| rows[*row][column] != 0) else {
            continue;
        };
        rows.swap(rank, pivot);
        for row in rank + 1..rows.len() {
            let (by, of) = (rows[rank][column], rows[row][column]);
            let led = rows[rank].clone();
            for (entry, led) in rows[row].iter_mut().zip(led) {
                *entry = *entry * by - led * of;
            }
        }
        rank += 1;
    }
    rank == rows.len()
}

/// Every set of edges `cells` are an exact box by, from the corner of them that is first by its last entry.
pub(super) fn boxes(cells: &BTreeSet<Point>) -> Vec<Vec<Edge>> {
    type Points<'a> = HashMap<i128, &'a Point>;
    // The edges of a box are taken off it in any order, so they are tried in one: each past the one before it.
    fn along(
        cells: &BTreeSet<i128>,
        points: &Points,
        past: i128,
        taken: &mut Vec<Edge>,
        found: &mut BTreeSet<Vec<Edge>>,
    ) {
        let corner = *cells.first().expect("a box holds a cell");
        if cells.len() == 1 {
            if independent(taken) {
                let mut edges = taken.clone();
                edges.sort();
                found.insert(edges);
            }
            return;
        }
        for cell in cells.iter().skip(1) {
            let edge = cell - corner;
            if edge <= past {
                continue;
            }
            let on = |cell: i128, by: usize| cells.contains(&(cell + by as i128 * edge));
            // As many steps from every cell no step leads to as from the corner, and every one a cell: no two of
            // them are one cell, so they are all the cells where they are as many.
            let steps = 1 + (1..).take_while(|by| on(corner, *by)).count();
            if !cells.len().is_multiple_of(steps) {
                continue;
            }
            let mut base: BTreeSet<i128> = BTreeSet::new();
            let whole = (cells.iter())
                .filter(|cell| !cells.contains(&(**cell - edge)))
                .all(|cell| base.insert(*cell) && (1..steps).all(|by| on(*cell, by)));
            if whole && cells.len() == steps * base.len() {
                taken.push((moved(points[cell], points[&corner], -1), steps));
                along(&base, points, edge, taken, found);
                taken.pop();
            }
        }
    }
    // Each cell as one number, a step along an edge then one sum: an entry counts for more than every one before it,
    // also a step outside the cells on either side.
    let width = cells.first().map_or(0, Vec::len);
    let least: Point = (0..width)
        .map(|at| cells.iter().map(|cell| cell[at]).min().unwrap_or(0))
        .collect();
    let mut counts = Vec::new();
    let mut unit = 1i128;
    for (at, least) in least.iter().enumerate() {
        let most = cells.iter().map(|cell| cell[at]).max().unwrap_or(0);
        counts.push(unit);
        unit *= 3 * (most - least + 1) + 1;
    }
    let number = |cell: &Point| -> i128 {
        (cell.iter().zip(&least).zip(&counts))
            .map(|((at, least), by)| (at - least) * by)
            .sum()
    };
    let points: Points = cells.iter().map(|cell| (number(cell), cell)).collect();
    let numbers: BTreeSet<i128> = points.keys().copied().collect();
    let mut found = BTreeSet::new();
    along(&numbers, &points, 0, &mut Vec::new(), &mut found);
    found.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Interval, parse};

    /// The boxes the cells `row` reads are, `i` and `j` each below four.
    fn boxes_of(row: &str) -> Vec<Vec<Edge>> {
        let mut ctx = SimplifyCtx::empty();
        for name in ["i", "j"] {
            ctx.ranges.insert(Name::from(name), Interval::new(0, 3));
        }
        let row = [parse(row).unwrap()];
        let cells = trips(&row, &ctx).unwrap();
        let cells = cells.iter().map(|at| vec![value(&row[0], at).unwrap()]);
        boxes(&cells.collect())
    }

    #[test]
    fn a_box_is_told_and_a_set_with_a_hole_is_not() {
        assert_eq!(boxes_of("4 * i + j"), [[(vec![1], 16)]]);
        assert_eq!(boxes_of("minimum(i, 2) + 5"), [[(vec![1], 3)]]);
        assert!(boxes_of("i * i").is_empty());
    }
}
