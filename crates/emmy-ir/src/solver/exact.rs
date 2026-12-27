//! The exact box of a small set of cells, found by trying every one, and the solver's answer held to it.
//!
//! The cells of a computation are what its places read: one point for each value the coordinates of a place take,
//! with an entry for each argument. They are an exact box where they are one corner and, along each of some edges, a
//! whole number of steps: the edges independent, every such sum a cell, and no cell twice. A set of cells is an exact
//! box by one set of edges at most, which the search confirms of every set it is given.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::Solved;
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

/// Why an answer does not hold to the cells of its table.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Fault {
    /// The answer is wrong: a place passes what lies outside the box, or reads another cell than the table says, or
    /// the search found two sets of edges, which no set of cells has.
    Wrong(String),
    /// The answer holds, and its box is not the exact box the cells are.
    Missed(String),
}

/// What [`held`] read of one table: how many cells its places read, the cells of the solver's box, and the edges the
/// cells are an exact box by, where they are one.
#[derive(Debug)]
pub(super) struct Held {
    pub cells: usize,
    pub solved: u128,
    pub exact: Option<Vec<Edge>>,
}

/// `found`, the solver's answer to `table` under `given`, held to the cells the places read, each found by going
/// through every value of every coordinate.
///
/// At every cell, what a place passes lies inside the box, and each argument computed from it is what the place
/// reads. Where the cells are an exact box, the solver's box has as many cells; and where every argument is then a
/// sum of whole multiples of the parameters, the parameters are the edges of that box. `Err` says which of these does
/// not hold; `None` where the cells are not listed: a coordinate with no range of its own, or an argument that
/// comes to no whole number.
pub(super) fn held(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    found: &Solved,
) -> Result<Option<Held>, Fault> {
    let named = |at: usize| Name::new(&format!("_k{at}"));
    let stands = |passed: &Point| -> Option<Point> {
        let at: HashMap<Name, i128> = (passed.iter().enumerate())
            .map(|(at, value)| (named(at), *value))
            .collect();
        found.stands.iter().map(|held| value(held, &at)).collect()
    };
    let mut cells: BTreeSet<Point> = BTreeSet::new();
    let mut passes: Vec<(Point, Point)> = Vec::new();
    for (place, (row, ctx)) in table.iter().zip(given).enumerate() {
        let Some(trips) = trips(row, ctx) else {
            return Ok(None);
        };
        for at in &trips {
            let read: Option<Point> = row.iter().map(|held| value(held, at)).collect();
            let passed: Option<Point> = (found.passed[place].iter())
                .map(|held| value(held, at))
                .collect();
            let (Some(read), Some(passed)) = (read, passed) else {
                return Ok(None);
            };
            let inside = |(value, side): (&i128, &u128)| *value >= 0 && (*value as u128) < *side;
            if !passed.iter().zip(&found.sides).all(inside) {
                return Err(Fault::Wrong(format!(
                    "place {place} passes {passed:?}, outside the box {:?}",
                    found.sides
                )));
            }
            let Some(stood) = stands(&passed) else {
                return Ok(None);
            };
            if stood != read {
                return Err(Fault::Wrong(format!(
                    "place {place} reads {read:?}, and the parameters {passed:?} give {stood:?}"
                )));
            }
            cells.insert(read.clone());
            passes.push((passed, read));
        }
    }
    let solved: u128 = found.sides.iter().product();
    let mut exact = boxes(&cells);
    if exact.len() > 1 {
        return Err(Fault::Wrong(format!(
            "the cells are an exact box by more than one set of edges: {exact:?}"
        )));
    }
    let exact = exact.pop();
    if let Some(edges) = &exact {
        if solved != cells.len() as u128 {
            return Err(Fault::Missed(format!(
                "a box of {solved} cells, sides {:?}, where the {} cells read are an exact box along {edges:?}",
                found.sides,
                cells.len()
            )));
        }
        // What each parameter adds to the arguments, were they sums of whole multiples of the parameters.
        let Some(corner) = stands(&vec![0; found.sides.len()]) else {
            return Ok(None);
        };
        let mut adds: Vec<Point> = Vec::new();
        for at in 0..found.sides.len() {
            let mut one = vec![0; found.sides.len()];
            one[at] = i128::from(found.sides[at] > 1);
            let Some(stood) = stands(&one) else {
                return Ok(None);
            };
            adds.push(moved(&stood, &corner, -1));
        }
        let summed = |passed: &Point| {
            (passed.iter().zip(&adds))
                .fold(corner.clone(), |cell, (by, add)| moved(&cell, add, *by))
        };
        if passes.iter().all(|(passed, read)| summed(passed) == *read) {
            // An edge leads on from the corner: a parameter that leads back to it is the same edge.
            let mut own: Vec<Edge> = (adds.iter().zip(&found.sides))
                .filter(|(_, side)| **side > 1)
                .map(|(add, side)| {
                    let back = add.iter().rfind(|by| **by != 0).is_some_and(|by| *by < 0);
                    (
                        moved(&vec![0; add.len()], add, if back { -1 } else { 1 }),
                        *side as usize,
                    )
                })
                .collect();
            own.sort();
            if own != *edges {
                return Err(Fault::Missed(format!(
                    "parameters that add {own:?}, where the cells are an exact box along {edges:?}"
                )));
            }
        }
    }
    Ok(Some(Held {
        cells: cells.len(),
        solved,
        exact,
    }))
}

/// The tables noted, each by what the solver reads of it, with what holds of its answer.
pub(super) type Noted = BTreeMap<String, Result<Option<Held>, Fault>>;

thread_local! {
    /// The tables solved on this thread while they are noted ([`noting`]), each by what the solver reads of it, with
    /// what holds of its answer.
    static NOTED: RefCell<Option<Noted>> = const { RefCell::new(None) };
}

/// The answer `found` to `table`, held to its cells and kept under `key`, while the tables of this thread are noted.
pub(super) fn note(key: &str, table: &[Vec<Expression>], given: &[&SimplifyCtx], found: &Solved) {
    let asked =
        NOTED.with_borrow(|noted| noted.as_ref().is_some_and(|noted| !noted.contains_key(key)));
    if asked {
        let told = held(table, given, found);
        NOTED.with_borrow_mut(|noted| {
            noted
                .as_mut()
                .map(|noted| noted.insert(key.to_string(), told))
        });
    }
}

/// What `run` does, and every table the solver answered on this thread while it ran, each held to its cells.
pub(super) fn noting<R>(run: impl FnOnce() -> R) -> (R, Noted) {
    NOTED.set(Some(BTreeMap::new()));
    let ran = run();
    (ran, NOTED.take().unwrap_or_default())
}
