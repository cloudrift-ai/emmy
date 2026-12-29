//! The cover of several parts: the one nest whose trips would hold them all, read off the parts with no search.
//!
//! A part is a row of whole-number sums of its own loops, one for each thing it reads or writes: a point for each
//! trip. The cover is a corner, directions and a range along each. It says nothing of whether the parts fill it: the
//! caller counts ([`super::parts`]). Parts that do not overlap and have as many points between them as the cover has
//! trips are the cover, whatever way they lie to each other.
//!
//! The directions are the steps the parts' own loops take, each as fine as the parts of one line of them stand
//! apart, and the steps between the lines, found on the lines themselves ([`box_of`]). The ranges are the least and
//! the greatest the parts reach.

use std::collections::{BTreeMap, BTreeSet};

use crate::Name;
use crate::expr::{Affine, Expression, SimplifyCtx};
use crate::solver::digits::in_their_digits;

/// A ratio of two whole numbers, in lowest terms, the divisor above nought.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Ratio(i128, i128);

impl Ratio {
    fn of(value: i128) -> Ratio {
        Ratio(value, 1)
    }

    fn new(over: i128, under: i128) -> Ratio {
        let by = common(over, under).max(1) * under.signum();
        Ratio(over / by, under / by)
    }

    fn times(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.0, self.1 * other.1)
    }

    fn less(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.1 - other.0 * self.1, self.1 * other.1)
    }

    fn over(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.1, self.1 * other.0)
    }

    fn is_zero(self) -> bool {
        self.0 == 0
    }
}

/// The greatest common divisor.
fn common(a: i128, b: i128) -> i128 {
    match b {
        0 => a.abs(),
        _ => common(b, a % b),
    }
}

/// The name of the loop of a cover at a place.
pub(super) fn kept_name(place: usize) -> Name {
    Name::new(&format!("_k{place}"))
}

/// What a trip reads and writes, entry by entry.
type Point = Vec<i128>;

/// One part: the point of its first trip, and for each of its loops of two trips or more the step it takes and how
/// many trips it has, the step walked from the end that puts it above nought.
struct Part {
    corner: Point,
    sides: Vec<(Point, i128)>,
}

/// The part that passes `row` under `ctx`, its coordinates in their digits. `None` where an entry is no whole-number
/// sum of them, or a range follows another coordinate.
fn part(row: &[Expression], ctx: &SimplifyCtx) -> Option<Part> {
    let read = in_their_digits(row, ctx, false);
    let ranged = |name: Name| read.ctx.ranges.contains_key(&name);
    let sums: Vec<Affine> = (read.held.iter())
        .map(|held| Affine::of(held, &ranged))
        .collect::<Option<_>>()?;
    let names: BTreeSet<Name> = sums
        .iter()
        .flat_map(|sum| sum.terms.keys().copied())
        .collect();
    let mut corner: Point = sums.iter().map(|sum| i128::from(sum.constant)).collect();
    let mut sides = Vec::new();
    for name in names {
        // A range that follows another coordinate is no side of a box.
        let follows = |bound: &Expression| !bound.free_vars().is_empty();
        if read.ctx.bounds.get(&name).is_some_and(follows) {
            return None;
        }
        let range = read.ctx.ranges.get(&name)?;
        let extent = range.hi.checked_sub(range.lo)?.checked_add(1)?;
        if extent < 1 {
            return None;
        }
        let by = |sum: &Affine| i128::from(sum.terms.get(&name).copied().unwrap_or(0));
        let mut step: Point = sums.iter().map(by).collect();
        let back = step.iter().find(|by| **by != 0).is_some_and(|by| *by < 0);
        // The corner is where the loop starts, and where it ends for a step that walks back.
        let first = if back { range.hi } else { range.lo };
        for (at, by) in corner.iter_mut().zip(&step) {
            *at = at.checked_add(first.checked_mul(*by)?)?;
        }
        if back {
            step.iter_mut().for_each(|by| *by = -*by);
        }
        if extent > 1 {
            sides.push((step, extent));
        }
    }
    Some(Part { corner, sides })
}

/// `step` as a sum of `directions`, each taken some ratio of times, and what is left of it: nought at the entries the
/// directions are solved at, which are the same for every step. `None` where the directions are not independent.
fn along(directions: &[Point], step: &[i128]) -> Option<(Vec<Ratio>, Vec<Ratio>)> {
    let (width, count) = (step.len(), directions.len());
    let mut rows: Vec<Vec<Ratio>> = (0..width)
        .map(|entry| {
            let held = directions
                .iter()
                .map(|direction| Ratio::of(direction[entry]));
            held.chain([Ratio::of(step[entry])]).collect()
        })
        .collect();
    let mut solved: Vec<usize> = Vec::with_capacity(count);
    for column in 0..count {
        let open = |row: &usize| !solved.contains(row) && !rows[*row][column].is_zero();
        let pivot = (0..width).find(open)?;
        let by = rows[pivot][column];
        for held in rows[pivot].iter_mut() {
            *held = held.over(by);
        }
        for row in (0..width).filter(|row| *row != pivot) {
            let times = rows[row][column];
            if times.is_zero() {
                continue;
            }
            let from = rows[pivot].clone();
            for (held, taken) in rows[row].iter_mut().zip(from) {
                *held = held.less(taken.times(times));
            }
        }
        solved.push(pivot);
    }
    let times = solved.iter().map(|row| rows[*row][count]).collect();
    let left = (0..width).map(|row| match solved.contains(&row) {
        true => Ratio::of(0),
        false => rows[row][count],
    });
    Some((times, left.collect()))
}

/// The box `points` are, where they are one: its corner, the least of them, and its edges with how many points lie
/// along each. The least point off the box made so far gives the next edge, so nothing is searched: the points of a
/// box in its canonical spelling stand in that order.
fn box_of(points: &BTreeSet<Point>) -> Option<(Point, Vec<(Point, i128)>)> {
    let corner = points.first()?.clone();
    let mut edges: Vec<(Point, i128)> = Vec::new();
    loop {
        let mut made: BTreeSet<Point> = [corner.clone()].into();
        for (edge, extent) in &edges {
            let moved = |point: &Point, by: i128| -> Point {
                point
                    .iter()
                    .zip(edge)
                    .map(|(at, step)| at + by * step)
                    .collect()
            };
            made = (made.iter())
                .flat_map(|point| (0..*extent).map(move |by| moved(point, by)))
                .collect();
        }
        if !made.is_subset(points) {
            return None;
        }
        let Some(next) = points.iter().find(|point| !made.contains(*point)) else {
            return Some((corner, edges));
        };
        let edge: Point = next
            .iter()
            .zip(&corner)
            .map(|(at, from)| at - from)
            .collect();
        let reached = |by: i128| -> Point {
            corner
                .iter()
                .zip(&edge)
                .map(|(from, step)| from + by * step)
                .collect()
        };
        let extent = (2..).find(|by| !points.contains(&reached(*by)))?;
        edges.push((edge, extent));
    }
}

/// A cover: how many trips each of its loops takes, and what each entry of a row is of those loops, which are named
/// by their place ([`kept_name`]).
pub(super) struct Cover {
    pub extents: Vec<i64>,
    pub entries: Vec<Affine>,
}

/// The cover of the parts `table`, each the row it passes and the ranges it stands under. `None` where it is not
/// told: an entry is no whole-number sum, a range follows another coordinate, the steps of the parts are not
/// independent, or the lines the parts stand on are no box.
pub(super) fn cover(table: &[(Vec<Expression>, &SimplifyCtx)]) -> Option<Cover> {
    let parts: Vec<Part> = (table.iter())
        .map(|(row, ctx)| part(row, ctx))
        .collect::<Option<_>>()?;
    let width = parts.first()?.corner.len();
    let directions: BTreeSet<Point> = (parts.iter())
        .flat_map(|part| part.sides.iter().map(|(step, _)| step.clone()))
        .collect();
    let directions: Vec<Point> = directions.into_iter().collect();
    let reference = &parts[0].corner;
    // Parts whose corners differ by steps along the directions stand on one line of them: what is left of the step
    // from the first corner says which line, and how far along it the part starts.
    let mut lines: BTreeMap<Vec<Ratio>, Vec<(usize, Vec<Ratio>)>> = BTreeMap::new();
    for (at, part) in parts.iter().enumerate() {
        let step: Point = part
            .corner
            .iter()
            .zip(reference)
            .map(|(at, from)| at - from)
            .collect();
        let (times, left) = along(&directions, &step)?;
        lines.entry(left).or_default().push((at, times));
    }
    // Along each direction the parts of one line stand apart by whole steps, or by a part of one: the direction is
    // then as fine as that part.
    let mut finer = vec![1i128; directions.len()];
    for held in lines.values() {
        let (_, first) = &held[0];
        for (_, times) in held {
            for (at, (own, from)) in times.iter().zip(first).enumerate() {
                let apart = own.less(*from);
                finer[at] = finer[at] / common(finer[at], apart.1) * apart.1;
            }
        }
    }
    let mut steps = Vec::with_capacity(directions.len());
    for (direction, by) in directions.iter().zip(&finer) {
        if direction.iter().any(|entry| entry % by != 0) {
            return None;
        }
        steps.push(direction.iter().map(|entry| entry / by).collect::<Point>());
    }
    // Each line, from the part that starts first along every direction: where the line starts, and how far its
    // parts reach.
    let mut starts: BTreeSet<Point> = BTreeSet::new();
    let mut reach = vec![1i128; directions.len()];
    for held in lines.values() {
        let (first, from) = &held[0];
        let mut placed: Vec<(usize, Vec<i128>)> = Vec::with_capacity(held.len());
        for (at, times) in held {
            let mut moved = Vec::with_capacity(directions.len());
            for ((own, from), by) in times.iter().zip(from).zip(&finer) {
                let apart = own.less(*from);
                moved.push(apart.0.checked_mul(by / apart.1)?);
            }
            placed.push((*at, moved));
        }
        let mut start = parts[*first].corner.clone();
        for (at, step) in steps.iter().enumerate() {
            let least = placed.iter().map(|(_, moved)| moved[at]).min()?;
            let trips = |part: &Part| {
                let own = part.sides.iter().find(|(own, _)| *own == directions[at]);
                own.map_or(1, |(_, extent)| *extent)
            };
            let most = (placed.iter())
                .map(|(part, moved)| moved[at] + finer[at] * (trips(&parts[*part]) - 1))
                .max()?;
            reach[at] = reach[at].max(most - least + 1);
            for (entry, by) in start.iter_mut().zip(step) {
                *entry += least * by;
            }
        }
        starts.insert(start);
    }
    let (corner, edges) = box_of(&starts)?;
    let sides = steps.into_iter().zip(reach).chain(edges);
    let sides: Vec<(Point, i128)> = sides.collect();
    let small = |value: i128| i64::try_from(value).ok();
    let entries = (0..width).map(|entry| {
        let terms = sides
            .iter()
            .enumerate()
            .map(|(place, (step, _))| Some((kept_name(place), small(step[entry])?)));
        let terms: BTreeMap<Name, i64> = terms.collect::<Option<_>>()?;
        Some(Affine {
            terms: terms.into_iter().filter(|(_, by)| *by != 0).collect(),
            constant: small(corner[entry])?,
        })
    });
    Some(Cover {
        entries: entries.collect::<Option<_>>()?,
        extents: (sides.iter())
            .map(|(_, extent)| small(*extent))
            .collect::<Option<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Interval, parse};

    /// A part as its entries and the ranges of its loops.
    type Given<'a> = (&'a [&'a str], &'a [(&'a str, i128)]);
    /// Parts with the extents and the entries of their cover.
    type Row<'a> = (&'a [Given<'a>], &'a [i64], &'a [&'a str]);

    /// The cover of parts each given as its entries and the ranges of its loops: its extents and its entries.
    fn covered(parts: &[Given]) -> Option<(Vec<i64>, Vec<String>)> {
        let under: Vec<SimplifyCtx> = (parts.iter())
            .map(|(_, ranges)| {
                ranges
                    .iter()
                    .fold(SimplifyCtx::empty(), |ctx, (name, extent)| {
                        ctx.extend(name, Interval::new(0, extent - 1), None)
                    })
            })
            .collect();
        let table: Vec<(Vec<Expression>, &SimplifyCtx)> = (parts.iter().zip(&under))
            .map(|((row, _), ctx)| (row.iter().map(|e| parse(e).unwrap()).collect(), ctx))
            .collect();
        let found = cover(&table)?;
        Some((
            found.extents,
            (found.entries.iter())
                .map(|entry| entry.expression().text())
                .collect(),
        ))
    }

    #[test]
    fn the_cover_is_read_off_the_parts() {
        let rows: &[Row] = &[
            // End to end, the same loop twice.
            (
                &[
                    (&["i", "i"], &[("i", 4)]),
                    (&["i + 4", "i + 4"], &[("i", 4)]),
                ],
                &[8],
                &["_k0", "_k0"],
            ),
            // End to end in three parts of other lengths, the last a trip written out.
            (
                &[
                    (&["i"], &[("i", 2)]),
                    (&["i + 2"], &[("i", 5)]),
                    (&["7"], &[]),
                ],
                &[8],
                &["_k0"],
            ),
            // Interleaved: the step is half the loop's.
            (
                &[(&["2 * i"], &[("i", 3)]), (&["2 * i + 1"], &[("i", 3)])],
                &[6],
                &["_k0"],
            ),
            // Another cell and the same thing read: the row, and which part.
            (
                &[(&["i", "i"], &[("i", 4)]), (&["i + 4", "i"], &[("i", 4)])],
                &[4, 2],
                &["_k0 + 4 * _k1", "_k0"],
            ),
            // Every trip written out.
            (
                &[(&["0"], &[]), (&["1"], &[]), (&["2"], &[])],
                &[3],
                &["_k0"],
            ),
            // Each row starts one further on: one nest in a direction that is no loop of either part.
            (
                &[(&["a", "0"], &[("a", 4)]), (&["a + 1", "1"], &[("a", 4)])],
                &[4, 2],
                &["_k0 + _k1", "_k1"],
            ),
            // The same nest from unequal parts: two in the first row and one in the second.
            (
                &[
                    (&["a", "0"], &[("a", 2)]),
                    (&["a + 2", "0"], &[("a", 2)]),
                    (&["a + 1", "1"], &[("a", 4)]),
                ],
                &[4, 2],
                &["_k0 + _k1", "_k1"],
            ),
            // And from rows of two, where a step between two corners lies along the loop.
            (
                &[
                    (&["a", "0"], &[("a", 2)]),
                    (&["a + 2", "0"], &[("a", 2)]),
                    (&["a + 1", "1"], &[("a", 2)]),
                    (&["a + 3", "1"], &[("a", 2)]),
                ],
                &[4, 2],
                &["_k0 + _k1", "_k1"],
            ),
            // Parts that leave gaps: the cover holds each of them whole, so it has more trips than they have
            // cells, and the count refuses it. Three trips for their three cells would be `0, 2, 4`.
            (&[(&["2 * i"], &[("i", 2)]), (&["5"], &[])], &[6], &["_k0"]),
            // A loop walked backwards beside the same loop forwards.
            (
                &[(&["3 - i"], &[("i", 4)]), (&["i + 4"], &[("i", 4)])],
                &[8],
                &["_k0"],
            ),
        ];
        for (parts, extents, entries) in rows {
            let (found, held) = covered(parts).unwrap_or_else(|| panic!("{parts:?}"));
            let entries: Vec<String> = entries.iter().map(|held| held.to_string()).collect();
            assert_eq!((&found[..], held), (*extents, entries), "{parts:?}");
        }
        // Three lines that are no box, and an entry that is no sum.
        assert!(covered(&[(&["0"], &[]), (&["1"], &[]), (&["3"], &[])]).is_none());
        assert!(covered(&[(&["i < 2 ? i : 0"], &[("i", 4)])]).is_none());
    }
}
