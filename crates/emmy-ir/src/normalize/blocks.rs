//! A loop over the blocks of a longer one, shared with it.
//!
//! One store may take a row block by block and another value by value: a scale of each block of 16 values, and the code
//! of each value, which divides by the scale of its block and so reads `x / 16`. The two loops are not as long, so side
//! by side they stay two, and every value computes the scale of its block again. The longer loop is a loop over the
//! blocks around one over the places in a block, and the outer of these may be the loop of the other store.
//!
//! A loop is read so only to be shared, as a loop is brought outside another, and only by a number that something in
//! it divides its trip by. The two nests walk one buffer at one coordinate: at the whole of it in the one and at its
//! block and its place in the other, or both at the block. That one loop is as long as a part of another says nothing.
//! Both loops are of stores. The loops of a fold are one axis to a schedule, so a loop over the blocks of a fold shares
//! nothing.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::behind::names_as_value;
use super::levels::{Reading, Scope, Unit};
use super::simplify::simplify_body;
use super::with_bodies;
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::expr::{Digits, Expression, Interval, QuasiAffine, SimplifyCtx, Term};
use crate::solver::digits::divisors_in;
use crate::statement::*;

/// The numbers `body` divides `name` by.
pub(crate) fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx) -> BTreeSet<i64> {
    let mut out = BTreeSet::new();
    let stmts = body.iter_stmts();
    let within = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Loop(l) => Some(&l.axis),
        _ => None,
    });
    let ctx = ranged(within, ctx);
    for stmt in &stmts {
        for read in stmt.own_expressions() {
            divisors_in(&read, name, &ctx, &mut out);
        }
    }
    out
}

/// `ctx` with the range of each of `axes` that has a number of trips.
pub(crate) fn ranged<'a>(
    axes: impl IntoIterator<Item = &'a Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> SimplifyCtx {
    axes.into_iter()
        .fold(ctx.clone(), |ctx, axis| match axis.extent.as_static() {
            Some(extent) => ctx.extend(&axis.name, Interval::new(0, i128::from(extent) - 1), None),
            None => ctx,
        })
}

/// The trips of a loop that takes every one of its axis, where a number says how many.
fn every_trip(l: &Loop) -> Option<i64> {
    l.axis.extent.as_static().filter(|_| l.range.is_none())
}

/// Whether a sum put in the place of the trip of `l` reaches everything that reads it.
fn reads_a_sum(l: &Loop) -> bool {
    let name = l.axis.name;
    l.body.iter_stmts().iter().all(|stmt| {
        let mut axes = stmt.bound_axes().into_iter();
        !names_as_value(stmt, name)
            && !axes.any(|axis| axis.extent.expression.free_vars().contains(&name))
    })
}

/// Each entry of each index `nest` loads or stores at, as the buffer, the place of the entry and its sum, where it is
/// one.
fn coordinates(nest: &Arc<Statement>) -> Vec<(Name, usize, QuasiAffine)> {
    let sums = |(buffer, index): (Name, &[Expression])| {
        let entries = index.iter().enumerate();
        let sums = entries
            .filter_map(|(place, entry)| Some((buffer, place, QuasiAffine::as_written(entry)?)));
        sums.collect::<Vec<_>>()
    };
    let stmts = Body::new(vec![nest.clone()]).iter_stmts();
    let found = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Load(load) => Some(sums((load.input, &load.index))),
        Statement::Write(write) => Some(sums((write.output, &write.index))),
        _ => None,
    });
    found.flatten().collect()
}

/// Whether `values` and `blocks` walk one buffer at one coordinate: `values` at what its loop `value` counts, times a
/// number, and `blocks` at that coordinate's block of `by`, its loop `block`, and the place in it; or both at the block
/// alone, which `values` divides out.
fn one_coordinate(
    (values, value): (&Arc<Statement>, Name),
    (blocks, block): (&Arc<Statement>, Name),
    by: i64,
) -> bool {
    let nested = Body::new(vec![blocks.clone()]).iter_stmts();
    let loops: HashMap<Name, i64> = (nested.iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Loop(l) => Some((l.axis.name, every_trip(l)?)),
            _ => None,
        })
        .collect();
    // How far a block is from the next in `sum`, and whether it reads the places in one.
    let walked = |sum: &QuasiAffine| {
        let [(term, times)] = sum.terms.iter().collect::<Vec<_>>()[..] else {
            return None;
        };
        let (size, places) = match term {
            Term::Name(name) if *name == value => (times.checked_mul(by)?, true),
            Term::Quotient(of, held) if *held == by && of.is_name(value) => (*times, false),
            _ => return None,
        };
        (size > 0).then_some((size, places))
    };
    let in_blocks = coordinates(blocks);
    coordinates(values).iter().any(|(buffer, place, sum)| {
        let Some((size, places)) = walked(sum) else {
            return false;
        };
        in_blocks.iter().any(|(other, at, sum)| {
            // The place in the block: a sum of other loops that stays under the size of a block.
            let block = Term::Name(block);
            let rest = sum.terms.iter().filter(|(term, _)| **term != block);
            let last = rest.clone().try_fold(0i64, |last, (term, times)| {
                let Term::Name(name) = term else { return None };
                let trips = loops.get(name).filter(|_| *times > 0)?;
                last.checked_add(times.checked_mul(trips - 1)?)
            });
            (other, at) == (buffer, place)
                && sum.terms.get(&block) == Some(&size)
                && (rest.count() > 0) == places
                && last.is_some_and(|last| last < size)
        })
    })
}

/// `nest` with its loop `l` as the loops of `digits`, the least of them innermost.
fn in_digits(nest: &Arc<Statement>, l: &Loop, digits: &Digits) -> Option<Arc<Statement>> {
    let at = HashMap::from([(l.axis.name, digits.sum().expression())]);
    let made = (digits.iter()).fold(l.body.substitute(&at), |body, digit| {
        let axis = Axis::new(&digit.name, Dim::static_(digit.extent), None);
        Body::new(vec![Arc::new(Statement::Loop(Loop {
            axis,
            body,
            ..l.clone()
        }))])
    });
    let whole = Body::new(vec![nest.clone()]).map_stmts(&mut |stmt| match &**stmt {
        Statement::Loop(held) if held.axis.name == l.axis.name => made.stmts().first().cloned(),
        _ => Some(stmt.clone()),
    });
    simplify_body(&whole).ok()?.stmts().first().cloned()
}

/// `body` with a loop of one store read as the loop over its blocks around the loop over the places in one, and the
/// first of these shared with the loop of another store: in this scope, or in the first inside it that has such two.
/// `None` where there are none.
pub(super) fn blocks_shared(body: &Body, reading: &mut Reading) -> Option<Body> {
    let nests = |stmt: &&Arc<Statement>| !stmt.nested().is_empty();
    if body.stmts().iter().filter(nests).count() > 1
        && let Some(stmts) = shared_in(&Scope::of(body.stmts()), reading)
    {
        return Some(Body::new(stmts));
    }
    (body.stmts().iter().enumerate()).find_map(|(at, stmt)| {
        let mut inner = stmt.nested();
        let (held, next) = (inner.iter().enumerate())
            .find_map(|(held, scope)| Some((held, blocks_shared(scope, reading)?)))?;
        inner[held] = next;
        let mut stmts = body.stmts().to_vec();
        stmts[at] = with_bodies(stmt, inner);
        Some(Body::new(stmts))
    })
}

/// [`blocks_shared`] in one scope.
fn shared_in(scope: &Scope, reading: &mut Reading) -> Option<Vec<Arc<Statement>>> {
    // The loops of the nests that only store: the unit, the depth and the trips of each.
    let of_a_store = |(at, unit): (usize, &Unit)| {
        let own = unit.chain.iter().enumerate();
        let own = own.filter_map(|(depth, link)| Some((at, depth, every_trip(&link.l)?)));
        own.filter(|_| unit.gives.is_empty()).collect::<Vec<_>>()
    };
    let loops: Vec<(usize, usize, i64)> = (scope.units.iter().enumerate())
        .flat_map(of_a_store)
        .collect();
    for (at, depth, trips) in &loops {
        let shorter = |(other, _, blocks): &&(usize, usize, i64)| {
            other != at && *blocks > 1 && blocks < trips && trips % blocks == 0
        };
        let shorter: Vec<_> = loops.iter().filter(shorter).collect();
        let (nest, l) = (&scope.units[*at].stmt, &scope.units[*at].chain[*depth].l);
        if shorter.is_empty() || !reads_a_sum(l) {
            continue;
        }
        // The shortest block first: the loop over them may be read by blocks of its own again.
        let ctx = ranged([&l.axis], &SimplifyCtx::empty());
        for by in divisors(&l.body, l.axis.name, &ctx) {
            let of_blocks: Vec<_> = (shorter.iter())
                .filter(|(_, _, blocks)| blocks.checked_mul(by) == Some(*trips))
                .filter(|(other, held, _)| {
                    let blocks = &scope.units[*other];
                    let block = blocks.chain[*held].l.axis.name;
                    one_coordinate((nest, l.axis.name), (&blocks.stmt, block), by)
                })
                .collect();
            if of_blocks.is_empty() {
                continue;
            }
            let digits = [trips / by, by].map(|extent| (reading.fresh(l.axis.name), extent));
            let nest = in_digits(nest, l, &Digits::spelled(digits)?)?;
            let mut stmts: Vec<Arc<Statement>> =
                scope.units.iter().map(|unit| unit.stmt.clone()).collect();
            stmts[*at] = nest.clone();
            let read = Scope::of(&stmts);
            for (other, held, _) in of_blocks {
                if let Some(groups) = read.pair_shared([(*at, *depth), (*other, *held)]) {
                    reading.tie(&Body::new(vec![nest]));
                    return read.with_groups(&groups, reading);
                }
            }
        }
    }
    None
}
