//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, and the
//! free loops of a nest take row-major output storage order.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::{assign, substituted, with_bodies};
use crate::body::{Body, free_ssa};
use crate::expr::{Expression, affine_form};
use crate::numbering::{Key, role, spelled_key};
use crate::statement::*;
use crate::{Name, Result};

// --- size-one axes ----------------------------------------------------------------------------------------

/// Inline every free loop of extent one, its axis a literal zero.
pub fn drop_size_one_free_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        if let Statement::Loop(l) = &**stmt
            && !l.is_reduce()
            && let Some(only) = l.one_trip()
        {
            return Some(
                l.body
                    .stmts()
                    .iter()
                    .map(|c| at_trip(c, &l.axis.name, &only))
                    .collect(),
            );
        }
        Some(vec![stmt.clone()])
    })
}

/// `stmt` of a loop over `axis` that takes one trip, at the trip `only`: what folds under it folds over its own axes
/// alone.
fn at_trip(stmt: &Arc<Statement>, axis: &Name, only: &Expression) -> Arc<Statement> {
    let stmt = match &**stmt {
        Statement::Accum(a) if a.axes.contains(axis) => {
            let axes = a.axes.iter().filter(|held| *held != axis).copied();
            Arc::new(Statement::Accum(Accum {
                axes: axes.collect(),
                ..a.clone()
            }))
        }
        _ => stmt.clone(),
    };
    let nested = stmt.nested().into_iter();
    let nested: Vec<Body> = nested
        .map(|body| body.map_each(&mut |inner| at_trip(inner, axis, only)))
        .collect();
    let stmt = if nested.is_empty() {
        stmt
    } else {
        with_bodies(&stmt, nested)
    };
    substituted(&stmt, axis, only.clone())
}

/// Whether `stmt` computes or stores values and does nothing else, the reductions inside it among them.
fn computes(stmt: &Statement) -> bool {
    match stmt {
        Statement::Loop(l) => l.body.stmts().iter().all(|inner| computes(inner)),
        Statement::Accum(_) | Statement::Call(_) | Statement::Recur(_) | Statement::Write(_) => {
            true
        }
        _ => stmt.is_pure(),
    }
}

/// Inline a canonical extent-one reduction as its single update, the reductions inside it as they are. The update folds
/// the seed a kernel starts the reduction from into its value, as the loop did (a base names the step's own running
/// value instead), and a read of the accumulator ahead of the update reads the step before, which the one step has none
/// of: the seed, bound by a `Let` the reads ahead are renamed to.
pub fn drop_size_one_reduce_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        if !l.is_reduce() {
            return Some(vec![stmt.clone()]);
        }
        let Some(only) = l.one_trip() else {
            return Some(vec![stmt.clone()]);
        };
        let accums: Vec<&Accum> = l
            .body
            .stmts()
            .iter()
            .filter_map(|m| match &**m {
                Statement::Accum(a) => Some(a),
                _ => None,
            })
            .collect();
        let names: HashSet<&Name> = accums.iter().map(|a| &a.name).collect();
        if names.len() != accums.len() || !l.body.stmts().iter().all(|m| computes(m)) {
            return Some(vec![stmt.clone()]);
        }
        let mut taken = calls::names(&l.body);
        let mut seeds: HashMap<Name, Name> = HashMap::new();
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for a in &accums {
            let read = l.body.stmts().iter().any(|m| {
                !matches!(&**m, Statement::Accum(x) if x.name == a.name)
                    && free_ssa(m).contains(&a.name)
            });
            if !(read || a.base.is_none()) {
                continue;
            }
            let Some(seed) = a.op.seed() else {
                return Some(vec![stmt.clone()]);
            };
            let mut index = 0;
            let bound = loop {
                let candidate = Name::new(&format!("{}__seed{index}", a.name));
                if taken.insert(candidate) {
                    break candidate;
                }
                index += 1;
            };
            seeds.insert(a.name, bound);
            out.push(Arc::new(Statement::Let(Let {
                name: bound,
                value: Expression::float(seed),
                dtype: a.dtype,
            })));
        }
        for member in l.body.stmts() {
            let member = at_trip(member, &l.axis.name, &only);
            let seed = match &*member {
                Statement::Accum(a) => seeds.remove(&a.name),
                _ => None,
            };
            let member = if seeds.is_empty() {
                member
            } else {
                Statement::rename_with(&member, &|name| seeds.get(&name).copied())
            };
            match &*member {
                // The one update folds the value it started from — its base as renamed (the step's own running value,
                // or the seed of a sibling accumulator updated later in the step) or its own bound seed. A seed that IS
                // the op's neutral element (a sum's zero, a product's one) folds away here, whatever the operands'
                // types: the one update is its value, at the accumulator's dtype. A clamped stand-in (a maximum's
                // `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral
                // element.
                Statement::Accum(a) => {
                    let Some(op) = a.op.known() else {
                        return Some(vec![stmt.clone()]);
                    };
                    let combined = match (&a.base, seed) {
                        (Some(base), _) => {
                            Expression::apply(op, vec![Expression::var(base), a.value.clone()])
                        }
                        (None, Some(_))
                            if op.info().neutral.is_some_and(|n| Some(n) == op.seed()) =>
                        {
                            a.value.clone()
                        }
                        (None, Some(seed)) => {
                            Expression::apply(op, vec![Expression::var(&seed), a.value.clone()])
                        }
                        // The first pass bound a seed for every accumulator without a base.
                        (None, None) => return Some(vec![stmt.clone()]),
                    };
                    out.push(assign(&a.name, combined, a.dtype))
                }
                _ => out.push(member),
            }
        }
        Some(out)
    })
}

// --- the free-loop order ----------------------------------------------------------------------------------

/// How far from the right the stores of `stmts` carry `axis`: the depth of its loop in row-major storage order. `None`
/// where they do not agree on it or carry it at a stride.
fn output_storage_depth(stmts: &Body, axis: &Name) -> Option<usize> {
    let mut depths: Vec<usize> = Vec::new();
    for write in stmts.writes() {
        let Statement::Write(w) = &**write.stmt() else {
            continue;
        };
        let mut positions = Vec::new();
        for (position, expression) in w.index.iter().enumerate() {
            if !expression.reads(*axis) {
                continue;
            }
            if let Some((_, coeffs)) = affine_form(expression, &|name| name == **axis)
                && coeffs.get(axis).copied().unwrap_or(0) != 1
            {
                return None;
            }
            positions.push(position);
        }
        if let Some(last) = positions.last() {
            depths.push(w.index.len() - last - 1);
        }
    }
    match depths.first() {
        Some(first) if depths.iter().all(|d| d == first) => Some(*first),
        _ => None,
    }
}

/// Whether `l` can stand inside or outside another loop: it walks its whole axis, and nothing is folded in it along
/// that axis or from a trip of it to the next.
pub(super) fn free(l: &Loop) -> bool {
    let whole = l.seed && !l.unroll && !l.unrolled && l.range.is_none() && l.step.is_none();
    let carried = |stmt: &Arc<Statement>| matches!(**stmt, Statement::Accum(_));
    let folded = l.body.accums().iter().any(|held| {
        matches!(&**held.stmt(), Statement::Accum(accum)
            if accum.axes.is_empty() || accum.axes.contains(&l.axis.name))
    });
    whole && !folded && !l.body.stmts().iter().any(carried)
}

/// The loops of the nest the free loop `outer` heads that can stand in any order, the outermost first, and the nest
/// with every statement in its innermost loop. A loop goes on into the one statement of its body that stores, where
/// that is a free loop: what stands beside that loop computes values alone, and goes in with it.
pub(super) fn free_chain(outer: &Loop) -> (Vec<Loop>, Body) {
    let stores = |stmt: &Arc<Statement>| !Body::new(vec![stmt.clone()]).writes().is_empty();
    let moves = |stmt: &Arc<Statement>| !matches!(&**stmt, Statement::Loop(l) if !l.seed);
    let (mut chain, mut sunk) = (vec![outer.clone()], Vec::new());
    loop {
        let here = &chain[chain.len() - 1].body;
        let (storing, beside): (Vec<_>, Vec<_>) = here.stmts().iter().cloned().partition(stores);
        let inner = match storing.as_slice() {
            [only] => match &**only {
                Statement::Loop(inner) if free(inner) && beside.iter().all(moves) => {
                    Some(inner.clone())
                }
                _ => None,
            },
            _ => None,
        };
        let Some(inner) = inner else {
            sunk.extend(here.stmts().iter().cloned());
            return (chain, Body::new(sunk));
        };
        sunk.extend(beside);
        chain.push(inner);
    }
}

/// The free loops `chain` of one nest in order, the outermost first, by their places in the chain: read off `terminal`,
/// the nest with every statement in its innermost loop. A loop stands by the depth the stores carry its coordinate at,
/// the last coordinate innermost, and one they do not place stands outside those. Loops the stores do not tell apart
/// stand by what each is to the nest ([`role`]), every loop that has its place a coordinate of its own: by its number
/// with no buffer named, by its extent, then by its number with the buffers named. Two that tie in all three are the
/// nest's to swap. The order the nest was given in is read nowhere else.
fn storage_order(terminal: &Body, chain: &[Loop]) -> Result<Vec<usize>> {
    let names: Vec<Name> = chain.iter().map(|held| held.axis.name).collect();
    let depths: Vec<Option<Reverse<usize>>> = (names.iter())
        .map(|name| output_storage_depth(terminal, name).map(Reverse))
        .collect();
    let mut order: Vec<usize> = (0..chain.len()).collect();
    order.sort_by_key(|at| depths[*at]);
    let alone = |at: &&usize| {
        depths
            .iter()
            .filter(|depth| **depth == depths[**at])
            .count()
            == 1
    };
    let mut kept: Vec<Name> = order.iter().filter(alone).map(|at| names[*at]).collect();
    let mut out = Vec::with_capacity(order.len());
    for group in order.chunk_by(|one, other| depths[*one] == depths[*other]) {
        let mut left = group.to_vec();
        while left.len() > 1 {
            let mut keys = Vec::with_capacity(left.len());
            for at in &left {
                let extent = &chain[*at].axis.extent;
                keys.push((
                    role(terminal, None, &names, *at, &kept, &|_| Key::None)?,
                    (extent.as_static(), extent.expression.text()),
                    role(terminal, None, &names, *at, &kept, &spelled_key)?,
                ));
            }
            let first = (0..left.len()).min_by_key(|at| &keys[*at]);
            let first = left.remove(first.expect("a group holds a loop"));
            kept.push(names[first]);
            out.push(first);
        }
        out.extend(left);
    }
    Ok(out)
}

/// `body` with the free loops of each nest in storage order ([`storage_order`]), so one kernel has one nest. A nest
/// keeps its order where it reads its own store back along one of its loops (`Body::reads_back`): the rounds of that
/// loop run in order.
pub fn free_loops_in_storage_order(body: &Body) -> Result<Body> {
    in_storage_order(body, 0)
}

/// [`free_loops_in_storage_order`] of `body`, the loop of it that stores the head of `settled` loops of a nest that
/// stand in order: a part of a nest is no nest to order again.
fn in_storage_order(body: &Body, settled: usize) -> Result<Body> {
    let ordered = |stmt: &Arc<Statement>| -> Result<Arc<Statement>> {
        let Statement::Loop(l) = &**stmt else {
            return Ok(stmt.clone());
        };
        let mut inside = settled.saturating_sub(1);
        if settled == 0 && free(l) {
            let (chain, terminal) = free_chain(l);
            let back = |held: &Loop| terminal.reads_back(&held.axis.name);
            if !chain.iter().any(back) {
                let order = storage_order(&terminal, &chain)?;
                if !order.iter().copied().eq(0..chain.len()) {
                    let nest =
                        (order.iter().rev()).fold(in_storage_order(&terminal, 0)?, |body, at| {
                            let held = chain[*at].clone();
                            Body::new(vec![Arc::new(Statement::Loop(Loop { body, ..held }))])
                        });
                    return Ok(nest.stmts()[0].clone());
                }
                inside = chain.len() - 1;
            }
        }
        let inner = in_storage_order(&l.body, inside)?;
        Ok(match inner.ptr_eq(&l.body) {
            true => stmt.clone(),
            false => with_bodies(stmt, vec![inner]),
        })
    };
    let stmts: Result<Vec<Arc<Statement>>> = body.stmts().iter().map(ordered).collect();
    Ok(body.rebuilt(stmts?))
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A loop over one row is what it does there, whatever it holds: a reduction inside it is no reason to stay.
    #[test]
    fn a_loop_of_one_row_around_a_reduction_is_that_reduction() {
        let normal = |given: &str| text(&normalize_body(&body(given)).unwrap());
        let alone = normal(
            "for i in 0..8:
  for j in 0..4:
    x = load X[i, j, i]
    s <- add(s, x) over j
  u = exp(s)
  O[i] = u",
        );
        let around = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(around, alone);
        // A value it reads off a recurrence is one like any other.
        let walked = |sum: &str| {
            normal(&format!(
                "sub walk(t in 0..8, i in 0..4) -> s seed 1.0:
  f32 x = load X[t, i]
  back = recur(t - 1, i)
  s = x * back
for i in 0..4:
  last = call walk[X](7, i)
{sum}
  O[i] = u"
            ))
        };
        assert_eq!(
            walked(
                "  for k in 2..3 of 8:\n    v = call walk[X](k, i)\n    d = last - v\n    t <- add(t, d) over k\n  u = exp(t)"
            ),
            walked("  v = call walk[X](2, i)\n  d = last - v\n  u = exp(d)")
        );
        // One that goes on from row to row folds over its own axis alone.
        let both = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over k, j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(both, alone);
    }
}
