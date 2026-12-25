//! The range of a reduction: one that folds its neutral value wherever a bound on its axis fails runs over the
//! trips the bound leaves.
//!
//! A sum of a row masked to its first columns is a sum over a range of the columns, and the causal softmax that
//! fills its scores with minus infinity past the row is the one whose loops stop at the row. The loop states the
//! part as its range (`for a1 in 0..a0 + 1 of 8`), and the choice between the value and the neutral one is gone.
//!
//! It is the small of it: one reduction alone in its loop, read after its last trip, whose choice has two branches
//! and whose test is bounds on the loop's own axis and nothing else. A choice that names the neutral value first is
//! read by where its test fails, which one bound says and several do not. A loop that holds two reductions and a test
//! that says more than bounds on the axis stay as they are.

use std::collections::HashMap;
use std::sync::Arc;

use super::{inner_ctx, with_bodies};
use crate::axis::Range;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Constraint, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with every reduction over the trips at which it folds something ([`trips_left`]), in every scope;
/// `body` itself where no guard bounds one.
pub(crate) fn guards_as_ranges(body: &Body) -> Result<Body> {
    let mut numbers: HashMap<Name, f64> = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Statement::Let(held) = &*stmt {
            let number = held.value.as_literal().map(|held| held.value.as_f64());
            numbers.extend(number.map(|number| (held.name, number)));
        }
    }
    match numbers.is_empty() {
        true => Ok(body.clone()),
        false => under(body, &SimplifyCtx::empty(), &numbers),
    }
}

fn under(body: &Body, ctx: &SimplifyCtx, numbers: &HashMap<Name, f64>) -> Result<Body> {
    let mut found = false;
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let inner = inner_ctx(ctx, stmt);
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies: Result<Vec<Body>> = (nested.iter())
                .map(|held| under(held, &inner, numbers))
                .collect();
            let bodies = bodies?;
            if bodies
                .iter()
                .zip(&nested)
                .any(|(made, held)| !made.ptr_eq(held))
            {
                (stmt, found) = (with_bodies(&stmt, bodies), true);
            }
        }
        if let Statement::Loop(l) = &*stmt
            && let Some(ranged) = trips_left(l, &inner, numbers)?
        {
            (stmt, found) = (Arc::new(Statement::Loop(ranged)), true);
        }
        out.push(stmt);
    }
    Ok(if found {
        body.rebuilt(out)
    } else {
        body.clone()
    })
}

/// `l`, a loop of one reduction, over the trips its guard leaves, under the ranges `ctx` of its body; `None` where
/// no guard bounds it. The reduction folds a choice of two, a value where bounds on the loop's axis hold and the
/// neutral value of its operation wherever one fails, or the neutral value where a bound holds and a value where it
/// fails: a bound the axis is past or at stops the walk there, and one it has to reach starts it there. The loop takes
/// its trips in any order and may leave out those that fold nothing: it stores nothing, and what it folds is read
/// after its last trip alone.
fn trips_left(l: &Loop, ctx: &SimplifyCtx, numbers: &HashMap<Name, f64>) -> Result<Option<Loop>> {
    let axis = l.axis.name;
    let stmts = l.body.stmts();
    // What a loop inside folds from no seed of its own, it folds over the trips of this one too.
    fn folds_in(body: &Body, out: &mut Vec<Arc<Statement>>) {
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Accum(_) => out.push(stmt.clone()),
                Statement::Loop(inner) if inner.seed => {}
                _ => (stmt.nested().iter()).for_each(|held| folds_in(held, out)),
            }
        }
    }
    let mut folds = Vec::new();
    folds_in(&l.body, &mut folds);
    let [only] = &folds[..] else {
        return Ok(None);
    };
    let (Statement::Accum(accum), Some(at)) = (
        &**only,
        stmts.iter().position(|stmt| Arc::ptr_eq(stmt, only)),
    ) else {
        return Ok(None);
    };
    let read_running = (l.body.iter_stmts().iter()).any(|stmt| stmt.deps().contains(&accum.name));
    if l.step.is_some()
        || !l.body.writes().is_empty()
        || !accum.axes.contains(&axis)
        || read_running
    {
        return Ok(None);
    }
    let select = accum.value.as_var().and_then(|read| {
        stmts.iter().find_map(|stmt| match &**stmt {
            Statement::Select(select) if select.name == *read => Some(select),
            _ => None,
        })
    });
    let (Some(select), Some(neutral)) = (select, accum.op.known().and_then(|op| op.info().neutral))
    else {
        return Ok(None);
    };
    let [first, last] = &select.branches[..] else {
        return Ok(None);
    };
    let folds_nothing = |side: &SelectBranch| numbers.get(&side.value) == Some(&neutral);
    if !last.select.is_truthy() {
        return Ok(None);
    }
    let (kept, bounds) = match (folds_nothing(first), folds_nothing(last)) {
        (_, true) => (&first.value, bounds_where(&first.select, true, ctx)),
        (true, false) => (&last.value, bounds_where(&first.select, false, ctx)),
        (false, false) => return Ok(None),
    };
    let Some(bounds) = bounds else {
        return Ok(None);
    };
    let Range { mut start, mut end } = match &l.range {
        Some((start, end)) => Range {
            start: start.clone(),
            end: end.clone(),
        },
        None => Range::whole(&l.axis),
    };
    for bound in bounds {
        let mut side = bound.sum;
        let by = side
            .terms
            .remove(&axis)
            .filter(|by| !bound.equality && by.abs() == 1);
        let (Some(by), side) = (by, side.expression()) else {
            return Ok(None);
        };
        match by {
            // `axis + side >= 0`: the walk starts at `-side`.
            1 => {
                let from = Expression::apply(Operation::Negative, vec![side]);
                start = Expression::binary(Operation::Maximum, start, from);
            }
            // `side - axis >= 0`: it ends past `side`.
            _ => {
                let past = Expression::binary(Operation::Add, side, Expression::int(1));
                end = Expression::binary(Operation::Minimum, end, past);
            }
        }
    }
    let mut out = stmts.to_vec();
    out[at] = Arc::new(Statement::Accum(Accum {
        value: Expression::var(kept),
        ..accum.clone()
    }));
    Ok(Some(Loop {
        range: Some((start.simplify(ctx)?, end.simplify(ctx)?)),
        body: l.body.rebuilt(out),
        ..l.clone()
    }))
}

/// The bounds on the coordinates `ctx` ranges that say where `test` holds, or where it fails (`holds` false); `None`
/// where no bounds alone do. One bound fails where another holds, and an equality at an end of its range on the one
/// side of it the ranges leave.
fn bounds_where(test: &Expression, holds: bool, ctx: &SimplifyCtx) -> Option<Vec<Constraint>> {
    let (held, rest) = IntegerPolyhedron::of(test, &|name| ctx.ranges.contains_key(&name));
    if !rest.is_empty() || held.is_empty() {
        return None;
    }
    match held.constraints() {
        [] => None,
        bounds if holds => Some(bounds.to_vec()),
        [bound] => {
            let mut sides = bound.failures();
            sides.retain(|side| (side.sum.expression().range(ctx)).is_none_or(|sum| sum.hi >= 0));
            (sides.len() == 1).then_some(sides)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::testing::*;

    /// A loop inside that goes on with a fold of this one takes every trip of it, whatever bound the other fold has.
    #[test]
    fn a_fold_an_inner_loop_goes_on_with_keeps_every_trip() {
        let formed = text(&afresh(
            "for i in 0..4:
  for k in 0..8:
    let f32 w = 0.0
    f32 x = load X[i, k]
    v = select:
      x when k < i
      w when true
    s <- add(s, v) over k
    for j in 0..3 seed=false:
      f32 y = load Y[i, k, j]
      u <- maximum(u, y) over k, j
  O[i] = s
  P[i] = u",
        ));
        assert!(formed.contains("for a1 in 0..8:"), "{formed}");
    }
}
