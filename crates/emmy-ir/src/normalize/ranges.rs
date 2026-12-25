//! The range of a reduction: one that folds its neutral value wherever a bound on its axis fails runs over the
//! trips the bound leaves.
//!
//! A sum of a row masked to its first columns is a sum over a range of the columns, and the causal softmax that
//! fills its scores with minus infinity past the row is the one whose loops stop at the row. The loop states the
//! part as its range (`for a1 in 0..a0 + 1 of 8`), and the choice between the value and the neutral one is gone.
//!
//! It is the small of it: one reduction alone in its loop, read after its last trip, whose choice has two branches
//! and whose test is bounds on the loop's own axis and nothing else. A loop that holds two reductions, a test that
//! says more than bounds on the axis, and a choice that names the neutral value first stay as they are.

use std::collections::HashMap;
use std::sync::Arc;

use super::{inner_ctx, with_bodies};
use crate::axis::Range;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, IntegerPolyhedron, SimplifyCtx};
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
/// neutral value of its operation wherever one fails: a bound the axis is past or at stops the walk there, and one
/// it has to reach starts it there. The loop takes its trips in any order and may leave out those that fold nothing:
/// it stores nothing, and what it folds is read after its last trip alone.
fn trips_left(l: &Loop, ctx: &SimplifyCtx, numbers: &HashMap<Name, f64>) -> Result<Option<Loop>> {
    let axis = l.axis.name;
    let stmts = l.body.stmts();
    let folds = stmts
        .iter()
        .enumerate()
        .filter_map(|(at, stmt)| match &**stmt {
            Statement::Accum(accum) => Some((at, accum)),
            _ => None,
        });
    let folds: Vec<(usize, &Accum)> = folds.collect();
    let [(at, accum)] = folds[..] else {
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
    let [kept, fill] = &select.branches[..] else {
        return Ok(None);
    };
    if !fill.select.is_truthy() || numbers.get(&fill.value) != Some(&neutral) {
        return Ok(None);
    }
    let (held, rest) = IntegerPolyhedron::of(&kept.select, &|name| ctx.ranges.contains_key(&name));
    if !rest.is_empty() || held.is_empty() || held.constraints().is_empty() {
        return Ok(None);
    }
    let Range { mut start, mut end } = match &l.range {
        Some((start, end)) => Range {
            start: start.clone(),
            end: end.clone(),
        },
        None => Range::whole(&l.axis),
    };
    for bound in held.constraints() {
        let mut side = bound.sum.clone();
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
        value: Expression::var(&kept.value),
        ..accum.clone()
    }));
    Ok(Some(Loop {
        range: Some((start.simplify(ctx)?, end.simplify(ctx)?)),
        body: l.body.rebuilt(out),
        ..l.clone()
    }))
}
