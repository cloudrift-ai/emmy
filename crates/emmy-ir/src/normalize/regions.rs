//! The ranges of loops, read: a loop that takes no trip, a coordinate its range leaves one value, and a bound that is
//! the larger or the smaller of two.
//!
//! A bound of a loop is a list of bounds, spelled as a chain of `maximum` at its start and of `minimum` at its end
//! ([`crate::axis::Range`]). A choice there that is the larger or the smaller of its two sides is spelled so.
//!
//! A choice, a minimum or a maximum of coordinates in an index stays in the index: the form keeps one loop and
//! writes the clamp, and does not cut the loop where it bends. Cutting a loop by region is a schedule's to choose.

use std::collections::HashMap;
use std::sync::Arc;

use super::canonical::distinct_names;
use super::{inner_ctx, with_bodies};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with every loop's range read: a loop that takes no trip left out, a coordinate its range leaves one value
/// read as that value, and a bound that is the larger or the smaller of two spelled so. An exact simplification, which
/// every body takes.
pub(crate) fn ranges_read(body: &Body) -> Result<Body> {
    distinct(body, under(body, &SimplifyCtx::empty())?)
}

/// `made` of `body`, each binding under a name of its own where it is another body: the parts of a loop hold copies
/// of one body, so two parts that later stand in one scope (a part of one trip is no loop) fold no accumulator of
/// the other.
fn distinct(body: &Body, made: Body) -> Result<Body> {
    Ok(match made.ptr_eq(body) {
        true => made,
        false => distinct_names(&made),
    })
}

fn under(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let mut found = false;
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        found |= read_into(stmt, ctx, &mut out)?;
    }
    Ok(if found {
        body.rebuilt(out)
    } else {
        body.clone()
    })
}

/// `stmt` as [`under`] reads it, into `out`; whether that is another statement than `stmt`.
fn read_into(
    stmt: &Arc<Statement>,
    ctx: &SimplifyCtx,
    out: &mut Vec<Arc<Statement>>,
) -> Result<bool> {
    let inner = inner_ctx(ctx, stmt);
    let (mut stmt, mut found) = (stmt.clone(), false);
    let nested = stmt.nested();
    if !nested.is_empty() {
        let bodies: Result<Vec<Body>> = nested.iter().map(|held| under(held, &inner)).collect();
        let bodies = bodies?;
        if (bodies.iter().zip(&nested)).any(|(made, held)| !made.ptr_eq(held)) {
            (stmt, found) = (with_bodies(&stmt, bodies), true);
        }
    }
    if let Statement::Loop(l) = &*stmt
        && let Some(left) = no_trip(l, ctx)
    {
        out.extend(left);
        return Ok(true);
    }
    let read = match &*stmt {
        Statement::Loop(l) => bounds_listed(&at_its_one_value(&stmt, l, ctx), ctx)?,
        _ => stmt.clone(),
    };
    found |= !Arc::ptr_eq(&read, &stmt);
    out.push(read);
    Ok(found)
}

/// What is left of the loop `l` where its range takes no trip, whatever the coordinates around it are: nothing of a
/// loop that folds nothing, and of one that starts its folds, each at what it starts from. `None` where it may take
/// a trip, or folds further in.
fn no_trip(l: &Loop, ctx: &SimplifyCtx) -> Option<Vec<Arc<Statement>>> {
    let (start, end) = l.range.as_ref()?;
    let stated = Affine::difference(end, start, &|_| true);
    let never = stated.is_some_and(|trips| trips.terms.is_empty() && trips.constant <= 0);
    let walked = l.walk().interval(ctx);
    if l.step.is_some() || !(never || walked.hi < walked.lo) {
        return None;
    }
    let folds_deeper = l.body.stmts().iter().any(|stmt| match &**stmt {
        Statement::Loop(held) => !held.seed && folds_on(&held.body),
        Statement::Cond(held) => folds_on(&held.body) || folds_on(&held.else_body),
        _ => false,
    });
    if folds_deeper {
        return None;
    }
    let mut left: Vec<Arc<Statement>> = Vec::new();
    let mut named: Vec<Name> = Vec::new();
    for stmt in l.body.stmts() {
        if let Statement::Accum(accum) = &**stmt
            && l.seed
            && !named.contains(&accum.name)
        {
            named.push(accum.name);
            left.push(Arc::new(Statement::Let(Let {
                name: accum.name,
                value: accum.init(),
                dtype: accum.dtype,
            })));
        }
    }
    Some(left)
}

/// The loop `l` (`stmt`) with its coordinate read as the one value its range leaves it, where it leaves one: a loop
/// over `i..1` inside a loop from zero takes a trip at zero or none.
fn at_its_one_value(stmt: &Arc<Statement>, l: &Loop, ctx: &SimplifyCtx) -> Arc<Statement> {
    let walked = l.walk().interval(ctx);
    if l.range.is_none() || l.step.is_some() || walked.lo != walked.hi {
        return stmt.clone();
    }
    let Ok(value) = i64::try_from(walked.lo) else {
        return stmt.clone();
    };
    let there = HashMap::from([(l.axis.name, Expression::int(value))]);
    let body = l.body.map(&mut |held| {
        Some(vec![Statement::map_expressions(held, &mut |e| {
            e.substitute(&there)
        })])
    });
    match body == l.body {
        true => stmt.clone(),
        false => Arc::new(Statement::Loop(Loop { body, ..l.clone() })),
    }
}

/// The loop `stmt` with each choice in its range that is the larger or the smaller of its sides spelled as
/// that: a bound of the list a range is.
fn bounds_listed(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        return Ok(stmt.clone());
    };
    let Some((start, end)) = &l.range else {
        return Ok(stmt.clone());
    };
    let listed = |bound: &Expression| bound.rebuild(&mut |node| clamp(&node, ctx).unwrap_or(node));
    let (from, to) = (listed(start), listed(end));
    if from == *start && to == *end {
        return Ok(stmt.clone());
    }
    Ok(Arc::new(Statement::Loop(Loop {
        range: Some((from.simplify(ctx)?, to.simplify(ctx)?)),
        ..l.clone()
    })))
}

/// The choice `node` as the maximum or the minimum of its two sides, where the ranges say it is one: the side it
/// takes is the larger wherever its test holds and wherever it fails, or the smaller.
fn clamp(node: &Expression, ctx: &SimplifyCtx) -> Option<Expression> {
    let (test, [one, other]) = node.choice()?;
    let apart = Affine::difference(one, other, &|_| true)?.expression();
    let side = |holds: bool| apart.range(&ctx.assuming(test, holds)?);
    let (held, failed) = (side(true)?, side(false)?);
    let op = if held.lo >= 0 && failed.hi <= 0 {
        Operation::Maximum
    } else if held.hi <= 0 && failed.lo >= 0 {
        Operation::Minimum
    } else {
        return None;
    };
    Some(Expression::binary(op, one.clone(), other.clone()))
}

/// Whether a statement over `body` still binds an accumulator of it after it closes: one of the body's own, or of a
/// loop in it that starts none, or of a branch of a condition.
fn folds_on(body: &Body) -> bool {
    body.stmts().iter().any(|stmt| match &**stmt {
        Statement::Accum(_) => true,
        Statement::Loop(held) => !held.seed && folds_on(&held.body),
        Statement::Cond(held) => folds_on(&held.body) || folds_on(&held.else_body),
        _ => false,
    })
}
