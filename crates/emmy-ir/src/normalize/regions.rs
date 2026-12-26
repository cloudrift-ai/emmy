//! Regions: an index reads the coordinates around it through no choice, minimum or maximum.
//!
//! PROTOTYPE. An integer of coordinates has two homes: a bound of a loop, and an affine index. A choice over a
//! coordinate in an index says the statement reads one place over part of its loop and another over the rest, and
//! a load is taken at every trip, so the parts are loops: the loop is cut where the test of the choice turns, and
//! each part reads the side the test leaves it (`X[j < 4 ? j : 0]` over a loop of 64 is `X[j]` over `0..4` and
//! `X[0]` over `4..64`). A minimum or a maximum of integers in an index is read as the choice it is.
//!
//! A bound of a loop is a list of bounds, spelled as a chain of `maximum` at its start and of `minimum` at its end
//! ([`crate::axis::Range`]). A choice there that is the larger or the smaller of its two sides is spelled so.
//!
//! A loop a reduction folds over is cut the same way: its parts are sibling loops that fold one accumulator, the
//! second going on from the first.
//!
//! What it leaves: a choice over a parameter of a subroutine (a subroutine is one body over the box of its
//! parameters), and one whose test is no single bound on a coordinate.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;

use super::canonical::distinct_names;
use super::ranges::bounds_where;
use super::subroutines::is_store;
use super::{inner_ctx, with_bodies};
use crate::axis::Range;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, ExprClass, Expression, LitType, Num, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with no choice of coordinates in an index where a loop can be cut for it, and every loop's range read
/// ([`ranges_read`]); `body` itself where nothing changes. The kernel's own loops are cut, once what its values hold
/// has been rolled: a walk and the copies a sum reads are found of the body as it is given, and cut by the loop they
/// leave.
pub(crate) fn by_region(body: &Body) -> Result<Body> {
    distinct(body, under(body, &SimplifyCtx::empty(), true)?)
}

/// `body` with every loop's range read: a loop that takes no trip left out, a coordinate its range leaves one value
/// read as that value, and a bound that is the larger or the smaller of two spelled so. An exact simplification, which
/// every body takes.
pub(crate) fn ranges_read(body: &Body) -> Result<Body> {
    distinct(body, under(body, &SimplifyCtx::empty(), false)?)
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

fn under(body: &Body, ctx: &SimplifyCtx, cut: bool) -> Result<Body> {
    let mut found = false;
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        found |= read_into(stmt, ctx, cut, &mut out)?;
    }
    Ok(if found {
        body.rebuilt(out)
    } else {
        body.clone()
    })
}

/// `stmt` as [`under`] reads it, into `out`; whether that is another statement than `stmt`. The parts of a loop that
/// is cut are read the same way, so a loop is cut at every turn of its choices at once, and what reads the kernel
/// next reads it cut whole.
fn read_into(
    stmt: &Arc<Statement>,
    ctx: &SimplifyCtx,
    cut: bool,
    out: &mut Vec<Arc<Statement>>,
) -> Result<bool> {
    let inner = inner_ctx(ctx, stmt);
    let (mut stmt, mut found) = (stmt.clone(), false);
    let nested = stmt.nested();
    if !nested.is_empty() {
        let bodies: Result<Vec<Body>> = (nested.iter())
            .map(|held| under(held, &inner, cut))
            .collect();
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
    let parts = match &*read {
        Statement::Loop(l) if cut => parted(l, ctx, &inner_ctx(ctx, &read))?,
        _ => None,
    };
    let Some(parts) = parts else {
        out.push(read);
        return Ok(found);
    };
    for part in &parts {
        read_into(part, ctx, cut, out)?;
    }
    Ok(true)
}

/// The test and the two sides of `node` where it picks one of two: a choice, or a minimum or a maximum, which over
/// integers is the choice `a < b ? a : b` or `a < b ? b : a`.
fn picks(node: &Expression) -> Option<(Expression, [&Expression; 2])> {
    if let Some((test, sides)) = node.choice() {
        return Some((test.clone(), sides));
    }
    let (op @ (Operation::Minimum | Operation::Maximum), [one, other]) = node.operation()? else {
        return None;
    };
    let test = Expression::binary(Operation::Less, one.clone(), other.clone());
    Some(match op {
        Operation::Minimum => (test, [one, other]),
        _ => (test, [other, one]),
    })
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

/// Where a test over the axis of a loop turns: the test, the first value of the axis past the turn, and whether the
/// test holds from the turn on (or up to it).
struct Turn {
    test: Expression,
    at: Expression,
    holds_from: bool,
}

/// The turn of the choice `node`, where its test is one bound on `axis` over the coordinates `inner` ranges.
fn turn_of(node: &Expression, axis: Name, inner: &SimplifyCtx) -> Option<Turn> {
    let (test, _) = picks(node)?;
    if !test.free_vars().contains(&axis) {
        return None;
    }
    let bounds = bounds_where(&test, true, inner)?;
    let [bound] = &bounds[..] else {
        return None;
    };
    let mut side = bound.sum.clone();
    let by = (side.terms.remove(&axis)).filter(|by| !bound.equality && by.abs() == 1)?;
    let side = side.expression();
    let (at, holds_from) = match by {
        // `axis + side >= 0`: the test holds from `-side` on.
        1 => (Expression::apply(Operation::Negative, vec![side]), true),
        // `side - axis >= 0`: it holds up to `side`.
        _ => (
            Expression::binary(Operation::Add, side, Expression::int(1)),
            false,
        ),
    };
    Some(Turn {
        test,
        at,
        holds_from,
    })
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

/// The loop `l` as the loops of the two parts of its range a choice in an index of its body tells apart, each with
/// the side of the choice its part takes; the loop with the choice decided where one part takes no trip; `None`
/// where no index holds such a choice. `ctx` ranges the coordinates around the loop, `inner` those of its body.
fn parted(l: &Loop, ctx: &SimplifyCtx, inner: &SimplifyCtx) -> Result<Option<Vec<Arc<Statement>>>> {
    let axis = l.axis.name;
    let stmts = l.body.iter_stmts();
    let kept_whole = stmts.iter().any(|stmt| match &**stmt {
        Statement::Recur(_) => true,
        // A subroutine is one body over the box of its parameters, so the loop of a parameter is not cut.
        Statement::Write(write) => is_store(&write.output),
        _ => false,
    });
    if l.step.is_some() || kept_whole {
        return Ok(None);
    }
    let mut turn: Option<Turn> = None;
    for stmt in &stmts {
        if matches!(**stmt, Statement::Loop(_)) {
            continue;
        }
        let _ = Statement::try_map_classed_expressions(stmt, &mut |class, e| {
            if class == ExprClass::Index && turn.is_none() {
                e.rebuild(&mut |node| {
                    if turn.is_none() {
                        turn = turn_of(&node, axis, inner);
                    }
                    node
                });
            }
            Ok::<_, Infallible>(e.clone())
        });
        if turn.is_some() {
            break;
        }
    }
    let Some(turn) = turn else {
        return Ok(None);
    };
    let Range { start, end } = l.walk();
    let whole = Range::whole(&l.axis);
    // The trip before the turn may stand in either part where every choice by this test has both sides one place
    // there, and nothing else reads the test.
    let before = Expression::binary(Operation::Subtract, turn.at.clone(), Expression::int(1));
    let there = HashMap::from([(axis, before.clone())]);
    let (mut read_bare, mut all_tie) = (0i64, true);
    for stmt in &stmts {
        for e in stmt.expressions() {
            e.rebuild(&mut |node| {
                read_bare += i64::from(node == turn.test);
                if let Some((test, [one, other])) = picks(&node)
                    && test == turn.test
                {
                    read_bare -= i64::from(node.choice().is_some());
                    let (one, other) = (one.substitute(&there), other.substitute(&there));
                    let apart = Affine::difference(&one, &other, &|_| true);
                    all_tie &=
                        apart.is_some_and(|apart| apart.terms.is_empty() && apart.constant == 0);
                }
                node
            });
        }
    }
    let early = (read_bare == 0 && all_tie).then_some(before);
    // The body with the choice decided: the side it takes where its test holds, or where it fails. Where the test is
    // one truth over the whole part (`exact`), whatever else reads it reads that.
    let decided = |holds: bool, exact: bool| {
        l.body.map(&mut |stmt| {
            Some(vec![Statement::map_expressions(stmt, &mut |e| {
                let sided = e.rebuild(&mut |node| match picks(&node) {
                    Some((test, [one, other])) if test == turn.test => match holds {
                        true => one.clone(),
                        false => other.clone(),
                    },
                    _ => node,
                });
                match exact {
                    true => sided.rebuild(&mut |node| match node == turn.test {
                        true => Expression::literal(Num::Bool(holds), LitType::Bool),
                        false => node,
                    }),
                    false => sided,
                }
            })])
        })
    };
    // The two ranges a turn at `at` leaves, each `None` where it takes no trip.
    let ranges = |at: &Expression| -> Result<[Option<(Expression, Expression)>; 2]> {
        let taken =
            |from: Expression, to: Expression| -> Result<Option<(Expression, Expression)>> {
                let (from, to) = (from.simplify(ctx)?, to.simplify(ctx)?);
                let trips = Affine::difference(&to, &from, &|_| true);
                let none = trips.is_some_and(|apart| apart.terms.is_empty() && apart.constant <= 0);
                Ok((!none).then_some((from, to)))
            };
        Ok([
            taken(
                start.clone(),
                Expression::binary(Operation::Minimum, end.clone(), at.clone()),
            )?,
            taken(
                Expression::binary(Operation::Maximum, start.clone(), at.clone()),
                end.clone(),
            )?,
        ])
    };
    let (below_holds, above_holds) = (!turn.holds_from, turn.holds_from);
    let [below, above] = match ranges(&turn.at)? {
        [Some(below), Some(above)] => match &early {
            // A trip at which both sides are one place belongs to the part above, so a turn stands as early as it
            // can: `i < 4 ? 0 : i - 3` turns at 3, as `i < 3 ? 0 : i - 3` does.
            Some(early) => ranges(early)?,
            None => [Some(below), Some(above)],
        },
        // One part takes every trip: the choice is its side there, and the loop stands as it is.
        [below, _] => {
            let holds = if below.is_some() {
                below_holds
            } else {
                above_holds
            };
            return Ok(Some(vec![Arc::new(Statement::Loop(Loop {
                body: decided(holds, true),
                ..l.clone()
            }))]));
        }
    };
    let (Some(below), Some(above)) = (below, above) else {
        return Ok(None);
    };
    // What the loop folds. A fold over a loop is the fold over one part and the fold over the other, joined by
    // its operation, so each part folds accumulators of its own and the loop's are their join. That holds for a
    // fold the loop starts, that nothing reads while it runs and that goes on from no other.
    let folded: Vec<&Accum> = (l.body.stmts().iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Accum(accum) => Some(accum),
            _ => None,
        })
        .collect();
    let folds_deeper = l.body.stmts().iter().any(|stmt| match &**stmt {
        Statement::Loop(held) => !held.seed && folds_on(&held.body),
        Statement::Cond(held) => folds_on(&held.body) || folds_on(&held.else_body),
        _ => false,
    });
    let joined = |accum: &Accum| {
        let op = accum
            .op
            .known()
            .filter(|op| op.info().associative && op.info().neutral.is_some())?;
        let read = stmts.iter().any(|stmt| stmt.deps().contains(&accum.name));
        // A fold at a whole type rounds what it folds at every trip, so its two halves do not add up to it.
        let rounds = accum.dtype.is_some_and(|dtype| !dtype.is_float());
        (accum.base.is_none() && !read && !rounds).then_some(op)
    };
    if folds_deeper
        || (!folded.is_empty() && !l.seed)
        || folded.iter().any(|accum| joined(accum).is_none())
    {
        return Ok(None);
    }
    let part = |(from, to): (Expression, Expression), holds: bool, tag: &str| {
        let body = decided(holds, early.is_none());
        let stmts = (body.stmts().iter())
            .map(|stmt| match &**stmt {
                Statement::Accum(accum) => Arc::new(Statement::Accum(Accum {
                    name: Name::from(format!("{}__{tag}", accum.name).as_str()),
                    ..accum.clone()
                })),
                _ => stmt.clone(),
            })
            .collect();
        let stated = from != whole.start || to != whole.end;
        Arc::new(Statement::Loop(Loop {
            // Each part is a loop of its own, so each has an axis of its own.
            axis: Arc::new((*l.axis).clone()),
            range: stated.then_some((from, to)),
            body: body.rebuilt(stmts),
            ..l.clone()
        }))
    };
    let mut parts = vec![
        part(below, below_holds, "below"),
        part(above, above_holds, "above"),
    ];
    let mut named: Vec<Name> = Vec::new();
    for accum in folded {
        if named.contains(&accum.name) {
            continue;
        }
        named.push(accum.name);
        let op = joined(accum).expect("checked above");
        let side = |tag: &str| Expression::var(&format!("{}__{tag}", accum.name));
        parts.push(Arc::new(Statement::Assign(Assign {
            name: accum.name,
            value: Expression::apply(op, vec![side("below"), side("above")]),
            dtype: accum.dtype,
        })));
    }
    Ok(Some(parts))
}
