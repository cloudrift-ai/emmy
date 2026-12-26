//! The range of a reduction: one that folds its neutral value wherever a bound on its axis fails runs over the
//! trips the bound leaves.
//!
//! A sum of a row masked to its first columns is a sum over a range of the columns, and the causal softmax that
//! fills its scores with minus infinity past the row is the one whose loops stop at the row. The loop states the
//! part as its range (`for a1 in 0..a0 + 1 of 8`), and the choice between the value and the neutral one is gone.
//!
//! It is the small of it: a reduction read after its last trip, under a guard that is bounds on the loop's own axis and
//! nothing else. The guard is one thing however it is spelled: a select of two branches, a `?:`, or the condition the
//! update stands under. A choice that names the neutral value first is read by where its test fails, which one bound
//! says and several do not. A loop that holds several reductions is asked as a loop for each: which loop held a
//! reduction says nothing of the trips it folds over, so one that a guard bounds runs over its own range whether it
//! stood alone or beside another, and those that walk alike are one loop again. A test that says more than bounds on
//! the axis stays as it is.

use std::collections::HashMap;
use std::sync::Arc;

use super::canonical::distinct_names;
use super::selects::says_no_type;
use super::siblings::reductions_apart;
use super::{inner_ctx, with_bodies};
use crate::axis::Range;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Constraint, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

/// What the reading of a body has met: the number each constant holds, each value that is an integer of coordinates as
/// the expression it is, and whether a statement says no type but the one its operands give it.
struct Met<'a> {
    numbers: HashMap<Name, f64>,
    integers: HashMap<Name, Expression>,
    plain: &'a dyn Fn(&Arc<Statement>) -> bool,
    /// Whether a loop of several reductions was written as a loop for each, whose copies of one body need names of
    /// their own.
    apart: bool,
}

/// `body` with every reduction over the trips at which it folds something ([`trips_left`]), in every scope;
/// `body` itself where no guard bounds one.
pub(crate) fn guards_as_ranges(body: &Body) -> Result<Body> {
    let mut met = Met {
        numbers: HashMap::new(),
        integers: HashMap::new(),
        plain: &says_no_type(body),
        apart: false,
    };
    let ranged = under(body, &SimplifyCtx::empty(), &mut met)?;
    Ok(match met.apart {
        true => distinct_names(&ranged),
        false => ranged,
    })
}

fn under(body: &Body, ctx: &SimplifyCtx, met: &mut Met) -> Result<Body> {
    let mut found = false;
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let inner = inner_ctx(ctx, stmt);
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies: Result<Vec<Body>> = (nested.iter())
                .map(|held| under(held, &inner, met))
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
        let ranged = match &*stmt {
            Statement::Let(held) => {
                let number = held.value.as_literal().map(|held| held.value.as_f64());
                (met.numbers).extend(number.map(|number| (held.name, number)));
                None
            }
            Statement::Assign(made) => {
                let value = made.value.substitute(&met.integers);
                if value.has_range(ctx) && (met.plain)(&stmt) {
                    met.integers.insert(made.name, value);
                }
                None
            }
            Statement::Loop(l) => trips_left(l, &inner, met)?,
            _ => None,
        };
        if let Some(ranged) = ranged {
            (stmt, found) = (Arc::new(Statement::Loop(ranged)), true);
        } else if let Some(each) = each_reduction_ranged(&stmt, &inner, met)? {
            (found, met.apart) = (true, true);
            out.extend(each);
            continue;
        }
        out.push(stmt);
    }
    Ok(if found {
        body.rebuilt(out)
    } else {
        body.clone()
    })
}

/// `stmt`, a loop of several reductions, as a loop for each, where a guard bounds one of them: that one over the trips
/// its guard leaves ([`trips_left`]), the others as they were. `None` where it is no such loop, or no guard bounds
/// one.
fn each_reduction_ranged(
    stmt: &Arc<Statement>,
    ctx: &SimplifyCtx,
    met: &Met,
) -> Result<Option<Vec<Arc<Statement>>>> {
    if !matches!(&**stmt, Statement::Loop(l) if l.is_reduce() && l.body.writes().is_empty()) {
        return Ok(None);
    }
    let apart = reductions_apart(stmt)?;
    let mut ranged = false;
    let mut each = Vec::with_capacity(apart.len());
    for part in &apart {
        let left = match &**part {
            Statement::Loop(l) => trips_left(l, ctx, met)?,
            _ => None,
        };
        ranged |= left.is_some();
        each.push(left.map_or_else(|| part.clone(), |left| Arc::new(Statement::Loop(left))));
    }
    Ok((ranged && apart.len() > 1).then_some(each))
}

/// `l`, a loop of one reduction, over the trips its guard leaves, under the ranges `ctx` of its body; `None` where
/// no guard bounds it. The guard is a choice the reduction folds, a select or a `?:`, of a value where bounds on the
/// loop's axis hold and the neutral value of its operation wherever one fails, or of the neutral value where a bound
/// holds and a value where it fails; or it is the condition the update stands under. A bound the axis is past or at
/// stops the walk there, and one it has to reach starts it there. The loop takes its trips in any order and may leave
/// out those that fold nothing: it stores nothing, and what it folds is read after its last trip alone.
fn trips_left(l: &Loop, ctx: &SimplifyCtx, met: &Met) -> Result<Option<Loop>> {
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
    let Statement::Accum(accum) = &**only else {
        return Ok(None);
    };
    let read_running = (l.body.iter_stmts().iter()).any(|stmt| stmt.deps().contains(&accum.name));
    // A fold that goes on from another name takes that name again at every trip, a left-out one included.
    if l.step.is_some()
        || !l.body.writes().is_empty()
        || !accum.axes.contains(&axis)
        || accum.base.is_some()
        || read_running
    {
        return Ok(None);
    }
    // The body without the guard, the guard's test, and whether the reduction folds where it holds or where it fails.
    let mut out = stmts.to_vec();
    let (test, holds) = if let Some(at) = stmts.iter().position(|stmt| Arc::ptr_eq(stmt, only)) {
        let neutral = accum.op.known().and_then(|op| op.info().neutral);
        let folds_nothing = |side: &Expression| {
            let number = side.as_literal().map(|side| side.value.as_f64());
            let number = number.or_else(|| met.numbers.get(side.as_var()?).copied());
            number.is_some() && number == neutral
        };
        let Some((test, [one, other])) = choice_folded(accum, stmts, met.plain) else {
            return Ok(None);
        };
        let (kept, holds) = match (folds_nothing(&one), folds_nothing(&other)) {
            (_, true) => (one, true),
            (true, false) => (other, false),
            (false, false) => return Ok(None),
        };
        out[at] = Arc::new(Statement::Accum(Accum {
            value: kept,
            ..accum.clone()
        }));
        (test, holds)
    } else {
        let guarded = stmts
            .iter()
            .enumerate()
            .find_map(|(at, stmt)| match &**stmt {
                Statement::Cond(guard) if guard.else_body.is_empty() => {
                    let folds = guard.body.accums();
                    let held = folds.iter().any(|held| Arc::ptr_eq(held.stmt(), only));
                    held.then_some((at, guard))
                }
                _ => None,
            });
        let Some((at, guard)) = guarded else {
            return Ok(None);
        };
        out.splice(at..=at, guard.body.stmts().iter().cloned());
        (&guard.cond, true)
    };
    let Some(bounds) = bounds_where(&test.substitute(&met.integers), holds, ctx) else {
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
    Ok(Some(Loop {
        range: Some((start.simplify(ctx)?, end.simplify(ctx)?)),
        body: l.body.rebuilt(out),
        ..l.clone()
    }))
}

/// The choice of two `accum` folds, where a statement of `stmts` makes it: its test, and the value where the test holds
/// and where it fails.
fn choice_folded<'a>(
    accum: &Accum,
    stmts: &'a [Arc<Statement>],
    plain: &dyn Fn(&Arc<Statement>) -> bool,
) -> Option<(&'a Expression, [Expression; 2])> {
    let read = *accum.value.as_var()?;
    stmts.iter().find_map(|stmt| match &**stmt {
        Statement::Select(select) if select.name == read => match &select.branches[..] {
            [one, other] if other.select.is_truthy() => {
                let values = [one, other].map(|side| Expression::var(&side.value));
                Some((&one.select, values))
            }
            _ => None,
        },
        Statement::Assign(made) if made.name == read && plain(stmt) => {
            let (test, [one, other]) = made.value.choice()?;
            Some((test, [one.clone(), other.clone()]))
        }
        _ => None,
    })
}

/// The bounds on the coordinates `ctx` ranges that say where `test` holds, or where it fails (`holds` false); `None`
/// where no bounds alone do. One bound fails where another holds, and several fail where no bounds say. An equality
/// at an end of its range is a bound: what fails it stands on the one side of it the ranges leave.
pub(super) fn bounds_where(
    test: &Expression,
    holds: bool,
    ctx: &SimplifyCtx,
) -> Option<Vec<Constraint>> {
    if let Some((Operation::NotEqual, one, other)) = test.as_binary() {
        let equal = Expression::binary(Operation::Equal, one.clone(), other.clone());
        return bounds_where(&equal, !holds, ctx);
    }
    let (held, rest) = IntegerPolyhedron::of(test, &|name| ctx.ranges.contains_key(&name));
    let bounds = held.constraints();
    if !rest.is_empty() || held.is_empty() || bounds.is_empty() || !(holds || bounds.len() == 1) {
        return None;
    }
    // The bound that holds where `bound` fails.
    let failure = |bound: &Constraint| {
        let mut sides = bound.failures();
        sides.retain(|side| (side.sum.expression().range(ctx)).is_none_or(|sum| sum.hi >= 0));
        match &sides[..] {
            [side] => Some(side.clone()),
            _ => None,
        }
    };
    let read = |bound: &Constraint| match (holds, bound.equality) {
        (true, false) => Some(bound.clone()),
        (true, true) => failure(&failure(bound)?),
        (false, _) => failure(bound),
    };
    bounds.iter().map(read).collect()
}
