//! The cells of a recurrence: what its reads leave of the parameters it was written with.
//!
//! A subroutine the rule makes has the parameters the solver leaves: no column of one value, and one order whatever
//! order its arguments were stated in. A recurrence is never written out, since its steps are a loop, so one a body
//! is given with, or one the roll makes over the cells its states are stored at, keeps the cells it was written
//! with. Its reads are a table all the same: each call of it and each read of it a step back passes one argument a
//! cell. A cell of one value is passed that value by every read, and is no parameter. The cells that stay stand by
//! what each is to the step ([`role`]) and not by where each was written. Every read then passes what is left, in
//! that order.
//!
//! A body that holds a value of a step keeps the cells of its recurrences: such a value reads the recurrence its
//! call names by the places its own text holds.

use std::collections::HashMap;
use std::sync::Arc;

use super::calls::object;
use super::digits::{joined_whole, read_together};
use super::subroutines::canonical_calls;
use crate::body::{Body, Seed, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx};
use crate::field::{Axes, Exprs};
use crate::numbering::{Key, role};
use crate::statement::*;
use crate::{Name, Result};

/// The parameters of a recurrence that stay, each by the place it was written at, in the order they then stand:
/// the step first.
type Kept = Vec<usize>;

/// `body` with each statement `over` gives another for that other, at any depth.
fn rewritten(body: &Body, over: &dyn Fn(&Statement) -> Option<Statement>) -> Body {
    body.map_stmts(&mut |stmt| Some(over(stmt).map_or_else(|| stmt.clone(), Arc::new)))
}

/// What a read of a recurrence passes over its new cells, from what it passed over the ones it had.
type Passed = Box<dyn Fn(&[Expression]) -> Exprs>;

/// A recurrence over other cells and what a read of it then passes, where it takes others.
type Other = Option<(Arc<Subroutine>, Passed)>;

/// The step or the seed of a recurrence over other cells, with those, where it can stand over them.
type Part = Option<(Body, Axes)>;

/// `body` with every recurrence it reaches what `over` makes of it and its step, and every call of one passing what
/// `over` says; `body` itself where it holds a value of a step. A recurrence whose seed stands over other cells than
/// its own is left as it is.
fn over_other_cells(
    body: &Body,
    over: &dyn Fn(&Subroutine, &Body) -> Result<Other>,
) -> Result<Body> {
    if holds_a_value_of_a_step(body)? {
        return Ok(body.clone());
    }
    // Each recurrence that changed, by the object it is now.
    let mut moved: HashMap<usize, Passed> = HashMap::new();
    let passing = |body: &Body, moved: &HashMap<usize, Passed>| {
        rewritten(body, &|stmt| match stmt {
            Statement::Call(call) => moved.get(&object(&call.target.0)).map(|passed| {
                Statement::Call(Call {
                    args: passed(&call.args),
                    ..call.clone()
                })
            }),
            _ => None,
        })
    };
    let made = body.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
        let own = passing(&target.body, &moved);
        let fits = target.seed.as_ref().is_some_and(|seed| {
            (seed.value()).is_none_or(|seed| seed.axes.len() + 1 == target.axes.len())
        });
        if fits && let Some((made, passed)) = over(&target, &own)? {
            moved.insert(object(&made), passed);
            return Ok(made);
        }
        target.with_parts(target.axes.clone(), own, target.seed.clone())
    })?;
    Ok(passing(&made, &moved))
}

/// The recurrence `sub`, whose step is `step`, with each read of it a step back passing what `passed` makes of what
/// it passed, and its step and its seed what `part` makes of each: a body, the axes it stands over, and how many
/// parameters of the recurrence stand ahead of the first of those. `None` where `part` makes nothing of one.
fn with_cells(
    sub: &Subroutine,
    step: &Body,
    passed: Passed,
    part: &dyn Fn(&Body, &Axes, usize) -> Result<Part>,
) -> Result<Other> {
    let step = rewritten(step, &|stmt| match stmt {
        Statement::Recur(read) => Some(Statement::Recur(Recur {
            args: passed(&read.args),
            ..read.clone()
        })),
        _ => None,
    });
    let Some((step, axes)) = part(&step, &sub.axes, 0)? else {
        return Ok(None);
    };
    let seed = match &sub.seed {
        Some(Seed::Value(seed)) => {
            let Some((body, axes)) = part(&seed.body, &seed.axes, 1)? else {
                return Ok(None);
            };
            Some(Seed::Value(seed.with_parts(
                axes,
                body,
                seed.seed.clone(),
            )?))
        }
        other => other.clone(),
    };
    let made = Subroutine::new(sub.name, axes, step, sub.result, seed)?;
    Ok(Some((made, passed)))
}

/// `body` with every recurrence it reaches over the cells its reads leave ([`kept_of`]). What a cell is to a step is
/// read off the canonical form of the step: the step the roll writes is in no normal form yet, and its cells could
/// stand in another order once it is.
pub(crate) fn cells_by_their_reads(body: &Body) -> Result<Body> {
    over_other_cells(&canonical_calls(body)?, &|sub, step| {
        let kept = kept_of(sub, step)?;
        if kept.iter().copied().eq(0..sub.axes.len()) {
            return Ok(None);
        }
        // A cell that goes is the one value it has, wherever the step or the seed reads it.
        let part = |body: &Body, axes: &Axes, ahead: usize| {
            let gone = (0..axes.len()).filter(|at| !kept.contains(&(at + ahead)));
            let gone = gone.map(|at| (axes[at].name, Expression::int(0))).collect();
            let axes = kept[ahead..].iter().map(|at| axes[at - ahead].clone());
            Ok(Some((body.substitute(&gone), axes.collect())))
        };
        let own = kept.clone();
        let passed: Passed = Box::new(move |args| own.iter().map(|at| args[*at].clone()).collect());
        with_cells(sub, step, passed, &part)
    })
}

/// Whether `body` holds a value of a step anywhere: a subroutine that reads a recurrence it does not hold, or a call
/// that names one.
fn holds_a_value_of_a_step(body: &Body) -> Result<bool> {
    let mut open = false;
    let look = |body: &Body, open: &mut bool| {
        body.walk(&mut |here| {
            if let Statement::Call(call) = &**here.stmt() {
                *open |= call.recur.is_some() || call.target.open.is_some();
            }
        })
    };
    look(body, &mut open);
    body.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
        look(&target.body, &mut open);
        open |= target.open.is_some();
        Ok(target)
    })?;
    Ok(open)
}

/// `body` with two cells of a recurrence that its step and its seed read only together one cell, and every call of
/// it passing the one. A parameter is a coordinate: `X[t, 4 * a + b]` with `b` over four values reads one cell of
/// sixteen, as the loops of a nest read only together are one loop ([`super::digits`]). The step reads the state a
/// step back at the two as they stand, which is at the one. A call passes `4 * a + b` for whatever it passed for the
/// two. Cells some read takes apart stay two.
pub(crate) fn cells_read_together(body: &Body) -> Result<Body> {
    let made = over_other_cells(body, &|sub, step| {
        let cells = 1..sub.axes.len();
        let pairs = (cells.clone()).flat_map(|high| cells.clone().map(move |low| (high, low)));
        for (high, low) in pairs.filter(|(high, low)| high != low) {
            let (outer, inner) = (sub.axes[high].name, sub.axes[low].name);
            let extents = [high, low].map(|at| sub.axes[at].extent.as_static());
            let [Some(taken), Some(by)] = extents else {
                continue;
            };
            let as_they_stand = |stmt: &Arc<Statement>| match &**stmt {
                Statement::Recur(read) => [(high, outer), (low, inner)]
                    .iter()
                    .all(|(at, name)| read.args.get(*at).and_then(|e| e.as_var()) == Some(name)),
                _ => true,
            };
            if !read_together(step, (outer, taken), (inner, by))
                || !step.iter_stmts().iter().all(as_they_stand)
            {
                continue;
            }
            let part = |body: &Body, axes: &Axes, ahead: usize| {
                let (high, low) = (high - ahead, low - ahead);
                let one = joined_whole(body, &axes[high], &axes[low], &SimplifyCtx::empty())?;
                Ok(one.map(|(read, one)| {
                    let mut axes = axes.to_vec();
                    axes[high] = one;
                    axes.remove(low);
                    (read, axes.into())
                }))
            };
            let passed: Passed = Box::new(move |args| {
                let mut args = args.to_vec();
                let taken = Expression::binary(
                    Operation::Multiply,
                    Expression::int(by),
                    args[high].clone(),
                );
                args[high] = Expression::binary(Operation::Add, taken, args[low].clone());
                args.remove(low);
                args.into()
            });
            if let Some(found) = with_cells(sub, step, passed, &part)? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    })?;
    match made.ptr_eq(body) {
        true => Ok(made),
        // A recurrence over three cells read together is two cells after one pass.
        false => cells_read_together(&made),
    }
}

/// The parameters of the recurrence `sub`, whose step is `body`, that stay: the step, then each cell of more than
/// one value, in the order of what each is to the step. A cell is told with each read of the recurrence passing the
/// step and that cell alone: where a cell stands in a read is the order asked for here, and no part of what the cell
/// is. Cells that are one thing to the step keep the order they were written in.
fn kept_of(sub: &Subroutine, body: &Body) -> Result<Kept> {
    let cells: Vec<usize> = (1..sub.axes.len())
        .filter(|at| sub.axes[*at].extent.as_static() != Some(1))
        .collect();
    let named: Vec<Name> = cells.iter().map(|at| sub.axes[*at].name).collect();
    // What starts the walk reads the cells too: cells that are one thing to the step stand by what each is to it.
    let start = match &sub.seed {
        Some(Seed::Value(seed)) => Some(seed),
        _ => None,
    };
    let unkeyed = |_: &Name| Key::None;
    let mut roles = Vec::with_capacity(cells.len());
    for (place, at) in cells.iter().enumerate() {
        let started = match start {
            Some(seed) => {
                let named: Vec<Name> = cells.iter().map(|at| seed.axes[at - 1].name).collect();
                role(&seed.body, Some(seed.result), &named, place, &[], &unkeyed)?
            }
            None => None,
        };
        let alone = rewritten(body, &|stmt| match stmt {
            Statement::Recur(read) if read.args.len() == sub.axes.len() => {
                Some(Statement::Recur(Recur {
                    args: [read.args[0].clone(), read.args[*at].clone()].into(),
                    ..read.clone()
                }))
            }
            _ => None,
        });
        let step = [sub.axes[0].name];
        let stepped = role(&alone, Some(sub.result), &named, place, &step, &unkeyed)?;
        roles.push((stepped, started));
    }
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by_cached_key(|place| roles[*place].clone());
    Ok(std::iter::once(0)
        .chain(order.into_iter().map(|place| cells[place]))
        .collect())
}
