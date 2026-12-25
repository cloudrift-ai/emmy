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

use super::outline::substituted;
use crate::body::{Body, Seed, Subroutine};
use crate::expr::Expression;
use crate::field::Axes;
use crate::numbering::{Key, role};
use crate::statement::*;
use crate::{Name, Result};

/// The parameters of a recurrence that stay, each by the place it was written at, in the order they then stand:
/// the step first.
type Kept = Vec<usize>;

fn object(sub: &Arc<Subroutine>) -> usize {
    Arc::as_ptr(sub) as usize
}

/// `body` with each statement `over` gives another for that other, at any depth; `body` itself where it gives none.
fn rewritten(body: &Body, over: &dyn Fn(&Statement) -> Option<Statement>) -> Body {
    let mut found = false;
    let made = body.map_stmts(&mut |stmt| {
        Some(match over(stmt) {
            Some(other) => {
                found = true;
                Arc::new(other)
            }
            None => stmt.clone(),
        })
    });
    if found { made } else { body.clone() }
}

/// `body` with every recurrence it reaches over the cells its reads leave ([`kept_of`]), and every call of one
/// passing those.
pub(crate) fn cells_by_their_reads(body: &Body) -> Result<Body> {
    // A value of a step anywhere: a subroutine that reads a recurrence it does not hold, or a call that names one.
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
    if open {
        return Ok(body.clone());
    }
    // Each recurrence that changed, by the object it is now, with the parameters it kept.
    let mut moved: HashMap<usize, Kept> = HashMap::new();
    let passing = |body: &Body, moved: &HashMap<usize, Kept>| {
        rewritten(body, &|stmt| match stmt {
            Statement::Call(call) => moved.get(&object(&call.target.0)).map(|kept| {
                let args = kept.iter().map(|at| call.args[*at].clone());
                Statement::Call(Call {
                    args: args.collect(),
                    ..call.clone()
                })
            }),
            _ => None,
        })
    };
    let made = body.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
        let own = passing(&target.body, &moved);
        let cells = target.axes.len().saturating_sub(1);
        let seed = target.seed.as_ref().filter(|seed| match seed {
            Seed::Value(seed) => seed.axes.len() == cells,
            Seed::Number(_) => true,
        });
        let given: Kept = (0..target.axes.len()).collect();
        let kept = match seed {
            Some(_) => kept_of(&target, &own)?,
            None => given.clone(),
        };
        if kept == given {
            return target.with_parts(target.axes.clone(), own, target.seed.clone());
        }
        // A cell that goes is the one value it has, wherever the step or the seed reads it.
        let gone = |axes: &Axes, by: usize| -> HashMap<Name, Expression> {
            let stay = |at: &usize| kept.contains(&(at + by));
            let left = (0..axes.len()).filter(|at| !stay(at));
            left.map(|at| (axes[at].name, Expression::int(0))).collect()
        };
        let own = substituted(&own, &gone(&target.axes, 0));
        let own = rewritten(&own, &|stmt| match stmt {
            Statement::Recur(read) => Some(Statement::Recur(Recur {
                args: kept.iter().map(|at| read.args[*at].clone()).collect(),
                ..read.clone()
            })),
            _ => None,
        });
        let seed = match &target.seed {
            Some(Seed::Value(seed)) => {
                let axes: Vec<_> = kept[1..]
                    .iter()
                    .map(|at| seed.axes[at - 1].clone())
                    .collect();
                let body = substituted(&seed.body, &gone(&seed.axes, 1));
                Some(Seed::Value(seed.with_parts(
                    axes.into(),
                    body,
                    seed.seed.clone(),
                )?))
            }
            other => other.clone(),
        };
        let axes: Vec<_> = kept.iter().map(|at| target.axes[*at].clone()).collect();
        let made = target.with_parts(axes.into(), own, seed)?;
        moved.insert(object(&made), kept);
        Ok(made)
    })?;
    Ok(passing(&made, &moved))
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
