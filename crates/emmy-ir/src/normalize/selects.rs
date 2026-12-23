//! Building a select: the choice of the values of some arms, and a statement given others in its place. What reads
//! a select as written builds one with these.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::{assign, with_bodies};
use crate::Name;
use crate::body::Body;
use crate::dtype::{DType, promote};
use crate::expr::Expression;
use crate::statement::*;

/// The select `name` of `arms`, each with the test it is taken under, with the values it picks from defined ahead of
/// it: a literal and what an arm computes say the type `dtype` of the choice, and a value the choice's type does not
/// hold as it is (an integer of another type, a float of more bits, any float in an integer choice) is converted ahead
/// of it, so a branch that is all that is left of an operation is at the type the operation gave.
pub(crate) fn choice(
    name: Name,
    arms: impl Iterator<Item = (Expression, Expression)>,
    dtype: DType,
    types: &HashMap<Name, DType>,
    taken: &mut HashSet<Name>,
) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    let mut branches: Vec<SelectBranch> = Vec::new();
    for (select, arm) in arms {
        let other = |name: &Name| {
            types.get(name).is_some_and(|held| {
                let wider = !held.is_whole()
                    && !dtype.is_whole()
                    && promote(None, &[*held, dtype]) == dtype;
                *held != dtype && !wider
            })
        };
        let held = (arm.as_var()).filter(|held| !other(held));
        let value = held.copied().unwrap_or_else(|| fresh(&name, taken));
        if arm.as_literal().is_some() {
            out.push(Arc::new(Statement::Let(Let {
                name: value,
                value: arm,
                dtype: Some(dtype),
            })));
        } else if held.is_none() {
            out.push(assign(&value, arm, Some(dtype)));
        }
        branches.push(SelectBranch { value, select });
    }
    out.push(Arc::new(Statement::Select(Select {
        name,
        branches: branches.into(),
    })));
    Body::new(out)
}

/// `body` with each statement `by` gives others for those others.
pub(crate) fn spliced(body: &Body, by: &mut dyn FnMut(&Arc<Statement>) -> Option<Body>) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies = nested.iter().map(|child| spliced(child, by)).collect();
            out.push(with_bodies(stmt, bodies));
            continue;
        }
        match by(stmt) {
            Some(others) => out.extend(others.stmts().iter().cloned()),
            None => out.push(stmt.clone()),
        }
    }
    body.rebuilt(out)
}
