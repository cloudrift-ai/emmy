//! A select is one list of branches, each a value and the test it is taken under, read in order: the first whose test
//! holds is the value, and the last is taken where none before it is. Reading a select is reading that list, through
//! any select a branch binds ([`selects_read_through`]); the simplification of a select writes the list back
//! (`simplify::decided`), and a list of one branch is its value (`fold_trivial_selects`).
//!
//! Beside the reading stand the builders of a select: the choice of the values of some arms, and a statement given
//! others in its place.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::{assign, with_bodies};
use crate::Name;
use crate::body::Body;
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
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

/// `body` with each select read as one list of branches: a branch that binds a select in scope is that select's
/// branches in its place, each taken where its own test and the branch's both hold. Where the branch's test holds
/// the first of them that holds is what the select it bound picks, and where it fails none of them holds. The last
/// branch of a select is taken wherever no other is, so the last of those taken in reads the branch's test alone,
/// and those taken in for a last branch read their own. The select a branch bound stays for what else reads it.
pub(crate) fn selects_read_through(body: &Body) -> Body {
    fn scope(body: &Body, held: &HashMap<Name, Arc<[SelectBranch]>>) -> Body {
        let mut held = held.clone();
        let read = |stmt: &Arc<Statement>| {
            let nested = stmt.nested();
            let stmt = match nested.is_empty() {
                true => stmt.clone(),
                false => with_bodies(stmt, nested.iter().map(|b| scope(b, &held)).collect()),
            };
            for name in stmt.defines() {
                held.remove(&name);
            }
            let Statement::Select(select) = &*stmt else {
                return stmt;
            };
            let last = select.branches.len().saturating_sub(1);
            let mut branches: Vec<SelectBranch> = Vec::new();
            for (at, branch) in select.branches.iter().enumerate() {
                let Some(bound) = held.get(&branch.value) else {
                    branches.push(branch.clone());
                    continue;
                };
                for (place, taken) in bound.iter().enumerate() {
                    let select = match (at == last, place + 1 == bound.len()) {
                        (true, _) => taken.select.clone(),
                        (false, true) => branch.select.clone(),
                        (false, false) => Expression::binary(
                            Operation::LogicalAnd,
                            branch.select.clone(),
                            taken.select.clone(),
                        ),
                    };
                    let value = taken.value;
                    branches.push(SelectBranch { value, select });
                }
            }
            let branches: Arc<[SelectBranch]> = branches.into();
            held.insert(select.name, branches.clone());
            if branches.len() == select.branches.len() {
                return stmt;
            }
            let name = select.name;
            Arc::new(Statement::Select(Select { name, branches }))
        };
        let stmts = body.stmts().iter().map(read).collect();
        body.rebuilt(stmts)
    }
    scope(body, &HashMap::new())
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
