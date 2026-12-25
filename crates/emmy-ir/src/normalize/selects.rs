//! A select is one list of branches, each a value and the test it is taken under, read in order: the first whose test
//! holds is the value, and the last is taken where none before it is. Reading a select is reading that list, through
//! any select a branch binds ([`selects_read_through`]); the simplification of a select writes the list back
//! (`simplify::decided`), and a list of one branch is its value (`fold_trivial_selects`).
//!
//! Beside the reading stand the builders of a select: the choice of the values of some arms, and a statement given
//! others in its place.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::{assign, inner_ctx, with_bodies};
use crate::Name;
use crate::body::Body;
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx};
use crate::statement::*;
use crate::types::given_types;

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

/// A choice read as its list: the branches ahead of the last, and the value the last binds.
type List = (Vec<SelectBranch>, Name);

/// What the reading of a body has in scope: each choice as its list, each value that is an integer of coordinates
/// as the expression it is, and the ranges of the coordinates.
#[derive(Clone, Default)]
struct Scope {
    lists: HashMap<Name, List>,
    integers: HashMap<Name, Expression>,
    ctx: SimplifyCtx,
}

impl Scope {
    /// The list of the statement `stmt`: a select's branches, and of a value that is a choice of two others
    /// (`t ? a : b`) the first where its test holds and the other where it fails. `plain` says whether the value
    /// says no type but the one its operands give it: one that does is converted, and is no choice of the two as
    /// they stand.
    fn list_of(&self, stmt: &Statement, plain: &dyn Fn() -> bool) -> Option<(Name, List)> {
        match stmt {
            Statement::Select(select) => {
                let (last, ahead) = select.branches.split_last()?;
                Some((select.name, (ahead.to_vec(), last.value)))
            }
            Statement::Assign(made) => {
                let (test, [one, other]) = made.value.choice()?;
                let (value, end) = (*one.as_var()?, *other.as_var()?);
                let select = test.substitute(&self.integers);
                plain().then(|| (made.name, (vec![SelectBranch { value, select }], end)))
            }
            _ => None,
        }
    }

    /// The select `select` as one list: each test with the integers it names spelled out, and each branch that
    /// binds a choice in scope that choice's branches in its place.
    fn read(&self, select: &Select) -> Vec<SelectBranch> {
        let last = select.branches.len().saturating_sub(1);
        let mut branches: Vec<SelectBranch> = Vec::new();
        for (at, branch) in select.branches.iter().enumerate() {
            let test = branch.select.substitute(&self.integers);
            let (ahead, value) = match self.lists.get(&branch.value) {
                Some((ahead, end)) => (&ahead[..], *end),
                None => (&[][..], branch.value),
            };
            branches.extend(ahead.iter().map(|taken| SelectBranch {
                value: taken.value,
                select: match at == last {
                    true => taken.select.clone(),
                    false => {
                        let (test, own) = (test.clone(), taken.select.clone());
                        Expression::binary(Operation::LogicalAnd, test, own)
                    }
                },
            }));
            branches.push(SelectBranch {
                value,
                select: test,
            });
        }
        branches
    }
}

/// `body` with each select read as one list of branches. A branch that binds a choice in scope, a select or a value
/// that is a choice of two others, is that choice's branches in its place, each taken where its own test and the
/// branch's both hold. Where the branch's test holds the first of them that holds is what the choice it bound picks,
/// and where it fails none of them holds. The last branch of a choice is taken wherever no other is, so the last of
/// those taken in reads the branch's test alone, and those taken in for a last branch read their own. The choice a
/// branch bound stays for what else reads it.
///
/// A test is read through the values it names: one that is an integer of coordinates, a sum of them or a comparison
/// a choice was given by, is spelled out in the test. The simplifier and the canonical spelling of a condition read
/// coordinates, so a test says the same whether it was written in a branch or named ahead of it.
pub(crate) fn selects_read_through(body: &Body) -> Body {
    type Plain<'a> = &'a dyn Fn(&Arc<Statement>) -> bool;
    fn scope(body: &Body, outer: &Scope, plain: Plain) -> Body {
        let mut held = outer.clone();
        let read = |given: &Arc<Statement>| {
            let says_none = || plain(given);
            let nested = given.nested();
            let mut stmt = match nested.is_empty() {
                true => given.clone(),
                false => {
                    let ctx = inner_ctx(&held.ctx, given);
                    let inner = Scope {
                        ctx,
                        ..held.clone()
                    };
                    let bodies = nested.iter().map(|b| scope(b, &inner, plain));
                    with_bodies(given, bodies.collect())
                }
            };
            for name in stmt.defines() {
                held.lists.remove(&name);
                held.integers.remove(&name);
            }
            if let Statement::Select(select) = &*stmt {
                let branches = held.read(select);
                if branches[..] != select.branches[..] {
                    let (name, branches) = (select.name, branches.into());
                    stmt = Arc::new(Statement::Select(Select { name, branches }));
                }
            }
            if let Some((name, list)) = held.list_of(&stmt, &says_none) {
                held.lists.insert(name, list);
            }
            if let Statement::Assign(made) = &*stmt {
                let value = made.value.substitute(&held.integers);
                if value.has_range(&held.ctx) && says_none() {
                    held.integers.insert(made.name, value);
                }
            }
            stmt
        };
        let stmts = body.stmts().iter().map(read).collect();
        body.rebuilt(stmts)
    }
    let plain = says_no_type(body);
    scope(body, &Scope::default(), &plain)
}

/// Whether a statement of `body` says no type but the one its operands give it: one that says another converts.
pub(crate) fn says_no_type(body: &Body) -> impl Fn(&Arc<Statement>) -> bool + '_ {
    let given = OnceCell::new();
    move |stmt| match stmt.dtype() {
        None => true,
        said => {
            given
                .get_or_init(|| given_types(body))
                .get(&Arc::as_ptr(stmt))
                == said
        }
    }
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
