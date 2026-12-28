//! A kernel as it came: the entry points of the normal form with no step of a writer in them.
//!
//! The writer of a Loop IR body may guess, and a body it gets wrong is refused and the kernel compiled as it came.
//! So a kernel as it came is always right, and it is the first writer: its expressions simplified, nothing turned,
//! joined, shared or named. Each real step of the writer goes in behind the check of a written body. What is here
//! besides is mechanical: a call is the body of its subroutine at the call's arguments, and the value a store
//! writes is a subroutine of the cell it is stored at.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::simplify::simplify_body;
use super::with_bodies;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::Exprs;
use crate::statement::*;
use crate::{Name, Result};

/// Whether `sub` is a plain value of its parameters: no recurrence, and no value of a step of one.
fn plain_value(sub: &Subroutine) -> bool {
    sub.seed.is_none() && sub.open.is_none()
}

/// Every name `body` holds, and those of the subroutines it reaches.
fn names_in(body: &Body, out: &mut HashSet<Name>) {
    out.extend(body.defined().iter().copied());
    out.extend(body.free().iter().copied());
    out.extend(body.axis_names().iter().copied());
}

struct Expansion {
    taken: HashSet<Name>,
    count: usize,
}

impl Expansion {
    fn fresh(&mut self, name: Name) -> Name {
        loop {
            self.count += 1;
            let fresh = Name::new(&format!("{name}__c{}", self.count));
            if self.taken.insert(fresh) {
                return fresh;
            }
        }
    }

    fn scope(&mut self, body: &Body) -> Result<Body> {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if !nested.is_empty() {
                let mut bodies = Vec::with_capacity(nested.len());
                for inner in &nested {
                    bodies.push(self.scope(inner)?);
                }
                out.push(with_bodies(stmt, bodies));
                continue;
            }
            let Statement::Call(call) = &**stmt else {
                out.push(stmt.clone());
                continue;
            };
            let sub = &call.target.0;
            if call.recur.is_some() || !plain_value(sub) {
                out.push(stmt.clone());
                continue;
            }
            // The body of the subroutine under names of its own, its result under the call's name, at the
            // arguments of the call.
            let mut own: HashMap<Name, Name> = HashMap::new();
            let held: Vec<Name> = (sub.body.defined().iter())
                .chain(sub.body.axis_names().iter())
                .copied()
                .collect();
            for name in held {
                if name != sub.result && !own.contains_key(&name) {
                    own.insert(name, self.fresh(name));
                }
            }
            own.insert(sub.result, call.name);
            let at: HashMap<Name, Expression> = (sub.params().into_iter())
                .zip(call.args.iter().cloned())
                .collect();
            let placed: Vec<Arc<Statement>> = (sub.body.stmts().iter())
                .map(|inner| Statement::substitute(&Statement::rename(inner, &own), &at))
                .collect();
            // What it calls in turn is expanded the same way.
            let placed = self.scope(&Body::new(placed))?;
            out.extend(placed.stmts().iter().cloned());
        }
        Ok(body.rebuilt(out))
    }
}

/// `body` with each call of a plain value expanded: the body of the subroutine in place of the call, at the call's
/// arguments. A recurrence's call stays, since its steps are a loop.
pub(super) fn expand_calls(body: &Body) -> Result<Body> {
    let mut taken = HashSet::new();
    names_in(body, &mut taken);
    body.map_reached(&mut |sub| {
        names_in(&sub.body, &mut taken);
        taken.insert(sub.name);
        Ok::<_, crate::Error>(sub)
    })?;
    Expansion { taken, count: 0 }.scope(body)
}

/// `body` with every plain value computed where it is read, and its expressions simplified.
pub(super) fn written_out(body: &Body) -> Result<Body> {
    simplify_body(&expand_calls(body)?)
}

/// A store with the loops around it and the statements ahead of it at each level.
type Store = (Write, Vec<Loop>, Vec<Arc<Statement>>);

/// The value `body` stores to `output`, as a subroutine of the cell, and the cell it is stored at. `None` where
/// `body` does not store `output` once under plain loops, one loop for each coordinate of the cell: an index that
/// is no loop and no number, a loop the index does not name, and a store under a test are not read here.
pub(super) fn stored_subroutine(
    body: &Body,
    output: Name,
) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    /// The stores of `output` in `scope`, each with the loops around it and the statements ahead of it at each level.
    fn stores(
        scope: &Body,
        output: Name,
        around: &mut Vec<Loop>,
        ahead: &mut Vec<Arc<Statement>>,
        found: &mut Vec<Store>,
        plain: &mut bool,
    ) {
        let held = ahead.len();
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) if write.output == output => {
                    found.push((write.clone(), around.clone(), ahead.clone()));
                }
                Statement::Write(_) => {}
                Statement::Loop(l) => {
                    around.push(l.clone());
                    stores(&l.body, output, around, ahead, found, plain);
                    around.pop();
                    // A loop that stores nothing may hold a value the store reads: a sum.
                    if Body::new(vec![stmt.clone()]).writes().is_empty() {
                        ahead.push(stmt.clone());
                    }
                }
                other if !other.nested().is_empty() => {
                    // A store under a test is no value of its cell alone.
                    if (Body::new(vec![stmt.clone()]).writes().iter()).any(|held| {
                        match &**held.stmt() {
                            Statement::Write(write) => write.output == output,
                            _ => false,
                        }
                    }) {
                        *plain = false;
                    }
                    ahead.push(stmt.clone());
                }
                _ => ahead.push(stmt.clone()),
            }
        }
        ahead.truncate(held);
    }
    let (mut found, mut plain) = (Vec::new(), true);
    stores(
        body,
        output,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut found,
        &mut plain,
    );
    let [(write, around, ahead)] = &found[..] else {
        return Ok(None);
    };
    let [value] = &write.values[..] else {
        return Ok(None);
    };
    if !plain || write.atomic || around.iter().any(|l| l.step.is_some()) {
        return Ok(None);
    }
    // One parameter for each entry of the cell: the loop the entry names, or one position where it is a number.
    let mut axes: Vec<Arc<Axis>> = Vec::with_capacity(write.index.len());
    let mut named: HashSet<Name> = HashSet::new();
    for (at, entry) in write.index.iter().enumerate() {
        match (entry.as_var(), entry.int_literal()) {
            (Some(name), _) => {
                let Some(l) = around.iter().find(|l| l.axis.name == *name) else {
                    return Ok(None);
                };
                if !named.insert(*name) {
                    return Ok(None);
                }
                axes.push(l.axis.clone());
            }
            (None, Some(number)) if number >= 0 => {
                axes.push(Axis::new(
                    &format!("_p{at}"),
                    Dim::static_(number + 1),
                    None,
                ));
            }
            _ => return Ok(None),
        }
    }
    if around.iter().any(|l| !named.contains(&l.axis.name)) {
        return Ok(None);
    }
    let cone = Body::new(ahead.clone()).cone(&[*value])?;
    if cone.has_side_effects() || !cone.definitions().contains_key(value) {
        return Ok(None);
    }
    let target = Subroutine::new(Name::new("_stored"), axes.into(), cone, *value, None)?;
    Ok(Some((target, write.index.clone())))
}
