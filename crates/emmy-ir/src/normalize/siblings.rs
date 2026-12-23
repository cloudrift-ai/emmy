//! Sibling reduce loops: the loops of one scope that walk one range are one loop wherever none waits on another. Which
//! loop of the source held a reduction says nothing: one that could stand ahead of the others of its loop does.

use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use super::{distinct_names, with_bodies};
use crate::body::{Body, free_names, ordered_sibling_defs};
use crate::statement::*;
use crate::{Name, Result};

/// `stmt`, a loop with each reduction it folds in a loop of its own, and what it stores last, with what that reads.
pub(super) fn reductions_apart(stmt: &Arc<Statement>) -> Result<Vec<Arc<Statement>>> {
    let parts = match &**stmt {
        Statement::Loop(l) if l.is_reduce() => reductions(&l.body)?,
        _ => Vec::new(),
    };
    Ok(match parts.is_empty() {
        true => vec![stmt.clone()],
        false => (parts.into_iter())
            .map(|body| with_bodies(stmt, vec![body]))
            .collect(),
    })
}

/// `body` with every reduction of the loops `of` says in a loop of its own, at every depth, each value named once:
/// `body` itself where each has one.
pub(super) fn every_reduction_apart(body: &Body, of: &dyn Fn(&Loop) -> bool) -> Result<Body> {
    fn scope(body: &Body, of: &dyn Fn(&Loop) -> bool) -> Result<Body> {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let parts = match &**stmt {
                Statement::Loop(l) if of(l) => reductions_apart(stmt)?,
                _ => vec![stmt.clone()],
            };
            for part in parts {
                let nested = part.nested();
                let nested = nested.iter().map(|child| scope(child, of));
                let nested = nested.collect::<Result<Vec<Body>>>()?;
                out.push(with_bodies(&part, nested));
            }
        }
        Ok(body.rebuilt(out))
    }
    let apart = scope(body, of)?;
    Ok(match apart == *body {
        true => body.clone(),
        false => distinct_names(&apart),
    })
}

/// The statements of each reduction a loop over `body` folds, the ones that read one another while they run as one, and
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none where they
/// are one or a loop or a test inside the body folds a state.
fn reductions(body: &Body) -> Result<Vec<Body>> {
    let states = body.escaping_states();
    let folds = |stmt: &Statement| {
        stmt.defines()
            .into_iter()
            .filter(|name| states.contains(name))
    };
    // What a statement folds counts at any depth: a loop or a test that updates a state inside it folds it too, and the
    // loop that holds it stays whole. Where every update is a statement of this body, the updates of one state are
    // one reduction.
    let nested = body.stmts().iter().any(|stmt| {
        let deep = ordered_sibling_defs(stmt).into_iter();
        deep.filter(|name| states.contains(name)).count() != folds(stmt).count()
    });
    if nested {
        return Ok(Vec::new());
    }
    let mut order: Vec<Name> = Vec::new();
    for state in body.stmts().iter().flat_map(|stmt| folds(stmt)) {
        if !order.contains(&state) {
            order.push(state);
        }
    }
    let mut parts: Vec<(HashSet<Name>, BTreeSet<usize>)> = Vec::new();
    for state in order {
        // Every update of a total is its, with what each update reads: a total updated twice is one reduction.
        let own: BTreeSet<usize> = (0..body.len())
            .filter(|index| folds(&body.stmts()[*index]).any(|folded| folded == state))
            .collect();
        let read: Vec<Name> = (own.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        let (cone, _) = body.backward_cone(&read);
        let mut held: (HashSet<Name>, BTreeSet<usize>) = (
            cone.iter()
                .flat_map(|member| folds(member.stmt()))
                .chain([state])
                .collect(),
            cone.iter().map(|member| member.index).chain(own).collect(),
        );
        let (joined, apart): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|part| !part.0.is_disjoint(&held.0));
        for part in joined {
            held.0.extend(part.0);
            held.1.extend(part.1);
        }
        parts = apart;
        parts.push(held);
    }
    let stores = |index: &usize| body.stmts()[*index].has_side_effects();
    let mut held: BTreeSet<usize> = (0..body.len()).filter(stores).collect();
    if !held.is_empty() {
        let read: Vec<Name> = (held.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        held.extend(
            body.backward_cone(&read)
                .0
                .iter()
                .map(|member| member.index),
        );
        let loads_back = |index: &usize| {
            let loaded = body.stmts()[*index].external_reads();
            loaded.iter().any(|name| body.buffers().1.contains(name))
        };
        let (with, apart): (Vec<_>, Vec<_>) = (parts.into_iter()).partition(|(states, own)| {
            let mut folded = held.iter().flat_map(|index| folds(&body.stmts()[*index]));
            folded.any(|state| states.contains(&state))
                || own.iter().any(|index| stores(index) || loads_back(index))
        });
        parts = apart;
        let states = with
            .iter()
            .flat_map(|part| part.0.iter().copied())
            .collect();
        held.extend(with.iter().flat_map(|part| part.1.iter()));
        parts.push((states, held));
    }
    if parts.len() < 2 {
        return Ok(Vec::new());
    }
    let of = |(states, held): (HashSet<Name>, BTreeSet<usize>)| {
        let held = held.into_iter().map(|index| body.stmts()[index].clone());
        let states: Vec<Name> = states.into_iter().collect();
        body.rebuilt(held.collect()).pruned(&states)
    };
    parts.into_iter().map(of).collect()
}
