//! The loops of a kernel, shared along the values it computes more than once.
//!
//! Fusion writes the text of a value into each place that reads it. A buffer ties the loops that move along one of its
//! coordinates, and a value that was written in twice has no buffer: two nests that compute it are tied by nothing but
//! what its loads say, so the nest of an output may take the wrong loop of the nest beside it, or run a third loop
//! over what the second already computed.
//!
//! So the repeated values are named first, by the reading a cut takes ([`reductions_outlined`]): a value two places
//! compute is one subroutine and a call at each. A subroutine with one call is written back in its place, so its
//! loops stand in the kernel. The loops are then shared with a call tying the loops of its arguments, as a load ties
//! those of its index ([`Reading::tie`](super::Reading::tie)), and a call that a scope then holds twice is one
//! value. The calls are written out again behind that: a schedule is made on a kernel with none.
//!
//! The reading stands where it has fewer loops than the kernel shared as it is written, and where the key says it is
//! the kernel. A kernel with a recurrence, a call or a loop that goes on from another is read as it is written.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::super::outline::reductions_outlined;
use super::super::plain::expand_calls_but;
use super::super::with_bodies;
use crate::body::Body;
use crate::statement::*;
use crate::{Name, Result};

/// How many statements a run of the key may take, as a compile takes a key.
const KEY_LIMIT: u64 = 2_000_000;

/// How many loops `body` holds, at any depth.
fn loops(body: &Body) -> usize {
    let is_loop = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Loop(_));
    body.iter_stmts()
        .iter()
        .filter(|stmt| is_loop(stmt))
        .count()
}

/// `body` with its loops shared along its repeated values, where that leaves fewer loops than `written`, the kernel
/// with its loops shared as it is written, and is the same kernel by its key.
pub(super) fn along_calls(body: &Body, written: &Body) -> Option<Body> {
    let as_written = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Call(_) | Statement::Recur(_) => false,
        Statement::Loop(l) => l.seed,
        _ => true,
    };
    if !body.iter_stmts().iter().all(as_written) {
        return None;
    }
    let named = reductions_outlined(body).ok()?;
    // A subroutine with one call names nothing that is computed twice.
    let mut calls: HashMap<usize, usize> = HashMap::new();
    let mut within = vec![named.clone()];
    while let Some(body) = within.pop() {
        for stmt in body.iter_stmts() {
            if let Statement::Call(call) = &*stmt {
                let target = &call.target.0;
                let count = calls.entry(Arc::as_ptr(target) as usize).or_default();
                *count += 1;
                if *count == 1 {
                    within.push(target.body.clone());
                }
            }
        }
    }
    calls.retain(|_, count| *count > 1);
    let tied =
        super::as_written(&expand_calls_but(&named, calls.into_keys().collect()).ok()?).ok()?;
    let once = calls_once(&tied, &[]);
    let read = super::as_written(&expand_calls_but(&once, HashSet::new()).ok()?).ok()?;
    if loops(&read) >= loops(written) {
        return None;
    }
    let key = |body: &Body| {
        crate::fingerprint::key(body, KEY_LIMIT)
            .ok()
            .map(|found| found.key)
    };
    let own = key(body)?;
    (key(&read) == Some(own)).then_some(read)
}

/// A call by the subroutine it is of and the text of its arguments, and the name that holds its value.
type Held = ((usize, Vec<String>), Name);

/// `body` with one value for a call that a scope holds twice, or holds behind the same call of a scope around it:
/// the later one is gone, and what read it reads the first. `around` are the calls ahead in the scopes around.
fn calls_once(body: &Body, around: &[Held]) -> Body {
    let mut held: Vec<Held> = around.to_vec();
    let mut names: HashMap<Name, Name> = HashMap::new();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.stmts().len());
    for stmt in body.stmts() {
        let stmt = Statement::rename(stmt, &names);
        if let Statement::Call(call) = &*stmt
            && call.recur.is_none()
        {
            let args = call.args.iter().map(|arg| arg.text()).collect();
            let of = (Arc::as_ptr(&call.target.0) as usize, args);
            match held.iter().find(|(other, _)| *other == of) {
                Some((_, first)) => {
                    names.insert(call.name, *first);
                    continue;
                }
                None => held.push((of, call.name)),
            }
        }
        let nested = stmt.nested();
        out.push(match nested.is_empty() {
            true => stmt,
            false => {
                let bodies = nested.iter().map(|inner| calls_once(inner, &held));
                with_bodies(&stmt, bodies.collect())
            }
        });
    }
    body.rebuilt(out)
}
