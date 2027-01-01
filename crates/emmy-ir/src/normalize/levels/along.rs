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
//! those of its index ([`Reading::tie`](super::Reading::tie)). The calls are written out again behind that, each
//! value once in the scope that now reads it twice ([`expand_calls_but`]): a schedule is made on a kernel with none.
//!
//! Of the two readings that one stands in which fewer folds are in a loop they do not read, where each trip computes
//! them again ([`folds_again`]), and of two alike in that the one with fewer loops. Where they are alike in both, the
//! kernel is read as it is written.
//!
//! A kernel that loads a buffer it stores is read as it is written: a value computed where it is read is another one
//! behind a store of what it loads. So is a kernel that holds a call already.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::super::outline::reductions_outlined;
use super::super::plain::expand_calls_but;
use super::{as_written, folds_again};
use crate::Result;
use crate::body::Body;
use crate::statement::*;

/// `body` with its loops shared along its repeated values, where that is the better reading than `written`, the kernel
/// with its loops shared as it is written.
pub(super) fn along_calls(body: &Body, written: &Body) -> Result<Option<Body>> {
    let (loads, stores) = body.buffers();
    let calls = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Call(_));
    if loads.iter().any(|buffer| stores.contains(buffer)) || body.iter_stmts().iter().any(calls) {
        return Ok(None);
    }
    let named = reductions_outlined(body)?;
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
    if calls.is_empty() {
        return Ok(None);
    }
    let tied = as_written(&expand_calls_but(&named, calls.into_keys().collect())?)?;
    let read = as_written(&expand_calls_but(&tied, HashSet::new())?)?;
    let order = |body: &Body| (folds_again(body), body.loops().len());
    Ok((order(&read) < order(written)).then_some(read))
}
