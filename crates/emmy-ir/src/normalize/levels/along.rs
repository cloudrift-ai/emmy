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
//! Of the two readings the one that shares more stands: this one where it has fewer loops than the kernel shared as
//! it is written. It has to have the key of that kernel too. The reading of a cut computes a value where it is read,
//! which is another kernel where a store of what the value loads stands between, and the key says so. A kernel with
//! no key, and one that holds a call already, is read as it is written.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::super::outline::reductions_outlined;
use super::super::plain::expand_calls_but;
use super::{as_written, folds_again};
use crate::body::Body;
use crate::statement::*;

/// `body` with its loops shared along its repeated values, where that shares more than `written`, the kernel with its
/// loops shared as it is written, and is the same kernel by its key.
pub(super) fn along_calls(body: &Body, written: &Body) -> Option<Body> {
    // The calls are written out at the end, and one the kernel holds already would be too.
    let is_call = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Call(_));
    if body.iter_stmts().iter().any(is_call) {
        return None;
    }
    // A value computed where it is read is another one behind a store of what it loads.
    let (loads, stores) = body.buffers();
    if loads.iter().any(|buffer| stores.contains(buffer)) {
        return None;
    }
    let t = std::time::Instant::now();
    let named = reductions_outlined(body).ok()?;
    let t1 = t.elapsed();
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
        return None;
    }
    let t2 = t.elapsed();
    let tied = as_written(&expand_calls_but(&named, calls.into_keys().collect()).ok()?).ok()?;
    let t3 = t.elapsed();
    let read = as_written(&expand_calls_but(&tied, HashSet::new()).ok()?).ok()?;
    let t4 = t.elapsed();
    let _ = (folds_again(&read), folds_again(written));
    let t5 = t.elapsed();
    let f = |x: std::time::Duration, y: std::time::Duration| (x - y).as_secs_f64() * 1e3;
    println!(
        "T\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
        t1.as_secs_f64() * 1e3,
        f(t2, t1),
        f(t3, t2),
        f(t4, t3),
        f(t5, t4)
    );
    let order = |body: &Body| (folds_again(body), body.loops().len());
    if order(&read) >= order(written) {
        return None;
    }
    Some(read)
}
