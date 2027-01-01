//! What a body divides a loop's trip by, and the ranges of the loops around an expression: what the reading of a loop in
//! its digits asks ([`crate::fingerprint`]).

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::Name;
use crate::axis::Axis;
use crate::body::Body;
use crate::expr::{Interval, SimplifyCtx};
use crate::solver::digits::divisors_in;
use crate::statement::*;

/// The numbers `body` divides `name` by.
pub(crate) fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx) -> BTreeSet<i64> {
    let mut out = BTreeSet::new();
    let stmts = body.iter_stmts();
    let within = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Loop(l) => Some(&l.axis),
        _ => None,
    });
    let ctx = ranged(within, ctx);
    for stmt in &stmts {
        for read in stmt.own_expressions() {
            divisors_in(&read, name, &ctx, &mut out);
        }
    }
    out
}

/// `ctx` with the range of each of `axes` that has a number of trips.
pub(crate) fn ranged<'a>(
    axes: impl IntoIterator<Item = &'a Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> SimplifyCtx {
    axes.into_iter()
        .fold(ctx.clone(), |ctx, axis| match axis.extent.as_static() {
            Some(extent) => ctx.extend(&axis.name, Interval::new(0, i128::from(extent) - 1), None),
            None => ctx,
        })
}
