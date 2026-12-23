//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, and an
//! outer free-loop chain takes row-major output storage order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::{assign, substituted, with_bodies};
use crate::Name;
use crate::body::{Body, free_ssa};
use crate::expr::Expression;
use crate::statement::*;

// --- size-one axes ----------------------------------------------------------------------------------------

/// Inline every free loop of extent one, its axis a literal zero.
pub fn drop_size_one_free_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        if let Statement::Loop(l) = &**stmt
            && !l.is_reduce()
            && let Some(only) = l.one_trip()
        {
            return Some(
                l.body
                    .stmts()
                    .iter()
                    .map(|c| at_trip(c, &l.axis.name, &only))
                    .collect(),
            );
        }
        Some(vec![stmt.clone()])
    })
}

/// `stmt` of a loop over `axis` that takes one trip, at the trip `only`: what folds under it folds over its own axes
/// alone.
fn at_trip(stmt: &Arc<Statement>, axis: &Name, only: &Expression) -> Arc<Statement> {
    let stmt = match &**stmt {
        Statement::Accum(a) if a.axes.contains(axis) => {
            let axes = a.axes.iter().filter(|held| *held != axis).copied();
            Arc::new(Statement::Accum(Accum {
                axes: axes.collect(),
                ..a.clone()
            }))
        }
        _ => stmt.clone(),
    };
    let nested = stmt.nested().into_iter();
    let nested: Vec<Body> = nested
        .map(|body| body.map_each(&mut |inner| at_trip(inner, axis, only)))
        .collect();
    let stmt = if nested.is_empty() {
        stmt
    } else {
        with_bodies(&stmt, nested)
    };
    substituted(&stmt, axis, only.clone())
}

/// Whether `stmt` computes or stores values and does nothing else, the reductions inside it among them.
fn computes(stmt: &Statement) -> bool {
    match stmt {
        Statement::Loop(l) => l.body.stmts().iter().all(|inner| computes(inner)),
        Statement::Accum(_) | Statement::Call(_) | Statement::Recur(_) | Statement::Write(_) => {
            true
        }
        _ => stmt.is_pure(),
    }
}

/// Inline a canonical extent-one reduction as its single update, the reductions inside it as they are. The update folds
/// the seed a kernel starts the reduction from into its value, as the loop did (a base names the step's own running
/// value instead), and a read of the accumulator ahead of the update reads the step before, which the one step has none
/// of: the seed, bound by a `Let` the reads ahead are renamed to.
pub fn drop_size_one_reduce_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        if !l.is_reduce() {
            return Some(vec![stmt.clone()]);
        }
        let Some(only) = l.one_trip() else {
            return Some(vec![stmt.clone()]);
        };
        let accums: Vec<&Accum> = l
            .body
            .stmts()
            .iter()
            .filter_map(|m| match &**m {
                Statement::Accum(a) => Some(a),
                _ => None,
            })
            .collect();
        let names: HashSet<&Name> = accums.iter().map(|a| &a.name).collect();
        if names.len() != accums.len() || !l.body.stmts().iter().all(|m| computes(m)) {
            return Some(vec![stmt.clone()]);
        }
        let mut taken = calls::names(&l.body);
        let mut seeds: HashMap<Name, Name> = HashMap::new();
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for a in &accums {
            let read = l.body.stmts().iter().any(|m| {
                !matches!(&**m, Statement::Accum(x) if x.name == a.name)
                    && free_ssa(m).contains(&a.name)
            });
            if !(read || a.base.is_none()) {
                continue;
            }
            let Some(seed) = a.op.seed() else {
                return Some(vec![stmt.clone()]);
            };
            let mut index = 0;
            let bound = loop {
                let candidate = Name::new(&format!("{}__seed{index}", a.name));
                if taken.insert(candidate) {
                    break candidate;
                }
                index += 1;
            };
            seeds.insert(a.name, bound);
            out.push(Arc::new(Statement::Let(Let {
                name: bound,
                value: Expression::float(seed),
                dtype: a.dtype,
            })));
        }
        for member in l.body.stmts() {
            let member = at_trip(member, &l.axis.name, &only);
            let seed = match &*member {
                Statement::Accum(a) => seeds.remove(&a.name),
                _ => None,
            };
            let member = if seeds.is_empty() {
                member
            } else {
                Statement::rename_with(&member, &|name| seeds.get(&name).copied())
            };
            match &*member {
                // The one update folds the value it started from — its base as renamed (the step's own running value,
                // or the seed of a sibling accumulator updated later in the step) or its own bound seed. A seed that IS
                // the op's neutral element (a sum's zero, a product's one) folds away here, whatever the operands'
                // types: the one update is its value, at the accumulator's dtype. A clamped stand-in (a maximum's
                // `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral
                // element.
                Statement::Accum(a) => {
                    let Some(op) = a.op.known() else {
                        return Some(vec![stmt.clone()]);
                    };
                    let combined = match (&a.base, seed) {
                        (Some(base), _) => {
                            Expression::apply(op, vec![Expression::var(base), a.value.clone()])
                        }
                        (None, Some(_))
                            if op.info().neutral.is_some_and(|n| Some(n) == op.seed()) =>
                        {
                            a.value.clone()
                        }
                        (None, Some(seed)) => {
                            Expression::apply(op, vec![Expression::var(&seed), a.value.clone()])
                        }
                        // The first pass bound a seed for every accumulator without a base.
                        (None, None) => return Some(vec![stmt.clone()]),
                    };
                    out.push(assign(&a.name, combined, a.dtype))
                }
                _ => out.push(member),
            }
        }
        Some(out)
    })
}

// --- the free-axis order ----------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A loop over one row is what it does there, whatever it holds: a reduction inside it is no reason to stay.
    #[test]
    fn a_loop_of_one_row_around_a_reduction_is_that_reduction() {
        let normal = |given: &str| text(&normalize_body(&body(given)).unwrap());
        let alone = normal(
            "for i in 0..8:
  for j in 0..4:
    x = load X[i, j, i]
    s <- add(s, x) over j
  u = exp(s)
  O[i] = u",
        );
        let around = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(around, alone);
        // A value it reads off a recurrence is one like any other.
        let walked = |sum: &str| {
            normal(&format!(
                "sub walk(t in 0..8, i in 0..4) -> s seed 1.0:
  f32 x = load X[t, i]
  back = recur(t - 1, i)
  s = x * back
for i in 0..4:
  last = call walk[X](7, i)
{sum}
  O[i] = u"
            ))
        };
        assert_eq!(
            walked(
                "  for k in 2..3 of 8:\n    v = call walk[X](k, i)\n    d = last - v\n    t <- add(t, d) over k\n  u = exp(t)"
            ),
            walked("  v = call walk[X](2, i)\n  d = last - v\n  u = exp(d)")
        );
        // One that goes on from row to row folds over its own axis alone.
        let both = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over k, j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(both, alone);
    }
}
