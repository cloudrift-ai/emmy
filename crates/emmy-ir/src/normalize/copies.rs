//! Copies: the terms of a sum that are one value a step apart are one reduction over the steps.
//!
//! A trace leaves a short loop of the source unrolled, and what the loop gave stands where its copies meet: a sum
//! over the taps of a convolution. The rule for what is a subroutine names the copies, as calls of one subroutine
//! whose arguments differ by a whole number each. Where one sum alone reads them and they stand a step apart from
//! the first to the last, they are the values a loop over the steps adds up. The call in that loop is written out
//! like any other, and the rule reads the kernel again. It is to a sum what the roll is to a chain of steps
//! ([`super::roll`]).
//!
//! A sum alone: copies a product reads stay the calls they are, which is the form every case of them was given.
//! The copies are read of a kernel and never of one subroutine: another body may call the same value.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::fold::read_counts;
use super::{calls, with_bodies};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{Expression, QuasiAffine, SimplifyCtx};
use crate::field::Names;
use crate::statement::*;

/// `body`, a kernel with its repeated work named, with every run of copies a sum reads one reduction over their
/// steps ([`fold`]); `body` itself where it holds none.
pub(crate) fn copies_folded(body: &Body) -> Body {
    let counts = read_counts(body, &HashSet::new());
    let mut taken = calls::names(body);
    let mut found = false;
    let folded = scope(body, &counts, &mut taken, &mut found);
    if found { folded } else { body.clone() }
}

fn scope(
    body: &Body,
    counts: &HashMap<Name, usize>,
    taken: &mut HashSet<Name>,
    found: &mut bool,
) -> Body {
    let mut stmts: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let nested = stmt.nested();
        stmts.push(match nested.is_empty() {
            true => stmt.clone(),
            false => {
                let bodies = nested.iter().map(|b| scope(b, counts, taken, found));
                with_bodies(stmt, bodies.collect())
            }
        });
    }
    while let Some(next) = fold(&stmts, counts, taken) {
        (stmts, *found) = (next, true);
    }
    body.rebuilt(stmts)
}

/// How far the arguments of `later` stand from those of `first`, each a whole number, or `None`.
fn apart(first: &Call, later: &Call) -> Option<Vec<i64>> {
    let ctx = SimplifyCtx::empty();
    let pairs = first.args.iter().zip(later.args.iter());
    pairs
        .map(|(one, other)| {
            let other = QuasiAffine::with_others(other, &ctx)?;
            other
                .plus(&QuasiAffine::with_others(one, &ctx)?, -1)?
                .number()
        })
        .collect()
}

/// `stmts`, the statements of one scope, with the first run of copies it holds added up by a loop, or `None` where
/// it holds none. A run is two calls or more of one subroutine that one sum reads, each once, as terms, and that
/// stand a step apart: the arguments of each are those of the one before and the same whole numbers. The loop runs
/// over the steps from the first, calls the subroutine at each and adds up what it gives; the sum reads that total
/// where it read the calls.
fn fold(
    stmts: &[Arc<Statement>],
    counts: &HashMap<Name, usize>,
    taken: &mut HashSet<Name>,
) -> Option<Vec<Arc<Statement>>> {
    let called = |operand: &Expression| {
        let name = operand.as_var()?;
        let at = stmts.iter().position(|stmt| stmt.defines() == [*name])?;
        match &*stmts[at] {
            Statement::Call(call) if call.recur.is_none() && counts.get(name) == Some(&1) => {
                Some((at, call))
            }
            _ => None,
        }
    };
    for (at, stmt) in stmts.iter().enumerate() {
        let Statement::Assign(reader) = &**stmt else {
            continue;
        };
        let Some((op @ Operation::Add, [_, _])) = reader.value.operation() else {
            continue;
        };
        let operands = reader.value.chain(op);
        let calls: Vec<(usize, &Call)> = operands.iter().filter_map(called).collect();
        for (_, first) in &calls {
            // The copies of this subroutine, each with how far it stands from the first, in the order of the steps.
            let mut run: Vec<(Vec<i64>, usize)> = (calls.iter())
                .filter(|(_, call)| call.target == first.target)
                .filter_map(|(place, call)| Some((apart(first, call)?, *place)))
                .collect();
            run.sort();
            let Some(step) = stepped(&run) else {
                continue;
            };
            let Statement::Call(base) = &*stmts[run[0].1] else {
                continue;
            };
            let axis = fresh(&reader.name, taken);
            let (copy, total) = (fresh(&base.name, taken), fresh(&reader.name, taken));
            let args = base.args.iter().zip(&step).map(|(arg, by)| match by {
                0 => arg.clone(),
                _ => {
                    let moved = Expression::binary(
                        Operation::Multiply,
                        Expression::int(*by),
                        Expression::var(&axis),
                    );
                    Expression::binary(Operation::Add, arg.clone(), moved)
                }
            });
            let call = Statement::Call(Call {
                name: copy,
                args: args.collect(),
                ..base.clone()
            });
            let folded = Statement::Accum(Accum {
                name: total,
                value: Expression::var(&copy),
                op: ElementwiseOp::Known(op),
                dtype: None,
                axes: Names::from([axis]),
                base: None,
            });
            let over = Statement::Loop(Loop {
                axis: Axis::new(&axis, Dim::static_(run.len() as i64), None),
                body: Body::new(vec![Arc::new(call), Arc::new(folded)]),
                unroll: false,
                seed: true,
                unrolled: false,
                range: None,
                step: None,
            });
            let gone: Vec<Name> = run
                .iter()
                .flat_map(|(_, place)| stmts[*place].defines())
                .collect();
            let kept = operands
                .iter()
                .filter(|o| !o.as_var().is_some_and(|name| gone.contains(name)));
            let rest: Vec<Expression> = kept.cloned().chain([Expression::var(&total)]).collect();
            let value = match rest.len() {
                1 => rest[0].clone(),
                _ => Expression::apply(op, rest),
            };
            let reads = Statement::Assign(Assign {
                value,
                ..reader.clone()
            });
            let mut out: Vec<Arc<Statement>> = Vec::with_capacity(stmts.len());
            for (place, held) in stmts.iter().enumerate() {
                if place == at {
                    out.extend([Arc::new(over.clone()), Arc::new(reads.clone())]);
                } else if !run.iter().any(|(_, gone)| *gone == place) {
                    out.push(held.clone());
                }
            }
            return Some(out);
        }
    }
    None
}

/// The step of `run`, copies in the order of how far each stands from the first: what the second stands from the
/// first, where each stands that far from the one before and they do not all stand at one place.
fn stepped(run: &[(Vec<i64>, usize)]) -> Option<Vec<i64>> {
    let [(first, _), (second, _), ..] = run else {
        return None;
    };
    let step: Vec<i64> = first.iter().zip(second).map(|(a, b)| b - a).collect();
    let even = run.iter().enumerate().all(|(nth, (stands, _))| {
        (stands.iter().zip(first).zip(&step)).all(|((at, from), by)| at - from == nth as i64 * by)
    });
    (even && step.iter().any(|by| *by != 0)).then_some(step)
}
