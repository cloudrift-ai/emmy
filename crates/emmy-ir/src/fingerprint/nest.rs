//! PROTOTYPE for an experiment, not for a merge: a loop whose trip is read by its quotients, as the nest it stands for.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, SimplifyCtx};
use crate::normalize::{reads_a_fold_of, simplify_in};
use crate::solver::digits::{cut, divisors_in};
use crate::statement::{Accum, Loop, Statement};
use crate::{Error, Name, Result};

/// What each subroutine divides its parameters by, by the object it is.
type Divided = HashMap<usize, Vec<BTreeSet<i64>>>;

/// `body` with each loop whose trip is read as `trip / n` or `trip % n` written as the loops of those digits, inside
/// its subroutines too. One loop over 32 trips that stores at `O[a / 8, a % 8]` and a nest of 4 by 8 that stores at
/// `O[i, j]` are one kernel, and only the nest has a number for each coordinate.
pub fn in_digits(body: &Body) -> Result<Body> {
    let mut divided = Divided::new();
    let mut kept: Vec<Arc<Subroutine>> = Vec::new();
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let ranges = ranged(sub.axes.iter(), &SimplifyCtx::empty());
        let nested = simplified(&sub.body, &ranges, &divided)?;
        let sub = sub.with_parts(sub.axes.clone(), nested, sub.seed.clone())?;
        let by = (sub.axes.iter())
            .map(|axis| divisors(&sub.body, axis.name, &ranges, &divided))
            .collect();
        divided.insert(Arc::as_ptr(&sub) as usize, by);
        kept.push(sub.clone());
        Ok::<_, Error>(sub)
    })?;
    simplified(&made, &SimplifyCtx::empty(), &divided)
}

/// `body` with its loops in digits, and its expressions simplified where one was: a quotient that is one digit now
/// reads the loop of that digit alone.
fn simplified(body: &Body, ctx: &SimplifyCtx, divided: &Divided) -> Result<Body> {
    let nested = nested(body, ctx, divided);
    match nested.ptr_eq(body) {
        true => Ok(nested),
        false => simplify_in(&nested, ctx),
    }
}

/// `ctx` with the range of each of `axes` that has a number of trips.
fn ranged<'a>(axes: impl IntoIterator<Item = &'a Arc<Axis>>, ctx: &SimplifyCtx) -> SimplifyCtx {
    axes.into_iter()
        .fold(ctx.clone(), |ctx, axis| match axis.extent.as_static() {
            Some(extent) => ctx.extend(&axis.name, Interval::new(0, i128::from(extent) - 1), None),
            None => ctx,
        })
}

/// The numbers `body` divides `name` by, itself and through the subroutines it calls.
fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx, divided: &Divided) -> BTreeSet<i64> {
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
        if let Statement::Call(call) = &**stmt
            && let Some(by) = divided.get(&(Arc::as_ptr(&call.target.0) as usize))
        {
            for (arg, by) in call.args.iter().zip(by) {
                for by in by {
                    let quotient = Expression::binary(
                        Operation::FloorDivide,
                        arg.clone(),
                        Expression::int(*by),
                    );
                    divisors_in(&quotient, name, &ctx, &mut out);
                }
            }
        }
    }
    out
}

/// `body` with each loop its trips are divided in as the loops of its digits.
fn nested(body: &Body, ctx: &SimplifyCtx, divided: &Divided) -> Body {
    body.map_each(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            let inner = stmt.nested();
            return match inner.is_empty() {
                true => stmt.clone(),
                false => Statement::rebuild_bodies(
                    stmt,
                    inner
                        .iter()
                        .map(|body| nested(body, ctx, divided))
                        .collect(),
                ),
            };
        };
        let ctx = ranged([&l.axis], ctx);
        let inner = nested(&l.body, &ctx, divided);
        // A fold its own loop reads runs through every trip in order, so its loop stays one.
        let folds: Vec<Accum> = (inner.stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(accum) => Some(accum.clone()),
                _ => None,
            })
            .collect();
        let whole = l.range.is_none()
            && l.step.is_none()
            && folds.len() == super::run::folds_over(l).len()
            && folds
                .iter()
                .all(|accum| *accum.axes == [l.axis.name] && accum.base.is_none())
            && !reads_a_fold_of(&inner, l.axis.name);
        let digits = (l.axis.extent.as_static().filter(|_| whole)).and_then(|extent| {
            let by = divisors(&inner, l.axis.name, &ctx, divided);
            cut(l.axis.name, extent, &by, false)
        });
        let Some(digits) = digits else {
            return match inner.ptr_eq(&l.body) {
                true => stmt.clone(),
                false => Arc::new(Statement::Loop(Loop {
                    body: inner,
                    ..l.clone()
                })),
            };
        };
        let at = HashMap::from([(l.axis.name, digits.sum().expression())]);
        // Each digit's loop folds into a name of its own, which the loop around it folds again.
        let named = |accum: &Accum, place: usize| match place + 1 == digits.len() {
            true => accum.name,
            false => Name::new(&format!("{}_d{place}", accum.name)),
        };
        let fold = |place: usize, stmts: &mut Vec<Arc<Statement>>| {
            stmts.extend(folds.iter().map(|accum| {
                let mut out = accum.clone();
                out.name = named(accum, place);
                out.axes = [digits[place].name].into_iter().collect();
                if place > 0 {
                    out.value = Expression::var(&named(accum, place - 1));
                }
                Arc::new(Statement::Accum(out))
            }));
        };
        let mut inner: Vec<Arc<Statement>> = (inner.substitute(&at).stmts().iter())
            .filter(|stmt| !matches!(&***stmt, Statement::Accum(_)))
            .cloned()
            .collect();
        // The digits stand the least significant first, so the last is the outermost loop.
        for (place, digit) in digits.iter().enumerate() {
            fold(place, &mut inner);
            let axis = Axis::new(&digit.name, Dim::static_(digit.extent), None);
            inner = vec![Arc::new(Statement::Loop(Loop {
                axis,
                body: Body::new(inner),
                ..l.clone()
            }))];
        }
        inner.remove(0)
    })
}
