//! PROTOTYPE for an experiment, not for a merge: a loop whose trip is read by its quotients, as the nest it stands for.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::named_sizes;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Digit, Digits, Expression, Interval, SimplifyCtx};
use crate::normalize::simplify_in;
use crate::solver::digits::{cut, divisors_in};
use crate::statement::{Accum, Loop, Statement};
use crate::{Error, Name, Result};

/// The digits each parameter of a subroutine was cut in, by the object the subroutine is.
type Cuts = HashMap<usize, Vec<Option<Digits>>>;

/// `body` with each loop whose trip is read as `trip / n` or `trip % n` written as the loops of those digits, inside
/// its subroutines too, and each parameter so read as those digits. One loop over 32 trips that stores at
/// `O[a / 8, a % 8]` and a nest of 4 by 8 that stores at `O[i, j]` are one kernel, and only the nest has a number for
/// each coordinate.
pub fn in_digits(body: &Body) -> Result<Body> {
    let mut cuts = Cuts::new();
    let mut kept: Vec<Arc<Subroutine>> = Vec::new();
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let ranges = ranged(sub.axes.iter(), &SimplifyCtx::empty());
        let mut body = simplified(&sub.body, &ranges, &cuts)?;
        let mut axes: Vec<Arc<Axis>> = Vec::new();
        let mut of: Vec<Option<Digits>> = Vec::new();
        let mut at = HashMap::new();
        // The parameters of a recurrence are read a step back too, and stay as they are.
        let plain = sub.seed.is_none() && sub.open.is_none();
        let bound = body.axis_names().clone();
        for axis in sub.axes.iter() {
            let digits = (axis.extent.as_static())
                .filter(|_| plain && !bound.contains(&axis.name))
                .and_then(|extent| {
                    cut(
                        axis.name,
                        extent,
                        &divisors(&body, axis.name, &ranges),
                        false,
                    )
                });
            match &digits {
                Some(digits) => {
                    axes.extend(digits.iter().rev().map(counted));
                    at.insert(axis.name, digits.sum().expression());
                }
                None => axes.push(axis.clone()),
            }
            of.push(digits);
        }
        if !at.is_empty() {
            let ranges = ranged(axes.iter(), &SimplifyCtx::empty());
            body = simplify_in(&placed(&body, &at), &ranges)?;
        }
        let sub = sub.with_parts(axes.into(), body, sub.seed.clone())?;
        if !at.is_empty() {
            cuts.insert(Arc::as_ptr(&sub) as usize, of);
            kept.push(sub.clone());
        }
        Ok::<_, Error>(sub)
    })?;
    let nest = simplified(&made, &SimplifyCtx::empty(), &cuts)?;
    // A name that was cut and is still read somewhere would be taken for a size.
    let sizes = named_sizes(body)?;
    match named_sizes(&nest)?.iter().all(|name| sizes.contains(name)) {
        true => Ok(nest),
        false => Err(Error::NotTold(
            "the fingerprint is not told: a loop in digits whose trip is still read".into(),
        )),
    }
}

/// `body` with each name of `at` the expression it maps to, in the extents of its loops too, which a substitution
/// leaves as they are.
fn placed(body: &Body, at: &HashMap<Name, Expression>) -> Body {
    body.substitute(at).map_stmts(&mut |stmt| match &**stmt {
        Statement::Loop(l) if !l.axis.extent.is_static() => {
            let extent = Dim::new(l.axis.extent.expression.substitute(at), l.axis.extent.hint);
            Some(Arc::new(Statement::Loop(Loop {
                axis: Axis::new(&l.axis.name, extent, l.axis.window.clone()),
                ..l.clone()
            })))
        }
        _ => Some(stmt.clone()),
    })
}

/// The axis of a digit.
fn counted(digit: &Digit) -> Arc<Axis> {
    Axis::new(&digit.name, Dim::static_(digit.extent), None)
}

/// `body` with its calls at the digits of the parameters that were cut and its loops in digits, simplified where
/// that changed one: a quotient that is one digit now reads the loop of that digit alone.
fn simplified(body: &Body, ctx: &SimplifyCtx, cuts: &Cuts) -> Result<Body> {
    let called = body.map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Some(stmt.clone());
        };
        let Some(of) = cuts.get(&(Arc::as_ptr(&call.target.0) as usize)) else {
            return Some(stmt.clone());
        };
        let mut args: Vec<Expression> = Vec::new();
        for (arg, digits) in call.args.iter().zip(of) {
            let Some(digits) = digits else {
                args.push(arg.clone());
                continue;
            };
            let by = |op, of: Expression, by: i64| Expression::binary(op, of, Expression::int(by));
            args.extend(digits.iter().rev().enumerate().map(|(place, digit)| {
                let quotient = by(Operation::FloorDivide, arg.clone(), digit.by);
                match place {
                    0 => quotient,
                    _ => by(Operation::Remainder, quotient, digit.extent),
                }
            }));
        }
        let mut call = call.clone();
        call.args = args.into();
        Some(Arc::new(Statement::Call(call)))
    });
    let nested = nested(&called, ctx);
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

/// Whether `stmt` holds a body that updates a fold of the loop around it.
fn goes_on(stmt: &Statement) -> bool {
    match stmt {
        Statement::Loop(l) => !l.seed && !l.body.escaping_states().is_empty(),
        Statement::Cond(c) => [&c.body, &c.else_body]
            .iter()
            .any(|body| !body.escaping_states().is_empty()),
        _ => false,
    }
}

/// The numbers `body` divides `name` by.
fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx) -> BTreeSet<i64> {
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

/// `body` with each loop its trips are divided in as the loops of its digits.
fn nested(body: &Body, ctx: &SimplifyCtx) -> Body {
    body.map_each(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            let inner = stmt.nested();
            return match inner.is_empty() {
                true => stmt.clone(),
                false => Statement::rebuild_bodies(
                    stmt,
                    inner.iter().map(|body| nested(body, ctx)).collect(),
                ),
            };
        };
        let ctx = ranged([&l.axis], ctx);
        let inner = nested(&l.body, &ctx);
        // A fold its own loop reads, or that a loop in it goes on with, runs through every trip in order, so its loop
        // stays one.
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
            && !super::run::carries(l, &folds)
            && !inner.stmts().iter().any(|stmt| goes_on(stmt))
            && !inner.axis_names().contains(&l.axis.name);
        let digits = (l.axis.extent.as_static().filter(|_| whole)).and_then(|extent| {
            let by = divisors(&inner, l.axis.name, &ctx);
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
        let mut inner: Vec<Arc<Statement>> = (placed(&inner, &at).stmts().iter())
            .filter(|stmt| !matches!(&***stmt, Statement::Accum(_)))
            .cloned()
            .collect();
        // The digits stand the least significant first, so the last is the outermost loop.
        for (place, digit) in digits.iter().enumerate() {
            fold(place, &mut inner);
            inner = vec![Arc::new(Statement::Loop(Loop {
                axis: counted(digit),
                body: Body::new(inner),
                ..l.clone()
            }))];
        }
        inner.remove(0)
    })
}
