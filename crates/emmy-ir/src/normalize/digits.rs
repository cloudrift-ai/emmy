//! The digits of a loop: a coordinate read through a quotient or a remainder by a number is cut into the loops of
//! its digits, and every index that read it is affine in them.
//!
//! A loop of 8 read at `h / 4` and at `h % 4` is a loop of 2 around a loop of 4: the quotient is the outer
//! coordinate, the remainder the inner one, and the loop itself is `4 * a0 + a1`. Loops that are read together as
//! one coordinate, `3 * a + b` with `b` over three values, are one loop, so the digits a nest has are read off the
//! flat coordinate alone and not off how the nest was given: loops read only together stay one loop, and a nest cut
//! one way is cut the way its reads say.
//!
//! The divisors a coordinate is read by are taken from the least. Each that is a multiple of the one before it, and
//! divides the extent, is a digit boundary: `h / 4` and `h / 2` of a loop of 8 give three digits of 2. One that does
//! not nest in those keeps its quotient, which is then a quotient of the digits: `h / 3` beside `h / 2`.
//!
//! The cut takes a division out of every trip and adds no work, so it decides nothing: it is a canonical form like
//! the fold of a constant.
//!
//! A parameter of a subroutine is cut by the same rule where the subroutine is made
//! ([`parameters_in_their_digits`]): the solved table ([`super::solve`]) reads no quotient of a coordinate itself.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::axes::{free, free_chain};
use super::{extend_simplify_ctx, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, SimplifyCtx, affine_form};
use crate::statement::{Loop, Statement};
use crate::{Name, Result};

/// One coordinate a nest walks: its loop, and its extent.
#[derive(Clone)]
struct Walked {
    held: Loop,
    extent: i64,
}

/// `body`, the statements of a nest, with `f` applied to each expression of it, and the result simplified under the
/// ranges `ctx`.
fn rewritten(
    body: &Body,
    ctx: &SimplifyCtx,
    f: &dyn Fn(&Expression) -> Expression,
) -> Result<Body> {
    let mut failed = None;
    let out = body.map(&mut |stmt| {
        Some(vec![Statement::map_expressions(stmt, &mut |e| {
            let made = f(e);
            match made == *e {
                true => made,
                false => made.simplify(ctx).unwrap_or_else(|error| {
                    failed = Some(error);
                    made
                }),
            }
        })])
    });
    match failed {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

/// Whether some expression of `body` reads `a` and `b` together as one coordinate: a sum that takes `a` at the
/// extent of `b` times what it takes `b` at.
fn read_together(body: &Body, a: Name, b: Name, extent: i64) -> bool {
    fn within(e: &Expression, a: Name, b: Name, extent: i64) -> bool {
        let both =
            affine_form(e, &|name| name == a || name == b).is_some_and(|(_, coeffs)| {
                match (coeffs.get(&a), coeffs.get(&b)) {
                    (Some(outer), Some(inner)) => inner.checked_mul(extent) == Some(*outer),
                    _ => false,
                }
            });
        both || e.children().iter().any(|child| within(child, a, b, extent))
    }
    body.iter_stmts()
        .iter()
        .any(|stmt| (stmt.own_expressions().iter()).any(|e| within(e, a, b, extent)))
}

/// `e` with the coordinates `a` and `b` read as the one coordinate `flat`, which is `extent * a + b`: a sum that
/// takes them so reads `flat`, and any other read of one of them its quotient or what that leaves.
fn as_one(e: &Expression, a: Name, b: Name, flat: Name, extent: i64) -> Expression {
    let reads = |e: &Expression| e.reads(a) || e.reads(b);
    if !reads(e) {
        return e.clone();
    }
    let one = Expression::var(&flat);
    let part = |op: Operation| Expression::binary(op, one.clone(), Expression::int(extent));
    let times = |held: Expression, by: i64| {
        Expression::binary(Operation::Multiply, Expression::int(by), held)
    };
    match affine_form(e, &|name| name == a || name == b) {
        Some((anchor, coeffs)) => {
            let (outer, inner) = (
                coeffs.get(&a).copied().unwrap_or(0),
                coeffs.get(&b).copied().unwrap_or(0),
            );
            let terms = match inner.checked_mul(extent) == Some(outer) && inner != 0 {
                true => vec![times(one.clone(), inner)],
                false => {
                    let parts = [
                        (outer, part(Operation::Divide)),
                        (inner, part(Operation::Remainder)),
                    ];
                    let held = parts.into_iter().filter(|(by, _)| *by != 0);
                    held.map(|(by, part)| times(part, by)).collect()
                }
            };
            terms.into_iter().fold(anchor, |sum, term| {
                Expression::binary(Operation::Add, sum, term)
            })
        }
        None => e.map_children(&mut |child| as_one(child, a, b, flat, extent)),
    }
}

/// The numbers `e` divides the coordinate `name` by, or takes its remainder by, into `out`.
fn divisors_in(e: &Expression, name: Name, out: &mut BTreeSet<i64>) {
    if let Some((Operation::Divide | Operation::Remainder, [of, by])) = e.operation()
        && of.as_var() == Some(&name)
        && let Some(by) = by.int_literal().filter(|by| *by > 1)
    {
        out.insert(by);
    }
    for child in e.children() {
        divisors_in(&child, name, out);
    }
}

/// The numbers the statements of `body` divide the coordinate `name` by, or take its remainder by.
fn divisors(body: &Body, name: Name) -> BTreeSet<i64> {
    let mut out = BTreeSet::new();
    for stmt in body.iter_stmts() {
        for e in stmt.own_expressions() {
            divisors_in(&e, name, &mut out);
        }
    }
    out
}

/// The extents of the digits a coordinate of `extent` values read by `divisors` is cut into, the most significant
/// first: one extent where no divisor cuts it.
fn digits_of(extent: i64, divisors: &BTreeSet<i64>) -> Vec<i64> {
    let mut kept: Vec<i64> = Vec::new();
    for by in divisors {
        let nests = kept.last().is_none_or(|last| by % last == 0);
        if *by < extent && extent % by == 0 && nests {
            kept.push(*by);
        }
    }
    let mut digits = Vec::with_capacity(kept.len() + 1);
    let mut of = extent;
    for by in kept.iter().rev() {
        digits.push(of / by);
        of = *by;
    }
    digits.push(of);
    digits
}

/// The nest `outer` heads with each of its coordinates in its digits; `None` where it stands so already.
fn in_digits(outer: &Loop, ctx: &SimplifyCtx) -> Result<Option<Arc<Statement>>> {
    let (chain, given) = free_chain(outer);
    let walked: Option<Vec<Walked>> = (chain.iter())
        .map(|held| {
            let (held, extent) = (held.clone(), held.axis.extent.as_static()?);
            Some(Walked { held, extent })
        })
        .collect();
    let Some(mut loops) = walked else {
        return Ok(None);
    };
    // A nest that reads its own store back along a loop runs that loop's rounds in order, and is left as it is.
    if chain.iter().any(|held| given.reads_back(&held.axis.name)) {
        return Ok(None);
    }
    let under = |loops: &[Walked]| {
        (loops.iter()).fold(ctx.clone(), |ctx, walked| {
            extend_simplify_ctx(&ctx, &walked.held.axis)
        })
    };
    // The digits each coordinate was given in, the most significant first: those of the loops read together as it.
    let mut members: Vec<Vec<i64>> = loops.iter().map(|walked| vec![walked.extent]).collect();
    let mut terminal = given.clone();
    // Loops read together as one coordinate are one loop.
    'joined: loop {
        for outer in 0..loops.len() {
            for inner in (0..loops.len()).filter(|inner| *inner != outer) {
                let (a, b) = (loops[outer].held.axis.name, loops[inner].held.axis.name);
                let extent = loops[inner].extent;
                if !read_together(&terminal, a, b, extent) {
                    continue;
                }
                let flat = Name::new(&format!("{a}_{b}"));
                let whole = loops[outer].extent * extent;
                let axis = Axis::new(&flat, Dim::static_(whole), None);
                let held = Loop {
                    axis: axis.clone(),
                    ..loops[outer].held.clone()
                };
                let mut joined = members[outer].clone();
                joined.extend(members[inner].iter().copied());
                loops[outer] = Walked {
                    held,
                    extent: whole,
                };
                members[outer] = joined;
                loops.remove(inner);
                members.remove(inner);
                terminal = rewritten(&terminal, &under(&loops), &|e| {
                    as_one(e, a, b, flat, extent)
                })?;
                continue 'joined;
            }
        }
        break;
    }
    // Each coordinate is cut into the digits its reads say. A nest that stands in those digits as it was given is
    // left as it is: the loops it was given as are its digits.
    let digits: Vec<Vec<i64>> = (loops.iter())
        .map(|walked| digits_of(walked.extent, &divisors(&terminal, walked.held.axis.name)))
        .collect();
    if digits == members {
        return Ok(None);
    }
    let mut nest: Vec<Walked> = Vec::with_capacity(loops.len());
    let mut at: HashMap<Name, Expression> = HashMap::new();
    for (walked, digits) in loops.iter().zip(&digits) {
        if digits.len() == 1 {
            nest.push(walked.clone());
            continue;
        }
        let name = walked.held.axis.name;
        let mut weight = walked.extent;
        let mut sum: Option<Expression> = None;
        for (place, extent) in digits.iter().enumerate() {
            let digit = Name::new(&format!("{name}_d{place}"));
            weight /= extent;
            let term = Expression::binary(
                Operation::Multiply,
                Expression::int(weight),
                Expression::var(&digit),
            );
            sum = Some(match sum {
                Some(sum) => Expression::binary(Operation::Add, sum, term),
                None => term,
            });
            let held = Loop {
                axis: Axis::new(&digit, Dim::static_(*extent), None),
                ..walked.held.clone()
            };
            let extent = *extent;
            nest.push(Walked { held, extent });
        }
        at.extend(sum.map(|sum| (name, sum)));
    }
    let body = rewritten(&terminal, &under(&nest), &|e| e.substitute(&at))?;
    let made = nest.iter().rev().fold(body, |body, walked| {
        Body::new(vec![Arc::new(Statement::Loop(Loop {
            body,
            ..walked.held.clone()
        }))])
    });
    Ok(Some(made.stmts()[0].clone()))
}

/// The parameters of a subroutine in their digits, as the loops of a nest are. `sides` is how many values each takes,
/// `stands` what each expression of the body that reads them is of them, by the names `named` gives, and `passed`
/// what each call passes, under the ranges `given` of its place. A parameter the body reads through a quotient or a
/// remainder by a number is the parameters of its digits, and a call passes the quotient and what that leaves: a flat
/// index read beside its quotient by eight is a row and a column.
pub(super) fn parameters_in_their_digits(
    sides: &mut Vec<i64>,
    stands: &mut [Expression],
    passed: &mut [Vec<Expression>],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
) {
    let binary = Expression::binary;
    let mut at = 0;
    while at < sides.len() {
        let mut by = BTreeSet::new();
        for held in stands.iter() {
            divisors_in(held, named(at), &mut by);
        }
        let digits = digits_of(sides[at], &by);
        if digits.len() == 1 {
            at += 1;
            continue;
        }
        // The parameters after it move up, and it is the sum of its digits, each by its weight.
        let mut to: HashMap<Name, Expression> = (at + 1..sides.len())
            .map(|later| {
                (
                    named(later),
                    Expression::var(&named(later + digits.len() - 1)),
                )
            })
            .collect();
        let (mut weight, mut sum, mut weights) = (sides[at], Expression::int(0), Vec::new());
        for (place, side) in digits.iter().enumerate() {
            weight /= side;
            weights.push(weight);
            let digit = Expression::var(&named(at + place));
            let term = binary(Operation::Multiply, Expression::int(weight), digit);
            sum = binary(Operation::Add, sum, term);
        }
        to.insert(named(at), sum);
        sides.splice(at..=at, digits.iter().copied());
        let under = (sides.iter().enumerate()).fold(SimplifyCtx::empty(), |ctx, (at, side)| {
            ctx.extend(&named(at), Interval::new(0, i128::from(*side) - 1), None)
        });
        for held in stands.iter_mut() {
            let made = held.substitute(&to);
            *held = made.simplify(&under).unwrap_or(made);
        }
        for (held, ctx) in passed.iter_mut().zip(given) {
            let whole = held[at].clone();
            let part = |(side, weight): (&i64, &i64)| {
                let over = binary(Operation::Divide, whole.clone(), Expression::int(*weight));
                let part = binary(Operation::Remainder, over, Expression::int(*side));
                part.simplify(ctx).unwrap_or(part)
            };
            let parts: Vec<Expression> = digits.iter().zip(&weights).map(part).collect();
            held.splice(at..=at, parts);
        }
        at += digits.len();
    }
}

/// `body` with every nest of free loops over the digits of its coordinates ([`in_digits`]). `ctx` are the ranges of
/// the coordinates around it.
pub fn loops_in_their_digits(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let stmts: Result<Vec<Arc<Statement>>> = (body.stmts().iter())
        .map(|stmt| {
            let Statement::Loop(l) = &**stmt else {
                return Ok(stmt.clone());
            };
            if free(l)
                && let Some(made) = in_digits(l, ctx)?
            {
                return Ok(made);
            }
            let inner = loops_in_their_digits(&l.body, &extend_simplify_ctx(ctx, &l.axis))?;
            Ok(match inner.ptr_eq(&l.body) {
                true => stmt.clone(),
                false => with_bodies(stmt, vec![inner]),
            })
        })
        .collect();
    Ok(body.rebuilt(stmts?))
}
