//! The simplifier: folds literals, drops algebraic identities and decides static comparisons under the ranges a
//! [`SimplifyCtx`] carries.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use super::{
    Expr, ExprClass, Expression, Lit, LitType, Num, Operation, PAST_F32, QuasiAffine, apply_binop,
};
use crate::{Name, Result};

// --- the simplifier's helpers ---------------------------------------------------------------------

/// The low 64 bits of a sum, a difference or a product of two integers.
pub fn wrapping(op: Operation, left: Num, right: Num) -> Option<i64> {
    let (left, right) = (left.int()?, right.int()?);
    match op {
        Operation::Add => Some(left.wrapping_add(right)),
        Operation::Subtract => Some(left.wrapping_sub(right)),
        Operation::Multiply => Some(left.wrapping_mul(right)),
        _ => None,
    }
}

/// What a true division gives of two integers: the quotient of the two as an `f32` holds them, as it computes them.
/// Any that an `f32` holds exactly keep their quotient unrounded, which every reader rounds to its own type.
pub fn true_quotient(left: i64, right: i64) -> f64 {
    match left.unsigned_abs().max(right.unsigned_abs()) < PAST_F32 {
        true => left as f64 / right as f64,
        false => f64::from(left as f32 / right as f32),
    }
}

/// The literal two literals fold to, or `None` for a quotient of integers that does not divide exactly: whether that
/// is an integer quotient or a float is the field's class's to say, and the canonical form folds it there.
/// An integer the operation of a float reads is the `f32` it computes on. A sum, a difference or a product of a value
/// that passes 64 bits keeps the low ones, which are the low bits of the result at every integer type.
pub(super) fn fold_binop_literals(
    op: Operation,
    left: &Lit,
    right: &Lit,
    class: ExprClass,
) -> Result<Option<Expression>> {
    let both_int = left.dtype == LitType::Int && right.dtype == LitType::Int;
    if op == Operation::Divide
        && both_int
        && let (Some(l), Some(r)) = (left.value.int(), right.value.int())
        && (r == 0 || l % r != 0 || class == ExprClass::Value && l.unsigned_abs() >= PAST_F32)
    {
        return Ok(None);
    }
    let floats = [left, right].iter().any(|lit| lit.dtype == LitType::Float);
    let read = |lit: &Lit| match lit.value.int() {
        Some(value) if floats => Num::Float(f64::from(value as f32)),
        _ => lit.value,
    };
    let folded = match (class, wrapping(op, left.value, right.value)) {
        (ExprClass::Value, Some(kept)) if both_int => Num::Int(kept),
        _ => apply_binop(op, read(left), read(right))?,
    };
    if let Num::Bool(flag) = folded {
        return Ok(Some(Expression::int(flag as i64)));
    }
    if let Num::Int(v) = folded
        && both_int
    {
        return Ok(Some(Expression::int(v)));
    }
    Ok(Some(Expression::float(folded.as_f64())))
}

/// The integer `e` with every quotient of two literals in it at its floor.
fn floored(e: &Expression) -> Expression {
    let e = e.map_children(&mut |child| floored(child));
    match e.as_binary() {
        Some((Operation::Divide, l, r)) => match (l.int_literal(), r.int_literal()) {
            (Some(over), Some(by)) if by > 0 => Expression::int(over.div_euclid(by)),
            _ => e,
        },
        _ => e,
    }
}

pub(super) fn simplify_binary(
    this: &Expression,
    op: Operation,
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
    class: ExprClass,
) -> Result<Expression> {
    let (orig_left, orig_right) = (left, right);
    // A test of two integers holds an index's arithmetic, in a value too: a quotient in it floors, also where a number
    // stands for the last coordinate it read. `i / 2 < k` where `i` is 1 is `0 < k`.
    let whole = op.is_comparison() && left.has_range(ctx) && right.has_range(ctx);
    let class = if whole { ExprClass::Index } else { class };
    let side = |side: &Expression| {
        let simple = side.simplify_as(ctx, class)?;
        match whole
            .then(|| floored(&simple))
            .filter(|floor| *floor != simple)
        {
            Some(floor) => floor.simplify_as(ctx, class),
            None => Ok(simple),
        }
    };
    let (left, right) = (side(left)?, side(right)?);
    // The integer rules hold over integers: an index's operands, or a value's the ranges prove integer (a float has
    // no range), as a predicate over coordinates is.
    let integer = class == ExprClass::Index || (left.has_range(ctx) && right.has_range(ctx));
    if let (Some(l), Some(r)) = (left.as_literal(), right.as_literal())
        && let Some(folded) = fold_binop_literals(op, l, r, class)?
    {
        return Ok(folded);
    }
    // A quotient and a remainder the ranges leave one value are that value. By a number, each is what the quasi-affine
    // sum reads it as, over operands the ranges prove integer: the whole multiples of the divisor leave it, a quotient
    // of a quotient is one quotient, and a remainder is what its quotient leaves. One of two literals is the field's
    // to fold.
    if integer && left.as_literal().is_none() && (op.is_division() || op == Operation::Remainder) {
        let given = Expression::binary(op, left.clone(), right.clone());
        if let Some(span) = given.spanned(ctx, false)
            && span.lo == span.hi
            && let Ok(value) = i64::try_from(span.lo)
        {
            return Ok(Expression::int(value));
        }
        if right.int_literal().is_some()
            && left.has_range(ctx)
            && let Some(read) = QuasiAffine::with_others(&given, ctx)
        {
            let written = read.expression();
            if written != given {
                return Ok(written);
            }
        }
    }
    // An identity element folds away only as an INTEGER literal: `x * 1.0` and `x + 0.0` keep their float literal,
    // which is what makes the operation a float one over an integer `x`; the affine form spells them `1.0 * x`.
    let int_zero = |e: &Expression| e.int_literal() == Some(0);
    let int_one = |e: &Expression| e.int_literal() == Some(1);
    match op {
        Operation::Add => {
            if int_zero(&left) {
                return Ok(right);
            }
            if int_zero(&right) {
                return Ok(left);
            }
            if integer
                && let Some(folded) =
                    fold_digits(&Expression::binary(op, left.clone(), right.clone()), ctx)?
            {
                return Ok(folded);
            }
        }
        Operation::Subtract => {
            if int_zero(&right) {
                return Ok(left);
            }
            if left == right {
                return Ok(Expression::int(0));
            }
            if integer
                && let Some(folded) =
                    fold_digits(&Expression::binary(op, left.clone(), right.clone()), ctx)?
            {
                return Ok(folded);
            }
        }
        Operation::Multiply => {
            if int_zero(&left) || int_zero(&right) {
                return Ok(Expression::int(0));
            }
            if int_one(&left) {
                return Ok(right);
            }
            if int_one(&right) {
                return Ok(left);
            }
        }
        Operation::Divide | Operation::FloorDivide => {
            // A quotient of two integer literals that does not divide exactly is the field's class's to fold (an
            // index floors it, a value makes it a float), so the index rules below leave it alone. One of what a
            // coordinate left is an integer's: `(i / 8 + 3) / 2` is 1 for `i` in `0..8`.
            if op == Operation::Divide
                && let (Some(l), Some(r)) = (left.int_literal(), right.int_literal())
            {
                let sides = [orig_left, orig_right];
                if r != 0
                    && sides.iter().any(|side| !side.free_vars().is_empty())
                    && sides.iter().all(|side| side.has_range(ctx))
                {
                    let floored = apply_binop(op, Num::Int(l), Num::Int(r))?;
                    return Ok(Expression::literal(floored, LitType::Int));
                }
                return Ok(Expression::binary(op, left, right));
            }
            // A true division by one is its dividend for any operand; a floor division by one only for an integer
            // one (a float's `x // 1` is its floor), which a ranged dividend is — an index under its loops; the
            // canonical form folds an index read through an unranged name.
            if int_one(&right) && (op == Operation::Divide || left.has_range(ctx)) {
                return Ok(left);
            }
            if int_zero(&left) {
                return Ok(Expression::int(0));
            }
            if !integer {
                return Ok(rebuilt(this, op, left, right, orig_left, orig_right));
            }
            if op == Operation::FloorDivide
                && right.int_literal().is_some_and(|n| n > 1)
                && left.range(ctx).is_some_and(|bounds| bounds.lo >= 0)
            {
                return Ok(Expression::binary(Operation::Divide, left, right));
            }
            if let Some(cancelled) = cancel_common_factors(op, &left, &right, ctx) {
                return Ok(cancelled);
            }
        }
        Operation::Remainder => {
            // A zero dividend leaves zero, and so does a remainder by one of an integer dividend (a ranged one is);
            // a float's `x % 1` is its fraction, so an unranged value keeps it.
            if int_zero(&left) || (int_one(&right) && left.has_range(ctx)) {
                return Ok(Expression::int(0));
            }
            if !integer {
                return Ok(rebuilt(this, op, left, right, orig_left, orig_right));
            }
            if right.int_literal().is_none_or(|n| n <= 1)
                && let Some(below) = mod_below_divisor(&left, &right, ctx)?
            {
                return Ok(below);
            }
            if let Some(cancelled) = cancel_common_factors(op, &left, &right, ctx) {
                return Ok(cancelled);
            }
        }
        Operation::LogicalAnd => {
            if left.is_truthy() {
                return Ok(right);
            }
            if right.is_truthy() {
                return Ok(left);
            }
            if left.is_falsy() || right.is_falsy() {
                return Ok(Expression::int(0));
            }
            // Each test is read where the one beside it holds, which says nothing of the points where it fails.
            let beside = |test: &Expression, side: &Expression| match ctx.assuming(test, true) {
                None => Ok(Expression::int(0)),
                Some(here) if here == *ctx => Ok(side.clone()),
                Some(here) => {
                    let pinned = side.substitute(&ctx.pinned_in(&here));
                    pinned.simplify_as(&here, class)
                }
            };
            let read = beside(&left, &right)?;
            let other = beside(&read, &left)?;
            if read != right || other != left {
                return Expression::binary(op, other, read).simplify_as(ctx, class);
            }
        }
        Operation::LogicalOr => {
            if left.is_falsy() {
                return Ok(right);
            }
            if right.is_falsy() {
                return Ok(left);
            }
            if left.is_truthy() || right.is_truthy() {
                return Ok(Expression::int(1));
            }
        }
        Operation::Less
        | Operation::LessEqual
        | Operation::Greater
        | Operation::GreaterEqual
        | Operation::Equal => {
            if let (Some(la), Some(lb)) = (left.range(ctx), right.range(ctx)) {
                let apart = || static_cmp(op, difference(&left, &right, ctx)?, Interval::new(0, 0));
                if let Some(decided) = static_cmp(op, la, lb).or_else(apart) {
                    return Ok(Expression::int(decided as i64));
                }
                if let Some((low, high)) = met(op, la, lb) {
                    return Ok(pinned_sides(left, right, la, lb, low, high));
                }
                // A test reads how far its sides are apart: a quotient on one and what it leaves on the other are the
                // remainder.
                let apart = Expression::binary(Operation::Subtract, left.clone(), right.clone());
                if integer && let Some(digits) = fold_digits(&apart, ctx)? {
                    return Ok(Expression::binary(op, digits, Expression::int(0)));
                }
                if integer && let Some(high) = bound_on_the_high_digits(op, &left, &right, ctx) {
                    return high.simplify(ctx);
                }
            }
        }
        // Two values are apart where the test that they are one fails.
        Operation::NotEqual => {
            let one = Expression::binary(Operation::Equal, left.clone(), right.clone());
            let read = one.simplify_as(ctx, class)?;
            if read.is_truthy() || read.is_falsy() {
                return Ok(Expression::int(i64::from(read.is_falsy())));
            }
            if read != one
                && let Some((Operation::Equal, left, right)) = read.as_binary()
            {
                return Ok(Expression::binary(op, left.clone(), right.clone()));
            }
        }
        _ => {}
    }
    Ok(rebuilt(this, op, left, right, orig_left, orig_right))
}

/// `this` over its simplified operands: itself when neither changed.
fn rebuilt(
    this: &Expression,
    op: Operation,
    left: Expression,
    right: Expression,
    orig_left: &Expression,
    orig_right: &Expression,
) -> Expression {
    if Arc::ptr_eq(&left.0, &orig_left.0) && Arc::ptr_eq(&right.0, &orig_right.0) {
        return this.clone();
    }
    Expression::binary(op, left, right)
}

/// Flatten a tree of `*` into its non-int factors and its int coefficient.
pub(super) fn multiplicative_factors(expression: &Expression) -> (Vec<Expression>, i64) {
    if let Some(Lit { value, dtype }) = expression.as_literal()
        && *dtype == LitType::Int
        && value.is_integral()
    {
        return (vec![], value.as_int().unwrap_or(0));
    }
    if let Some((Operation::Multiply, left, right)) = expression.as_binary() {
        let (mut lf, lk) = multiplicative_factors(left);
        let (rf, rk) = multiplicative_factors(right);
        if let Some(k) = lk.checked_mul(rk) {
            lf.extend(rf);
            return (lf, k);
        }
    }
    (vec![expression.clone()], 1)
}

pub(super) fn is_positive(expression: &Expression, ctx: &SimplifyCtx) -> bool {
    if let Some(Lit { value, .. }) = expression.as_literal()
        && value.is_integral()
    {
        return value.as_int().is_ok_and(|v| v >= 1);
    }
    expression.range(ctx).is_some_and(|rng| rng.lo >= 1)
}

pub(super) fn rebuild_product(factors: &[Expression], k: i64) -> Expression {
    if k == 0 {
        return Expression::int(0);
    }
    if factors.is_empty() {
        return Expression::int(k);
    }
    let mut out = factors[0].clone();
    for f in &factors[1..] {
        out = Expression::binary(Operation::Multiply, out, f.clone());
    }
    if k != 1 {
        out = Expression::binary(Operation::Multiply, out, Expression::int(k));
    }
    out
}

pub(crate) fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

pub(super) fn cancel_common_factors(
    op: Operation,
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> Option<Expression> {
    let (l_factors, mut l_k) = multiplicative_factors(left);
    let (r_factors, mut r_k) = multiplicative_factors(right);
    let mut cancelled = false;
    let mut r_remaining = r_factors;
    let mut l_remaining = Vec::new();
    let mut common_factors = Vec::new();
    let mut common_int = 1;
    for f in l_factors {
        match r_remaining
            .iter()
            .position(|rf| f == *rf && is_positive(&f, ctx))
        {
            Some(index) => {
                r_remaining.remove(index);
                cancelled = true;
                common_factors.push(f);
            }
            None => l_remaining.push(f),
        }
    }
    if l_k > 0 && r_k > 0 {
        let g = gcd(l_k, r_k);
        if g > 1 {
            l_k /= g;
            r_k /= g;
            cancelled = true;
            common_int = g;
        }
    }
    if !cancelled {
        return None;
    }
    let new_left = rebuild_product(&l_remaining, l_k);
    let new_right = rebuild_product(&r_remaining, r_k);
    if op.is_division() {
        if new_right.is_one() {
            return Some(new_left);
        }
        if new_left.is_zero() {
            return Some(Expression::int(0));
        }
    } else if op == Operation::Remainder {
        if new_right.is_one() || new_left.is_zero() {
            return Some(Expression::int(0));
        }
        let common = rebuild_product(&common_factors, common_int);
        let modulo = Expression::binary(Operation::Remainder, new_left, new_right);
        return Some(if common.is_one() {
            modulo
        } else {
            Expression::binary(Operation::Multiply, common, modulo)
        });
    }
    Some(Expression::binary(op, new_left, new_right))
}

/// Whether the ranges prove that no value of `e` is negative, and so that it is an integer.
pub(super) fn non_negative(e: &Expression, ctx: &SimplifyCtx) -> bool {
    e.range(ctx).is_some_and(|range| range.lo >= 0)
}

/// The terms of a sum with their integer coefficients, through additions, subtractions, negations and integer
/// literal factors.
fn signed_terms(e: &Expression, sign: i64, out: &mut Vec<(i64, Expression)>) {
    match e.operation() {
        Some((Operation::Add, [a, b])) => {
            signed_terms(a, sign, out);
            signed_terms(b, sign, out);
        }
        Some((Operation::Subtract, [a, b])) => {
            signed_terms(a, sign, out);
            signed_terms(b, -sign, out);
        }
        Some((Operation::Negative, [a])) => signed_terms(a, -sign, out),
        Some((Operation::Multiply, [a, b]))
            if let Some((k, other)) = [(a, b), (b, a)]
                .into_iter()
                .find_map(|(k, other)| k.int_literal().map(|k| (k, other)))
                && let Some(scaled) = sign.checked_mul(k) =>
        {
            signed_terms(other, scaled, out)
        }
        _ => out.push((sign, e.clone())),
    }
}

/// `left op right` as the test of the high digits alone: where the sides are apart by `w * Q + R` with `R` in `0..w`,
/// the sum is below zero where `Q` is, and not below it where `Q` is not. `4 * a + b < 8` is `a < 2` for `b` below 4:
/// a bound on a coordinate cut into its digits is a bound on the digit it falls on.
fn bound_on_the_high_digits(
    op: Operation,
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> Option<Expression> {
    if !matches!(op, Operation::Less | Operation::GreaterEqual) {
        return None;
    }
    let mut terms = Vec::new();
    signed_terms(left, 1, &mut terms);
    signed_terms(right, -1, &mut terms);
    let (mut number, mut rest): (i64, Vec<(i64, Expression)>) = (0, Vec::new());
    for (by, term) in collected(terms)? {
        match term.int_literal() {
            Some(held) => number = number.checked_add(by.checked_mul(held)?)?,
            None => rest.push((by, term)),
        }
    }
    let weight = rest
        .iter()
        .map(|(by, _)| by.abs())
        .max()
        .filter(|by| *by > 1)?;
    let (high, low): (Vec<_>, Vec<_>) = rest.into_iter().partition(|(by, _)| by % weight == 0);
    if low.is_empty() {
        return None;
    }
    let (whole, left_over) = (number.div_euclid(weight), number.rem_euclid(weight));
    let range = sum_range(&low, ctx)?;
    let below = range.lo.checked_add(left_over.into())? >= 0
        && range.hi.checked_add(left_over.into())? < i128::from(weight);
    if !below {
        return None;
    }
    let digits = summed(high.into_iter().map(|(by, term)| (by / weight, term)));
    let digits = Expression::binary(Operation::Add, digits, Expression::int(whole));
    Some(Expression::binary(op, digits, Expression::int(0)))
}

/// The range of `left - right`, what both read counted once: `i + 2` is never below `i + 1`, though each takes values
/// the other does.
fn difference(left: &Expression, right: &Expression, ctx: &SimplifyCtx) -> Option<Interval> {
    let apart = Expression::binary(Operation::Subtract, left.clone(), right.clone());
    QuasiAffine::with_others(&apart, ctx)?.range(ctx)
}

/// The terms of a sum with the equal ones one, and none that is taken no times.
fn collected(terms: Vec<(i64, Expression)>) -> Option<Vec<(i64, Expression)>> {
    let mut sum: Vec<(i64, Expression)> = Vec::with_capacity(terms.len());
    for (by, term) in terms {
        match sum.iter_mut().find(|(_, held)| *held == term) {
            Some(held) => held.0 = held.0.checked_add(by)?,
            None => sum.push((by, term)),
        }
    }
    sum.retain(|(by, _)| *by != 0);
    Some(sum)
}

/// The range of the sum of `terms`, where each has one.
fn sum_range(terms: &[(i64, Expression)], ctx: &SimplifyCtx) -> Option<Interval> {
    terms
        .iter()
        .try_fold(Interval::new(0, 0), |sum, (by, term)| {
            let range = term.range(ctx)?;
            let [one, other] = [range.lo, range.hi].map(|end| end.checked_mul((*by).into()));
            let (one, other) = (one?, other?);
            Some(Interval::new(
                sum.lo.checked_add(one.min(other))?,
                sum.hi.checked_add(one.max(other))?,
            ))
        })
}

/// The sum of `terms`, each with how often it is taken.
fn summed(terms: impl IntoIterator<Item = (i64, Expression)>) -> Expression {
    terms
        .into_iter()
        .map(|(k, e)| match k {
            1 => e,
            k => Expression::binary(Operation::Multiply, Expression::int(k), e),
        })
        .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))
        .unwrap_or_else(|| Expression::int(0))
}

/// `sum`, which holds a quotient or a remainder by a number, as the quasi-affine sum reads it, where that is other
/// terms than it was given with: a quotient beside what it leaves is the value (`8 * (i / 8) + i % 8` is `i`), and a
/// value less its remainder the quotient (`i - i % 8` is `8 * (i / 8)`). `None` where the terms are the same, in
/// whatever order. Where the ranges do not prove the sum an integer, as an index read through a name with no range,
/// a quotient is read as it was written ([`QuasiAffine::as_written`]).
pub(super) fn fold_digits(sum: &Expression, ctx: &SimplifyCtx) -> Result<Option<Expression>> {
    // The terms of a sum as they stand, its numbers as one.
    let terms = |sum: &Expression| {
        let (mut terms, mut number) = (Vec::new(), Some(0i64));
        signed_terms(sum, 1, &mut terms);
        terms.retain(|(by, term)| {
            let held = term.int_literal();
            if let Some(held) = held {
                number = number.and_then(|number| number.checked_add(by.checked_mul(held)?));
            }
            held.is_none()
        });
        Some((terms, number?))
    };
    // A quotient of two literals is the field's class's to fold, and a sum that holds one is left to it.
    fn of_literals(e: &Expression) -> bool {
        let both = |(op, of, by): (Operation, &Expression, &Expression)| {
            op.is_division() && of.as_literal().is_some() && by.as_literal().is_some()
        };
        e.as_binary().is_some_and(both) || e.children().iter().any(of_literals)
    }
    let divides = |(_, term): &(i64, Expression)| {
        matches!(term.as_binary(), Some((op, _, by))
            if (op.is_division() || op == Operation::Remainder) && by.int_literal().is_some())
    };
    let Some(given) = terms(sum).filter(|(given, _)| given.iter().any(divides)) else {
        return Ok(None);
    };
    if of_literals(sum) {
        return Ok(None);
    }
    // A sum given with two numbers is one with their sum.
    let mut every = Vec::new();
    signed_terms(sum, 1, &mut every);
    let number = |(_, term): &&(i64, Expression)| term.int_literal().is_some_and(|held| held != 0);
    let numbers = every.iter().filter(number).count();
    // Where the ranges do not prove the sum an integer, a quotient stands as it was written, and only one beside
    // what it leaves is put back together: the sum is rewritten where every quotient and remainder it is then
    // written with is one it was given with, taken as often. A new one may be no floor of a float.
    let whole = sum.has_range(ctx);
    let read = match whole {
        true => QuasiAffine::with_others(sum, ctx),
        false => QuasiAffine::as_written(sum),
    };
    let Some(made) = read.and_then(|read| Some((terms(&read.expression())?, read.expression())))
    else {
        return Ok(None);
    };
    let ((made, number), written) = made;
    let alike = made.len() == given.0.len() && made.iter().all(|term| given.0.contains(term));
    let same = alike && number == given.1 && numbers <= 1;
    let stands = whole || (made.iter()).all(|term| !divides(term) || given.0.contains(term));
    Ok((!same && stands).then_some(written))
}

pub(super) fn mod_below_divisor(
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> Result<Option<Expression>> {
    let Expr::Var(name) = &**left else {
        return Ok(None);
    };
    let Some(bound) = ctx.bounds.get(name) else {
        return Ok(None);
    };
    if bound.simplify(ctx)? != *right {
        return Ok(None);
    }
    Ok(left
        .range(ctx)
        .filter(|rng| rng.lo >= 0)
        .map(|_| left.clone()))
}

/// The one value each side of a bound takes where the bound holds, where their ranges leave it one point: `7 <= i`
/// under a loop of eight holds at `i == 7` alone.
fn met(op: Operation, la: Interval, lb: Interval) -> Option<(i128, i128)> {
    match op {
        Operation::LessEqual => (la.lo == lb.hi).then_some((la.lo, lb.hi)),
        Operation::Less => (la.lo + 1 == lb.hi).then_some((la.lo, lb.hi)),
        Operation::GreaterEqual => (la.hi == lb.lo).then_some((la.hi, lb.lo)),
        Operation::Greater => (la.hi == lb.lo + 1).then_some((la.hi, lb.lo)),
        _ => None,
    }
}

/// A bound that holds at one point, `left` at `low` and `right` at `high`, as the equality it is: a test says what
/// it pins however it was written. A side that is one value already leaves the other pinned to its own.
fn pinned_sides(
    left: Expression,
    right: Expression,
    la: Interval,
    lb: Interval,
    low: i128,
    high: i128,
) -> Expression {
    let (low, high) = (low as i64, high as i64);
    let (left, right) = match (la.lo == la.hi, lb.lo == lb.hi) {
        (_, true) => (left, Expression::int(low)),
        (true, false) => (Expression::int(high), right),
        (false, false) if low == high => (left, right),
        (false, false) => (
            Expression::binary(Operation::Add, left, Expression::int(high - low)),
            right,
        ),
    };
    Expression::binary(Operation::Equal, left, right)
}

pub(super) fn static_cmp(op: Operation, la: Interval, lb: Interval) -> Option<bool> {
    match op {
        Operation::Less => (la.hi < lb.lo)
            .then_some(true)
            .or((la.lo >= lb.hi).then_some(false)),
        Operation::LessEqual => (la.hi <= lb.lo)
            .then_some(true)
            .or((la.lo > lb.hi).then_some(false)),
        Operation::Greater => (la.lo > lb.hi)
            .then_some(true)
            .or((la.hi <= lb.lo).then_some(false)),
        Operation::GreaterEqual => (la.lo >= lb.hi)
            .then_some(true)
            .or((la.hi < lb.lo).then_some(false)),
        Operation::Equal => {
            if la.hi < lb.lo || la.lo > lb.hi {
                Some(false)
            } else if la.lo == la.hi && la.hi == lb.lo && lb.lo == lb.hi {
                Some(true)
            } else {
                None
            }
        }
        _ => None,
    }
}

// --- the simplification context -------------------------------------------------------------------

/// A closed integer interval `[lo, hi]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    pub fn new(lo: i128, hi: i128) -> Interval {
        Interval { lo, hi }
    }

    /// The least interval that holds this one and `other`.
    pub fn hull(self, other: Interval) -> Interval {
        Interval::new(self.lo.min(other.lo), self.hi.max(other.hi))
    }
}

/// The ranges in scope: an integer interval per name, and a symbolic exclusive upper bound per name where one is
/// known (`i < seq_len`), so a modulo by a non-literal divisor folds.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct SimplifyCtx {
    pub ranges: HashMap<Name, Interval>,
    pub bounds: HashMap<Name, Expression>,
}

impl SimplifyCtx {
    pub fn empty() -> SimplifyCtx {
        SimplifyCtx::default()
    }

    /// Whether `name` takes every value of its range: no symbolic size bounds it (a symbolic axis ranges to a
    /// sentinel no run reaches). A bound that reads other coordinates, a loop that runs as far as an outer one has
    /// come, is reached where they reach theirs.
    pub fn takes_its_range(&self, name: &Name) -> bool {
        self.bounds.get(name).is_none_or(|bound| {
            let reached =
                |read: &Name| self.ranges.contains_key(read) && self.takes_its_range(read);
            bound.free_vars().iter().all(reached)
        })
    }

    /// Whether `name`'s bound reads `other`, through any chain of bounds.
    fn bounded_by(&self, name: &Name, other: &Name) -> bool {
        self.bounds.get(name).is_some_and(|bound| {
            let reads = |read: &Name| read == other || self.bounded_by(read, other);
            bound.free_vars().iter().any(reads)
        })
    }

    /// What the ranges say of `names` and of every name a bound of theirs reads, in the order of the names: all a
    /// reading of an expression over `names` can ask of these ranges.
    pub(crate) fn of(&self, names: &[Name]) -> Vec<(Name, Option<Interval>, Option<Expression>)> {
        let mut read: Vec<Name> = names.to_vec();
        let mut at = 0;
        while at < read.len() {
            for name in self
                .bounds
                .get(&read[at])
                .map(Expression::free_vars)
                .unwrap_or_default()
            {
                if !read.contains(&name) {
                    read.push(name);
                }
            }
            at += 1;
        }
        read.sort();
        read.dedup();
        let said = |name: Name| {
            (
                name,
                self.ranges.get(&name).copied(),
                self.bounds.get(&name).cloned(),
            )
        };
        read.into_iter().map(said).collect()
    }

    /// Whether each of `names` takes its range whatever the others are: none is bounded by another of them.
    pub fn independent(&self, names: &[Name]) -> bool {
        names.iter().all(|name| {
            let bounds = |other: &Name| other != name && self.bounded_by(name, other);
            !names.iter().any(bounds)
        })
    }

    pub fn extend(&self, name: &str, interval: Interval, bound: Option<Expression>) -> SimplifyCtx {
        let mut out = self.clone();
        out.ranges.insert(name.into(), interval);
        if let Some(bound) = bound {
            out.bounds.insert(name.into(), bound);
        }
        out
    }

    /// The names `narrowed` leaves one value where this context leaves more, each with that value.
    pub(super) fn pinned_in(&self, narrowed: &SimplifyCtx) -> HashMap<Name, Expression> {
        (narrowed.ranges.iter())
            .filter(|(name, range)| range.lo == range.hi && self.ranges.get(name) != Some(range))
            .filter_map(|(name, range)| Some((*name, Expression::int(range.lo.try_into().ok()?))))
            .collect()
    }

    /// The ranges where the test `cond` holds, or fails: each name the test compares with a value of known range is
    /// held to the side the test says. `None` where no value is left to a name, so the side is never reached. A
    /// test that bounds no name (a disjunction that holds, a comparison of two expressions) leaves the ranges as
    /// they are.
    pub fn assuming(&self, cond: &Expression, holds: bool) -> Option<SimplifyCtx> {
        let Some((op, [left, right])) = cond.operation() else {
            return Some(self.clone());
        };
        match (op, holds) {
            (Operation::LogicalAnd, true) | (Operation::LogicalOr, false) => {
                self.assuming(left, holds)?.assuming(right, holds)
            }
            (Operation::LogicalAnd, false) | (Operation::LogicalOr, true) => Some(self.clone()),
            _ => {
                let mut out = self.clone();
                // The test as `name op value`, read from either side.
                for (side, value, mirrored) in [(left, right, false), (right, left, true)] {
                    let Some(name) = side.as_var() else {
                        continue;
                    };
                    let Some(bound) = value.range(self) else {
                        continue;
                    };
                    let Some(held) = out.ranges.get(name).copied() else {
                        continue;
                    };
                    // What the name is to the value on this side of the test: `value < name` is `name > value`,
                    // and where `name < value` fails `name >= value`.
                    let relation = match (op, mirrored) {
                        (Operation::Less, true) => Operation::Greater,
                        (Operation::LessEqual, true) => Operation::GreaterEqual,
                        (Operation::Greater, true) => Operation::Less,
                        (Operation::GreaterEqual, true) => Operation::LessEqual,
                        _ => op,
                    };
                    let relation = match (relation, holds) {
                        (Operation::Less, false) => Operation::GreaterEqual,
                        (Operation::LessEqual, false) => Operation::Greater,
                        (Operation::Greater, false) => Operation::LessEqual,
                        (Operation::GreaterEqual, false) => Operation::Less,
                        // What is not the first value of a range, or not the last, is past it.
                        (Operation::Equal, false) | (Operation::NotEqual, true) => match bound {
                            _ if bound.lo != bound.hi => continue,
                            _ if bound.lo == held.lo => Operation::Greater,
                            _ if bound.hi == held.hi => Operation::Less,
                            _ => continue,
                        },
                        (Operation::NotEqual, false) => Operation::Equal,
                        _ => relation,
                    };
                    let narrowed = match relation {
                        Operation::Less => Interval::new(held.lo, held.hi.min(bound.hi - 1)),
                        Operation::LessEqual => Interval::new(held.lo, held.hi.min(bound.hi)),
                        Operation::Greater => Interval::new(held.lo.max(bound.lo + 1), held.hi),
                        Operation::GreaterEqual => Interval::new(held.lo.max(bound.lo), held.hi),
                        Operation::Equal => {
                            Interval::new(held.lo.max(bound.lo), held.hi.min(bound.hi))
                        }
                        _ => continue,
                    };
                    if narrowed.lo > narrowed.hi {
                        return None;
                    }
                    out.ranges.insert(*name, narrowed);
                }
                Some(out)
            }
        }
    }
}

impl Expression {
    /// The test that holds where this one fails, where a choice of two is read by it and not by this one: the one value
    /// of a range ahead of all the others (`7 == i` for `i < 7`, where `7` is the last value `i` takes, and `j + 7 == i`
    /// for `i < j + 7`, where the two go no further apart), and of two values the first (`0 == i` for `1 == i`). Two
    /// values that are one is the test of two that are not.
    pub(crate) fn opposite(&self, ctx: &SimplifyCtx) -> Option<Expression> {
        let (op, [left, right]) = self.operation()? else {
            return None;
        };
        if op == Operation::NotEqual {
            return Some(Expression::binary(
                Operation::Equal,
                left.clone(),
                right.clone(),
            ));
        }
        let (la, lb) = (left.range(ctx)?, right.range(ctx)?);
        let one =
            |low: i128, high: i128| pinned_sides(right.clone(), left.clone(), lb, la, low, high);
        match op {
            Operation::Less => met(Operation::LessEqual, lb, la).map(|(low, high)| one(low, high)),
            Operation::LessEqual => met(Operation::Less, lb, la).map(|(low, high)| one(low, high)),
            Operation::Equal if la.lo == la.hi && lb.lo + 1 == lb.hi && lb.hi == la.lo => {
                let first = Expression::int(lb.lo as i64);
                Some(Expression::binary(op, first, right.clone()))
            }
            Operation::Equal if lb.lo == lb.hi && la.lo + 1 == la.hi && la.hi == lb.lo => {
                let first = Expression::int(la.lo as i64);
                Some(Expression::binary(op, left.clone(), first))
            }
            _ => None,
        }
    }

    /// [`Expression::opposite`] of a test that guards an index. What an index is read as under its guard is a range, so
    /// of one coordinate the end of a range is read ahead of the one value past it: `i < 7` for `7 == i`.
    pub(super) fn opposite_of_a_guard(&self, ctx: &SimplifyCtx) -> Option<Expression> {
        let (op, [left, right]) = self.operation()? else {
            return None;
        };
        let (last, value) = match (left.int_literal(), right.int_literal()) {
            (Some(last), None) => (last, right),
            (None, Some(last)) => (last, left),
            _ => return self.opposite(ctx),
        };
        match op {
            Operation::NotEqual => return self.opposite(ctx),
            Operation::Equal => {}
            _ => return None,
        }
        let range = value.range(ctx)?;
        (range.hi == i128::from(last) && range.lo < range.hi)
            .then(|| Expression::binary(Operation::Less, value.clone(), Expression::int(last)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(f * coeff) <op> divisor`.
    fn scaled(op: Operation, coeff: i64, divisor: i64) -> Expression {
        let product = Expression::binary(
            Operation::Multiply,
            Expression::var("f"),
            Expression::int(coeff),
        );
        Expression::binary(op, product, Expression::int(divisor))
    }

    fn at(e: &Expression, f: i64) -> Num {
        e.eval(&HashMap::from([(Name::from("f"), Num::Int(f))]))
            .unwrap()
    }

    /// A value that holds one term twice is taken apart once: the search for a quotient beside its value ends.
    #[test]
    fn a_value_beside_its_quotient_that_holds_a_term_twice_ends() {
        let j = Expression::var("j");
        let of = |op, left: &Expression, right: &Expression| {
            Expression::binary(op, left.clone(), right.clone())
        };
        let int = Expression::int;
        let (times, over) = (Operation::Multiply, Operation::Divide);
        let scaled = |by| of(over, &of(times, &int(by), &j), &int(4));
        let one = of(Operation::Add, &scaled(3), &scaled(5));
        let twice = of(over, &of(Operation::Add, &j, &j), &int(3));
        let other = of(Operation::Add, &twice, &of(times, &int(4), &j));
        let test = of(Operation::Equal, &one, &other);
        let ctx = SimplifyCtx::empty().extend("j", Interval::new(0, 2), None);
        let simple = test.simplify(&ctx).unwrap();
        for value in 0..3 {
            let env = HashMap::from([(Name::from("j"), Num::Int(value))]);
            let (want, got) = (test.eval(&env).unwrap(), simple.eval(&env).unwrap());
            assert_eq!(want.as_f64(), got.as_f64(), "{simple:?} at {value}");
        }
    }

    /// An identity element folds away as an integer literal and stays as a float one: the float literal is what
    /// makes `x * 1.0` a float operation over an integer `x`, and the affine form spells it `1.0 * x`.
    #[test]
    fn a_float_identity_element_is_not_folded_away() {
        let ctx = SimplifyCtx::empty();
        let x = Expression::var("x");
        let by_one = Expression::binary(Operation::Multiply, x.clone(), Expression::int(1));
        assert_eq!(by_one.simplify(&ctx).unwrap(), x);
        let plus_zero = Expression::binary(Operation::Add, x.clone(), Expression::int(0));
        assert_eq!(plus_zero.simplify(&ctx).unwrap(), x);
        for kept in [
            Expression::binary(Operation::Multiply, x.clone(), Expression::float(1.0)),
            Expression::binary(Operation::Add, x.clone(), Expression::float(0.0)),
            Expression::binary(Operation::Multiply, Expression::float(0.0), x.clone()),
        ] {
            assert_eq!(kept.simplify(&ctx).unwrap(), kept);
        }
    }

    /// A coordinate of a loop of eight, and the test `text` simplified under it.
    fn under_eight(text: &str) -> String {
        let ctx = SimplifyCtx::empty().extend("i", Interval::new(0, 7), None);
        let test = crate::expr::parse(text).unwrap();
        test.simplify(&ctx).unwrap().to_string()
    }

    #[test]
    fn a_bound_its_sides_ranges_leave_one_point_is_the_equality() {
        // The last row of eight and the first, each written as a bound and as two.
        assert_eq!(under_eight("7 <= i"), "7 == i");
        assert_eq!(under_eight("7 <= i && i < 8"), "7 == i");
        assert_eq!(under_eight("i < 1"), "i == 0");
        assert_eq!(under_eight("i > 6"), "i == 7");
        // A bound that leaves two values stays a bound, and one that leaves none is decided.
        assert_eq!(under_eight("6 <= i"), "6 <= i");
        assert_eq!(under_eight("8 <= i"), "0");
    }

    #[test]
    fn each_side_of_a_ternary_is_read_under_its_test() {
        // One value over the whole range, however many cases spell it.
        let below_three = SimplifyCtx::empty().extend("a", Interval::new(0, 2), None);
        let choice = crate::expr::parse("a < 2 ? 0 : a - 2").unwrap();
        assert_eq!(choice.simplify(&below_three).unwrap().to_string(), "0");
        // A test the outer one decides, on either side of it, and a remainder in one block.
        assert_eq!(under_eight("i < 3 ? i < 5 ? i : 9 : 0"), "i < 3 ? i : 0");
        assert_eq!(
            under_eight("i < 3 ? 0 : i < 2 ? 9 : i % 8"),
            "i < 3 ? 0 : i"
        );
        assert_eq!(under_eight("0 == i ? 5 : i < 1 ? 9 : i"), "0 == i ? 5 : i");
        // At the one value that takes it, a side is what the other side gives there.
        assert_eq!(under_eight("i < 7 ? i : 7"), "i");
        assert_eq!(under_eight("i < 7 ? i + 1 : 0"), "i < 7 ? i + 1 : 0");
    }

    #[test]
    fn what_both_sides_of_a_test_read_says_nothing_of_which_is_the_larger() {
        assert_eq!(under_eight("i + 2 < i + 1"), "0");
        assert_eq!(under_eight("i / 2 + i < i / 2 + i + 1"), "1");
        assert_eq!(under_eight("2 * i == i + i + 1"), "0");
        assert_eq!(under_eight("i < 2 * i + 1"), "1");
        // At zero the two are one value.
        assert_eq!(under_eight("i < 2 * i"), "i < 2 * i");
    }

    #[test]
    fn the_first_branch_of_a_ternary_reads_what_its_test_pins() {
        // A scatter's lowering guards a read by the branch it feeds: at the first column the guard is the column.
        assert_eq!(under_eight("i < 1 ? i : 0"), "0");
        assert_eq!(under_eight("3 == i ? i + 1 : 0"), "3 == i ? 4 : 0");
        assert_eq!(under_eight("i < 3 ? i : 0"), "i < 3 ? i : 0");
    }

    #[test]
    fn a_test_is_read_under_the_tests_beside_it() {
        let mut ctx = SimplifyCtx::empty();
        ctx.ranges.insert("i".into(), Interval::new(0, 3));
        ctx.ranges.insert("j".into(), Interval::new(0, 3));
        let seen = |test: &str| {
            let test = crate::expr::parse(test).unwrap();
            test.simplify(&ctx).unwrap().to_string()
        };
        assert_eq!(seen("i == 2 && (i < 2 ? 0 : j) < 2"), "i == 2 && j < 2");
        assert_eq!(seen("(i == 2 ? j : 0) < 2 && i == 2"), "j < 2 && i == 2");
        assert_eq!(seen("1 <= i && i < 2"), "i == 1");
        assert_eq!(seen("i < 3 && i == 1"), "i == 1");
        // What the test beside it does not settle stays a choice.
        assert!(seen("i < 3 && (i < 2 ? 0 : j) < 2").contains('?'));
    }

    #[test]
    fn a_value_is_told_apart_from_its_own_quotient() {
        let mut ctx = SimplifyCtx::empty();
        ctx.ranges.insert("i".into(), Interval::new(0, 7));
        ctx.ranges.insert("j".into(), Interval::new(0, 7));
        let seen = |test: &str| {
            let test = crate::expr::parse(test).unwrap();
            test.simplify(&ctx).unwrap().to_string()
        };
        assert_eq!(seen("i < i / 2"), "0");
        assert_eq!(seen("i / 2 < i + 1"), "1");
        assert_eq!(seen("3 * (i / 2) < 2 * i + 1"), "1");
        assert_eq!(seen("(i + j) / 4 <= i + j"), "1");
        // At zero the two are one value, so which is the larger is the coordinate's to say.
        assert_eq!(seen("i / 2 < i"), "i / 2 < i");
        assert_eq!(seen("i / 2 < j"), "i / 2 < j");
        assert_eq!(seen("i < 4 * (i / 4) + 2"), "i % 4 - 2 < 0");
        assert_eq!(seen("i - 4 * (i / 4) < 2"), "i % 4 < 2");
    }

    /// A quotient the ranges hold in one block of its divisor is a number, and the remainder beside it the value less
    /// a number.
    #[test]
    fn a_quotient_the_ranges_leave_one_value_is_that_value() {
        let ctx = digits_ctx(2, 4);
        let simplified = |text: &str| crate::expr::parse(text).unwrap().simplify(&ctx).unwrap();
        assert_eq!(simplified("(5 - i) / 2").to_string(), "1");
        assert_eq!(simplified("(5 - i) / 2 - 1").to_string(), "0");
        assert_eq!(simplified("(i - 2) / 2 + 3").to_string(), "3");
        assert_ne!(simplified("(6 - i) / 2").to_string(), "1");
        // The remainder beside such a quotient is the value less a constant, so the two digits of one value and the
        // value itself are one spelling where a test says which quotient it has.
        assert_eq!(simplified("(i + 2) % 4").to_string(), "i - 2");
        assert_eq!(under_eight("i < 4 ? 0 : i % 4"), "i < 4 ? 0 : i - 4");
    }

    /// A quotient beside the quotient of its low digit is one quotient: the form a call writes out where the subroutine
    /// took a multiple of its divisor out of the quotient.
    #[test]
    fn a_quotient_beside_the_quotient_of_its_low_digit_is_one() {
        let mut ctx = SimplifyCtx::empty();
        ctx.ranges.insert("i".into(), Interval::new(0, 40));
        let simplified = |text: &str| {
            crate::expr::parse(text)
                .unwrap()
                .simplify(&ctx)
                .unwrap()
                .to_string()
        };
        assert_eq!(
            simplified("(i % 2 + 1) / 2 + i / 2 + 2"),
            simplified("(i + 1) / 2 + 2")
        );
        assert_eq!(
            simplified("(i % 4 + 3) / 4 + i / 4"),
            simplified("(i + 3) / 4")
        );
        // A reshape reads the digits so: a row of 6 cells at `6 * i + 1`, of a buffer 4 wide.
        assert_eq!(
            simplified("(6 * (i % 4) + 1) / 4 + 6 * (i / 4)"),
            simplified("(6 * i + 1) / 4")
        );
        assert_eq!(
            simplified("(6 * (i % 4) + 1) % 4"),
            simplified("(6 * i + 1) % 4")
        );
        // The low digit's multiple of 9 is no multiple of 4.
        assert_ne!(simplified("(i % 9 + 1) % 4"), simplified("(i + 1) % 4"));
        // The high digit beside the low one: the value's own digits, read by the remainder.
        assert_eq!(
            simplified("(512 * (i / 256) + i % 256) % 128"),
            simplified("i % 128")
        );
        // And one whose high digit is no multiple of the divisor keeps its digits, and stops.
        assert_eq!(
            simplified("(3 * (i / 256) + i % 256 + 256) % 128"),
            simplified("(3 * (i / 256) + i % 256 + 256) % 128")
        );
        // A multiple of the divisor drops, its digit with it.
        assert_eq!(
            simplified("(6144 * ((i / 1536) % 3) + i % 256) % 256"),
            simplified("i % 256")
        );
    }

    /// The terms of a flat index share a multiple where no one of them shows the divisor: its quotient and its
    /// remainder are those of what is left with the multiple taken out. So the index given flat and the one given by
    /// the row and the column it is made of are one spelling.
    #[test]
    fn a_quotient_of_terms_that_share_a_multiple_is_one_of_what_is_left() {
        let mut ctx = SimplifyCtx::empty();
        for (name, last) in [("a", 1), ("b", 23), ("c", 255)] {
            ctx.ranges.insert(name.into(), Interval::new(0, last));
        }
        let simplified = |text: &str| {
            crate::expr::parse(text)
                .unwrap()
                .simplify(&ctx)
                .unwrap()
                .to_string()
        };
        assert_eq!(
            simplified("(6144 * a + 256 * b + c) / 4096"),
            "a + (8 * a + b) / 16"
        );
        assert_eq!(
            simplified("(6144 * a + 256 * b + c) % 4096"),
            "c + 256 * ((8 * a + b) % 16)"
        );
        // A term that reaches the multiple leaves the terms no multiple to share but its own.
        assert_eq!(
            simplified("(6144 * a + 256 * b + 2 * c) / 4096"),
            "a + (1024 * a + 128 * b + c) / 2048"
        );
    }

    /// A value beside its own quotient stands as it was given, the fewest operations: it is not taken apart into its
    /// two digits. The whole multiples of the divisor leave a quotient whatever the sign of what is divided, since a
    /// quotient of integers floors.
    #[test]
    fn a_value_beside_its_quotient_stands_and_whole_multiples_leave_a_quotient() {
        for (spelled, lo, simple) in [
            ("i - i / 2", 0, "i - i / 2"),
            ("i + 2 * (i / 3)", 0, "i + 2 * (i / 3)"),
            ("i - i / 2", -3, "i - i / 2"),
            ("(42 - i) / 4 - i", 0, "(3 * i + 2) / 4 - 2 * i + 10"),
            ("(42 - 2 * i) / 4 - i", 0, "(i + 1) / 2 - 2 * i + 10"),
            ("(i - 18) / 9", 18, "i / 9 - 2"),
            ("(i - 18) % 9", 18, "i % 9"),
            ("(i - 18) / 9", 17, "i / 9 - 2"),
            ("(i - 18) % 9", 17, "i % 9"),
            ("(i - 17) / 9", 18, "(i + 1) / 9 - 2"),
        ] {
            let mut ctx = SimplifyCtx::empty();
            ctx.ranges.insert("i".into(), Interval::new(lo, 40));
            let given = crate::expr::parse(spelled).unwrap();
            let simplified = given.simplify(&ctx).unwrap();
            assert_eq!(simplified.to_string(), simple, "{spelled} from {lo}");
            let at = |e: &Expression, i: i64| {
                let env = HashMap::from([("i".into(), Num::Int(i))]);
                e.eval(&env).unwrap().int().unwrap()
            };
            for i in lo as i64..41 {
                assert_eq!(at(&given, i), at(&simplified, i), "{spelled} at {i}");
            }
        }
    }

    /// What lies in one block of its divisor is its own remainder, whichever way its terms go.
    #[test]
    fn a_value_below_its_divisor_is_its_own_remainder() {
        let ctx = SimplifyCtx::empty().extend("k", Interval::new(1, 2), None);
        let down = Expression::apply(Operation::Negative, vec![Expression::var("k")]);
        let turned = Expression::binary(Operation::Add, down, Expression::int(2));
        let rest = Expression::binary(Operation::Remainder, turned.clone(), Expression::int(2));
        let read = |e: &Expression| QuasiAffine::of(&e.simplify(&ctx).unwrap(), &ctx);
        assert_eq!(rest.simplify(&ctx).unwrap().to_string(), "2 - k");
        assert_eq!(read(&rest), read(&turned));
    }

    /// `(c·x) % (c·y)` is `c·(x % y)`: the common factor scales the remainder, it does not vanish.
    #[test]
    fn the_modulo_factor_cancel_keeps_the_value() {
        for (coeff, modulus) in [(8, 64), (2, 4), (3, 6), (4, 16), (16, 128), (2, 8), (5, 10)] {
            let e = scaled(Operation::Remainder, coeff, modulus);
            let s = e.simplify(&SimplifyCtx::empty()).unwrap();
            for v in 0..256 {
                assert_eq!(at(&e, v), at(&s, v), "mismatch at f={v}: {e} vs {s}");
            }
        }
    }

    /// The shape that broke vectorized cp.async: `(f*8) % 64` is `8 * (f % 8)`, not `f % 8`.
    #[test]
    fn the_modulo_factor_cancel_keeps_the_common_factor() {
        let s = scaled(Operation::Remainder, 8, 64)
            .simplify(&SimplifyCtx::empty())
            .unwrap();
        assert_eq!(at(&s, 1), Num::Int(8));
        assert_eq!(at(&s, 9), Num::Int(8));
    }

    /// Division cancels the factor outright: `(f*8) / 64 == f / 8`.
    #[test]
    fn the_division_factor_cancel_keeps_the_value() {
        let e = scaled(Operation::Divide, 8, 64);
        let s = e.simplify(&SimplifyCtx::empty()).unwrap();
        for v in 0..256 {
            assert_eq!(at(&e, v), at(&s, v), "mismatch at f={v}: {e} vs {s}");
        }
    }

    /// `i` in `lo..hi` and `j` in `0..8`.
    fn digits_ctx(lo: i128, hi: i128) -> SimplifyCtx {
        SimplifyCtx::empty()
            .extend("i", Interval::new(lo, hi - 1), None)
            .extend("j", Interval::new(0, 7), None)
    }

    /// The value of `e` at every point of `i` in `lo..hi`, `j` in `0..8`, as the evaluator floors.
    fn values(e: &Expression, lo: i64, hi: i64) -> Vec<Num> {
        (lo..hi)
            .flat_map(|i| (0..8).map(move |j| (i, j)))
            .map(|(i, j)| {
                e.eval(&HashMap::from([
                    (Name::from("i"), Num::Int(i)),
                    (Name::from("j"), Num::Int(j)),
                ]))
                .unwrap()
            })
            .collect()
    }

    /// Each pair is one value spelled two ways; the index simplifier gives both the terms of one sum, in the order
    /// each was given where nothing folded, which compute what the spelling they came from computes everywhere in
    /// range.
    #[test]
    fn two_spellings_of_one_digit_value_simplify_alike() {
        let ctx = digits_ctx(0, 64);
        for (a, b) in [
            ("2 * (i / 4) + (i / 2) % 2", "i / 2"),
            ("4 * (i / 16) + (i / 4) % 4", "i / 4"),
            ("(i % 8) / 2", "(i / 2) % 4"),
            ("(i % 16) % 8", "i % 8"),
            ("(i % 16) / 8", "(i / 8) % 2"),
            ("2 * ((i / 2) % 4) + i % 2", "i % 8"),
            ("4 * ((i / 4) % 2) + 2 * ((i / 2) % 2) + i % 2", "i % 8"),
            ("i - i % 8", "8 * (i / 8)"),
            ("i + j - i % 8", "8 * (i / 8) + j"),
            ("-1 * (i % 8) + i", "8 * (i / 8)"),
            ("3 * i - 3 * (i % 4)", "12 * (i / 4)"),
        ] {
            let (a, b) = (
                crate::expr::parse::parse(a).unwrap(),
                crate::expr::parse::parse(b).unwrap(),
            );
            let (sa, sb) = (a.simplify(&ctx).unwrap(), b.simplify(&ctx).unwrap());
            let read = |e: &Expression| QuasiAffine::of(e, &ctx);
            assert!(
                read(&sa).is_some() && read(&sa) == read(&sb),
                "{a} and {b}: {sa} and {sb}"
            );
            assert_eq!(values(&sa, 0, 64), values(&a, 0, 64), "{a} became {sa}");
        }
    }

    /// A minimum or maximum the ranges decide is the operand they pick, and one they leave open stays.
    #[test]
    fn a_minimum_the_ranges_decide_is_its_operand() {
        let ctx = digits_ctx(0, 64);
        for (spelling, simplified) in [
            ("minimum(i, 63)", "i"),
            ("maximum(0, i)", "i"),
            ("minimum(j, 64)", "j"),
            ("maximum(j, i)", "maximum(j, i)"),
            ("minimum(i, 32)", "minimum(i, 32)"),
        ] {
            let e = crate::expr::parse::parse(spelling).unwrap();
            assert_eq!(
                e.simplify(&ctx).unwrap(),
                crate::expr::parse::parse(simplified).unwrap(),
                "{e}"
            );
        }
    }

    /// A quotient of integers floors, so the digits of a value below zero fold as those of any other, and stay exact.
    #[test]
    fn a_signed_dividend_folds_as_any_other() {
        let ctx = digits_ctx(-16, 16);
        for (spelling, kept) in [
            ("(i % 8) / 2", false),
            ("(i % 16) % 8", false),
            ("2 * ((i / 2) % 4) + i % 2", false),
            ("i - i % 8", false),
        ] {
            let e = crate::expr::parse::parse(spelling).unwrap();
            let simplified = e.simplify(&ctx).unwrap();
            assert_eq!(simplified == e, kept, "{e} became {simplified}");
            assert_eq!(
                values(&simplified, -16, 16),
                values(&e, -16, 16),
                "{e} became {simplified}"
            );
        }
    }

    /// Over operands the ranges do not prove integer, a value keeps what the integer rules would take apart: `3 * x`
    /// and `3 * y` of two loaded floats round before they divide.
    #[test]
    fn a_value_over_unranged_operands_keeps_its_factors() {
        let ctx = digits_ctx(0, 64);
        let e = crate::expr::parse::parse("3 * x / (3 * y)").unwrap();
        assert_eq!(e.simplify_as(&ctx, ExprClass::Value).unwrap(), e);
        assert_eq!(
            e.simplify_as(&ctx, ExprClass::Index).unwrap(),
            crate::expr::parse::parse("x / y").unwrap()
        );
        let over_coordinates = crate::expr::parse::parse("(i % 8) / 2").unwrap();
        assert_eq!(
            over_coordinates
                .simplify_as(&ctx, ExprClass::Value)
                .unwrap(),
            over_coordinates.simplify(&ctx).unwrap(),
            "integer math over coordinates is an index's wherever it sits"
        );
    }

    /// A test of integers floors the quotient a number leaves in it; one of a float, and a value, keep the true quotient.
    #[test]
    fn a_quotient_in_a_test_of_integers_floors_at_a_number() {
        let ctx = digits_ctx(0, 64);
        let simple = |text: &str| {
            let e = crate::expr::parse::parse(text).unwrap();
            e.simplify_as(&ctx, ExprClass::Value).unwrap().text()
        };
        for (given, want) in [
            ("1 / 2 + 1 == i", "1 == i"),
            ("i == 3 && i / 2 < j", "i == 3 && 1 < j"),
            ("i == 3 && (1 - i * 2) / 2 + 4 < j", "i == 3 && 1 < j"),
            (
                "i == 3 ? (i / 2 < j ? 7 : 8) : 9",
                "i == 3 ? (1 < j ? 7 : 8) : 9",
            ),
            ("3 / 2 < x", "3 / 2 < x"),
        ] {
            assert_eq!(simple(given), simple(want), "{given}");
        }
        assert_eq!(simple("i == 3 ? i / 2 + 1 : 9"), "i == 3 ? 3 / 2 + 1 : 9");
    }
}
