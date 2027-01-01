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
            if let Some((whole, _)) = digits_by_a_size(&left, &right, ctx) {
                return whole.simplify_as(ctx, class);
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
            if let Some((_, rest)) = digits_by_a_size(&left, &right, ctx) {
                return Ok(rest);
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
    // A test the ranges do not decide one comparison at a time is decided all the same, where it is one of
    // whole-number sums ([`presburger::decided`]). The ranges are all there is to an inequality of plain sums of
    // coordinates that each take their own range: its sides reach their ends, and it holds at some and fails at others.
    let ordered = op.is_comparison() && !matches!(op, Operation::Equal | Operation::NotEqual);
    let settled = ordered && {
        let names: Vec<Name> = [&left, &right]
            .iter()
            .flat_map(|side| side.free_vars())
            .collect();
        let ranged = |name: &Name| ctx.ranges.contains_key(name) && ctx.takes_its_range(name);
        plain_sum(&left) && plain_sum(&right) && names.iter().all(ranged) && ctx.independent(&names)
    };
    if !settled
        && (op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr))
    {
        let test = Expression::binary(op, left.clone(), right.clone());
        if let Some(told) = super::presburger::decided(&test, ctx) {
            return Ok(Expression::int(i64::from(told)));
        }
    }
    Ok(rebuilt(this, op, left, right, orig_left, orig_right))
}

/// Whether `e` is a sum of whole multiples of names and a number, with nothing else in it.
fn plain_sum(e: &Expression) -> bool {
    match e.operation() {
        Some((Operation::Add | Operation::Subtract, [one, other])) => {
            plain_sum(one) && plain_sum(other)
        }
        Some((Operation::Negative, [one])) => plain_sum(one),
        Some((Operation::Multiply, [one, other])) => {
            (one.int_literal().is_some() && plain_sum(other))
                || (other.int_literal().is_some() && plain_sum(one))
        }
        Some(_) => false,
        None => e.as_var().is_some() || e.int_literal().is_some(),
    }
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

/// `factors` without each of `taken`, or `None` where one of those is not among them.
fn without(factors: &[Expression], taken: &[Expression]) -> Option<Vec<Expression>> {
    let mut left = factors.to_vec();
    for factor in taken {
        left.remove(left.iter().position(|held| held == factor)?);
    }
    Some(left)
}

/// The quotient and the remainder of the sum `left` by `right`, a product that holds a symbolic size, where the ranges
/// prove both: the terms that are whole multiples of `right` leave it, and the others are the digits of a number below
/// it, each digit below its base. `(i * (4 * n) + 4 * j + k) / (4 * n)` is `i` where `j` is below `n` and `k` below 4.
fn digits_by_a_size(
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> Option<(Expression, Expression)> {
    let (mut base, mut number) = multiplicative_factors(right);
    if base.is_empty() || number <= 0 {
        return None;
    }
    let mut terms = Vec::new();
    signed_terms(left, 1, &mut terms);
    let (mut whole, mut rest, mut digits) = (Vec::new(), Vec::new(), Vec::new());
    for (by, term) in terms {
        let (factors, held) = multiplicative_factors(&term);
        let taken = by.checked_mul(held)?;
        match without(&factors, &base).filter(|_| taken % number == 0) {
            Some(factors) => whole.push((taken / number, rebuild_product(&factors, 1))),
            None => {
                rest.push((by, term));
                digits.push((taken, factors));
            }
        }
    }
    // The highest digit first: what is below it is below its weight, which is then the base of the others.
    let places = |base: &[Expression], number: i64, (by, factors): &(i64, Vec<Expression>)| {
        factors.iter().enumerate().find_map(|(at, digit)| {
            let mut weight = factors.clone();
            weight.remove(at);
            if *by <= 0 || !non_negative(digit, ctx) {
                return None;
            }
            let bound = digit.as_var().and_then(|name| ctx.bounds.get(name));
            let below = bound.is_some_and(|bound| {
                let (factors, held) = multiplicative_factors(bound);
                let over = without(base, &factors).and_then(|left| without(&left, &weight));
                over.is_some_and(|left| left.is_empty())
                    && by.checked_mul(held).is_some_and(|top| top <= number)
            });
            let under = || {
                let top = (digit.range(ctx)?.hi + 1).checked_mul(i128::from(*by))?;
                let same = base.len() == weight.len() && without(base, &weight).is_some();
                (same && top <= i128::from(number)).then_some(())
            };
            (below || under().is_some()).then_some(weight)
        })
    };
    while !base.is_empty()
        && let Some((at, weight)) = (digits.iter().enumerate())
            .filter_map(|(at, digit)| Some((at, places(&base, number, digit)?)))
            .max_by_key(|(at, weight)| (weight.len(), digits[*at].0))
    {
        (base, number) = (weight, digits.remove(at).0);
    }
    let low: Vec<(i64, Expression)> = (digits.iter())
        .map(|(by, factors)| (*by, rebuild_product(factors, 1)))
        .collect();
    let range = sum_range(&low, ctx)?;
    // A size above a coordinate that is not negative is one at least.
    let size = |factor: &Expression| {
        is_positive(factor, ctx)
            || (ctx.bounds.iter()).any(|(name, bound)| {
                bound == factor && non_negative(&Expression::var(name.as_str()), ctx)
            })
    };
    (range.lo >= 0 && range.hi < i128::from(number) && base.iter().all(size))
        .then(|| (summed(whole), summed(rest)))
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
