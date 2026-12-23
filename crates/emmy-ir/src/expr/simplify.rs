//! The simplifier: folds literals, drops algebraic identities and decides static comparisons under the ranges a
//! [`SimplifyCtx`] carries; the affine form reads an index as anchor plus integer coefficients.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::Arc;

use super::{Expr, ExprClass, Expression, Lit, LitType, Num, Operation, PAST_F32, apply_binop};
use crate::{Name, Result};

use std::collections::BTreeMap;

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
    // A quotient and a remainder the ranges leave one value are that value, and the remainder beside such a quotient is
    // what the quotient leaves: `i % 2` is `i - 2` for `i` in `2..4`. The constant of a dividend keeps no whole divisor
    // that every value has to spare: for `k` in `0..4`, `(5 - k) % 2` is `(3 - k) % 2` and `(5 - k) / 2` is
    // `(3 - k) / 2 + 1`. One of two literals is the field's to fold.
    if integer && left.as_literal().is_none() && (op.is_division() || op == Operation::Remainder) {
        let span = |op| {
            let span = Expression::binary(op, left.clone(), right.clone()).spanned(ctx, false)?;
            Some((i64::try_from(span.lo).ok()?, span.lo == span.hi))
        };
        if let Some((value, true)) = span(op) {
            return Ok(Expression::int(value));
        }
        if let Some(by) = right.int_literal().filter(|by| *by > 0)
            && let Some((past, one)) = span(Operation::Divide).filter(|(past, _)| *past > 0)
        {
            if one && let Some(whole) = past.checked_mul(by) {
                let rest = Expression::binary(Operation::Subtract, left, Expression::int(whole));
                return rest.simplify_as(ctx, class);
            }
            if let Some((sum @ (Operation::Add | Operation::Subtract), a, b)) = left.as_binary()
                && let Some((constant, first)) = (a.int_literal().map(|held| (held, true)))
                    .or_else(|| (sum == Operation::Add).then_some((b.int_literal()?, false)))
                && constant >= by
            {
                let taken = past.min(constant / by);
                let kept = Expression::int(constant - taken * by);
                let (a, b) = if first {
                    (kept, b.clone())
                } else {
                    (a.clone(), kept)
                };
                let rest = Expression::binary(op, Expression::binary(sum, a, b), right);
                return match op == Operation::Remainder {
                    true => rest,
                    false => Expression::binary(Operation::Add, rest, Expression::int(taken)),
                }
                .simplify_as(ctx, class);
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
            if let Some(n) = right.int_literal().filter(|n| *n > 1) {
                // `(x % a) / n` is `(x / n) % (a / n)` when `n` divides `a`: the quotient's digits below `a`.
                if let Some((x, a)) = int_remainder(&left)
                    && a % n == 0
                    && non_negative(x, ctx)
                {
                    return Expression::binary(
                        Operation::Remainder,
                        Expression::binary(Operation::Divide, x.clone(), right.clone()),
                        Expression::int(a / n),
                    )
                    .simplify(ctx);
                }
                if let Some((inner_op, inner_left, inner_right)) = left.as_binary()
                    && inner_op.is_division()
                    && let Some(Lit { value, dtype }) = inner_right.as_literal()
                    && *dtype == LitType::Int
                    && value.as_f64() > 0.0
                    && inner_left.range(ctx).is_some_and(|bounds| bounds.lo >= 0)
                    // Positive constant quotient chains have one denominator in index normal form.
                    && let Ok(product) = apply_binop(Operation::Multiply, *value, Num::Int(n))
                {
                    return Expression::binary(
                        Operation::Divide,
                        inner_left.clone(),
                        Expression::literal(product, LitType::Int),
                    )
                    .simplify(ctx);
                }
                if non_negative(&left, ctx)
                    && let Some((q, _)) = div_mod_decompose(&left, n, ctx)?
                {
                    return Ok(q);
                }
                if non_negative(&left, ctx)
                    && let Some((q, low)) = above_multiple(&left, n, ctx)?
                {
                    let low = Expression::binary(Operation::Divide, low, right.clone());
                    return Expression::binary(Operation::Add, low, q).simplify(ctx);
                }
                if op == Operation::FloorDivide
                    && left.range(ctx).is_some_and(|bounds| bounds.lo >= 0)
                {
                    return Ok(Expression::binary(Operation::Divide, left, right));
                }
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
            if let Some(n) = right.int_literal().filter(|n| *n > 1) {
                // `(m * (x % a) + r) % n` is `(m * x + r) % n` when `n` divides `m * a` and not `m`: a multiple of `n`
                // is dropped whole.
                if let Some(whole) = low_digit_whole(&left, n, ctx, |_, a, times| times % a != 0) {
                    return Expression::binary(Operation::Remainder, whole, right.clone())
                        .simplify(ctx);
                }
                if non_negative(&left, ctx)
                    && let Some((_, r)) = div_mod_decompose(&left, n, ctx)?
                {
                    return Ok(r);
                }
                if non_negative(&left, ctx)
                    && let Some((_, low)) = above_multiple(&left, n, ctx)?
                {
                    return Expression::binary(Operation::Remainder, low, right.clone())
                        .simplify(ctx);
                }
            } else if let Some(below) = mod_below_divisor(&left, &right, ctx)? {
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
                if integer && let Some(high) = above_low_digits(op, &left, &right, ctx) {
                    return high.simplify(ctx);
                }
                // A test reads how far its sides are apart: a value on one and its quotient on the other are its digits.
                let apart = Expression::binary(Operation::Subtract, left.clone(), right.clone());
                if integer && let Some(digits) = fold_digits(&apart, ctx)? {
                    return Expression::binary(op, digits, Expression::int(0)).simplify(ctx);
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

/// `e` as `x / d` (a true or floor quotient) by an integer literal `d > 1`: `(x, d)`.
fn int_quotient(e: &Expression) -> Option<(&Expression, i64)> {
    let (op, x, d) = e.as_binary()?;
    let d = d.int_literal().filter(|d| *d > 1)?;
    op.is_division().then_some((x, d))
}

/// `e` as `x % c` by an integer literal `c > 1`: `(x, c)`.
fn int_remainder(e: &Expression) -> Option<(&Expression, i64)> {
    let (op, x, c) = e.as_binary()?;
    let c = c.int_literal().filter(|c| *c > 1)?;
    (op == Operation::Remainder).then_some((x, c))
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

/// The range of `left - right`, what both read counted once: `i + 2` is never below `i + 1`, though each takes values
/// the other does.
fn difference(left: &Expression, right: &Expression, ctx: &SimplifyCtx) -> Option<Interval> {
    let mut terms = Vec::new();
    signed_terms(left, 1, &mut terms);
    signed_terms(right, -1, &mut terms);
    sum_range(&collected(terms)?, ctx)
}

/// An order test of a sum whose low terms stay within one multiple of the high terms' common factor, as the test of
/// the high terms alone: `g·q + r < 0` is `q < -k` where `r` lies in `g·k ..= g·k + g - 1`, so `4·a + b < 8` is
/// `a < 2` for `b` in `0..4`. A test that is not strict is the strict one a step on, `a <= b` being `a - b - 1 < 0`,
/// and stays not strict. The largest factor of a coefficient that leaves the low terms so is taken; `None` where none
/// does.
fn above_low_digits(
    op: Operation,
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> Option<Expression> {
    let (sign, step) = match op {
        Operation::Less => (1, 0),
        Operation::LessEqual => (1, -1),
        Operation::Greater => (-1, 0),
        Operation::GreaterEqual => (-1, -1),
        _ => return None,
    };
    let mut terms = Vec::new();
    signed_terms(left, sign, &mut terms);
    signed_terms(right, -sign, &mut terms);
    terms.push((step, Expression::int(1)));
    let terms = collected(terms)?;
    // Every factor of a coefficient: `4·a + 6·b` has the common factor 2.
    let mut factors: Vec<i64> = Vec::new();
    for (by, _) in terms.iter().filter(|(_, term)| term.as_literal().is_none()) {
        let by = by.abs();
        let below = (1..).take_while(|d| d * d <= by).filter(|d| by % d == 0);
        factors.extend(below.flat_map(|d| [d, by / d]).filter(|g| *g > 1));
    }
    factors.sort_unstable_by(|a, b| b.cmp(a));
    factors.dedup();
    let divides =
        |g: i64| move |(by, term): &&(i64, Expression)| by % g == 0 && term.as_literal().is_none();
    factors.into_iter().find_map(|g| {
        let (high, low): (Vec<_>, Vec<_>) = terms.iter().partition(divides(g));
        let low: Vec<(i64, Expression)> = low.into_iter().cloned().collect();
        let range = sum_range(&low, ctx)?;
        let k = range.lo.div_euclid(g.into());
        if range.hi.div_euclid(g.into()) != k || high.is_empty() {
            return None;
        }
        // `q < -k` in the test's own operation, the high digit taken positively.
        let mut bound = i64::try_from(-k).ok()?.checked_mul(sign)?;
        if step != 0 {
            bound -= sign;
        }
        let mut high: Vec<(i64, Expression)> = high
            .into_iter()
            .map(|(by, term)| (by / g * sign, term.clone()))
            .collect();
        if high.iter().all(|(by, _)| *by < 0) {
            high.iter_mut().for_each(|(by, _)| *by = -*by);
            return Some(Expression::binary(
                op,
                Expression::int(-bound),
                summed(high),
            ));
        }
        Some(Expression::binary(op, summed(high), Expression::int(bound)))
    })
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

/// `sum`, not below zero, with a low digit in it the whole value: `m·(x % c) + r` as `m·x + r`, `x` not below zero, where
/// `m·c` is `times` the divisor `d`, so the quotient by `d` grows by `times·(x / c)` and the remainder stays. `holds`
/// says of `x`, `c` and `times` whether that digit is one to take. A sum that holds the high digit `x / c` beside it is
/// the value spelled by its digits, the form a sum of the two takes, and keeps them.
fn low_digit_whole(
    sum: &Expression,
    d: i64,
    ctx: &SimplifyCtx,
    holds: impl Fn(&Expression, i64, i64) -> bool,
) -> Option<Expression> {
    let mut parts = Vec::new();
    signed_terms(sum, 1, &mut parts);
    let (at, whole) = parts.iter().enumerate().find_map(|(at, (m, part))| {
        let (x, c) = int_remainder(part)?;
        if parts
            .iter()
            .any(|(_, other)| int_quotient(other) == Some((x, c)))
        {
            return None;
        }
        let span = m.checked_mul(c).filter(|span| *m > 0 && span % d == 0)?;
        (holds(x, c, span / d) && non_negative(x, ctx)).then(|| (at, x.clone()))
    })?;
    parts[at].1 = whole;
    non_negative(sum, ctx).then(|| summed(parts))
}

/// Two terms of a sum that are digits of one value, as the one term they make, with `x` proven non-negative where a
/// rule takes a quotient of a quotient:
///
/// - `(c·k)·(y / c) + k·(y % c)` is `k·y`, where `y` is `x` or `x / b` and the quotient is `x / (b·c)`: a value's
///   quotient and its next digit (`8·(i / 8) + i % 8` is `i`, `2·(i / 4) + (i / 2) % 2` is `i / 2`);
/// - `(b·k)·((x / b) % c) + k·(x % b)` is `k·(x % (b·c))`: two low digits (`2·((i / 2) % 4) + i % 2` is `i % 8`);
/// - `k·x - k·(x % c)` is `(c·k)·(x / c)`: a value less its low digit, rounded down (`i - i % 8` is `8·(i / 8)`);
/// - `(t·k)·(x / c) + k·((m·(x % c) + r) / d)` is `k·((m·x + r) / d)`, where `m·c` is `t·d` and `m·(x % c) + r` is not
///   below zero: a quotient beside the quotient of its low digit (`i / 2 + (i % 2 + 1) / 2` is `(i + 1) / 2`), which a
///   call of a subroutine whose quotient gave up a multiple of its divisor writes out.
fn digit_pair(
    (ka, a): &(i64, Expression),
    (kb, b): &(i64, Expression),
    ctx: &SimplifyCtx,
) -> Option<(i64, Expression)> {
    let (ka, kb) = (*ka, *kb);
    if let Some((x, d)) = int_quotient(a)
        && let Some((y, c)) = int_remainder(b)
        && kb.checked_mul(c) == Some(ka)
    {
        if y == x && d == c {
            return Some((kb, y.clone()));
        }
        if let Some((yx, bb)) = int_quotient(y)
            && yx == x
            && bb.checked_mul(c) == Some(d)
            && non_negative(x, ctx)
        {
            return Some((kb, y.clone()));
        }
    }
    if let Some((y, c)) = int_remainder(a)
        && let Some((x, bb)) = int_quotient(y)
        && let Some((x_low, b_low)) = int_remainder(b)
        && x_low == x
        && b_low == bb
        && kb.checked_mul(bb) == Some(ka)
        && non_negative(x, ctx)
        && let Some(modulus) = bb.checked_mul(c)
    {
        return Some((
            kb,
            Expression::binary(Operation::Remainder, x.clone(), Expression::int(modulus)),
        ));
    }
    if let Some((x, c)) = int_quotient(a)
        && let Some((y, d)) = int_quotient(b)
        && let Some(whole) = low_digit_whole(y, d, ctx, |low, by, times| {
            low == x && by == c && kb.checked_mul(times) == Some(ka)
        })
    {
        return Some((
            kb,
            Expression::binary(Operation::Divide, whole, Expression::int(d)),
        ));
    }
    if let Some((x, c)) = int_remainder(b)
        && x == a
        && kb == -ka
        && non_negative(x, ctx)
        && let Some(scale) = ka.checked_mul(c)
    {
        return Some((
            scale,
            Expression::binary(Operation::Divide, x.clone(), Expression::int(c)),
        ));
    }
    None
}

/// The sum of `terms`, each with how often it is taken.
pub(crate) fn summed(terms: impl IntoIterator<Item = (i64, Expression)>) -> Expression {
    terms
        .into_iter()
        .map(|(k, e)| match k {
            1 => e,
            k => Expression::binary(Operation::Multiply, Expression::int(k), e),
        })
        .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))
        .unwrap_or_else(|| Expression::int(0))
}

/// `terms` with a value that stands beside its own quotient its two digits: `i - i / 2` is `i / 2 + i % 2`. The value
/// may be a sum, whose terms then all stand there as often as it does: `(3 - i) / 3 - i` goes by `3 - i`. Every term of
/// the value leaves the sum, so this ends: a value comes back only where [`digit_pair`] takes its quotient out of the
/// sum, and no quotient is new here.
fn in_digits(terms: &[(i64, Expression)], ctx: &SimplifyCtx) -> Option<Vec<(i64, Expression)>> {
    terms.iter().find_map(|(_, quotient)| {
        let (x, k) = int_quotient(quotient).filter(|(x, _)| x.as_literal().is_none())?;
        let mut parts = Vec::new();
        signed_terms(x, 1, &mut parts);
        let parts = collected(parts)?;
        let times = |(by, part): &(i64, Expression)| {
            let (there, _) = terms.iter().find(|(_, term)| term == part)?;
            (there % by == 0).then_some(there / by)
        };
        let mut read = parts.iter().filter(|(_, part)| part.as_literal().is_none());
        let often = times(read.next()?)?;
        if !read.all(|part| times(part) == Some(often)) || !non_negative(x, ctx) {
            return None;
        }
        let low = Expression::binary(Operation::Remainder, x.clone(), Expression::int(k));
        let mut digits = vec![(often, low)];
        digits.extend_from_slice(terms);
        digits.push((often.checked_mul(k)?, quotient.clone()));
        for (by, part) in parts {
            digits.push((often.checked_mul(by)?.checked_neg()?, part));
        }
        collected(digits)
    })
}

/// `sum` with two of its terms that are digits of one value recombined (`digit_pair`), or a value beside its own
/// quotient taken apart (`in_digits`), then simplified again so the next pair can meet; `None` when no two terms
/// meet so.
pub(super) fn fold_digits(sum: &Expression, ctx: &SimplifyCtx) -> Result<Option<Expression>> {
    let mut terms = Vec::new();
    signed_terms(sum, 1, &mut terms);
    let Some(terms) = collected(terms) else {
        return Ok(None);
    };
    if let Some(digits) = in_digits(&terms, ctx) {
        return Ok(Some(summed(digits).simplify(ctx)?));
    }
    for i in 0..terms.len() {
        for j in 0..terms.len() {
            if i == j {
                continue;
            }
            let Some(merged) = digit_pair(&terms[i], &terms[j], ctx) else {
                continue;
            };
            let rest = terms
                .iter()
                .enumerate()
                .filter(|(at, _)| *at != i && *at != j)
                .map(|(_, term)| term.clone());
            let folded = summed(std::iter::once(merged).chain(rest));
            return Ok(Some(folded.simplify(ctx)?));
        }
    }
    Ok(None)
}

/// An affine `x` as `n * q + low`: `q` the terms whose multiple `n` divides, divided, and the floor of the constant's
/// share, and `low` the rest, which the ranges keep from below zero. Where `x` is not below zero either, its quotient by
/// `n` is `q` and the quotient of `low`, and its remainder that of `low`: `(2 * a + b + 1) / 2` is `a + (b + 1) / 2`.
/// `None` where nothing is a multiple of `n`, or `low` may fall below zero.
fn above_multiple(
    x: &Expression,
    n: i64,
    ctx: &SimplifyCtx,
) -> Result<Option<(Expression, Expression)>> {
    use super::polyhedron::Affine;
    let Some(sum) = Affine::of(x, &|_| true) else {
        return Ok(None);
    };
    let (mut q, mut low) = (Affine::default(), Affine::default());
    for (name, multiple) in sum.terms {
        match multiple % n {
            0 => q.terms.insert(name, multiple / n),
            _ => low.terms.insert(name, multiple),
        };
    }
    (q.constant, low.constant) = (sum.constant.div_euclid(n), sum.constant.rem_euclid(n));
    if q.terms.is_empty() && q.constant == 0 {
        return Ok(None);
    }
    let low = low.expression().simplify(ctx)?;
    if low.range(ctx).is_none_or(|bounds| bounds.lo < 0) {
        return Ok(None);
    }
    Ok(Some((q.expression().simplify(ctx)?, low)))
}

/// `expression` as `n * q + r` with `0 <= r < n`, both proven from operand ranges: its quotient and its remainder by
/// `n` where it is not below zero.
pub(super) fn div_mod_decompose(
    expression: &Expression,
    n: i64,
    ctx: &SimplifyCtx,
) -> Result<Option<(Expression, Expression)>> {
    if let Some(value) = expression.int_literal() {
        return Ok(Some((
            Expression::int(value.div_euclid(n)),
            Expression::int(value.rem_euclid(n)),
        )));
    }
    if let Some(rng) = expression.range(ctx)
        && rng.lo >= 0
        && rng.hi < n as i128
    {
        return Ok(Some((Expression::int(0), expression.clone())));
    }
    if let Some((Operation::Multiply, left, right)) = expression.as_binary() {
        for (k_side, other_side) in [(right, left), (left, right)] {
            let Some(k) = k_side.int_literal().filter(|k| *k > 0) else {
                continue;
            };
            if other_side.range(ctx).is_none_or(|rng| rng.lo < 0) {
                continue;
            }
            if k % n == 0 {
                let q = Expression::binary(
                    Operation::Multiply,
                    other_side.clone(),
                    Expression::int(k / n),
                )
                .simplify(ctx)?;
                return Ok(Some((q, Expression::int(0))));
            }
            if n % k == 0 {
                let d = Expression::int(n / k);
                let q = Expression::binary(Operation::Divide, other_side.clone(), d.clone())
                    .simplify(ctx)?;
                let r = Expression::binary(
                    Operation::Multiply,
                    Expression::binary(Operation::Remainder, other_side.clone(), d),
                    Expression::int(k),
                )
                .simplify(ctx)?;
                return Ok(Some((q, r)));
            }
        }
    }
    if let Some((Operation::Subtract, left, right)) = expression.as_binary()
        && let Some(less) = right.int_literal().and_then(i64::checked_neg)
    {
        let sum = Expression::binary(Operation::Add, left.clone(), Expression::int(less));
        return div_mod_decompose(&sum, n, ctx);
    }
    if let Some((Operation::Add, left, right)) = expression.as_binary() {
        let mut l = div_mod_decompose(left, n, ctx)?;
        let mut r = div_mod_decompose(right, n, ctx)?;
        if let Some((_, rl)) = &l
            && r.is_none()
            && rl.is_zero()
        {
            r = split_addend(right, n, ctx)?;
        } else if let Some((_, rr)) = &r
            && l.is_none()
            && rr.is_zero()
        {
            l = split_addend(left, n, ctx)?;
        }
        let (Some((ql, rl)), Some((qr, rr))) = (l, r) else {
            return Ok(None);
        };
        let r_sum = Expression::binary(Operation::Add, rl, rr).simplify(ctx)?;
        let Some(rng) = r_sum.range(ctx) else {
            return Ok(None);
        };
        if rng.lo < 0 || rng.hi >= n as i128 {
            return Ok(None);
        }
        let q = Expression::binary(Operation::Add, ql, qr).simplify(ctx)?;
        return Ok(Some((q, r_sum)));
    }
    if let Some((op, left, divisor)) = expression.as_binary()
        && op.is_division()
        && let Some(d) = divisor.int_literal().filter(|d| *d > 0)
        && non_negative(left, ctx)
        && let Some(nd) = n.checked_mul(d)
        && let Some((q_inner, r_inner)) = div_mod_decompose(left, nd, ctx)?
    {
        return Ok(Some((
            q_inner,
            Expression::binary(op, r_inner, divisor.clone()).simplify(ctx)?,
        )));
    }
    Ok(None)
}

pub(super) fn split_addend(
    expression: &Expression,
    n: i64,
    ctx: &SimplifyCtx,
) -> Result<Option<(Expression, Expression)>> {
    if expression.range(ctx).is_none_or(|rng| rng.lo < 0) {
        return Ok(None);
    }
    let lit = Expression::int(n);
    Ok(Some((
        Expression::binary(Operation::Divide, expression.clone(), lit.clone()).simplify(ctx)?,
        Expression::binary(Operation::Remainder, expression.clone(), lit).simplify(ctx)?,
    )))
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
    /// The comparison that holds where this one fails: the other bound, or for an equality with the one value at an end
    /// of a range the bound that leaves it out.
    pub(crate) fn failed(&self, ctx: &SimplifyCtx) -> Option<Expression> {
        let (op, [left, right]) = self.operation()? else {
            return None;
        };
        let less = |a: &Expression, b: &Expression| {
            Some(Expression::binary(Operation::Less, a.clone(), b.clone()))
        };
        match op {
            Operation::Less => Some(Expression::binary(
                Operation::LessEqual,
                right.clone(),
                left.clone(),
            )),
            Operation::LessEqual => less(right, left),
            Operation::Equal => {
                let (la, lb) = (left.range(ctx)?, right.range(ctx)?);
                match (la.lo >= lb.hi, lb.lo >= la.hi) {
                    (true, _) => less(right, left),
                    (_, true) => less(left, right),
                    _ => None,
                }
            }
            _ => None,
        }
    }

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

// --- the affine form ------------------------------------------------------------------------------

/// `expression` as `anchor + Σ coeffs[v]·v` over `vars`; `None` when it is not affine in them.
pub fn affine_form(
    expression: &Expression,
    vars: &dyn Fn(Name) -> bool,
) -> Option<(Expression, BTreeMap<Name, i64>)> {
    let uses = |e: &Expression| e.free_vars().into_iter().any(vars);
    if !uses(expression) {
        return Some((expression.clone(), BTreeMap::new()));
    }
    if let Expr::Var(name) = &**expression {
        return Some((Expression::int(0), BTreeMap::from([(*name, 1)])));
    }
    if let Some((Operation::Negative, [inner])) = expression.operation() {
        // The normal form spells `a - b` as `-b + a`: a negation flips every coefficient and the anchor.
        let (anchor, coeffs) = affine_form(inner, vars)?;
        let coeffs = coeffs
            .into_iter()
            .map(|(v, c)| Some((v, c.checked_neg()?)))
            .collect::<Option<_>>()?;
        return Some((Expression::apply(Operation::Negative, vec![anchor]), coeffs));
    }
    match expression.as_binary() {
        Some((op @ (Operation::Add | Operation::Subtract), left, right)) => {
            let (l_anchor, l_coeffs) = affine_form(left, vars)?;
            let (r_anchor, r_coeffs) = affine_form(right, vars)?;
            let sign = if op == Operation::Add { 1 } else { -1 };
            let anchor = Expression::binary(op, l_anchor, r_anchor);
            let mut coeffs = l_coeffs;
            for (v, c) in r_coeffs {
                let sum = coeffs
                    .get(&v)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(c.checked_mul(sign)?)?;
                coeffs.insert(v, sum);
            }
            coeffs.retain(|_, c| *c != 0);
            Some((anchor, coeffs))
        }
        Some((Operation::Multiply, left, right)) => {
            let (l_uses, r_uses) = (uses(left), uses(right));
            if l_uses && r_uses {
                return None;
            }
            let (side, mult) = if l_uses { (left, right) } else { (right, left) };
            let Lit { value, .. } = mult.as_literal()?;
            if !value.is_integral() {
                return None;
            }
            let factor = value.as_int().ok()?;
            let (sub_anchor, sub_coeffs) = affine_form(side, vars)?;
            let anchor = if l_uses {
                Expression::binary(Operation::Multiply, sub_anchor, mult.clone())
            } else {
                Expression::binary(Operation::Multiply, mult.clone(), sub_anchor)
            };
            let coeffs = sub_coeffs
                .into_iter()
                .map(|(v, c)| Some((v, c.checked_mul(factor)?)))
                .collect::<Option<_>>()?;
            Some((anchor, coeffs))
        }
        _ => None,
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

    /// A test of a sum whose low digit stays below the high one's multiple is the test of the high digit: whatever
    /// the low digit is, the sum is past the bound exactly where the high digit is.
    #[test]
    fn a_test_of_the_digits_of_a_coordinate_is_a_test_of_the_high_digit() {
        let ctx = SimplifyCtx::empty()
            .extend("a", Interval::new(0, 3), None)
            .extend("b", Interval::new(0, 3), None);
        let read = |text: &str| {
            crate::expr::parse(text)
                .unwrap()
                .simplify(&ctx)
                .unwrap()
                .to_string()
        };
        assert_eq!(read("4 * a + b < 8"), "a < 2");
        assert_eq!(read("4 <= 4 * a + b"), "1 <= a");
        assert_eq!(read("4 * a + b < 4"), "a == 0");
        assert_eq!(read("4 * a + b + 3 < 7"), "a == 0");
        // A bound inside a multiple tests the low digit too, and stays.
        assert_eq!(read("4 * a + b < 6"), "4 * a + b < 6");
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
        // At zero the two are one value, so which is the larger is the coordinate's to say, by its digits.
        assert_eq!(seen("i / 2 < i"), "-1 * (i % 2) + -1 * (i / 2) < 0");
        assert_eq!(seen("i / 2 < j"), "i / 2 < j");
        assert_eq!(seen("i < 4 * (i / 4) + 2"), "i % 4 + -2 < 0");
        assert_eq!(seen("i - 4 * (i / 4) < 2"), "i % 4 < 2");
    }

    /// A value beside its own quotient is its two digits, and a multiple of the divisor goes out of a quotient and a
    /// remainder whichever its sign, where what is divided is not below zero.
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
        assert_eq!(simplified("(i + 2) % 4").to_string(), "i + 2 - 4");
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

    #[test]
    fn a_quotient_and_its_value_are_two_digits() {
        for (spelled, lo, simple) in [
            ("i - i / 2", 0, "i % 2 + i / 2"),
            ("i + 2 * (i / 3)", 0, "i % 3 + 5 * (i / 3)"),
            ("i - i / 2", -3, "i - i / 2"),
            (
                "(42 - i) / 4 - i",
                0,
                "(42 - i) % 4 + 5 * ((42 - i) / 4) + -42",
            ),
            ("(42 - 2 * i) / 4 - i", 0, "(42 - 2 * i) / 4 - i"),
            ("(i - 18) / 9", 18, "i / 9 + -2"),
            ("(i - 18) % 9", 18, "i % 9"),
            ("(i - 18) / 9", 17, "(i - 18) / 9"),
            ("(i - 18) % 9", 17, "(i - 18) % 9"),
            ("(i - 17) / 9", 18, "(i + 1) / 9 + -2"),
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
            for i in
                (lo.max(0) as i64..41).filter(|i| *i >= 18 || !spelled.contains('-') || lo == 0)
            {
                assert_eq!(at(&given, i), at(&simplified, i), "{spelled} at {i}");
            }
        }
    }

    #[test]
    fn the_affine_form_reads_a_negated_coordinate() {
        // The normal form spells `key - row` as `-row + key`: the same coefficients as the subtraction.
        let (row, key) = (Name::from("a1"), Name::from("a2"));
        let vars = |name: Name| name == row || name == key;
        let negated = Expression::binary(
            Operation::Add,
            Expression::apply(Operation::Negative, vec![Expression::var("a1")]),
            Expression::var("a2"),
        );
        let subtracted = Expression::binary(
            Operation::Subtract,
            Expression::var("a2"),
            Expression::var("a1"),
        );
        let (_, from_negation) = affine_form(&negated, &vars).unwrap();
        let (_, from_subtraction) = affine_form(&subtracted, &vars).unwrap();
        assert_eq!(from_negation, from_subtraction);
        assert_eq!(from_negation, BTreeMap::from([(row, -1), (key, 1)]));
    }

    /// What lies in one block of its divisor is its own remainder, whichever way its terms go.
    #[test]
    fn a_value_below_its_divisor_is_its_own_remainder() {
        let ctx = SimplifyCtx::empty().extend("k", Interval::new(1, 2), None);
        let down = Expression::apply(Operation::Negative, vec![Expression::var("k")]);
        let turned = Expression::binary(Operation::Add, down, Expression::int(2));
        let rest = Expression::binary(Operation::Remainder, turned.clone(), Expression::int(2));
        assert_eq!(rest.simplify(&ctx).unwrap(), turned.simplify(&ctx).unwrap());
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

    /// Each pair is one value spelled two ways; the index simplifier gives both one spelling, which computes what
    /// the spelling it came from computes everywhere in range.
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
            assert_eq!(sa, sb, "{a} and {b}");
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

    /// Over a signed range a rule that needs a non-negative dividend is not taken, and what is taken stays exact.
    #[test]
    fn a_signed_dividend_keeps_its_digits() {
        let ctx = digits_ctx(-16, 16);
        for (spelling, kept) in [
            ("(i % 8) / 2", true),
            ("(i % 16) % 8", true),
            ("2 * ((i / 2) % 4) + i % 2", true),
            ("i - i % 8", true),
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
