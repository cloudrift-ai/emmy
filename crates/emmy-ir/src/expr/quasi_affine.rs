//! The quasi-affine sum: an integer expression read as whole multiples of names and of quotients by a number.
//!
//! A quotient of integers floors, and a remainder is what the quotient leaves: `e % d` is `e - d * (e / d)` for
//! every integer `e` and every `d` but zero. So a remainder is no term of its own, and the one term beside a name is
//! the quotient of such a sum by a number above one. A digit of a coordinate, `(x / 4) % 2`, is two terms: the
//! quotient by 4 less twice the quotient by 8.
//!
//! A quotient is read down to one form by what holds of every integer. The whole multiples of the divisor leave it:
//! `(8 * a + b + 9) / 8` is `a + 1 + (b + 1) / 8`. What its terms and its divisor share is divided out:
//! `(2 * a + 5) / 6` is `(a + 2) / 3`. A quotient of a quotient is one quotient: `(x / 4 + 1) / 2` is `(x + 4) / 8`.
//! The ranges say two things more. A quotient they hold in one block of its divisor is a number, and terms they hold
//! under what the others share with the divisor floor away: `(256 * b + c) / 4096` is `b / 16` for `c` in `0..256`.
//! Two expressions that read alike are equal at every value. Two that read apart may be equal still:
//! `x / 2 + (x + 1) / 2` is `x`, and nothing here says so.
//!
//! The sum is written back with no help from the simplifier, so the simplifier may ask it.
//!
//! The reader says the names are integers: over a float a quotient does not floor. A choice, a product of two names
//! and a quotient by a name are no such sum, and neither is one with a coefficient that leaves `i64`. A reader that
//! takes any integer expression ([`QuasiAffine::with_others`]) holds each of those as a term of its own, told by its
//! text, and says that it is an integer too.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::{Expression, Interval, SimplifyCtx};
use crate::Name;
use crate::elementwise::Operation;

/// What a quasi-affine sum takes whole times: a name, a sum over a number above one, floored, or an integer
/// expression the sum does not read into.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Term {
    Name(Name),
    Other(Other),
    Quotient(Arc<QuasiAffine>, i64),
}

impl Term {
    /// The term as an expression.
    pub fn expression(&self) -> Expression {
        match self {
            Term::Name(name) => Expression::var(name),
            Term::Quotient(of, by) => {
                Expression::binary(Operation::Divide, of.expression(), Expression::int(*by))
            }
            Term::Other(other) => other.held.clone(),
        }
    }
}

/// An expression held whole, told by its text.
#[derive(Clone, Debug)]
pub struct Other {
    text: String,
    held: Expression,
}

impl PartialEq for Other {
    fn eq(&self, other: &Other) -> bool {
        self.text == other.text
    }
}

impl Eq for Other {}

impl PartialOrd for Other {
    fn partial_cmp(&self, other: &Other) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Other {
    fn cmp(&self, other: &Other) -> std::cmp::Ordering {
        self.text.cmp(&other.text)
    }
}

impl std::hash::Hash for Other {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.text.hash(state);
    }
}

/// `Σ coefficient · term + constant`, with no zero coefficient.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct QuasiAffine {
    pub terms: BTreeMap<Term, i64>,
    pub constant: i64,
}

fn common(a: i64, b: i64) -> i64 {
    match b {
        0 => a.abs(),
        _ => common(b, a % b),
    }
}

impl QuasiAffine {
    /// `expression` as a quasi-affine sum, a quotient the ranges of `ctx` hold in one block a number; `None` where
    /// it is none.
    pub fn of(expression: &Expression, ctx: &SimplifyCtx) -> Option<QuasiAffine> {
        QuasiAffine::read(expression, Some(ctx), false)
    }

    /// [`QuasiAffine::of`] for any integer expression: what is no such sum is a term of its own.
    pub fn with_others(expression: &Expression, ctx: &SimplifyCtx) -> Option<QuasiAffine> {
        QuasiAffine::read(expression, Some(ctx), true)
    }

    /// [`QuasiAffine::with_others`] for an expression nothing proves an integer: a quotient by a number above one is
    /// a term as it stands, with nothing taken out of it, and a remainder is still the sum less its quotient the
    /// divisor's times, which holds of a float too where its quotient floors. So a quotient beside what it leaves is
    /// the value (`8 * (f / 8) + f % 8` is `f`), and nothing more is said of it.
    pub fn as_written(expression: &Expression) -> Option<QuasiAffine> {
        QuasiAffine::read(expression, None, true)
    }

    /// `expression` as a sum. Under `ctx` its names are integers, and a quotient is read down to its one form; with
    /// none a quotient stands as it was written. With `others`, what is no sum is a term of its own.
    fn read(
        expression: &Expression,
        ctx: Option<&SimplifyCtx>,
        others: bool,
    ) -> Option<QuasiAffine> {
        if let Some(constant) = expression.int_literal() {
            let terms = BTreeMap::new();
            return Some(QuasiAffine { terms, constant });
        }
        if let Some(name) = expression.as_var() {
            return QuasiAffine::default().with(&Term::Name(*name), 1);
        }
        let read = |held: &Expression| QuasiAffine::read(held, ctx, others);
        let over = |of: &QuasiAffine, by: i64| match ctx {
            Some(ctx) => of.over(by, ctx),
            None if by > 1 && of.number().is_none() => {
                QuasiAffine::default().with(&Term::Quotient(Arc::new(of.clone()), by), 1)
            }
            None => None,
        };
        let sum = || match expression.operation()? {
            (Operation::Negative, [of]) => read(of)?.scaled(-1),
            (Operation::Add, [one, other]) => read(one)?.plus(&read(other)?, 1),
            (Operation::Subtract, [one, other]) => read(one)?.plus(&read(other)?, -1),
            (Operation::Multiply, [one, other]) => {
                let (one, other) = (read(one)?, read(other)?);
                match (one.number(), other.number()) {
                    (Some(by), _) => other.scaled(by),
                    (_, Some(by)) => one.scaled(by),
                    _ => None,
                }
            }
            (Operation::Divide | Operation::FloorDivide, [of, by]) => {
                over(&read(of)?, read(by)?.number()?)
            }
            (Operation::Remainder, [of, by]) => {
                let (of, by) = (read(of)?, read(by)?.number()?);
                of.plus(&over(&of, by)?, by.checked_neg()?)
            }
            _ => None,
        };
        sum().or_else(|| {
            let (text, held) = (expression.text(), expression.clone());
            let other = Term::Other(Other { text, held });
            QuasiAffine::default().with(&other, 1).filter(|_| others)
        })
    }

    /// The number the sum is, where it reads nothing.
    pub fn number(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    /// The sum split by `coordinates`: how often it takes each of them, and the sum of what is left, which reads
    /// none. `None` where a quotient or a term held whole reads one: the sum is not affine in them.
    pub fn split(
        &self,
        coordinates: &dyn Fn(Name) -> bool,
    ) -> Option<(BTreeMap<Name, i64>, QuasiAffine)> {
        let mut taken = BTreeMap::new();
        let mut rest = QuasiAffine {
            terms: BTreeMap::new(),
            constant: self.constant,
        };
        for (term, by) in &self.terms {
            match term {
                Term::Name(name) if coordinates(*name) => {
                    taken.insert(*name, *by);
                }
                Term::Name(_) => {
                    rest.terms.insert(term.clone(), *by);
                }
                _ if term.expression().free_vars().into_iter().any(coordinates) => return None,
                _ => {
                    rest.terms.insert(term.clone(), *by);
                }
            }
        }
        Some((taken, rest))
    }

    /// The sum and `taken` of `term`.
    fn with(mut self, term: &Term, taken: i64) -> Option<QuasiAffine> {
        let held = self.terms.entry(term.clone()).or_insert(0);
        *held = held.checked_add(taken)?;
        if *held == 0 {
            self.terms.remove(term);
        }
        Some(self)
    }

    /// The sum and `by` of `other`, or `None` where a coefficient leaves `i64`.
    pub fn plus(&self, other: &QuasiAffine, by: i64) -> Option<QuasiAffine> {
        let mut sum = self.clone();
        sum.constant = sum.constant.checked_add(other.constant.checked_mul(by)?)?;
        for (term, taken) in &other.terms {
            sum = sum.with(term, taken.checked_mul(by)?)?;
        }
        Some(sum)
    }

    fn scaled(&self, by: i64) -> Option<QuasiAffine> {
        QuasiAffine::default().plus(self, by)
    }

    /// The sum over `by`, floored.
    fn over(&self, by: i64, ctx: &SimplifyCtx) -> Option<QuasiAffine> {
        match by {
            0 => return None,
            1 => return Some(self.clone()),
            ..0 => return self.scaled(-1)?.over(by.checked_neg()?, ctx),
            _ => {}
        }
        let number = |constant| QuasiAffine {
            terms: BTreeMap::new(),
            constant,
        };
        // One the ranges hold in one block of its divisor is a number, as it stands and with its multiples taken out.
        let block = |of: &QuasiAffine, by: i64| {
            let held = of.range(ctx)?;
            let (block, last) = (held.lo.div_euclid(by.into()), held.hi.div_euclid(by.into()));
            i64::try_from(block).ok().filter(|_| block == last)
        };
        if let Some(block) = block(self, by) {
            return Some(number(block));
        }
        let (mut out, mut left, mut by) = (number(0), self.clone(), by);
        loop {
            // The whole multiples of the divisor leave the quotient.
            let mut kept = number(left.constant.rem_euclid(by));
            out.constant = out.constant.checked_add(left.constant.div_euclid(by))?;
            for (term, taken) in &left.terms {
                out = out.with(term, taken.div_euclid(by))?;
                kept = kept.with(term, taken.rem_euclid(by))?;
            }
            left = kept;
            if left.terms.is_empty() {
                return Some(out);
            }
            // What the divisor shares with the terms taken farthest is divided out, and what stands under it is its
            // own quotient by that: `(g * a + u) / (g * d)` is `(a + u / g) / d`. It is taken so where that quotient
            // is nothing new: a number, as where the ranges hold `u` under `g` (`(256 * b + c) / 4096` is `b / 16`
            // for `c` in `0..256`), or quotients the sum holds already (`(256 * b + t % 256) / 4096` is `b / 16`,
            // the remainder `t` less 256 times a quotient the sum holds).
            let mut taken: Vec<i64> = left.terms.values().copied().collect();
            taken.sort_by_key(|taken| std::cmp::Reverse(*taken));
            let mut shared = by;
            let found = taken.iter().find_map(|taken| {
                shared = common(shared, *taken);
                let mut under = number(left.constant % shared);
                for (term, taken) in &left.terms {
                    under = under.with(term, taken % shared)?;
                }
                let quotient = under.over(shared, ctx).filter(|_| shared > 1)?;
                let held = |term: &Term| {
                    !matches!(term, Term::Quotient(..)) || left.terms.contains_key(term)
                };
                (quotient.terms.keys().all(held)).then_some((shared, quotient))
            });
            let Some((shared, quotient)) = found else {
                break;
            };
            left.terms.values_mut().for_each(|taken| *taken /= shared);
            left.terms.retain(|_, taken| *taken != 0);
            left.constant /= shared;
            left = left.plus(&quotient, 1)?;
            by /= shared;
        }
        if let Some(block) = block(&left, by) {
            return out.plus(&number(block), 1);
        }
        // A quotient of a quotient, and of what stands beside one, is one quotient.
        let mut quotients = left.terms.iter().filter_map(|(term, taken)| match term {
            Term::Quotient(of, under) => Some((term, of, *under, *taken)),
            _ => None,
        });
        if let (Some((term, of, under, 1)), None) = (quotients.next(), quotients.next()) {
            let beside = left.clone().with(term, -1)?;
            let whole = of.plus(&beside, under)?;
            return out.plus(&whole.over(under.checked_mul(by)?, ctx)?, 1);
        }
        out.with(&Term::Quotient(Arc::new(left), by), 1)
    }

    /// The least and the greatest the sum can be under the ranges `ctx` gives what it reads: `None` where one has no
    /// range. It is read off the sum as it is written, where a remainder stays under its divisor, and off the sum
    /// with each value that stands beside its own quotient as its two digits: `i - i / 2` is `i / 2 + i % 2`, never
    /// below zero. Both hold, so the range is what the two leave.
    pub fn range(&self, ctx: &SimplifyCtx) -> Option<Interval> {
        let written = self.expression().range(ctx)?;
        let (mut left, mut low) = (self.clone(), Interval::new(0, 0));
        for term in self.terms.keys() {
            let Term::Quotient(of, by) = term else {
                continue;
            };
            // How often the value under the quotient stands in the sum: each of its terms as many times.
            let mut times = of.terms.iter().map(|(read, taken)| {
                let there = left.terms.get(read)?;
                (there % taken == 0).then_some(there / taken)
            });
            let Some(Some(often)) = times.next() else {
                continue;
            };
            if !times.all(|other| other == Some(often)) {
                continue;
            }
            // The value is its quotient the divisor's times, and a remainder under the divisor.
            let mut value = (**of).clone();
            value.constant = 0;
            let digits = (left.plus(&value, often.checked_neg()?))
                .and_then(|left| left.with(term, often.checked_mul(*by)?))
                .and_then(|left| Some((left, often.checked_mul(of.constant)?)));
            let Some((mut digits, past)) = digits else {
                continue;
            };
            digits.constant = digits.constant.checked_sub(past)?;
            left = digits;
            let most = i128::from(often) * i128::from(by - 1);
            low = Interval::new(low.lo + most.min(0), low.hi + most.max(0));
        }
        let Some(high) = left.expression().range(ctx) else {
            return Some(written);
        };
        Some(Interval::new(
            written.lo.max(high.lo.checked_add(low.lo)?),
            written.hi.min(high.hi.checked_add(low.hi)?),
        ))
    }

    /// What the sum costs to write: a thing for each term, and one more for a term taken other than once either
    /// way. Its number costs nothing, and a sum costs what the same sum taken away does: a test and the test that
    /// holds where it fails, which are apart by a sign and a one, are then written with the same remainders.
    fn cost(&self) -> usize {
        let terms = self
            .terms
            .values()
            .map(|taken| 1 + usize::from(taken.abs() != 1));
        terms.sum()
    }

    /// What the quotient `term` of this sum is a quotient of, each with the divisor: the sum under it, and another
    /// quotient of this sum with what stands beside that one under it. `x / 8` is a quotient of `x / 4`, and
    /// `(x + 4 * y) / 8` one of `x / 4 + y`.
    fn dividends(&self, term: &Term) -> Vec<(QuasiAffine, i64)> {
        let Term::Quotient(of, by) = term else {
            return Vec::new();
        };
        let mut out = vec![((**of).clone(), *by)];
        for under in self.terms.keys().filter(|under| *under != term) {
            let Term::Quotient(within, inner) = under else {
                continue;
            };
            let Some(mut beside) = of
                .plus(within, -1)
                .filter(|_| by % inner == 0 && by != inner)
            else {
                continue;
            };
            let whole = |taken: &i64| taken % inner == 0;
            if beside.terms.values().all(whole) && whole(&beside.constant) {
                beside.terms.values_mut().for_each(|taken| *taken /= inner);
                beside.constant /= inner;
                if let Some(dividend) = beside.with(under, 1) {
                    out.push((dividend, by / inner));
                }
            }
        }
        out
    }

    /// The sum as it is written: its remainders, each with how often it is taken, the sum it is the remainder of and
    /// the divisor, and what is left beside them. A quotient that stands with what it leaves is a remainder where
    /// that costs less to write: `x - 8 * (x / 8)` is `x % 8`, and `x / 4 - 2 * (x / 8)` is `x / 4 % 2`.
    pub fn written(&self) -> (QuasiAffine, Vec<(i64, QuasiAffine, i64)>) {
        let mut left = self.clone();
        let mut remainders = Vec::new();
        loop {
            // The remainder that leaves the least to write, the first of those that leave as little.
            let mut best = (left.cost(), None);
            for (term, taken) in &left.terms {
                for (dividend, by) in left.dividends(term) {
                    // `taken` of the quotient is `-taken / by` of the remainder, and as much less of the dividend.
                    let Some(times) = taken.checked_neg().map(|away| away / by) else {
                        continue;
                    };
                    let rest = (left.clone().with(term, -taken))
                        .filter(|_| taken % by == 0)
                        .and_then(|without| without.plus(&dividend, -times));
                    let Some(rest) = rest else {
                        continue;
                    };
                    // The remainder takes its dividend out of the sum: where a term of it would be taken more
                    // often than before, the sum is no remainder and something beside it, and is left as it is.
                    // `8 * f + 8 * (f / 8)` is not `9 * f - f % 8`, which hides the 8 the sum is a multiple of.
                    let without = left.clone().with(term, -taken).unwrap_or_default();
                    let often = |sum: &QuasiAffine, read: &Term| {
                        sum.terms.get(read).map_or(0, |by| by.abs())
                    };
                    if dividend
                        .terms
                        .keys()
                        .any(|read| often(&rest, read) > often(&without, read))
                    {
                        continue;
                    }
                    let cost = rest.cost() + 1 + usize::from(times.abs() != 1);
                    if cost < best.0 {
                        best = (cost, Some((rest, (times, dividend, by))));
                    }
                }
            }
            let Some((rest, remainder)) = best.1 else {
                break;
            };
            left = rest;
            remainders.push(remainder);
        }
        (left, remainders)
    }

    /// The sum as an expression, as it is written ([`QuasiAffine::written`]): what it adds of its names, its
    /// quotients and its remainders, then what it takes away of them, then its number.
    pub fn expression(&self) -> Expression {
        let (binary, int) = (Expression::binary, Expression::int);
        let (left, remainders) = self.written();
        let remainders = remainders.into_iter().map(|(times, of, by)| {
            (
                times,
                binary(Operation::Remainder, of.expression(), int(by)),
            )
        });
        let terms = (left.terms.iter()).map(|(term, taken)| (*taken, term.expression()));
        // What is added stands ahead of what is taken away, and a number ahead of a sum that only takes away, so
        // the sum starts with no negation where it can: `2 - k`.
        let mut parts: Vec<(i64, Expression)> = terms.chain(remainders).collect();
        parts.sort_by_key(|(taken, _)| *taken < 0);
        let leads = left.constant > 0 && parts.first().is_some_and(|(taken, _)| *taken < 0);
        let mut sum = leads.then(|| int(left.constant));
        for (taken, read) in parts {
            let times = |by: i64| match by {
                1 => read.clone(),
                _ => binary(Operation::Multiply, int(by), read.clone()),
            };
            sum = Some(match (sum, taken.checked_neg().filter(|_| taken < 0)) {
                (Some(held), Some(away)) => binary(Operation::Subtract, held, times(away)),
                (Some(held), None) => binary(Operation::Add, held, times(taken)),
                (None, _) => times(taken),
            });
        }
        match (sum, left.constant) {
            (None, number) => int(number),
            (Some(sum), number) if number == 0 || leads => sum,
            (Some(sum), number) => match number.checked_neg().filter(|_| number < 0) {
                Some(away) => binary(Operation::Subtract, sum, int(away)),
                None => binary(Operation::Add, sum, int(number)),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::expr::{Num, parse};

    fn ranges(given: &[(&str, i128)]) -> SimplifyCtx {
        given
            .iter()
            .fold(SimplifyCtx::empty(), |ctx, (name, extent)| {
                ctx.extend(name, Interval::new(0, extent - 1), None)
            })
    }

    fn read(text: &str, ctx: &SimplifyCtx) -> Option<QuasiAffine> {
        QuasiAffine::of(&parse(text).unwrap(), ctx)
    }

    /// Whether `one` and `other` are equal at every value of the names from `least` to `most`, a name of `ctx`
    /// over its range alone.
    fn equal_everywhere(one: &Expression, other: &Expression, ctx: &SimplifyCtx) -> bool {
        let (least, most) = (-9, 9);
        let mut names = one.free_vars();
        names.extend(other.free_vars());
        names.sort();
        names.dedup();
        let span = |name: &Name| match ctx.ranges.get(name) {
            Some(held) => (held.lo as i64, held.hi as i64),
            None => (least, most),
        };
        let mut at: Vec<i64> = names.iter().map(|name| span(name).0).collect();
        loop {
            let env: HashMap<Name, Num> = (names.iter().zip(&at))
                .map(|(name, value)| (*name, Num::Int(*value)))
                .collect();
            if one.eval(&env).unwrap() != other.eval(&env).unwrap() {
                return false;
            }
            let Some(moved) = (0..names.len()).find(|place| at[*place] < span(&names[*place]).1)
            else {
                return true;
            };
            at[moved] += 1;
            (0..moved).for_each(|place| at[place] = span(&names[place]).0);
        }
    }

    #[test]
    fn two_spellings_of_one_quotient_read_alike() {
        let none = SimplifyCtx::empty();
        for (one, other) in [
            ("x % 8", "x - 8 * (x / 8)"),
            ("(8 * a + b + 9) / 8", "a + 1 + (b + 1) / 8"),
            ("(8 * a + b + 9) % 8", "(b + 1) % 8"),
            ("(2 * a + 5) / 6", "(a + 2) / 3"),
            ("(x / 4 + 1) / 2", "(x + 4) / 8"),
            ("(x / 4 + y) / 2", "(x + 4 * y) / 8"),
            ("x / 4 / 2", "x / 8"),
            ("8 * (h / 4) + h % 4", "h + 4 * (h / 4)"),
            ("4 * (h / 4) + h % 4", "h"),
            ("((((x + 1) % 4 + 1) % 4 + 1) % 4 + 1) % 4", "x % 4"),
            ("x / 4 % 2", "x / 4 - 2 * (x / 8)"),
            ("x % 8 / 4", "x / 4 % 2"),
            ("x / -2", "(0 - x) / 2"),
            ("x % -3", "x + 3 * (x / -3)"),
            ("(x + y) / 1", "y + x"),
        ] {
            let (left, right) = (read(one, &none), read(other, &none));
            assert!(left.is_some() && left == right, "{one} and {other}");
            let (one, other) = (parse(one).unwrap(), parse(other).unwrap());
            assert!(equal_everywhere(&one, &other, &none), "{one} and {other}");
        }
    }

    #[test]
    fn a_quotient_the_ranges_hold_in_one_block_is_a_number() {
        for (given, one, other) in [
            (
                &[("x", 4)][..],
                "((((x + 1) % 4 + 1) % 4 + 1) % 4 + 1) % 4",
                "x",
            ),
            (&[("b", 8)], "(8 * a + b) / 8", "a"),
            (&[("b", 8)], "(8 * a + b) % 8", "b"),
            (&[("x", 8)], "x / 4 % 2", "x / 4"),
            (&[("x", 8)], "(x + 8) / 8", "1"),
            (&[("a", 3), ("b", 2)], "(2 * a + b) / 6", "0"),
            (
                &[("c", 256)],
                "(6144 * a + 256 * b + c) / 4096",
                "a + (8 * a + b) / 16",
            ),
            (
                &[("c", 256)],
                "(6144 * a + 256 * b + 2 * c) / 4096",
                "a + (1024 * a + 128 * b + c) / 2048",
            ),
            (&[("i", 41)], "(i % 4 + 3) / 4 + i / 4", "(i + 3) / 4"),
            (&[("i", 2)], "(3 - i) / 2", "1"),
            (&[("t", 384)], "(256 * b + t % 256) / 983040", "b / 3840"),
            (
                &[("t", 384)],
                "(256 * b + t % 256) / 256 % 3840",
                "b % 3840",
            ),
            (&[("t", 256)], "(256 * b + t) / 32", "8 * b + t / 32"),
            (&[("i", 2)], "(1 - i) % 2", "1 - i"),
        ] {
            let ctx = ranges(given);
            let (left, right) = (read(one, &ctx), read(other, &ctx));
            assert!(left.is_some() && left == right, "{one} and {other}");
            let (one, other) = (parse(one).unwrap(), parse(other).unwrap());
            assert!(equal_everywhere(&one, &other, &ctx), "{one} and {other}");
        }
        // A quotient that crosses a block stays a quotient.
        let crossing = read("(2 * a + b) / 3", &ranges(&[("a", 3), ("b", 2)])).unwrap();
        assert!(matches!(
            crossing.terms.keys().next(),
            Some(Term::Quotient(_, 3))
        ));
    }

    #[test]
    fn a_sum_is_written_back_with_its_values() {
        let none = SimplifyCtx::empty();
        for (text, written) in [
            ("x % 8", "x % 8"),
            ("x - 8 * (x / 8)", "x % 8"),
            ("x / 4 - 2 * (x / 8)", "x / 4 % 2"),
            ("x % 8 / 4", "x / 4 % 2"),
            ("x + x % 8", "x + x % 8"),
            ("72 * (f / 8) + 8 * (f % 8)", "8 * f + 8 * (f / 8)"),
            ("(8 * a + b + 9) / 8", "a + (b + 1) / 8 + 1"),
            ("((((x + 1) % 4 + 1) % 4 + 1) % 4 + 1) % 4", "x % 4"),
            ("(x / 4 + 1) % 2", "(x / 4 + 1) % 2"),
            ("(2 * a0 + a1) / 3", "(2 * a0 + a1) / 3"),
            ("8 * (h / 4) + h % 4", "h + 4 * (h / 4)"),
            ("3 * (x % 5) - 2 * (y / 7) + 4", ""),
            ("(x / 3 + y / 5) / 2 - x % 6", ""),
        ] {
            let held = read(text, &none).unwrap();
            let back = held.expression();
            assert!(
                written.is_empty() || back.text() == written,
                "{text}: {back}"
            );
            assert_eq!(QuasiAffine::of(&back, &none), Some(held), "{text}: {back}");
            assert!(
                equal_everywhere(&parse(text).unwrap(), &back, &none),
                "{text}: {back}"
            );
        }
    }

    /// Expressions made of sums, multiples, quotients and remainders by numbers of either sign, read with and
    /// without ranges: each is written back with its values, and reads again as it was read.
    #[test]
    fn made_up_sums_keep_their_values() {
        fn made(seed: &mut u64, depth: u32) -> String {
            let mut next = |below: u64| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) % below
            };
            let number = |drawn: u64| [-4, -3, -2, -1, 2, 3, 4, 5, 6, 8][drawn as usize];
            let kind = if depth == 0 { next(2) } else { next(8) };
            let by = number(next(10));
            let mut part = || made(seed, depth.saturating_sub(1));
            match kind {
                0 => ["x", "y"][(by & 1) as usize].to_string(),
                1 => format!("{by}"),
                2 => format!("({} + {})", part(), part()),
                3 => format!("({} - {})", part(), part()),
                4 => format!("{by} * {}", part()),
                5 | 6 => format!("({} / {by})", part()),
                _ => format!("({} % {by})", part()),
            }
        }
        let mut seed = 7;
        for ctx in [SimplifyCtx::empty(), ranges(&[("x", 6), ("y", 5)])] {
            for _ in 0..400 {
                let text = made(&mut seed, 4);
                let given = parse(&text).unwrap();
                let held = QuasiAffine::of(&given, &ctx).unwrap_or_else(|| panic!("{text}"));
                let back = held.expression();
                assert!(equal_everywhere(&given, &back, &ctx), "{text}: {back}");
                assert_eq!(QuasiAffine::of(&back, &ctx), Some(held), "{text}: {back}");
            }
        }
    }

    #[test]
    fn what_is_no_sum_is_a_term_of_its_own_where_the_reader_takes_any_integer() {
        let none = SimplifyCtx::empty();
        for (one, other) in [
            ("(x * y) % 8", "x * y - 8 * (x * y / 8)"),
            (
                "(8 * (x < 2 ? x : 2) + y + 9) / 8",
                "(x < 2 ? x : 2) + 1 + (y + 1) / 8",
            ),
            ("4 * (x / y / 4) + x / y % 4", "x / y"),
        ] {
            let read = |text: &str| QuasiAffine::with_others(&parse(text).unwrap(), &none);
            let (left, right) = (read(one), read(other));
            assert!(left.is_some() && left == right, "{one} and {other}");
            let back = left.unwrap().expression();
            assert_eq!(read(&back.text()), read(one), "{one}: {back}");
        }
    }

    /// Where nothing proves the names integers, a quotient beside what it leaves is the value, and a quotient stands
    /// as it was written: no multiple leaves it, and a quotient of a quotient stays two.
    #[test]
    fn a_sum_nothing_proves_an_integer_is_read_as_it_is_written() {
        let read = |text: &str| QuasiAffine::as_written(&parse(text).unwrap()).unwrap();
        for (one, other) in [
            ("512 * (f // 512) + f % 512", "f"),
            ("128 * (f // 64) + 2 * (f % 64)", "2 * f"),
            (
                "row * 12288 + (f // 512) * 512 + f % 512",
                "12288 * row + f",
            ),
            ("f - f % 8", "8 * (f / 8)"),
        ] {
            assert_eq!(read(one), read(other), "{one} and {other}");
        }
        for kept in [
            "(8 * a + b) / 8",
            "value / 128 / 2",
            "(2 * a + 4) / 6",
            "x * y % 3 + 1",
        ] {
            assert_eq!(read(kept).expression().text(), kept, "{kept}");
        }
    }

    #[test]
    fn what_is_no_quasi_affine_sum_is_not_read() {
        for outside in [
            "x / y",
            "x * y",
            "x % y",
            "x / 0",
            "x < 2 ? x : 2",
            "(x < 2 ? x : 2) / 2",
            "x / 2.0",
        ] {
            assert_eq!(read(outside, &SimplifyCtx::empty()), None, "{outside}");
        }
    }
}
