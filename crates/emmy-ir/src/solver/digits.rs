//! A place read in its digits: the one way the solver reads what a place passes.
//!
//! A place passes integer expressions of its own coordinates. One it reads through a quotient or a remainder by a
//! number is the sum of its digits there ([`in_their_digits`]), so what the solver is given is a sum of digits and no
//! quotient. The cut of one coordinate by its divisors ([`cut`]) is the same for a place and for the loops of a nest.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::Name;
use crate::axis::SYMBOLIC_AXIS_HI;
use crate::elementwise::Operation;
use crate::expr::{Digits, Expression, Interval, QuasiAffine, SimplifyCtx, Term};

/// The numbers `e` divides the coordinate `name` by, or takes its remainder by, into `out`: the divisor of each
/// quotient of the coordinate alone that the quasi-affine sum of `e` holds, read under the ranges `ctx`. A remainder
/// is its quotient there, and a digit, `(x / 4) % 2`, the quotients by 4 and by 8, so the coordinate is cut at both
/// ends of the digit at once. A quotient of the coordinate and a number, `(x + 1) / 4`, is no digit of it.
pub(crate) fn divisors_in(e: &Expression, name: Name, ctx: &SimplifyCtx, out: &mut BTreeSet<i64>) {
    fn held(sum: &QuasiAffine, name: Name, ctx: &SimplifyCtx, out: &mut BTreeSet<i64>) {
        for term in sum.terms.keys() {
            match term {
                Term::Name(_) => {}
                Term::Quotient(of, by) => {
                    let alone = of.constant == 0
                        && of.terms.len() == 1
                        && of.terms.get(&Term::Name(name)) == Some(&1);
                    if alone {
                        out.insert(*by);
                    }
                    held(of, name, ctx, out);
                }
                Term::Other(_) => {
                    for child in term.expression().children() {
                        divisors_in(&child, name, ctx, out);
                    }
                }
            }
        }
    }
    match QuasiAffine::with_others(e, ctx) {
        Some(sum) => held(&sum, name, ctx, out),
        None => (e.children().iter()).for_each(|child| divisors_in(child, name, ctx, out)),
    }
}

/// The extents of the digits a coordinate of `extent` values read by `divisors` is cut into, the most significant
/// first: one extent where no divisor cuts it. With `short` a divisor that does not divide the extent cuts it too,
/// and the last block is short: a loop runs whole blocks, and what a value reads of a coordinate need not.
pub(crate) fn digits_of(extent: i64, divisors: &BTreeSet<i64>, short: bool) -> Vec<i64> {
    let mut kept: Vec<i64> = Vec::new();
    for by in divisors {
        let nests = kept.last().is_none_or(|last| by % last == 0);
        if *by < extent && (short || extent % by == 0) && nests {
            kept.push(*by);
        }
    }
    let mut digits = Vec::with_capacity(kept.len() + 1);
    let mut of = extent;
    for by in kept.iter().rev() {
        digits.push((of + by - 1) / by);
        of = *by;
    }
    digits.push(of);
    digits
}

/// The coordinate `name` in digits of the extents `extents`, the most significant first, each named after it: the
/// coordinate is their sum.
pub(crate) fn spelled(name: Name, extents: &[i64]) -> Option<Digits> {
    let named = |(place, extent): (usize, &i64)| (Name::new(&format!("{name}_d{place}")), *extent);
    Digits::spelled(extents.iter().enumerate().map(named))
}

/// The coordinate `name` of `extent` values in the digits the divisors `by` cut it into ([`digits_of`]), each named
/// after it ([`spelled`]); `None` where they leave it whole.
pub(crate) fn cut(name: Name, extent: i64, by: &BTreeSet<i64>, short: bool) -> Option<Digits> {
    let extents = digits_of(extent, by, short);
    (extents.len() > 1)
        .then(|| spelled(name, &extents))
        .flatten()
}

/// Expressions read with their coordinates in digits ([`in_their_digits`]): what each holds then, the ranges they
/// stand under with those of the digits, and the digits of each coordinate that was cut.
pub(crate) struct InDigits {
    pub held: Vec<Expression>,
    pub ctx: SimplifyCtx,
    pub cut: BTreeMap<Name, Digits>,
}

impl InDigits {
    /// What each digit is of the coordinate it was cut from: the quotient by what the digit is taken by, and of
    /// that what the digit's values leave.
    pub fn back(&self) -> HashMap<Name, Expression> {
        let (binary, int) = (Expression::binary, Expression::int);
        let digits =
            (self.cut.iter()).flat_map(|(name, cut)| cut.iter().map(move |digit| (name, digit)));
        digits
            .map(|(name, digit)| {
                let over = binary(Operation::Divide, Expression::var(name), int(digit.by));
                let left = binary(Operation::Remainder, over, int(digit.extent));
                (digit.name, left)
            })
            .collect()
    }
}

/// What `read` holds, with each coordinate it reads through a quotient or a remainder by a number in its digits, as
/// the loops of a nest are ([`digits_of`]): it is then a sum of them and no quotient, `x / 8` the block and `x / 4`
/// twice the block and the half of it. With `short` a coordinate the divisor does not divide is cut all the same,
/// its last block short. This is the one way a place is read in its digits: the solver reads every place of a table
/// so, and a nest the loops another nest may share.
pub(crate) fn in_their_digits(read: &[Expression], ctx: &SimplifyCtx, short: bool) -> InDigits {
    let (mut ctx, mut at, mut found) = (ctx.clone(), HashMap::new(), BTreeMap::new());
    let names: BTreeSet<Name> = read.iter().flat_map(|held| held.free_vars()).collect();
    for name in names {
        let mut by = BTreeSet::new();
        (read.iter()).for_each(|held| divisors_in(held, name, &ctx, &mut by));
        // A coordinate of a symbolic axis has no digits: its range ends at no number.
        let counted = |range: &&Interval| range.lo == 0 && range.hi < SYMBOLIC_AXIS_HI;
        let Some(range) = ctx.ranges.get(&name).filter(counted) else {
            continue;
        };
        let Some(digits) = cut(name, range.hi as i64 + 1, &by, short) else {
            continue;
        };
        for digit in digits.iter() {
            let range = Interval::new(0, i128::from(digit.extent) - 1);
            ctx = ctx.extend(&digit.name, range, None);
        }
        at.insert(name, digits.sum().expression());
        found.insert(name, digits);
    }
    let held = read.iter().map(|held| {
        let made = held.substitute(&at);
        made.simplify(&ctx).unwrap_or(made)
    });
    InDigits {
        held: held.collect(),
        ctx,
        cut: found,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse;

    /// A coordinate is cut where the quasi-affine sum of an index divides it alone: at both ends of a digit, under
    /// a whole multiple that left the quotient, and inside a choice. A quotient of the coordinate and a number, or
    /// of a multiple of it, is no digit of it.
    #[test]
    fn the_divisors_of_a_coordinate_are_those_of_its_quotients_alone() {
        let ctx = SimplifyCtx::empty()
            .extend("x", Interval::new(0, 63), None)
            .extend("y", Interval::new(0, 3), None);
        for (index, by) in [
            ("x / 4 % 2", &[4, 8][..]),
            ("x % 8 + x / 2", &[2, 8]),
            ("(8 * y + x) / 4", &[4]),
            ("(x + 16) / 8", &[8]),
            ("x / 4 < 2 ? x / 2 : 0", &[2, 4]),
            ("(x + 1) / 4", &[]),
            ("3 * x / 8", &[]),
            ("y / 4", &[]),
        ] {
            let mut found = BTreeSet::new();
            divisors_in(&parse(index).unwrap(), Name::new("x"), &ctx, &mut found);
            assert_eq!(found.into_iter().collect::<Vec<_>>(), by, "{index}");
        }
    }
}
