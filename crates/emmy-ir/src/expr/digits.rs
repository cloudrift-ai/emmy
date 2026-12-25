//! A number written in its digits: several names, each over a few values, that take every value of it once.
//!
//! `64 * a + b` with `b` over 64 values is one number, and `a` and `b` are its digits: a mixed-radix number. A loop
//! read at `h / 4` and at `h % 4` is cut into the loops of such digits, and loops read only together are found as the
//! digits of one loop. [`Digits`] is the one statement of what it is for names to be the digits of a number: the
//! reader that finds them in a sum and the writer of the sum they are.

use std::collections::BTreeMap;
use std::ops::Deref;

use super::Affine;
use crate::Name;

/// One digit of a number: the name that takes its values, the number it is taken by, and how many values it takes,
/// from zero.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Digit {
    pub name: Name,
    pub by: i64,
    pub extent: i64,
}

/// A number in its digits, the least significant first: each is taken by what the one below it is taken by, times
/// how many values that one takes. So no two settings of the digits are one value, and no value between two is left
/// out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Digits(Vec<Digit>);

impl Deref for Digits {
    type Target = [Digit];

    fn deref(&self) -> &[Digit] {
        &self.0
    }
}

impl Digits {
    /// The number the digits `named` spell, each with how many values it takes, the most significant first: the
    /// last is taken once. `None` where a digit would be taken by a number that leaves `i64`.
    pub fn spelled(named: impl IntoIterator<Item = (Name, i64)>) -> Option<Digits> {
        let mut digits: Vec<Digit> = (named.into_iter())
            .map(|(name, extent)| Digit {
                name,
                by: 1,
                extent,
            })
            .collect();
        digits.reverse();
        let mut by: i64 = 1;
        for digit in &mut digits {
            digit.by = by;
            by = by.checked_mul(digit.extent)?;
        }
        Some(Digits(digits))
    }

    /// `terms`, what a sum takes each name by, as one number in its digits taken some whole times: `extent` says how
    /// many values a name takes. `None` where a name has no extent, and where two of them spell one value or leave
    /// one out.
    pub fn scaled(
        terms: &BTreeMap<Name, i64>,
        extent: &dyn Fn(Name) -> Option<i64>,
    ) -> Option<Digits> {
        let digit = |(name, by): (&Name, &i64)| {
            let extent = extent(*name).filter(|extent| *extent >= 1)?;
            Some(Digit {
                name: *name,
                by: *by,
                extent,
            })
        };
        let mut digits: Vec<Digit> = terms.iter().map(digit).collect::<Option<_>>()?;
        // A digit of one value is taken by the number the one over it is, and stands under it.
        digits.sort_by_key(|digit| (digit.by.unsigned_abs(), digit.extent != 1));
        let over = |pair: &[Digit]| pair[0].by.checked_mul(pair[0].extent) == Some(pair[1].by);
        digits.windows(2).all(over).then_some(Digits(digits))
    }

    /// `sum` as one number in its digits: [`Digits::scaled`] where the sum is the number itself, which adds no
    /// number and takes its least digit once.
    pub fn of(sum: &Affine, extent: &dyn Fn(Name) -> Option<i64>) -> Option<Digits> {
        let digits = Digits::scaled(&sum.terms, extent)?;
        let itself = sum.constant == 0 && digits.first().is_none_or(|least| least.by == 1);
        itself.then_some(digits)
    }

    /// How many values the number takes; `None` where that leaves `i64`.
    pub fn extent(&self) -> Option<i64> {
        (self.iter()).try_fold(1i64, |extent, digit| extent.checked_mul(digit.extent))
    }

    /// The sum the digits are.
    pub fn sum(&self) -> Affine {
        Affine {
            terms: self.iter().map(|digit| (digit.name, digit.by)).collect(),
            constant: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(text: &str, extents: &[(&str, i64)]) -> Option<Digits> {
        let extent = |name: Name| {
            let held = extents.iter().find(|(held, _)| Name::from(*held) == name);
            held.map(|(_, extent)| *extent)
        };
        let sum = Affine::of(&crate::expr::parse(text).unwrap(), &|_| true)?;
        Digits::of(&sum, &extent)
    }

    #[test]
    fn a_sum_with_no_gap_and_no_overlap_is_one_number_in_its_digits() {
        let extents = [("a", 2), ("b", 4), ("c", 8)];
        let digits = read("32 * a + 8 * b + c", &extents).unwrap();
        let names: Vec<Name> = digits.iter().map(|digit| digit.name).collect();
        assert_eq!(names, ["c", "b", "a"].map(Name::from));
        assert_eq!(digits.extent(), Some(64));
        // A gap, an overlap, a number added, and a name of no extent are no such number.
        for other in [
            "64 * a + 8 * b + c",
            "16 * a + 8 * b + c",
            "32 * a + 8 * b + c + 1",
            "32 * a + 8 * b + d",
        ] {
            assert!(read(other, &extents).is_none(), "{other}");
        }
        assert!(read("64 * a + 16 * b + 2 * c", &extents).is_none());
    }

    #[test]
    fn the_digits_spelled_are_the_digits_read() {
        let named = [("a", 2), ("b", 4), ("c", 8)].map(|(name, extent)| (Name::from(name), extent));
        let digits = Digits::spelled(named).unwrap();
        let extent = |name: Name| {
            named
                .iter()
                .find(|(held, _)| *held == name)
                .map(|held| held.1)
        };
        assert_eq!(Digits::of(&digits.sum(), &extent), Some(digits.clone()));
        assert_eq!(
            digits.sum().expression().try_text().unwrap(),
            "32 * a + 8 * b + c"
        );
    }

    #[test]
    fn a_number_taken_some_whole_times_is_read_with_what_it_is_taken_by() {
        let terms: BTreeMap<Name, i64> = [(Name::from("a"), -12), (Name::from("b"), -3)].into();
        let extent = |name: Name| Some(if name == Name::from("b") { 4 } else { 2 });
        let digits = Digits::scaled(&terms, &extent).unwrap();
        assert_eq!(digits[0].by, -3);
        assert_eq!(digits[1].name, Name::from("a"));
    }
}
