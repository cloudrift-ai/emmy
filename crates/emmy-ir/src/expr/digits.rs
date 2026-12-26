//! A number written in its digits: several names, each over a few values, that take every value of it once.
//!
//! `64 * a + b` with `b` over 64 values is one number, and `a` and `b` are its digits: a mixed-radix number. A loop
//! read at `h / 4` and at `h % 4` is cut into the loops of such digits, and loops read only together are found as the
//! digits of one loop. [`Digits`] is the one statement of what it is for names to be the digits of a number, and the
//! writer of the sum they are. Whether the names a sum reads are such digits is asked of the solver
//! (`normalize::digits::one_number`), which holds what a place passes to the number its names spell here.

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

    #[test]
    fn the_digits_spelled_are_each_taken_by_the_values_below_it() {
        let named = [("a", 2), ("b", 4), ("c", 8)].map(|(name, extent)| (Name::from(name), extent));
        let digits = Digits::spelled(named).unwrap();
        let names: Vec<Name> = digits.iter().map(|digit| digit.name).collect();
        assert_eq!(names, ["c", "b", "a"].map(Name::from));
        assert_eq!(digits.extent(), Some(64));
        assert_eq!(
            digits.sum().expression().try_text().unwrap(),
            "32 * a + 8 * b + c"
        );
    }
}
