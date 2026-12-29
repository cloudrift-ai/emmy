//! An exact rational number: what a term of a symbol is taken by.
//!
//! Nearly all of them are a few digits long, and those are held in two machine words. A literal of a kernel is a float, so it
//! may have any of a thousand binary digits, and a product of a few such has more than fit in any word: those are held as
//! long numbers.

use std::fmt;
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{FromPrimitive, Signed, ToPrimitive};

/// A number in its lowest terms: the two words where both parts fit, and the long number only where one does not.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Q {
    Short(i64, i64),
    Long(Box<BigRational>),
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        // Two short numbers divide faster.
        if let (Ok(short), Ok(by)) = (u64::try_from(a), u64::try_from(b)) {
            let (mut a, mut b) = (short, by);
            while b != 0 {
                (a, b) = (b, a % b);
            }
            return a.into();
        }
        (a, b) = (b, a % b);
    }
    a
}

impl Q {
    pub const ZERO: Q = Q::Short(0, 1);
    pub const ONE: Q = Q::Short(1, 1);

    /// `numer / denom`, the second of which is not nought.
    fn of(numer: i128, denom: i128) -> Q {
        let common = match denom {
            1 => 1,
            _ => gcd(numer.unsigned_abs(), denom.unsigned_abs()) as i128 * denom.signum(),
        };
        let (numer, denom) = (numer / common, denom / common);
        match (i64::try_from(numer), i64::try_from(denom)) {
            (Ok(numer), Ok(denom)) => Q::Short(numer, denom),
            _ => Q::Long(Box::new(BigRational::new_raw(numer.into(), denom.into()))),
        }
    }

    fn held(long: BigRational) -> Q {
        match (long.numer().to_i64(), long.denom().to_i64()) {
            (Some(numer), Some(denom)) => Q::Short(numer, denom),
            _ => Q::Long(Box::new(long)),
        }
    }

    fn long(&self) -> BigRational {
        match self {
            Q::Short(numer, denom) => BigRational::new_raw((*numer).into(), (*denom).into()),
            Q::Long(long) => (**long).clone(),
        }
    }

    pub fn whole(value: i64) -> Q {
        Q::Short(value, 1)
    }

    /// The finite number `value`.
    pub fn float(value: f64) -> Q {
        Q::held(BigRational::from_f64(value).expect("a finite number"))
    }

    pub fn as_float(&self) -> f64 {
        match self {
            Q::Short(numer, 1) if numer.unsigned_abs() < 1 << 53 => *numer as f64,
            _ => self.long().to_f64().expect("a number"),
        }
    }

    /// The bits of the longer of its two parts.
    pub fn bits(&self) -> u64 {
        match self {
            Q::Short(..) => 64,
            Q::Long(long) => long.numer().bits().max(long.denom().bits()),
        }
    }

    /// Its words, no two numbers the same.
    pub fn words(&self, out: &mut Vec<u64>) {
        match self {
            Q::Short(numer, denom) => out.extend([0, *numer as u64, *denom as u64]),
            Q::Long(long) => {
                for part in [long.numer(), long.denom()] {
                    let digits = part.iter_u64_digits();
                    out.extend([1 + u64::from(part.is_negative()), digits.len() as u64]);
                    out.extend(digits);
                }
            }
        }
    }

    pub fn is_zero(&self) -> bool {
        *self == Q::ZERO
    }

    pub fn is_one(&self) -> bool {
        *self == Q::ONE
    }

    pub fn is_negative(&self) -> bool {
        match self {
            Q::Short(numer, _) => *numer < 0,
            Q::Long(long) => long.is_negative(),
        }
    }

    pub fn is_whole(&self) -> bool {
        match self {
            Q::Short(_, denom) => *denom == 1,
            Q::Long(long) => long.is_integer(),
        }
    }

    pub fn floor(&self) -> Q {
        match self {
            Q::Short(numer, denom) => Q::whole(numer.div_euclid(*denom)),
            Q::Long(long) => Q::held(long.floor()),
        }
    }

    pub fn abs(&self) -> Q {
        if self.is_negative() {
            -self
        } else {
            self.clone()
        }
    }

    /// One over it, which is not nought.
    pub fn over(&self) -> Q {
        &Q::ONE / self
    }

    /// The largest whole number that goes into two whole numbers.
    pub fn common(&self, other: &Q) -> Q {
        match (self, other) {
            (Q::Short(one, _), Q::Short(two, _)) => Q::of(
                gcd(one.unsigned_abs().into(), two.unsigned_abs().into()) as i128,
                1,
            ),
            _ => {
                let (one, two): (BigInt, BigInt) =
                    (self.long().to_integer(), other.long().to_integer());
                Q::held(BigRational::from_integer(num_integer::gcd(one, two)))
            }
        }
    }
}

impl PartialOrd for Q {
    fn partial_cmp(&self, other: &Q) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Q {
    fn cmp(&self, other: &Q) -> std::cmp::Ordering {
        match (self, other) {
            (Q::Short(a, b), Q::Short(c, d)) => {
                (i128::from(*a) * i128::from(*d)).cmp(&(i128::from(*c) * i128::from(*b)))
            }
            _ => self.long().cmp(&other.long()),
        }
    }
}

impl Neg for &Q {
    type Output = Q;

    fn neg(self) -> Q {
        match self {
            Q::Short(numer, denom) => Q::of(-i128::from(*numer), (*denom).into()),
            Q::Long(long) => Q::held(-(**long).clone()),
        }
    }
}

/// An operation on two numbers: `short` on the parts of two short ones, as a numerator and a denominator.
macro_rules! operation {
    ($name:ident, $method:ident, $op:tt, |$a:ident, $b:ident, $c:ident, $d:ident| $short:expr) => {
        impl $name for &Q {
            type Output = Q;

            fn $method(self, other: &Q) -> Q {
                match (self, other) {
                    (Q::Short(a, b), Q::Short(c, d)) => {
                        let [$a, $b, $c, $d] = [*a, *b, *c, *d].map(i128::from);
                        let (numer, denom) = $short;
                        Q::of(numer, denom)
                    }
                    _ => Q::held(self.long() $op other.long()),
                }
            }
        }
    };
}

operation!(Add, add, +, |a, b, c, d| if b == d { (a + c, b) } else { (a * d + c * b, b * d) });
operation!(Sub, sub, -, |a, b, c, d| if b == d { (a - c, b) } else { (a * d - c * b, b * d) });
operation!(Mul, mul, *, |a, b, c, d| (a * c, b * d));
operation!(Div, div, /, |a, b, c, d| (a * d, b * c));

impl AddAssign<&Q> for Q {
    fn add_assign(&mut self, other: &Q) {
        *self = &*self + other;
    }
}

impl fmt::Display for Q {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Q::Short(numer, 1) => write!(f, "{numer}"),
            Q::Short(numer, denom) => write!(f, "{numer}/{denom}"),
            Q::Long(long) => write!(f, "{long}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Short numbers and long ones are one kind of number: each operation gives what it gives on long ones, and what fits
    /// in two words is held so.
    #[test]
    fn a_number_is_exact_however_long_it_is() {
        let of = |numer: i64, denom: i64| Q::of(numer.into(), denom.into());
        let numbers = [
            Q::ZERO,
            Q::ONE,
            of(-3, 7),
            of(1, 1 << 40),
            of(i64::MIN, 3),
            of(i64::MAX, i64::MAX - 1),
            Q::float(0.1),
            Q::float(1e30),
            Q::float(-5e-324),
        ];
        for one in &numbers {
            for two in &numbers {
                let (long, by) = (one.long(), two.long());
                assert_eq!(one + two, Q::held(&long + &by));
                assert_eq!(one - two, Q::held(&long - &by));
                assert_eq!(one * two, Q::held(&long * &by));
                assert_eq!(one.cmp(two), long.cmp(&by));
                if !two.is_zero() {
                    assert_eq!(one / two, Q::held(&long / &by));
                }
                assert_eq!(&(one + two) - two, *one);
            }
            assert_eq!(one.floor(), Q::held(one.long().floor()));
            assert_eq!(-&-one, *one);
        }
        assert_eq!(Q::float(0.5), of(1, 2));
        assert_eq!(Q::float(0.1).as_float(), 0.1);
        assert_eq!(of(-7, 2).floor(), Q::whole(-4));
        assert_eq!(Q::whole(12).common(&Q::whole(-18)), Q::whole(6));
    }
}
