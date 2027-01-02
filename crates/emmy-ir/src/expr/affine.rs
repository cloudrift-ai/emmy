//! The affine sum: an expression read as integer multiples of coordinates and what is left.
//!
//! Both readers here are the quasi-affine sum ([`QuasiAffine`]) split by the coordinates, so there is one reading of
//! an expression as a sum. Which names are coordinates is the reader's to say. [`affine_form`] reads an expression
//! as an anchor, which reads no coordinate and may read any other name, plus an integer multiple of each coordinate.
//! [`Affine`] is the sum whose anchor is an integer: what the integer polyhedron's constraints are made of, and what
//! any reader takes that adds, scales or compares such sums. A reader that needs the anchor as an expression takes
//! `affine_form`.
//!
//! Both read exactly or not at all: a product of two coordinates, a quotient of a coordinate, a coefficient that
//! leaves `i64` are no affine sum. Neither says the names are integers, so a quotient stands as it was written. The
//! affine form of a value sum, whose terms are whole operands under float coefficients, is the normal form's
//! (`normalize::canonical::affine_terms`).

use std::collections::BTreeMap;

use super::{Expr, Expression, LitType, QuasiAffine, SimplifyCtx, Term};
use crate::Name;
use crate::elementwise::Operation;

/// A sum over integer coefficients: `Σ coefficient · term + constant`, with no zero coefficient. Over names it is the
/// affine sum ([`Affine`]), and over names and quotients by a number the quasi-affine one ([`QuasiAffine`]).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct IntegerSum<T> {
    pub terms: BTreeMap<T, i64>,
    pub constant: i64,
}

impl<T> Default for IntegerSum<T> {
    fn default() -> IntegerSum<T> {
        IntegerSum {
            terms: BTreeMap::new(),
            constant: 0,
        }
    }
}

impl<T: Ord + Clone> IntegerSum<T> {
    /// The number the sum is, where it reads nothing.
    pub fn number(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    /// The sum and `taken` of `term`.
    pub(super) fn with(mut self, term: &T, taken: i64) -> Option<IntegerSum<T>> {
        let held = self.terms.entry(term.clone()).or_insert(0);
        *held = held.checked_add(taken)?;
        if *held == 0 {
            self.terms.remove(term);
        }
        Some(self)
    }

    /// The sum and `by` of `other`, or `None` where a coefficient leaves `i64`.
    pub fn plus(&self, other: &IntegerSum<T>, by: i64) -> Option<IntegerSum<T>> {
        let mut sum = self.clone();
        sum.constant = sum.constant.checked_add(other.constant.checked_mul(by)?)?;
        for (term, taken) in &other.terms {
            sum = sum.with(term, taken.checked_mul(by)?)?;
        }
        Some(sum)
    }

    /// `by` of the sum, or `None` where a coefficient leaves `i64`.
    pub fn scaled(&self, by: i64) -> Option<IntegerSum<T>> {
        IntegerSum::default().plus(self, by)
    }
}

/// An affine sum over integer coordinates: `Σ coefficient · name + constant`, with no zero coefficient.
pub type Affine = IntegerSum<Name>;

impl Affine {
    /// `expression` as an affine sum of `coordinates` with integer coefficients and an integer constant, or `None`:
    /// it is not affine, or it reads a name that is no coordinate.
    pub fn of(expression: &Expression, coordinates: &dyn Fn(Name) -> bool) -> Option<Affine> {
        let (terms, rest) = QuasiAffine::as_written(expression)?.split(coordinates)?;
        let constant = rest.number()?;
        Some(Affine { terms, constant })
    }

    /// `left - right`.
    pub fn difference(
        left: &Expression,
        right: &Expression,
        coordinates: &dyn Fn(Name) -> bool,
    ) -> Option<Affine> {
        Affine::of(
            &Expression::binary(Operation::Subtract, left.clone(), right.clone()),
            coordinates,
        )
    }

    /// Whether `other` is this sum's coefficients negated, whatever the constants.
    pub(super) fn opposes(&self, other: &Affine) -> bool {
        self.terms.len() == other.terms.len()
            && self
                .terms
                .iter()
                .zip(&other.terms)
                .all(|(mine, theirs)| mine.0 == theirs.0 && *mine.1 == -*theirs.1)
    }

    /// The sum as an expression, as the quasi-affine sum of its names writes it.
    pub fn expression(&self) -> Expression {
        let terms = (self.terms.iter())
            .map(|(name, by)| (Term::Name(*name), *by))
            .collect();
        let constant = self.constant;
        QuasiAffine { terms, constant }.expression()
    }
}

/// What a load reads a buffer at, in the normal form: a sum of names and of quotients by a number, each taken some
/// whole times, and a number ([`QuasiAffine`]), or one choice between two such sums. A name is a coordinate or an
/// integer a statement loaded, which a cast to an integer leaves as it is. A store writes at a sum alone: a choice
/// there could write one cell twice.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum IndexForm {
    Sum(QuasiAffine),
    /// The first of `sides` where `apart`, the left of the test less its right, is to zero as `test` says, and the
    /// second elsewhere: a clamp, a row read in place of one past the end, a table read at a signed code.
    Choice {
        test: Operation,
        apart: QuasiAffine,
        sides: [QuasiAffine; 2],
    },
    /// The lesser or the greater of a sum and a number, as `held` says: a clamp the simplifier leaves whole.
    Held {
        held: Operation,
        sum: QuasiAffine,
        end: i64,
    },
    /// A sum held between two numbers, `minimum(most, maximum(least, sum))` or the other way round: a read kept
    /// inside its buffer at both ends. The form keeps the clamp in the index and cuts no loop where it bends.
    Between {
        sum: QuasiAffine,
        least: i64,
        most: i64,
    },
}

impl IndexForm {
    /// `expression` as an index of the form, or `None`: it reads a product of two names, a quotient by a name, a
    /// choice under a quotient, or a choice inside a choice.
    pub fn of(expression: &Expression) -> Option<IndexForm> {
        fn named(expression: &Expression) -> Expression {
            match &**expression {
                Expr::Cast(to, inner) if to.is(LitType::Int) && inner.as_var().is_some() => {
                    inner.clone()
                }
                _ => expression.map_children(&mut |child| named(child)),
            }
        }
        let sum =
            |expression: &Expression| QuasiAffine::of(&named(expression), &SimplifyCtx::empty());
        if let Some(sum) = sum(expression) {
            return Some(IndexForm::Sum(sum));
        }
        if let Some((test, [one, other])) = expression.choice() {
            let (test, [left, right]) = test.operation()? else {
                return None;
            };
            let apart = sum(&Expression::binary(
                Operation::Subtract,
                left.clone(),
                right.clone(),
            ))?;
            return test.is_comparison().then_some(IndexForm::Choice {
                test,
                apart,
                sides: [sum(one)?, sum(other)?],
            });
        }
        let (held @ (Operation::Minimum | Operation::Maximum), [one, other]) =
            expression.operation()?
        else {
            return None;
        };
        let (end, of) = match (one.int_literal(), other.int_literal()) {
            (Some(end), _) => (end, other),
            (_, Some(end)) => (end, one),
            _ => return None,
        };
        if let Some(sum) = sum(of) {
            return Some(IndexForm::Held { held, sum, end });
        }
        // A clamp on both sides: the other of the two inside, against a number.
        let (inner @ (Operation::Minimum | Operation::Maximum), [one, other]) = of.operation()?
        else {
            return None;
        };
        let (other_end, of) = match (one.int_literal(), other.int_literal()) {
            (Some(end), _) => (end, other),
            (_, Some(end)) => (end, one),
            _ => return None,
        };
        let (least, most) = match held {
            Operation::Minimum => (other_end, end),
            _ => (end, other_end),
        };
        (inner != held).then_some(IndexForm::Between {
            sum: sum(of)?,
            least,
            most,
        })
    }
}

/// `expression` as `anchor + Σ coeffs[v]·v` over `vars`; `None` when it is not affine in them. The anchor is the
/// rest of the quasi-affine sum, as that sum writes it.
pub fn affine_form(
    expression: &Expression,
    vars: &dyn Fn(Name) -> bool,
) -> Option<(Expression, BTreeMap<Name, i64>)> {
    let (terms, rest) = QuasiAffine::as_written(expression)?.split(vars)?;
    Some((rest.expression(), terms))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn an_index_is_a_sum_or_one_choice_between_two() {
        let read = |text: &str| IndexForm::of(&crate::expr::parse(text).unwrap());
        assert!(matches!(read("8 * p0 + p1 - 1"), Some(IndexForm::Sum(_))));
        // A clamp, a row read in place of one past the end, and a table read at a signed code a statement loaded.
        for choice in [
            "t < 3 ? 0 : t - 3",
            "p1 + a0 < 3 ? p1 + a0 + 1 : 0",
            "(int)v < 0 ? (int)v + 256 : (int)v",
        ] {
            assert!(
                matches!(read(choice), Some(IndexForm::Choice { .. })),
                "{choice}"
            );
        }
        let Some(IndexForm::Choice { test, apart, .. }) = read("i + 1 < 2 * j ? i : j") else {
            panic!("a choice");
        };
        assert_eq!((test, apart.constant), (Operation::Less, 1));
        assert!(matches!(
            read("minimum(30, 8 * p0 + p1)"),
            Some(IndexForm::Held { end: 30, .. })
        ));
        // A read kept inside its buffer at both ends.
        for both in [
            "minimum(5, maximum(0, p0 - 1))",
            "maximum(0, minimum(p0 - 1, 5))",
        ] {
            let Some(IndexForm::Between { least, most, .. }) = read(both) else {
                panic!("{both}");
            };
            assert_eq!((least, most), (0, 5), "{both}");
        }
        assert!(read("minimum(5, minimum(0, p0 - 1))").is_none());
        // A quotient and a remainder by a number, of a name and of a sum.
        for quotient in ["m / 8", "a1 % 2", "(2 * a0 + a1) / 3"] {
            assert!(
                matches!(read(quotient), Some(IndexForm::Sum(_))),
                "{quotient}"
            );
        }
        // A product of two names, a quotient by a name, and a choice under a sum, a quotient or a choice are outside
        // the form.
        for outside in [
            "i * j",
            "i / j",
            "(i < 2 ? i : 2) / 3",
            "(i < 2 ? i : 2) + j",
            "i < 2 ? (j < 1 ? 0 : j) : 2",
        ] {
            assert_eq!(read(outside), None, "{outside}");
        }
    }
}
