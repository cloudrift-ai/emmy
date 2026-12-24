//! The affine sum: an expression read as integer multiples of coordinates and what is left.
//!
//! Which names are coordinates is the reader's to say. [`affine_form`] reads an expression as an anchor, which reads
//! no coordinate and may read any other name, plus an integer multiple of each coordinate. [`Affine`] is the sum whose
//! anchor is an integer: what the integer polyhedron's constraints are made of, and what any reader takes that
//! adds, scales or compares such sums. A reader that needs the anchor as an expression takes `affine_form`.
//!
//! Both read exactly or not at all: a product of two coordinates, a quotient, a coefficient that leaves `i64` are no
//! affine sum. The affine form of a value sum, whose terms are whole operands under float coefficients, is the normal
//! form's (`normalize::canonical::affine_terms`).

use std::collections::BTreeMap;

use super::{Expr, Expression, Lit, LitType, QuasiAffine, SimplifyCtx};
use crate::Name;
use crate::elementwise::Operation;

/// An affine sum over integer coordinates: `Σ coefficient · name + constant`, with no zero coefficient.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Affine {
    pub terms: BTreeMap<Name, i64>,
    pub constant: i64,
}

impl Affine {
    /// `expression` as an affine sum of `coordinates` with integer coefficients and an integer constant, or `None`:
    /// it is not affine, or it reads a name that is no coordinate.
    pub fn of(expression: &Expression, coordinates: &dyn Fn(Name) -> bool) -> Option<Affine> {
        let (anchor, mut terms) = affine_form(expression, coordinates)?;
        let constant = anchor.simplify(&SimplifyCtx::empty()).ok()?.int_literal()?;
        terms.retain(|_, coefficient| *coefficient != 0);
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

    pub fn scaled(&self, factor: i64) -> Affine {
        Affine {
            terms: self
                .terms
                .iter()
                .map(|(name, coefficient)| (*name, coefficient * factor))
                .collect(),
            constant: self.constant * factor,
        }
    }

    /// [`Affine::scaled`], or `None` where a coefficient overflows.
    pub(super) fn checked_scaled(&self, factor: i64) -> Option<Affine> {
        let terms = self
            .terms
            .iter()
            .map(|(name, c)| Some((*name, c.checked_mul(factor)?)));
        Some(Affine {
            terms: terms.collect::<Option<_>>()?,
            constant: self.constant.checked_mul(factor)?,
        })
    }

    /// [`Affine::plus`], or `None` where a coefficient overflows.
    pub(super) fn checked_plus(&self, other: &Affine) -> Option<Affine> {
        let mut terms = self.terms.clone();
        for (name, coefficient) in &other.terms {
            let held = terms.entry(*name).or_insert(0);
            *held = held.checked_add(*coefficient)?;
        }
        terms.retain(|_, coefficient| *coefficient != 0);
        let constant = self.constant.checked_add(other.constant)?;
        Some(Affine { terms, constant })
    }

    pub fn plus(&self, other: &Affine) -> Affine {
        let mut terms = self.terms.clone();
        for (name, coefficient) in &other.terms {
            *terms.entry(*name).or_insert(0) += coefficient;
        }
        terms.retain(|_, coefficient| *coefficient != 0);
        Affine {
            terms,
            constant: self.constant + other.constant,
        }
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

    /// The sum as an expression: its terms, then its constant where there is one, the order the normal form spells.
    pub fn expression(&self) -> Expression {
        let mut sum: Option<Expression> = None;
        let mut add = |term: Expression| {
            sum = Some(match sum.take() {
                Some(held) => Expression::binary(Operation::Add, held, term),
                None => term,
            });
        };
        for (name, coefficient) in &self.terms {
            add(Expression::binary(
                Operation::Multiply,
                Expression::int(*coefficient),
                Expression::var(name),
            ));
        }
        if self.constant != 0 || self.terms.is_empty() {
            add(Expression::int(self.constant));
        }
        let sum = sum.expect("a term or the constant");
        sum.simplify(&SimplifyCtx::empty()).unwrap_or(sum)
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
        Some(IndexForm::Held {
            held,
            sum: sum(of)?,
            end,
        })
    }
}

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
