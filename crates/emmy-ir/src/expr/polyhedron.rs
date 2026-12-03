//! The integer polyhedron: a conjunction of affine comparisons over integer coordinates.
//!
//! A condition of a loop nest is mostly bounds on coordinates, each a comparison of affine sides. The integer points
//! every comparison holds at are an integer polyhedron, and what a pass asks of a condition is a question about that
//! set: whether two bounds meet, what a coordinate ranges over, whether the condition pins one coordinate to another.
//! One type answers them, so no pass reads how a condition happens to be spelled.
//!
//! It is built up a constraint at a time, as the affine form of a sum is built a term at a time
//! (`normalize::canonical::affine_terms`). Every constraint goes in scaled to its smallest integer coefficients, and
//! [`Told`] says what it did: nothing new, a tighter bound, a bound that met the opposite one and made an equality, or
//! a contradiction that leaves no point.
//!
//! It answers exactly or not at all. A constraint is scaled only where that is exact (`2 * i <= 4` is `i <= 2`,
//! `2 * i <= 5` stays), [`IntegerPolyhedron::implies`] reads equalities that pin a coordinate and bounds on the same
//! sum, and bounds on different sums are not combined. A test that is not affine in the coordinates (a comparison of
//! a loaded value) is no constraint: [`IntegerPolyhedron::of`] hands it back.

use std::collections::BTreeMap;

use super::{Expression, SimplifyCtx, affine_form};
use crate::Name;
use crate::elementwise::Operation;

/// An affine sum over integer coordinates: `Σ coefficient · name + constant`, with no zero coefficient.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Affine {
    pub terms: BTreeMap<Name, i64>,
    pub constant: i64,
}

impl Affine {
    /// `expression` as an affine sum with integer coefficients and an integer constant, or `None`.
    pub fn of(expression: &Expression) -> Option<Affine> {
        let (anchor, mut terms) = affine_form(expression, &|_| true)?;
        let constant = anchor.simplify(&SimplifyCtx::empty()).ok()?.int_literal()?;
        terms.retain(|_, coefficient| *coefficient != 0);
        Some(Affine { terms, constant })
    }

    /// `left - right`.
    fn difference(left: &Expression, right: &Expression) -> Option<Affine> {
        Affine::of(&Expression::binary(
            Operation::Subtract,
            left.clone(),
            right.clone(),
        ))
    }

    fn scaled(&self, factor: i64) -> Affine {
        Affine {
            terms: self
                .terms
                .iter()
                .map(|(name, coefficient)| (*name, coefficient * factor))
                .collect(),
            constant: self.constant * factor,
        }
    }

    fn plus(&self, other: &Affine) -> Affine {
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
    fn opposes(&self, other: &Affine) -> bool {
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

/// One affine constraint: its sum is zero (`equality`), or is at least zero.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Constraint {
    pub sum: Affine,
    pub equality: bool,
}

impl Constraint {
    /// `comparison` (`<`, `<=`, `>`, `>=`, `==`) of two affine sides as a constraint on coordinates, or `None`: another
    /// operation, a side that is not affine with integers, or a comparison that names no coordinate.
    pub fn of(comparison: &Expression) -> Option<Constraint> {
        let (lower, upper, slack, equality) = match comparison.as_binary()? {
            (Operation::Equal, left, right) => (right, left, 0, true),
            _ => {
                let (lower, upper, slack) = bound_sides(comparison)?;
                (lower, upper, slack, false)
            }
        };
        let mut sum = Affine::difference(upper, lower)?;
        sum.constant -= slack;
        (!sum.terms.is_empty()).then(|| Constraint { sum, equality }.scaled())
    }

    /// The constraint over its smallest integer coefficients, where dividing is exact, an equality with its first
    /// coefficient positive.
    fn scaled(mut self) -> Constraint {
        let divisor = self
            .sum
            .terms
            .values()
            .fold(self.sum.constant.abs(), |held, c| gcd(held, c.abs()));
        if divisor > 1 {
            self.sum.terms.values_mut().for_each(|c| *c /= divisor);
            self.sum.constant /= divisor;
        }
        if self.equality && self.sum.terms.values().next().is_some_and(|c| *c < 0) {
            self.sum = self.sum.scaled(-1);
        }
        self
    }

    /// Whether no integer point satisfies an equality: its coefficients share a factor its constant lacks.
    fn unsolvable(&self) -> bool {
        let divisor = self
            .sum
            .terms
            .values()
            .fold(0, |held, c| gcd(held, c.abs()));
        self.equality && divisor > 1 && self.sum.constant % divisor != 0
    }
}

/// A bound (`<`, `<=`, `>`, `>=`) as `lower + slack <= upper`: its two sides as spelled, and one where it is strict.
pub fn bound_sides(comparison: &Expression) -> Option<(&Expression, &Expression, i64)> {
    match comparison.as_binary()? {
        (Operation::Less, left, right) => Some((left, right, 1)),
        (Operation::LessEqual, left, right) => Some((left, right, 0)),
        (Operation::Greater, left, right) => Some((right, left, 1)),
        (Operation::GreaterEqual, left, right) => Some((right, left, 0)),
        _ => None,
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// What one more constraint did to a polyhedron.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Told {
    /// It bounds a sum nothing held bounded on that side: it is held as given.
    New,
    /// What is held already says it.
    Known,
    /// It is tighter than the held constraint at this position, which it replaces.
    Tightened(usize),
    /// It met the opposite bound held at this position: the two are now the equality held there.
    Met(usize),
    /// It contradicts what is held: no point is left.
    Empty,
}

/// The integer points a conjunction of affine constraints holds at.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct IntegerPolyhedron {
    constraints: Vec<Constraint>,
    empty: bool,
}

impl IntegerPolyhedron {
    /// Every point: no constraint.
    pub fn universe() -> IntegerPolyhedron {
        IntegerPolyhedron::default()
    }

    /// The polyhedron of the comparisons `condition` joins with `&&`, and the conjuncts that are no constraint on
    /// coordinates, in the order they stand.
    pub fn of(condition: &Expression) -> (IntegerPolyhedron, Vec<Expression>) {
        let mut held = IntegerPolyhedron::universe();
        let mut rest = Vec::new();
        for conjunct in condition.chain(Operation::LogicalAnd) {
            match Constraint::of(&conjunct) {
                Some(constraint) => {
                    held.constrain(constraint);
                }
                None => rest.push(conjunct),
            }
        }
        (held, rest)
    }

    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    pub fn is_empty(&self) -> bool {
        self.empty
    }

    /// Hold `constraint` too, and say what that did.
    pub fn constrain(&mut self, constraint: Constraint) -> Told {
        let constraint = constraint.scaled();
        if self.empty || constraint.unsolvable() {
            self.empty = true;
            return Told::Empty;
        }
        // What is held on the sum `t` the constraint bounds, as `t + h`, and on the other side of it, as `-t + o`.
        let k = constraint.sum.constant;
        let same = self
            .constraints
            .iter()
            .position(|held| held.sum.terms == constraint.sum.terms);
        let opposite = self
            .constraints
            .iter()
            .position(|held| held.sum.opposes(&constraint.sum));
        let at = |position: Option<usize>| {
            position.map(|p| {
                (
                    self.constraints[p].sum.constant,
                    self.constraints[p].equality,
                )
            })
        };
        let (floor, ceiling) = (at(same), at(opposite));
        // `t` is at least `-k`, or is `-k`: what a held equality says of `t` settles either.
        let pinned = match (floor, ceiling) {
            (Some((h, true)), _) => Some(-h),
            (_, Some((o, true))) => Some(o),
            _ => None,
        };
        if let Some(value) = pinned {
            let holds = if constraint.equality {
                value == -k
            } else {
                value >= -k
            };
            self.empty = !holds;
            return if holds { Told::Known } else { Told::Empty };
        }
        let (floor, ceiling) = (floor.map(|(h, _)| -h), ceiling.map(|(o, _)| o));
        if constraint.equality {
            if floor.is_some_and(|floor| -k < floor) || ceiling.is_some_and(|ceiling| -k > ceiling)
            {
                self.empty = true;
                return Told::Empty;
            }
            return self.place(constraint, same, opposite, false);
        }
        if floor.is_some_and(|floor| floor >= -k) {
            return Told::Known;
        }
        match ceiling {
            Some(ceiling) if ceiling < -k => {
                self.empty = true;
                Told::Empty
            }
            // The floor is the ceiling: the two bounds are the equality `t == -k`.
            Some(ceiling) if ceiling == -k => {
                let equality = Constraint {
                    sum: constraint.sum,
                    equality: true,
                };
                self.empty = equality.unsolvable();
                self.place(equality, opposite, same, true)
            }
            _ => self.place(constraint, same, None, false),
        }
    }

    /// `constraint` in the earlier of the two places given, or at the end where there is none; what is held at the
    /// later place goes. The answer is the place it took: a new one, or one a bound held (`Tightened`, and `Met` where
    /// `met` says two bounds made the equality).
    fn place(
        &mut self,
        constraint: Constraint,
        one: Option<usize>,
        other: Option<usize>,
        met: bool,
    ) -> Told {
        let (first, second) = match (one, other) {
            (Some(a), Some(b)) => (Some(a.min(b)), Some(a.max(b))),
            (held, None) | (None, held) => (held, None),
        };
        let Some(position) = first else {
            self.constraints.push(constraint.scaled());
            return Told::New;
        };
        self.constraints[position] = constraint.scaled();
        if let Some(second) = second {
            self.constraints.remove(second);
        }
        if met {
            Told::Met(position)
        } else {
            Told::Tightened(position)
        }
    }

    /// Whether `constraint` holds at every point: read off the equalities that pin a coordinate, then off a held
    /// bound on the same sum. `false` where this does not see it, which is no proof that it fails.
    pub fn implies(&self, constraint: &Constraint) -> bool {
        if self.empty {
            return true;
        }
        let sum = self.reduced(&constraint.sum);
        if sum.terms.is_empty() {
            return if constraint.equality {
                sum.constant == 0
            } else {
                sum.constant >= 0
            };
        }
        let wanted = Constraint {
            sum,
            equality: constraint.equality,
        }
        .scaled();
        self.constraints.iter().any(|held| {
            // A held bound is read without the pinned coordinates too, so the two are over the same ones.
            let held = match held.equality {
                true => held.clone(),
                false => Constraint {
                    sum: self.reduced(&held.sum),
                    equality: false,
                }
                .scaled(),
            };
            let same = held.sum.terms == wanted.sum.terms;
            let (h, k) = (held.sum.constant, wanted.sum.constant);
            match (held.equality, wanted.equality) {
                (true, true) => same && h == k,
                (false, false) => same && h <= k,
                _ => false,
            }
        })
    }

    /// `sum` without the coordinates the equalities pin: each equality says what its first coordinate at coefficient
    /// one is, and the sum is spelled over the others.
    fn reduced(&self, sum: &Affine) -> Affine {
        let mut sum = sum.clone();
        for held in self.constraints.iter().filter(|held| held.equality) {
            let pinned = held.sum.terms.iter().find(|(_, c)| c.abs() == 1);
            if let Some((name, coefficient)) = pinned
                && let Some(mine) = sum.terms.get(name).copied()
            {
                sum = sum.plus(&held.sum.scaled(-mine * coefficient));
            }
        }
        sum
    }

    /// Every coordinate the polyhedron pins a constant away from `anchor`, as `(coordinate, coordinate - anchor)`,
    /// in the order the equalities were told.
    pub fn pinned_to(&self, anchor: Name) -> Vec<(Name, i64)> {
        self.constraints
            .iter()
            .filter(|held| held.equality && held.sum.terms.len() == 2)
            .filter_map(|held| {
                let of_anchor = *held.sum.terms.get(&anchor)?;
                let (name, coefficient) =
                    held.sum.terms.iter().find(|(name, _)| **name != anchor)?;
                // `c * name - c * anchor + k == 0` with `c` of one: the coordinate is the anchor less `c * k`.
                (coefficient.abs() == 1 && of_anchor == -coefficient)
                    .then(|| (*name, -coefficient * held.sum.constant))
            })
            .collect()
    }

    /// The range `low <= name < high` the constraints that name `name` beside `over` coordinates alone give it, each
    /// side the last one told, or `None` where none bounds that side. An equality gives both.
    pub fn range_of(
        &self,
        name: Name,
        over: &dyn Fn(Name) -> bool,
    ) -> (Option<Affine>, Option<Affine>) {
        let (mut low, mut high) = (None, None);
        for held in &self.constraints {
            let Some(coefficient) = held.sum.terms.get(&name).copied() else {
                continue;
            };
            if coefficient.abs() != 1
                || !held
                    .sum
                    .terms
                    .keys()
                    .all(|other| *other == name || over(*other))
            {
                continue;
            }
            // `c * name + rest` is zero or at least zero: `name` is, or is on the side `c` says of, `-c * rest`.
            let mut value = held.sum.scaled(-coefficient);
            value.terms.remove(&name);
            let mut past = value.clone();
            past.constant += 1;
            if held.equality {
                (low, high) = (Some(value), Some(past));
            } else if coefficient == 1 {
                low = Some(value);
            } else {
                high = Some(past);
            }
        }
        (low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse as parse_expression;

    fn constraint(text: &str) -> Constraint {
        Constraint::of(&parse_expression(text).unwrap()).unwrap()
    }

    fn held(text: &str) -> IntegerPolyhedron {
        IntegerPolyhedron::of(&parse_expression(text).unwrap()).0
    }

    #[test]
    fn a_comparison_is_one_constraint_however_it_is_spelled() {
        assert_eq!(constraint("i < s + 3"), constraint("s + 2 >= i"));
        assert_eq!(constraint("2 * i <= 4"), constraint("i <= 2"));
        assert_eq!(constraint("s + 2 == i"), constraint("i - s == 2"));
        assert_ne!(
            constraint("2 * i <= 5"),
            constraint("i <= 2"),
            "a bound is not rounded"
        );
        assert!(Constraint::of(&parse_expression("x * y < 3").unwrap()).is_none());
        assert!(Constraint::of(&parse_expression("1 < 3").unwrap()).is_none());
    }

    #[test]
    fn each_constraint_says_what_it_did() {
        let mut polyhedron = IntegerPolyhedron::universe();
        assert_eq!(polyhedron.constrain(constraint("i < s + 5")), Told::New);
        assert_eq!(polyhedron.constrain(constraint("i < s + 9")), Told::Known);
        assert_eq!(
            polyhedron.constrain(constraint("i < s + 3")),
            Told::Tightened(0)
        );
        assert_eq!(polyhedron.constrain(constraint("j < 8")), Told::New);
        assert_eq!(polyhedron.constrain(constraint("s + 2 <= i")), Told::Met(0));
        assert_eq!(polyhedron.constraints()[0], constraint("s + 2 == i"));
        assert_eq!(polyhedron.constrain(constraint("i <= s + 4")), Told::Known);
        assert_eq!(polyhedron.constrain(constraint("i < s + 2")), Told::Empty);
        assert!(polyhedron.is_empty());
    }

    #[test]
    fn an_equality_takes_the_place_of_the_bounds_it_says() {
        let mut polyhedron = held("i < s + 5 && j < 8 && s <= i");
        assert_eq!(
            polyhedron.constrain(constraint("i == s + 2")),
            Told::Tightened(0)
        );
        assert_eq!(
            polyhedron.constraints(),
            [constraint("i == s + 2"), constraint("j < 8")]
        );
        assert_eq!(held("i < 3").constrain(constraint("i == 4")), Told::Empty);
        assert_eq!(held("2 * i <= 5 && 5 <= 2 * i").constraints().len(), 1);
        assert!(
            held("2 * i <= 5 && 5 <= 2 * i").is_empty(),
            "no integer is two and a half"
        );
    }

    #[test]
    fn what_a_polyhedron_says_is_read_through_what_it_pins() {
        let polyhedron = held("s + 2 == i && j < s + 2");
        assert!(polyhedron.implies(&constraint("i < s + 3")));
        assert!(polyhedron.implies(&constraint("j < i")));
        assert!(polyhedron.implies(&constraint("i - s == 2")));
        assert!(polyhedron.implies(&constraint("j <= s + 4")));
        assert!(!polyhedron.implies(&constraint("j < s")));
        assert!(!polyhedron.implies(&constraint("k < 4")));
    }

    #[test]
    fn a_coordinate_reads_its_range_and_what_it_is_pinned_to() {
        let polyhedron = held("s + 2 == i && j < s + 2 && 0 <= j && k < n");
        let s = Name::from("s");
        let text = |side: Option<Affine>| side.map(|sum| sum.expression().to_string());
        let (low, high) = polyhedron.range_of(Name::from("i"), &|name| name == s);
        assert_eq!(
            (text(low), text(high)),
            (Some("s + 2".into()), Some("s + 3".into()))
        );
        let (low, high) = polyhedron.range_of(Name::from("j"), &|name| name == s);
        assert_eq!(
            (text(low), text(high)),
            (Some("0".into()), Some("s + 2".into()))
        );
        // A bound over a coordinate the reader does not allow is no bound for it.
        assert_eq!(
            polyhedron.range_of(Name::from("k"), &|name| name == s),
            (None, None)
        );
        assert_eq!(polyhedron.pinned_to(s), [(Name::from("i"), 2)]);
        assert_eq!(
            held("i == j").pinned_to(Name::from("j")),
            [(Name::from("i"), 0)]
        );
    }
}
