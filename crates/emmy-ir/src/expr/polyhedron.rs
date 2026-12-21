//! The integer polyhedron: a conjunction of affine comparisons over integer coordinates.
//!
//! A condition of a loop nest is mostly bounds on coordinates, each a comparison of affine sides. The integer points
//! every comparison holds at are an integer polyhedron, and what a pass asks of a condition is a question about that
//! set: whether two bounds meet, what a coordinate ranges over, whether the condition pins one coordinate to another.
//! One type answers them, so no pass reads how a condition happens to be spelled.
//!
//! Which names are coordinates is the reader's to say: the axes its loops bind. A comparison that reads any other
//! name is no constraint, since a loaded value may be a float, and `y <= k && k < y + 1` holds at `k = y + 0.5`.
//!
//! It is built up a constraint at a time, as the affine form of a sum is built a term at a time
//! (`normalize::canonical::affine_terms`). Every constraint goes in scaled to its smallest integer coefficients, and
//! is held once: one the polyhedron already says adds nothing, a tighter bound takes the place of the looser, a bound
//! that meets the opposite one makes the equality they are, and a contradiction leaves no point.
//!
//! It answers exactly or not at all. A constraint is scaled only where that is exact (`2 * i <= 4` is `i <= 2`,
//! `2 * i <= 5` stays), [`IntegerPolyhedron::implies`] reads equalities that pin a coordinate and bounds on the same
//! sum, and bounds on different sums are not combined. Only [`IntegerPolyhedron::has_point`] combines them, to prove
//! that an integer point is left or that none is. A test that is not affine in the coordinates (a comparison of a
//! loaded value) is no constraint: [`IntegerPolyhedron::of`] hands it back.

use std::collections::{BTreeMap, BTreeSet};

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

    /// The sum over `by`, which divides every coefficient and the constant.
    fn scaled_down(&self, by: i64) -> Affine {
        Affine {
            terms: (self.terms.iter())
                .map(|(name, coefficient)| (*name, coefficient / by))
                .collect(),
            constant: self.constant / by,
        }
    }

    /// [`Affine::scaled`], or `None` where a coefficient overflows.
    fn checked_scaled(&self, factor: i64) -> Option<Affine> {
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
    fn checked_plus(&self, other: &Affine) -> Option<Affine> {
        let mut terms = self.terms.clone();
        for (name, coefficient) in &other.terms {
            let held = terms.entry(*name).or_insert(0);
            *held = held.checked_add(*coefficient)?;
        }
        terms.retain(|_, coefficient| *coefficient != 0);
        let constant = self.constant.checked_add(other.constant)?;
        Some(Affine { terms, constant })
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
    /// `comparison` (`<`, `<=`, `>`, `>=`, `==`) of two affine sides as a constraint on `coordinates`, or `None`:
    /// another operation, a side that is not affine in them with integers, or a comparison that names none.
    pub fn of(comparison: &Expression, coordinates: &dyn Fn(Name) -> bool) -> Option<Constraint> {
        let (lower, upper, slack, equality) = match comparison.as_binary()? {
            (Operation::Equal, left, right) => (right, left, 0, true),
            _ => {
                let (lower, upper, slack) = bound_sides(comparison)?;
                (lower, upper, slack, false)
            }
        };
        let mut sum = Affine::difference(upper, lower, coordinates)?;
        sum.constant -= slack;
        (!sum.terms.is_empty()).then(|| Constraint { sum, equality }.scaled())
    }

    /// The constraint over its smallest integer coefficients, an equality with its first coefficient positive. A bound
    /// divides by what its coefficients share, its constant rounded down: `2 * i < 8` and `2 * i < 7` are `i < 4`. An
    /// equality divides where its constant does.
    fn scaled(mut self) -> Constraint {
        let coefficients = self.sum.terms.values();
        let divisor = coefficients.fold(0, |held, c| gcd(held, c.abs()));
        if divisor > 1 && (!self.equality || self.sum.constant % divisor == 0) {
            self.sum.terms.values_mut().for_each(|c| *c /= divisor);
            self.sum.constant = self.sum.constant.div_euclid(divisor);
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

    /// The bound `sum >= 0`.
    fn at_least_zero(sum: Affine) -> Constraint {
        Constraint {
            sum,
            equality: false,
        }
        .scaled()
    }

    /// The bounds an integer point that fails the constraint holds one of: a sum that is not at least zero is at
    /// most minus one, and one that is not zero is below zero or above it.
    pub fn failures(&self) -> Vec<Constraint> {
        let past = |sum: Affine| {
            let mut sum = sum;
            sum.constant -= 1;
            Constraint::at_least_zero(sum)
        };
        let below = past(self.sum.scaled(-1));
        if self.equality {
            vec![below, past(self.sum.clone())]
        } else {
            vec![below]
        }
    }
}

/// A bound (`<`, `<=`, `>`, `>=`) as `lower + slack <= upper`: its two sides as spelled, and one where it is strict.
fn bound_sides(comparison: &Expression) -> Option<(&Expression, &Expression, i64)> {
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

    /// The polyhedron of the comparisons of `coordinates` that `condition` joins with `&&`, and the conjuncts that
    /// are no constraint on them, each once, in the order they stand. One that is a literal says nothing, or that no
    /// point is left.
    pub fn of(
        condition: &Expression,
        coordinates: &dyn Fn(Name) -> bool,
    ) -> (IntegerPolyhedron, Vec<Expression>) {
        let mut held = IntegerPolyhedron::universe();
        let mut rest = Vec::new();
        for conjunct in condition.chain(Operation::LogicalAnd) {
            match Constraint::of(&conjunct, coordinates) {
                Some(constraint) => held.constrain(constraint),
                None if conjunct.is_truthy() || rest.contains(&conjunct) => {}
                None if conjunct.is_falsy() => held.empty = true,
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

    /// Hold `constraint` too.
    pub fn constrain(&mut self, constraint: Constraint) {
        let constraint = constraint.scaled();
        if self.empty || constraint.unsolvable() {
            self.empty = true;
            return;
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
            self.empty = if constraint.equality {
                value != -k
            } else {
                value < -k
            };
            return;
        }
        let (floor, ceiling) = (floor.map(|(h, _)| -h), ceiling.map(|(o, _)| o));
        if constraint.equality {
            self.empty = floor.is_some_and(|floor| -k < floor)
                || ceiling.is_some_and(|ceiling| -k > ceiling);
            if !self.empty {
                self.place(constraint, same, opposite);
            }
            return;
        }
        if floor.is_some_and(|floor| floor >= -k) {
            return;
        }
        match ceiling {
            Some(ceiling) if ceiling < -k => self.empty = true,
            // The floor is the ceiling: the two bounds are the equality `t == -k`.
            Some(ceiling) if ceiling == -k => {
                let equality = Constraint {
                    sum: constraint.sum,
                    equality: true,
                };
                self.empty = equality.unsolvable();
                self.place(equality, opposite, same);
            }
            _ => self.place(constraint, same, None),
        }
    }

    /// `constraint` in the earlier of the two places given, or at the end where there is none; what is held at the
    /// later place goes.
    fn place(&mut self, constraint: Constraint, one: Option<usize>, other: Option<usize>) {
        let (first, second) = match (one, other) {
            (Some(a), Some(b)) => (Some(a.min(b)), Some(a.max(b))),
            (held, None) | (None, held) => (held, None),
        };
        let Some(position) = first else {
            self.constraints.push(constraint.scaled());
            return;
        };
        self.constraints[position] = constraint.scaled();
        if let Some(second) = second {
            self.constraints.remove(second);
        }
    }

    /// Whether `constraint` holds at every point: read off the equalities that pin a coordinate, then off a held
    /// bound on the same sum, an equality where both its bounds are. `false` where this does not see it, which is no
    /// proof that it fails.
    pub fn implies(&self, constraint: &Constraint) -> bool {
        if self.empty {
            return true;
        }
        if constraint.equality && !self.holds_as_spelled(constraint) {
            let bounds = [constraint.sum.clone(), constraint.sum.scaled(-1)];
            return bounds
                .into_iter()
                .all(|sum| self.holds_as_spelled(&Constraint::at_least_zero(sum)));
        }
        self.holds_as_spelled(constraint)
    }

    /// [`IntegerPolyhedron::implies`] read off one held constraint.
    fn holds_as_spelled(&self, constraint: &Constraint) -> bool {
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

    /// Whether no point satisfies `constraint`: every point holds one bound that a point failing it holds. `false`
    /// where this does not see it.
    pub fn refutes(&self, constraint: &Constraint) -> bool {
        constraint
            .failures()
            .iter()
            .any(|failure| self.implies(failure))
    }

    /// What both this polyhedron and `other` say: every constraint of either that the other implies, an equality by
    /// its two bounds where the other says one of them. It holds every point of both.
    pub fn join(&self, other: &IntegerPolyhedron) -> IntegerPolyhedron {
        if self.empty {
            return other.clone();
        }
        if other.empty {
            return self.clone();
        }
        let mut out = IntegerPolyhedron::universe();
        for (from, to) in [(self, other), (other, self)] {
            for held in &from.constraints {
                if to.implies(held) {
                    out.constrain(held.clone());
                } else if held.equality {
                    for sum in [held.sum.clone(), held.sum.scaled(-1)] {
                        let bound = Constraint::at_least_zero(sum);
                        if to.implies(&bound) {
                            out.constrain(bound);
                        }
                    }
                }
            }
        }
        out
    }

    /// The points this holds and those `other` holds, where they are one polyhedron: what both say ([`Self::join`]),
    /// where every point of it that breaks a bound of this one is in the other.
    pub fn union(&self, other: &IntegerPolyhedron) -> Option<IntegerPolyhedron> {
        let out = self.join(other);
        let inside = |failed: Constraint| {
            let mut left = out.clone();
            left.constrain(failed);
            other.constraints.iter().all(|held| left.implies(held))
        };
        (self.constraints.iter().flat_map(Constraint::failures))
            .all(inside)
            .then_some(out)
    }

    /// Each coordinate an equality gives as a sum of the others: the equality's first coordinate at a coefficient of
    /// one, and what it equals.
    pub fn pinned(&self) -> Vec<(Name, Affine)> {
        self.constraints
            .iter()
            .filter(|held| held.equality)
            .filter_map(|held| {
                let (name, coefficient) = held.sum.terms.iter().find(|(_, c)| c.abs() == 1)?;
                // `c * name + rest == 0` with `c` of one: the coordinate is `-c * rest`.
                let mut value = held.sum.scaled(-coefficient);
                value.terms.remove(name);
                Some((*name, value))
            })
            .collect()
    }

    /// `sum` without the coordinates the equalities pin, each spelled as what it equals.
    fn reduced(&self, sum: &Affine) -> Affine {
        let mut sum = sum.clone();
        for (name, value) in self.pinned() {
            if let Some(mine) = sum.terms.remove(&name) {
                sum = sum.plus(&value.scaled(mine));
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

    /// Whether an integer point holds every constraint: `Some` where an exact elimination tells, `None` where none
    /// does. A coordinate goes where each pair of a bound below it and one above has one of them at a coefficient of
    /// one: an integer then lies between the two exactly where their combination holds. An equality goes through a
    /// coordinate it holds at a coefficient of one. Any order of exact eliminations tells the same, so the first that
    /// tells is the answer.
    pub fn has_point(&self) -> Option<bool> {
        fn point(constraints: Vec<Constraint>) -> Option<bool> {
            let mut held = Vec::with_capacity(constraints.len());
            for constraint in constraints {
                let constraint = constraint.scaled();
                let k = constraint.sum.constant;
                match constraint.sum.terms.is_empty() {
                    true if constraint.equality && k != 0 || k < 0 => return Some(false),
                    true => {}
                    false if constraint.unsolvable() => return Some(false),
                    false => held.push(constraint),
                }
            }
            if held.is_empty() {
                return Some(true);
            }
            // `c * x + rest` with `c` of one, folded into `other`'s sum: `x` is gone from it.
            let through = |x: Name, by: &Affine, other: &Affine| -> Option<Affine> {
                let (c, o) = (by.terms[&x], other.terms.get(&x).copied().unwrap_or(0));
                let (by, other) = (by.checked_scaled(o)?, other.checked_scaled(c)?);
                other.checked_plus(&by.checked_scaled(-1)?)
            };
            if let Some((at, x)) = (held.iter().enumerate())
                .filter(|(_, held)| held.equality)
                .find_map(|(at, held)| {
                    Some((at, *held.sum.terms.iter().find(|(_, c)| c.abs() == 1)?.0))
                })
            {
                let by = held.remove(at).sum;
                let by = by.checked_scaled(by.terms[&x])?;
                let rest = held.into_iter().map(|other| {
                    let sum = through(x, &by, &other.sum)?;
                    Some(Constraint { sum, ..other })
                });
                return point(rest.collect::<Option<_>>()?);
            }
            if held.iter().any(|held| held.equality) {
                return None;
            }
            let names: BTreeSet<Name> = held
                .iter()
                .flat_map(|held| held.sum.terms.keys().copied())
                .collect();
            for x in names {
                let of = |held: &Constraint| held.sum.terms.get(&x).copied().unwrap_or(0);
                let (below, above): (Vec<&Constraint>, Vec<&Constraint>) = held
                    .iter()
                    .filter(|held| of(held) != 0)
                    .partition(|held| of(held) > 0);
                let exact = below
                    .iter()
                    .all(|b| above.iter().all(|a| of(b) == 1 || of(a) == -1));
                if !exact {
                    continue;
                }
                let mut rest: Vec<Constraint> =
                    held.iter().filter(|held| of(held) == 0).cloned().collect();
                for (b, a) in below.iter().flat_map(|b| above.iter().map(move |a| (b, a))) {
                    rest.push(Constraint {
                        sum: through(x, &b.sum, &a.sum)?,
                        equality: false,
                    });
                }
                if let Some(told) = point(rest) {
                    return Some(told);
                }
            }
            None
        }
        match self.empty {
            true => Some(false),
            false => point(self.constraints.clone()),
        }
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

/// What equalities, each a sum that is zero, say of the names a reader picks as unknowns: each unknown an equality
/// holds at a coefficient of one, as a sum of the other names, and the equalities left, which hold their unknowns at
/// larger coefficients only. An equality goes through the first unknown it holds at a coefficient of one, as
/// [`IntegerPolyhedron::has_point`] eliminates.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Equalities {
    pub pinned: BTreeMap<Name, Affine>,
    pub left: Vec<Affine>,
}

impl Equalities {
    /// Hold `sum == 0` too. `false`, and nothing held changes, where it contradicts what is held: an equality left
    /// with no unknown is not zero, or its unknowns share a factor the rest does not.
    pub fn hold(&mut self, sum: Affine, unknown: &dyn Fn(Name) -> bool) -> bool {
        let mut held = self.clone();
        let mut todo = vec![sum];
        while let Some(mut sum) = todo.pop() {
            for (name, value) in &held.pinned {
                if let Some(by) = sum.terms.remove(name) {
                    sum = sum.plus(&value.scaled(by));
                }
            }
            let shared = |of: &dyn Fn(Name) -> bool| {
                let terms = sum.terms.iter().filter(|(name, _)| of(**name));
                terms.fold(0, |held, (_, c)| gcd(held, c.abs()))
            };
            let (of_unknowns, of_all) = (shared(unknown), shared(&|_| true));
            if of_unknowns == 0 {
                if !sum.terms.is_empty() || sum.constant != 0 {
                    return false;
                }
                continue;
            }
            if gcd(of_all, sum.constant.abs()) % of_unknowns != 0 {
                return false;
            }
            let sum = sum.scaled_down(of_unknowns);
            let Some((name, by)) = (sum.terms.iter())
                .find(|(name, c)| unknown(**name) && c.abs() == 1)
                .map(|(name, c)| (*name, *c))
            else {
                held.left.push(sum);
                continue;
            };
            // `by * name + rest == 0` with `by` of one: the name is `-by * rest`.
            let mut value = sum.scaled(-by);
            value.terms.remove(&name);
            for pinned in held.pinned.values_mut() {
                if let Some(times) = pinned.terms.remove(&name) {
                    *pinned = pinned.plus(&value.scaled(times));
                }
            }
            held.pinned.insert(name, value);
            todo.append(&mut held.left);
        }
        *self = held;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse as parse_expression;

    fn constraint(text: &str) -> Constraint {
        Constraint::of(&parse_expression(text).unwrap(), &|_| true).unwrap()
    }

    fn held(text: &str) -> IntegerPolyhedron {
        IntegerPolyhedron::of(&parse_expression(text).unwrap(), &|_| true).0
    }

    #[test]
    fn a_comparison_is_one_constraint_however_it_is_spelled() {
        assert_eq!(constraint("i < s + 3"), constraint("s + 2 >= i"));
        assert_eq!(constraint("2 * i <= 4"), constraint("i <= 2"));
        assert_eq!(constraint("s + 2 == i"), constraint("i - s == 2"));
        assert_eq!(constraint("2 * i + 2 * s < 8"), constraint("i + s < 4"));
        // No integer lies between the last multiple and the bound.
        assert_eq!(constraint("2 * i <= 5"), constraint("i <= 2"));
        assert_eq!(constraint("5 <= 2 * i"), constraint("3 <= i"));
        let any = |_: Name| true;
        assert!(Constraint::of(&parse_expression("x * y < 3").unwrap(), &any).is_none());
        assert!(Constraint::of(&parse_expression("1 < 3").unwrap(), &any).is_none());
        // A name that is no coordinate may hold a float, and no bound on it is a bound on integers.
        let axis = |name: Name| name == Name::from("i");
        assert!(Constraint::of(&parse_expression("i < 3").unwrap(), &axis).is_some());
        assert!(Constraint::of(&parse_expression("i < x").unwrap(), &axis).is_none());
        assert!(Constraint::of(&parse_expression("x < 3").unwrap(), &axis).is_none());
    }

    #[test]
    fn a_point_is_proved_or_refuted_by_exact_eliminations() {
        // Bounds on different sums meet: `k == 0`, `i <= k` and `1 <= i` hold at no point.
        assert_eq!(held("0 == k && i <= k && 1 <= i").has_point(), Some(false));
        assert_eq!(held("0 == k && i <= k && 0 <= i").has_point(), Some(true));
        assert_eq!(
            held("j < s + 4 && j < 6 && 5 <= j && 0 <= s && s <= 4").has_point(),
            Some(true)
        );
        // A bound goes in at its smallest coefficients: `1 <= 2 * i` is `1 <= i`, and `2 * j <= 1` is `j <= 0`.
        assert_eq!(
            held("1 <= 2 * i && i <= j && 2 * j <= 1").has_point(),
            Some(false)
        );
        // Each pair of bounds on `i` and on `j` is at a coefficient past one: no exact elimination tells.
        assert_eq!(
            held("1 <= 2 * i + 3 * j && 2 * i + 3 * j <= 1 && 0 <= 3 * i - 2 * j").has_point(),
            None
        );
    }

    #[test]
    fn each_constraint_is_held_once() {
        let mut polyhedron = IntegerPolyhedron::universe();
        let mut told = |text: &str| {
            polyhedron.constrain(constraint(text));
            polyhedron.clone()
        };
        assert_eq!(told("i < s + 5"), held("i < s + 5"));
        assert_eq!(told("i < s + 9"), held("i < s + 5"), "what is held says it");
        assert_eq!(told("i < s + 3"), held("i < s + 3"), "the tighter bound");
        assert_eq!(told("j < 8"), held("i < s + 3 && j < 8"));
        // A bound that meets the opposite one makes the equality, where the first of the two stood.
        assert_eq!(told("s + 2 <= i"), held("s + 2 == i && j < 8"));
        assert_eq!(told("i <= s + 4"), held("s + 2 == i && j < 8"));
        assert!(told("i < s + 2").is_empty(), "no point is left");
    }

    #[test]
    fn an_equality_takes_the_place_of_the_bounds_it_says() {
        let mut polyhedron = held("i < s + 5 && j < 8 && s <= i");
        polyhedron.constrain(constraint("i == s + 2"));
        assert_eq!(
            polyhedron.constraints(),
            [constraint("i == s + 2"), constraint("j < 8")]
        );
        assert!(held("i < 3 && i == 4").is_empty());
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
    fn an_equality_holds_where_both_its_bounds_do() {
        // `j` is pinned only once `i` is read in: the two bounds say `j == 0` under either spelling of the test.
        let polyhedron = held("0 <= j && 3 == i && i + j <= 3");
        assert!(polyhedron.implies(&constraint("0 == j")));
        assert!(polyhedron.implies(&constraint("3 == i + j")));
        assert!(!held("0 <= j && j <= 1").implies(&constraint("0 == j")));
    }

    #[test]
    fn a_literal_is_no_fact() {
        let any = |_: Name| true;
        let of = |text: &str| IntegerPolyhedron::of(&parse_expression(text).unwrap(), &any);
        assert_eq!(of("1 && i < 3"), (held("i < 3"), Vec::new()));
        assert!(of("0 && i < 3").0.is_empty());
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

    #[test]
    fn a_polyhedron_refutes_what_no_point_of_it_holds() {
        let polyhedron = held("s + 2 == i && j < s + 2");
        assert!(polyhedron.refutes(&constraint("s + 2 <= j")));
        assert!(polyhedron.refutes(&constraint("i == s")));
        assert!(polyhedron.refutes(&constraint("j == i")));
        assert!(!polyhedron.refutes(&constraint("j < s")));
        assert!(!polyhedron.refutes(&constraint("j == s")));
    }

    #[test]
    fn a_join_says_what_both_say() {
        let one = held("s + 2 == i && j < s + 2");
        let other = held("i < s + 5 && s <= i && j < s");
        // The equality is inside the other's bounds on the row, and the tighter bound on the column inside the wider.
        assert_eq!(one.join(&other), held("j < s + 2 && i < s + 5 && s <= i"));
        assert_eq!(other.join(&one), held("i < s + 5 && s <= i && j < s + 2"));
        // An equality the other says half of is that half.
        assert_eq!(one.join(&held("i <= s + 2")), held("i <= s + 2"));
        assert_eq!(one.join(&held("k < 4")), IntegerPolyhedron::universe());
        // No point is no reader: the join is what the other says.
        assert_eq!(held("i < 3 && 4 <= i").join(&one), one);
    }
}
