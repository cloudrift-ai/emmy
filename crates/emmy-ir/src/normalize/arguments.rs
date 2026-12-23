//! What the parameters of a subroutine are: each expression a value reads of the coordinates around it, whole.
//!
//! A value's cone reads the outside through its arguments, and each argument is a parameter as it stands: nothing is
//! read into digits and no offset is moved. What the values of one way read of a parameter between them is its box
//! ([`boxed`]): every integer from the least any of them reads to the greatest.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::outline::Passed;
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx, affine_form};

/// A sum of coordinates and an integer: how many times it takes each coordinate, and the integer.
pub(super) type Affine = (BTreeMap<Name, i64>, i64);

/// A sum of parts and an integer: how many times it takes each part, by the part's text, and the integer.
pub(super) type Sum = (BTreeMap<String, i64>, i64);

/// One parameter at one value: the expression passed for it and the least and the greatest value that takes, or a
/// coordinate over an axis of symbolic extent, which is read as it is.
#[derive(Clone, Debug)]
pub(super) struct Parameter {
    value: Expression,
    ends: (i64, i64),
    axis: Option<Dim>,
    /// The value as a sum: each part it takes a multiple of, with the multiple and the least and the greatest value of
    /// the part, and the integer added. `None` where a part has no such range.
    sum: Option<(Vec<Part>, i64)>,
}

/// One part of a sum: the multiple, what is multiplied, and the least and the greatest value that takes.
type Part = (i64, Expression, (i64, i64));

impl Parameter {
    /// The parameter a value passes one integer for.
    pub(super) fn literal(value: i64) -> Parameter {
        Parameter {
            value: Expression::int(value),
            ends: (value, value),
            axis: None,
            sum: Some((Vec::new(), value)),
        }
    }

    /// What a value passes for the parameter.
    pub(super) fn value(&self) -> &Expression {
        &self.value
    }

    /// The parameter as a sum of the coordinates it reads and an integer: how many times it takes each, and the
    /// integer. `None` where it is no such sum (a quotient, a choice between two).
    pub(super) fn affine(&self) -> Option<Affine> {
        affine(&self.value)
    }

    /// The least and the greatest value it takes.
    pub(super) fn ends(&self) -> Option<(i64, i64)> {
        self.axis.is_none().then_some(self.ends)
    }

    /// The parameter as a sum of parts and an integer: how many times it takes each part, by the part's text, and the
    /// integer. A part is a coordinate, or what is no sum of them (a quotient, a remainder, a choice between two).
    /// `None` where it is no such sum.
    pub(super) fn parts(&self) -> Option<Sum> {
        match &self.sum {
            Some((parts, more)) => {
                let parts = parts.iter().map(|(times, part, _)| (part.text(), *times));
                Some((parts.collect(), *more))
            }
            None => {
                let (terms, more) = self.affine()?;
                let parts = terms
                    .into_iter()
                    .map(|(name, times)| (name.to_string(), times));
                Some((parts.collect(), more))
            }
        }
    }

    /// Whether this and `other` are two coordinates that are no one coordinate: each a sum of coordinates, neither
    /// the other taken some integer times with an integer more. An integer is none, and neither is `7 - i` beside `i`.
    pub(super) fn apart_from(&self, other: &Parameter) -> bool {
        let (Some((own, _)), Some((base, _))) = (self.affine(), other.affine()) else {
            return false;
        };
        let multiple = |of: &BTreeMap<Name, i64>, by: &BTreeMap<Name, i64>| {
            let times = by
                .iter()
                .next()
                .and_then(|(name, each)| Some(of.get(name)? / each));
            times.is_some_and(|times| {
                of.len() == by.len()
                    && by
                        .iter()
                        .all(|(name, each)| of.get(name) == Some(&(each * times)))
            })
        };
        !own.is_empty() && !base.is_empty() && !multiple(&own, &base) && !multiple(&base, &own)
    }

    /// The axis it stands over and the coordinate it is, where it is one read as it is.
    pub(super) fn axis(&self) -> Option<(&Dim, &Expression)> {
        self.axis.as_ref().map(|extent| (extent, &self.value))
    }
}

/// `value` as a sum of the coordinates it reads and an integer; `None` where it is no such sum.
pub(super) fn affine(value: &Expression) -> Option<Affine> {
    let (more, terms) = affine_form(value, &|_| true)?;
    let terms = terms.into_iter().filter(|(_, times)| *times != 0);
    // The integer comes back as the sum it was read off, `0 + 1`.
    let more = more.simplify(&SimplifyCtx::empty()).ok()?.int_literal()?;
    Some((terms.collect(), more))
}

/// One axis of the box of a parameter: `count` values from `least`, a `step` apart, and the place on it each value
/// reads.
pub(super) struct Side {
    pub(super) least: i64,
    pub(super) step: i64,
    pub(super) count: i64,
    pub(super) at: Vec<Expression>,
}

/// The values several values of one way read of a parameter between them, `read` what each does, as the sides of a
/// box that holds no value between the parts the calls read. Where every value passes a sum of the same multiples
/// (a block and a row in it, `64 * b + r`), each part is a side that steps by its multiple, and the integers the
/// values add are one side more, stepping by what they differ by. Two sides that tile are one: sixteenth rows at
/// blocks of 64 are every sixteenth row. The sides stand from the greatest step. Anything else is one side, every
/// integer from the least to the greatest.
pub(super) fn boxed(read: Vec<Parameter>) -> Vec<Side> {
    by_parts(&read).unwrap_or_else(|| {
        let least = read.iter().map(|held| held.ends.0).min().unwrap_or(0);
        let most = read.iter().map(|held| held.ends.1).max().unwrap_or(0);
        let at = |held: &Parameter| past(held.value.clone(), least);
        vec![Side {
            least,
            step: 1,
            count: most - least + 1,
            at: read.iter().map(at).collect(),
        }]
    })
}

/// `value` less `least`.
fn past(value: Expression, least: i64) -> Expression {
    Expression::binary(Operation::Subtract, value, Expression::int(least))
}

/// [`boxed`] by the parts of the sums `read` are; `None` where they are no sums of the same multiples, each
/// multiple positive and taken once.
fn by_parts(read: &[Parameter]) -> Option<Vec<Side>> {
    let sums: Vec<&(Vec<Part>, i64)> = read
        .iter()
        .map(|held| held.sum.as_ref())
        .collect::<Option<_>>()?;
    let mut ordered: Vec<Vec<&Part>> = Vec::with_capacity(sums.len());
    for (parts, _) in &sums {
        let mut parts: Vec<&Part> = parts.iter().collect();
        parts.sort_by_key(|(multiple, ..)| *multiple);
        let apart = parts.windows(2).all(|pair| pair[0].0 < pair[1].0);
        if !apart || parts.iter().any(|(multiple, ..)| *multiple < 1) {
            return None;
        }
        ordered.push(parts);
    }
    let multiples = |parts: &Vec<&Part>| {
        parts
            .iter()
            .map(|(multiple, ..)| *multiple)
            .collect::<Vec<i64>>()
    };
    if ordered
        .iter()
        .any(|parts| multiples(parts) != multiples(&ordered[0]))
    {
        return None;
    }
    // Each part over the values the sites read of it between them, and what a site adds once its parts count from
    // their least.
    let mut sides: Vec<Side> = Vec::with_capacity(ordered[0].len() + 1);
    let mut added: Vec<i64> = sums.iter().map(|(_, more)| *more).collect();
    for part in 0..ordered[0].len() {
        let step = ordered[0][part].0;
        let least = ordered.iter().map(|parts| parts[part].2.0).min()?;
        let most = ordered.iter().map(|parts| parts[part].2.1).max()?;
        for held in added.iter_mut() {
            *held += step * least;
        }
        let at = ordered
            .iter()
            .map(|parts| past(parts[part].1.clone(), least));
        sides.push(Side {
            least: 0,
            step,
            count: most - least + 1,
            at: at.collect(),
        });
    }
    // What the values add is read by each multiple, the greatest first: how many of it each adds goes to that part,
    // so a value sixteen heads on is the head sixteen on and no row far past its own. What is left counts from where
    // the values lie closest together, so the row before a block is the block's own row less one and no row from a
    // block's first to its last.
    for (part, under) in sides.iter_mut().enumerate().rev() {
        let rest = |held: i64| held.rem_euclid(under.step);
        let mut left: Vec<i64> = added.iter().map(|held| rest(*held)).collect();
        left.sort_unstable();
        left.dedup();
        // The widest gap between two of them, round the multiple: the values count from the one behind it.
        let gap = |at: usize| match at + 1 < left.len() {
            true => left[at + 1] - left[at],
            false => left[0] + under.step - left[at],
        };
        let widest = (0..left.len()).max_by_key(|at| (gap(*at), *at))?;
        let from = left[(widest + 1) % left.len()];
        let more: Vec<i64> = (added.iter())
            .map(|held| held.div_euclid(under.step) + i64::from(from > 0 && rest(*held) >= from))
            .collect();
        let fewest = more.iter().copied().min()?;
        // What each site reads of the part with what it adds, from the least any site reads of it: the side holds
        // the values the sites read between them, and a site that reads few of them far on reaches no further.
        let floor = ordered.iter().map(|parts| parts[part].2.0).min()?;
        let spans = ordered.iter().zip(&more).map(|(parts, more)| {
            let (low, high) = parts[part].2;
            (low - floor + more - fewest, high - floor + more - fewest)
        });
        let spans: Vec<(i64, i64)> = spans.collect();
        let from = spans.iter().map(|span| span.0).min()?;
        let to = spans.iter().map(|span| span.1).max()?;
        for (held, more) in added.iter_mut().zip(&more) {
            *held -= under.step * (more - fewest - from);
        }
        let moved = |(at, more): (&Expression, &i64)| {
            Expression::binary(
                Operation::Add,
                at.clone(),
                Expression::int(more - fewest - from),
            )
        };
        under.at = under.at.iter().zip(&more).map(moved).collect();
        under.count = to - from + 1;
    }
    let least = added.iter().copied().min()?;
    let step = added
        .iter()
        .fold(0, |step, held| gcd(step, held - least))
        .max(1);
    let most = added.iter().copied().max()?;
    sides.push(Side {
        least,
        step,
        count: (most - least) / step + 1,
        at: (added
            .iter()
            .map(|held| Expression::int((held - least) / step)))
        .collect(),
    });
    // A side of one value is the integer it is. Of the others, the lesser step first: two that tile are one, and two
    // that overlap are no digits of one number, which leaves the box from the least to the greatest.
    let (fixed, mut moving): (Vec<Side>, Vec<Side>) =
        sides.into_iter().partition(|side| side.count == 1);
    moving.sort_by_key(|side| side.step);
    let mut tiled: Vec<Side> = Vec::with_capacity(moving.len());
    for side in moving {
        match tiled.last_mut() {
            Some(under) if under.step * under.count > side.step => return None,
            Some(under) if under.step * under.count == side.step => {
                let over = |(low, high): (&Expression, &Expression)| {
                    let high = Expression::binary(
                        Operation::Multiply,
                        Expression::int(under.count),
                        high.clone(),
                    );
                    Expression::binary(Operation::Add, low.clone(), high)
                };
                under.at = under.at.iter().zip(&side.at).map(over).collect();
                under.least += side.least;
                under.count *= side.count;
            }
            _ => tiled.push(side),
        }
    }
    tiled.reverse();
    tiled.extend(fixed);
    Some(tiled)
}

fn gcd(one: i64, other: i64) -> i64 {
    match other {
        0 => one.abs(),
        _ => gcd(other, one % other),
    }
}

/// Whether the trips of the coordinate `name` repeat what `parameters` are between them: they read it through
/// quotients and remainders of it alone, which take fewer values between them than it has trips. Each takes as many
/// as it has values: a row read as `m / 4` over ten trips of `m` is three rows, and one read as `m / 4` beside
/// `m % 4` is every one of them. What a quotient stands in decides nothing: a clamp of one moves with it.
pub(super) fn repeated_over(parameters: &[Parameter], name: Name, ctx: &SimplifyCtx) -> bool {
    let count = |held: &Expression| {
        let range = held.range(ctx)?;
        i64::try_from(range.hi - range.lo + 1).ok()
    };
    let Some(trips) = count(&Expression::var(&name)) else {
        return false;
    };
    // Whether `held` reads the coordinate through such parts alone, each into `counts` with how many values it takes.
    fn through(
        held: &Expression,
        name: Name,
        count: &dyn Fn(&Expression) -> Option<i64>,
        counts: &mut BTreeMap<String, i64>,
    ) -> bool {
        let part = match held.operation() {
            Some((Operation::Divide | Operation::Remainder, [of, by])) => {
                by.int_literal().is_some() && of.free_vars().iter().all(|read| *read == name)
            }
            _ => false,
        };
        if part && let Some(values) = count(held) {
            counts.insert(held.text(), values);
            return true;
        }
        let mut alone = held.as_var() != Some(&name);
        held.each_child(&mut |child| alone = alone && through(child, name, count, counts));
        alone
    }
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    if !(parameters.iter()).all(|held| through(&held.value, name, &count, &mut counts)) {
        return false;
    }
    let values = (counts.values()).try_fold(1i64, |all, count| all.checked_mul(*count));
    !counts.is_empty() && values.is_some_and(|values| values < trips)
}

/// The name of the parameter at `place` in the arguments ([`made_of`]).
pub(super) fn parameter(place: usize) -> Name {
    Name::new(&format!("_p{place}"))
}

/// `passed`, expressions of the coordinates `axes`, as parameters: each is one, in the order the value reads them.
/// `None` where one takes no range of values a kernel has.
pub(super) fn made_of(
    passed: &[Passed],
    axes: &HashMap<Name, Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> Option<(Vec<Expression>, Vec<Parameter>)> {
    let end = |value: i128| i64::try_from(value).ok().filter(|end| end.abs() < 1 << 40);
    let mut parameters = Vec::with_capacity(passed.len());
    for held in passed {
        let own = held.value.as_var().and_then(|name| axes.get(name));
        let axis = own
            .filter(|axis| !axis.extent.is_static())
            .map(|axis| axis.extent.clone());
        let ends = match axis {
            Some(_) => (0, 0),
            None => {
                let range = held.value.range(ctx)?;
                (end(range.lo)?, end(range.hi)?)
            }
        };
        // The value as a sum of parts, each with the values it takes.
        let whole = |value: i128| i64::try_from(value).ok();
        let sum = super::outline::terms(&held.value, ctx)
            .ok()
            .and_then(|(parts, more)| {
                let ranged = |(multiple, part): (i64, Expression)| {
                    let range = part.range(ctx)?;
                    Some((multiple, part, (whole(range.lo)?, whole(range.hi)?)))
                };
                let parts: Option<Vec<Part>> = parts.into_iter().map(ranged).collect();
                Some((parts?, more))
            });
        parameters.push(Parameter {
            value: held.value.clone(),
            ends,
            axis,
            sum,
        });
    }
    let arguments = (0..passed.len()).map(|place| Expression::var(&parameter(place)));
    Some((arguments.collect(), parameters))
}
