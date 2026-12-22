//! What the arguments of a value are made of: the parameters of the subroutine the value is, read off the value
//! alone.
//!
//! An argument is an integer expression of the coordinates around a value. A coordinate the arguments read by a
//! divisor is its quotient and its remainder, the pair the solver makes of every division
//! ([`super::mapping::Sums`]), where the two cut it into whole digits (a row read as `r / 16` and as `r % 16` is two
//! digits), and an expression with no affine form that reads a coordinate nothing else reads (a clamp, a quotient
//! no digit spells) is a digit of its own. Each argument is then a sum of multiples of digits and an offset. A
//! parameter is one digit, or the digits every argument reads only together, as one sum: a flat index of rows and
//! columns is one parameter until something reads its row. An expression with no affine form over coordinates that
//! are all read beside it is computed from the parameters (a padded row beside the row shifted).
//!
//! The offset is the value's and not the arguments': each parameter is moved so that the first argument that reads
//! it has no offset, so a value read one step on is read the same way ([`made_of`]). So is the step a parameter goes
//! by: the two columns of a pair, read at `2 * j` and at `2 * j + 1`, are the columns read in one way. A test moves
//! with what it compares, since a comparison is read as the difference of its sides ([`levelled`]).
//!
//! What the values of one way read of a parameter between them is its box ([`boxed`]): the same pair, of what each
//! passes.

use std::collections::HashMap;
use std::sync::Arc;

use super::mapping::ends;
use super::outline::{Passed, sum_of, terms};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::expr::polyhedron::Affine;
use crate::expr::{Expression, Interval, SimplifyCtx, gcd};

/// The values a coordinate takes: every integer from the least to the greatest, or those of an axis of symbolic
/// extent, which is read as it is.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Span {
    Cells(i64, i64),
    Axis(Dim),
}

/// One parameter at one value: a sum of multiples of digits, each under its name, and an offset. A coordinate read as
/// it is is the one digit of its parameter.
#[derive(Clone, Debug)]
pub(super) struct Parameter {
    sum: Affine,
    digits: Vec<Digit>,
    /// Where it is the offset of an index that goes by a step: the step, which the offset lies within.
    within: Option<i64>,
}

/// A coordinate the arguments of a value read, and a term of a parameter: a loop's, a digit of one, or an expression
/// read whole. `value` is what it is of the coordinates around the value, and `span` the values that takes.
#[derive(Clone, Debug)]
struct Digit {
    name: Name,
    value: Expression,
    span: Span,
}

impl Parameter {
    /// The parameter that is `value`, an expression of the coordinates `ctx` holds the ranges of; `None` where a term
    /// of it has no end.
    pub(super) fn of(value: &Expression, ctx: &SimplifyCtx) -> Option<Parameter> {
        let (terms, constant) = terms(value, ctx).ok()?;
        let digit = |(_, value): &(i64, Expression)| {
            let span = value.exact_range(ctx).and_then(cells_of)?;
            let (name, value) = (Name::new(&value.text()), value.clone());
            Some(Digit { name, value, span })
        };
        let digits: Vec<Digit> = terms.iter().map(digit).collect::<Option<_>>()?;
        let terms = digits
            .iter()
            .zip(&terms)
            .map(|(digit, (by, _))| (digit.name, *by));
        let terms = terms.collect();
        Some(Parameter {
            sum: Affine { terms, constant },
            digits,
            within: None,
        })
    }

    /// Each digit with its multiple.
    fn terms(&self) -> impl Iterator<Item = (i64, &Digit)> {
        let digits = self.digits.iter();
        digits.map(|digit| (self.sum.terms[&digit.name], digit))
    }

    /// The parameter as one expression of the coordinates around the value.
    #[cfg(test)]
    pub(super) fn value(&self) -> Expression {
        let terms = self.terms().map(|(by, digit)| (by, digit.value.clone()));
        sum_of(terms, self.sum.constant)
    }

    /// The parameter over what a value is sought for where another is it, called `named`, and the ends of that: the
    /// parameter `whole`, or its one digit, so a block read as `8 * b` beside a row keeps its step, which tells the
    /// two apart. The finest parameter of every argument that reads it is sought whole: a value between two of its
    /// steps is a call all the same, at a place of the finer run the two read between them. `None` where it is an axis
    /// read as it is.
    pub(super) fn sought(&self, named: Name, whole: bool) -> Option<(Expression, Interval)> {
        let ends = |(lo, hi): (i64, i64)| Interval::new(lo.into(), hi.into());
        if let Some(step) = self.within {
            // An offset is sought within one step, as far below what it is as above.
            let least = self.sum.constant - step / 2;
            return Some((Expression::var(&named), ends((least, least + step - 1))));
        }
        match self.terms().collect::<Vec<_>>()[..] {
            [(_, digit)] if matches!(digit.span, Span::Axis(_)) => None,
            [(by, digit)] if !whole => Some((
                sum_of([(by, Expression::var(&named))], self.sum.constant),
                self.cells(&digit.name)?,
            )),
            _ => Some((Expression::var(&named), ends(self.ends()))),
        }
    }

    /// The least multiple a digit of the parameter goes by.
    pub(super) fn step(&self) -> i64 {
        let multiples = self.sum.terms.values().map(|by| by.abs());
        multiples.min().unwrap_or(1)
    }

    /// The axis it stands over and the coordinate it is, where it is one read as it is.
    pub(super) fn axis(&self) -> Option<(&Dim, &Expression)> {
        match &self.digits[..] {
            [
                Digit {
                    span: Span::Axis(extent),
                    value,
                    ..
                },
            ] => Some((extent, value)),
            _ => None,
        }
    }

    /// The least and the greatest value of the digit `name`: an axis read as it is counts as none.
    fn cells(&self, name: &Name) -> Option<Interval> {
        let digit = self.digits.iter().find(|digit| digit.name == *name)?;
        Some(match digit.span {
            Span::Cells(lo, hi) => Interval::new(lo.into(), hi.into()),
            Span::Axis(_) => Interval::new(0, 0),
        })
    }

    /// The least and the greatest value.
    pub(super) fn ends(&self) -> (i64, i64) {
        let (lo, hi) = ends(&self.sum, &|name| self.cells(name)).unwrap_or_default();
        (lo as i64, hi as i64)
    }
}

/// One axis of the box of a parameter: `count` values from `least`, a `step` apart, and the place on it each value
/// reads.
pub(super) struct Side {
    pub(super) least: i64,
    pub(super) step: i64,
    pub(super) count: i64,
    pub(super) at: Vec<Expression>,
}

/// The values several values of one way read of a parameter between them, `read` what each does: one side.
pub(super) fn boxed(read: Vec<Parameter>) -> Vec<Side> {
    vec![side(&read)]
}

/// The least and the greatest value `read` take between them.
fn hull(read: &[Parameter]) -> (i64, i64) {
    let ends = read.iter().map(Parameter::ends);
    let least = ends.clone().map(|held| held.0).min().unwrap_or(0);
    (least, ends.map(|held| held.1).max().unwrap_or(0))
}

/// The values of `read` from the least to the greatest, in the largest step that meets them all.
fn side(read: &[Parameter]) -> Side {
    let (least, most) = hull(read);
    let step = read.iter().fold(0, |step, held| {
        let digits = held.sum.terms.values();
        gcd(
            digits.fold(step, |step, by| gcd(step, *by)),
            held.ends().0 - least,
        )
    });
    let step = step.max(1);
    let at = |held: &Parameter| {
        let terms = held
            .terms()
            .map(|(by, digit)| (by / step, digit.value.clone()));
        sum_of(terms, (held.sum.constant - least) / step)
    };
    Side {
        least,
        step,
        count: (most - least) / step + 1,
        at: read.iter().map(at).collect(),
    }
}

/// The name of the parameter at `place` in the arguments ([`made_of`]).
pub(super) fn parameter(place: usize) -> Name {
    Name::new(&format!("_p{place}"))
}

/// `passed`, expressions of the coordinates `axes`, over their parameters: each coordinate they read is a parameter,
/// in the order they first read it. The offset of an expression that goes by a step above one is a parameter of its
/// own after those: `64 * b` and `64 * b + 1` are one value at two offsets, and an offset every value passes alike
/// is the number it is again ([`boxed`]). An expression that goes by one takes its offset with its coordinate.
pub(super) fn made_of(
    passed: &[Passed],
    axes: &HashMap<Name, Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> Option<(Vec<Expression>, Vec<Parameter>)> {
    let mut names: Vec<Name> = Vec::new();
    for name in passed.iter().flat_map(|held| held.value.free_vars()) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    // A coordinate is one digit: over its cells, or over its axis where the extent is symbolic.
    let bare = |name: &Name| {
        let cells = ctx
            .ranges
            .get(name)
            .filter(|_| axes[name].extent.is_static());
        let own = || Span::Axis(axes[name].extent.clone());
        Parameter {
            sum: Affine {
                terms: [(*name, 1)].into(),
                constant: 0,
            },
            digits: vec![Digit {
                name: *name,
                value: Expression::var(name),
                span: cells.and_then(|range| cells_of(*range)).unwrap_or_else(own),
            }],
            within: None,
        }
    };
    let stated: HashMap<Name, Expression> = names
        .iter()
        .enumerate()
        .map(|(place, name)| (*name, Expression::var(&parameter(place))))
        .collect();
    let mut parameters: Vec<Parameter> = names.iter().map(bare).collect();
    let mut arguments = Vec::with_capacity(passed.len());
    for held in passed {
        let stepped = terms(&held.value, ctx).ok().and_then(|(terms, offset)| {
            let step = terms.iter().fold(0, |step, (by, _)| gcd(step, *by)).abs();
            (step > 1).then_some((terms, offset, step))
        });
        let Some((terms, offset, step)) = stepped else {
            arguments.push(held.value.substitute(&stated));
            continue;
        };
        parameters.push(Parameter {
            sum: Affine {
                terms: [].into(),
                constant: offset,
            },
            digits: Vec::new(),
            within: Some(step),
        });
        let open = Expression::var(&parameter(parameters.len() - 1));
        let terms = (terms.into_iter()).map(|(by, part)| (by, part.substitute(&stated)));
        arguments.push(sum_of(terms.chain([(1, open)]), 0));
    }
    Some((arguments, parameters))
}

/// The span of `range`, where its ends are sizes a kernel has.
fn cells_of(range: Interval) -> Option<Span> {
    let end = |value: i128| i64::try_from(value).ok().filter(|end| end.abs() < 1 << 40);
    Some(Span::Cells(end(range.lo)?, end(range.hi)?))
}
