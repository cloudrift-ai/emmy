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
    /// The parameter that goes by that step in the same index, by its place, and the sign it goes by: a step of the
    /// offset is a step of that parameter.
    beside: Option<(usize, i64)>,
}

/// A coordinate the arguments of a value read, and a term of a parameter: a loop's, a digit of one, or an expression
/// read whole. `value` is what it is of the coordinates around the value, and `span` the values that takes.
#[derive(Clone, Debug)]
struct Digit {
    name: Name,
    value: Expression,
    span: Span,
    /// The coordinates whose value it says: its own where it is one read as it is, those of whole digits it joins.
    /// A clamp or a quotient says none: several values of its coordinate give it one value.
    tells: Vec<Name>,
}

impl Parameter {
    /// The parameter that is `value`, an expression of the coordinates `ctx` holds the ranges of; `None` where a term
    /// of it has no end.
    pub(super) fn of(value: &Expression, ctx: &SimplifyCtx) -> Option<Parameter> {
        let (terms, constant) = terms(value, ctx).ok()?;
        let digit = |(_, value): &(i64, Expression)| {
            let span = value.exact_range(ctx).and_then(cells_of)?;
            let (name, value) = (Name::new(&value.text()), value.clone());
            let tells = value.as_var().map(|name| vec![*name]).unwrap_or_default();
            Some(Digit {
                name,
                value,
                span,
                tells,
            })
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
            beside: None,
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

    /// The coordinates the parameter reads, and those it reads at every value: the ones whose value it says, and the
    /// terms of a sum of coordinates, which takes a new value at each. A clamp or a quotient reads its coordinate at
    /// fewer values than the coordinate takes.
    pub(super) fn coordinates(&self) -> (Vec<Name>, Vec<Name>) {
        let empty = SimplifyCtx::empty();
        let read = self.digits.iter().flat_map(|digit| digit.value.free_vars());
        let whole = self.digits.iter().flat_map(|digit| {
            let sum = terms(&digit.value, &empty).ok();
            let plain =
                sum.filter(|(terms, _)| terms.iter().all(|(_, part)| part.as_var().is_some()));
            match plain {
                Some(_) => digit.value.free_vars(),
                None => digit.tells.clone(),
            }
        });
        (read.collect(), whole.collect())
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

/// The parameters of several values of one way, `read` those of each, with each offset of an index that goes by a
/// step at the places nearest one another. An offset is told only up to its step: the last row of a block of 64 is
/// the row before the next block. Around a step, the offsets the values read stand in one run, the widest gap
/// between two of them left outside it, and an offset past that gap is the one a step back with the parameter beside
/// it a step on. So three rows read at 0, 1 and 63 are the rows -1, 0 and 1, and the box holds no row between.
pub(super) fn nearest(mut read: Vec<Vec<Parameter>>) -> Vec<Vec<Parameter>> {
    let places = read.first().map_or(0, Vec::len);
    for place in 0..places {
        let (Some(step), Some((beside, sign))) = (read[0][place].within, read[0][place].beside)
        else {
            continue;
        };
        let mut around: Vec<i64> = (read.iter())
            .map(|held| held[place].sum.constant.rem_euclid(step))
            .collect();
        around.sort_unstable();
        around.dedup();
        // The widest gap between two offsets, where it is wider than the one around the end of the step.
        let around_the_end = around[0] + step - around[around.len() - 1];
        let gaps = around.windows(2).map(|pair| (pair[1] - pair[0], pair[1]));
        let Some((_, from)) = gaps
            .filter(|(gap, _)| *gap > around_the_end)
            .max_by_key(|(gap, from)| (*gap, std::cmp::Reverse(*from)))
        else {
            continue;
        };
        for held in read.iter_mut() {
            if held[place].sum.constant.rem_euclid(step) >= from {
                held[place].sum.constant -= step;
                held[beside].sum.constant += sign;
            }
        }
    }
    read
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

/// `passed`, expressions of the coordinates `axes`, over their parameters, in the order they first read them.
///
/// A parameter is a coordinate the expressions read. An expression that is no sum of coordinates (a choice, a
/// quotient) and reads a coordinate nothing beside it reads is a parameter itself, over the values it takes: a row
/// read at `j < 4 ? j : 0` is a value over the four rows and not over the columns `j`, and a key head read at `h / 2`
/// one over the key heads. One whose coordinates are all read beside it is computed from them.
///
/// The offset of an expression that goes by a step above one is a parameter of its own after those: `64 * b` and
/// `64 * b + 1` are one value at two offsets, and an offset every value passes alike is the number it is again
/// ([`boxed`]). An expression that goes by one takes its offset with its coordinate.
pub(super) fn made_of(
    passed: &[Passed],
    axes: &HashMap<Name, Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> Option<(Vec<Expression>, Vec<Parameter>)> {
    // Each expression as its terms and its offset, where it is a sum.
    let split: Vec<Option<(Vec<(i64, Expression)>, i64)>> = (passed.iter())
        .map(|held| terms(&held.value, ctx).ok())
        .collect();
    // The coordinates read as they are, and the parts that are no sum, each with the coordinates it reads.
    let mut plain: Vec<Name> = Vec::new();
    let mut parts: Vec<Expression> = Vec::new();
    for (held, split) in passed.iter().zip(&split) {
        let Some((terms, _)) = split else {
            plain.extend(held.value.free_vars());
            continue;
        };
        for (_, part) in terms {
            match part.as_var() {
                Some(name) => plain.push(*name),
                None if !parts.contains(part) => parts.push(part.clone()),
                None => {}
            }
        }
    }
    // A part is a parameter where it reads a coordinate nothing beside it reads, and takes values between two ends.
    // One that is taken reads its coordinates for the others no more: `a < 4 ? b : 0` beside `a < 4 ? a : 0` are two.
    let mut coarse: Vec<(Expression, Span)> = Vec::new();
    loop {
        let taken = |part: &Expression| coarse.iter().any(|(held, _)| held == part);
        let own = |part: &Expression, name: &Name| {
            let beside = |other: &&Expression| *other != part && !taken(other);
            !plain.contains(name)
                && !(parts.iter().filter(beside)).any(|other| other.free_vars().contains(name))
        };
        let next = (parts.iter()).find_map(|part| {
            let span = part.range(ctx).and_then(cells_of)?;
            let read = part.free_vars();
            (!taken(part) && read.iter().any(|name| own(part, name))).then(|| (part.clone(), span))
        });
        match next {
            Some(found) => coarse.push(found),
            None => break,
        }
    }
    // A coordinate is one digit: over its cells, or over its axis where the extent is symbolic.
    let bare = |name: &Name| {
        let cells = ctx
            .ranges
            .get(name)
            .filter(|_| axes[name].extent.is_static());
        let own = || Span::Axis(axes[name].extent.clone());
        Digit {
            name: *name,
            value: Expression::var(name),
            span: cells.and_then(|range| cells_of(*range)).unwrap_or_else(own),
            tells: vec![*name],
        }
    };
    // Digits every expression reads only together, in one proportion, are one parameter where they leave no gap: a
    // block and its sixteen columns read at `16 * b + c` are the flat column, and rows read at `i + j` and at
    // `3 - i - j` are values over the row `i + j`. Digits that leave gaps (three rows of every 64) stay apart.
    let span_of = |value: &Expression| {
        let part = coarse.iter().find(|(part, _)| part == value);
        (part.map(|(_, span)| span.clone())).or_else(|| value.as_var().map(|name| bare(name).span))
    };
    // What each expression takes each digit by, and the coordinates read inside what is computed.
    let mut inside: Vec<Name> = Vec::new();
    let mut columns: Vec<(Expression, Vec<i64>)> = Vec::new();
    for (row, (held, split)) in passed.iter().zip(&split).enumerate() {
        let Some((terms, _)) = split else {
            inside.extend(held.value.free_vars());
            continue;
        };
        for (by, part) in terms {
            if span_of(part).is_none() {
                inside.extend(part.free_vars());
                continue;
            }
            let at = columns.iter().position(|(held, _)| held == part);
            let at = at.unwrap_or_else(|| {
                columns.push((part.clone(), vec![0; passed.len()]));
                columns.len() - 1
            });
            columns[at].1[row] += by;
        }
    }
    columns.retain(|(part, _)| part.as_var().is_none_or(|name| !inside.contains(name)));
    // A digit's direction: what every expression takes it by, less the multiple they share, which is the digit's.
    let direction = |column: &[i64]| -> (i64, Vec<i64>) {
        let first = column
            .iter()
            .find(|by| **by != 0)
            .map_or(1, |by| by.signum());
        let by = column
            .iter()
            .fold(0, |held, by| gcd(held, *by))
            .abs()
            .max(1)
            * first;
        (by, column.iter().map(|held| held / by).collect())
    };
    let mut joined: Vec<(Vec<Expression>, Vec<i64>, Expression)> = Vec::new();
    let mut joint: Vec<(Expression, Span, Vec<Name>)> = Vec::new();
    let mut seen: Vec<Vec<i64>> = Vec::new();
    for (_, column) in &columns {
        let (_, way) = direction(column);
        if seen.contains(&way) {
            continue;
        }
        seen.push(way.clone());
        let mut read: Vec<(i64, Expression)> = (columns.iter())
            .filter_map(|(part, column)| {
                let (by, other) = direction(column);
                (other == way).then(|| (by, part.clone()))
            })
            .collect();
        read.sort_by_key(|(by, _)| std::cmp::Reverse(by.abs()));
        let whole = read.len() > 1
            && read.windows(2).all(|pair| {
                let ((above, _), (by, low)) = (&pair[0], &pair[1]);
                let reach = match span_of(low) {
                    Some(Span::Cells(lo, hi)) => by.abs() * (hi - lo + 1),
                    _ => 0,
                };
                above % by == 0 && reach >= above.abs()
            });
        if !whole {
            continue;
        }
        let shared = read.iter().fold(0, |held, (by, _)| gcd(held, *by)).abs();
        let sum = sum_of(read.iter().map(|(by, part)| (by / shared, part.clone())), 0);
        let Some(span) = sum.range(ctx).and_then(cells_of) else {
            continue;
        };
        // Digits that each fill the step above exactly say every coordinate they are; ones that overlap say none.
        let exact = read.windows(2).all(|pair| {
            let ((above, _), (by, low)) = (&pair[0], &pair[1]);
            *above > 0 && *by > 0 && span_of(low) == Some(Span::Cells(0, above / by - 1))
        });
        let told = read.iter().filter_map(|(_, part)| part.as_var().copied());
        let told: Vec<Name> = if exact { told.collect() } else { Vec::new() };
        joint.push((sum.clone(), span, told));
        let taken = way.iter().map(|by| by * shared).collect();
        joined.push((read.into_iter().map(|(_, part)| part).collect(), taken, sum));
    }
    let whole_parts: Vec<(Expression, Span, Vec<Name>)> = (coarse.iter())
        .map(|(part, span)| (part.clone(), span.clone(), Vec::new()))
        .chain(joint.iter().cloned())
        .collect();
    let mut digits: Vec<Digit> = Vec::new();
    let mut held_as: Vec<Expression> = Vec::new();
    let mut place_of = |value: &Expression, digits: &mut Vec<Digit>| -> Expression {
        let at = held_as.iter().position(|held| held == value);
        let at = at.unwrap_or_else(|| {
            let part = whole_parts.iter().find(|(part, ..)| part == value);
            digits.push(match (part, value.as_var()) {
                (Some((part, span, tells)), _) => Digit {
                    name: Name::new(&part.text()),
                    value: part.clone(),
                    span: span.clone(),
                    tells: tells.clone(),
                },
                (None, Some(name)) => bare(name),
                (None, None) => unreachable!("a parameter is a coordinate or a part"),
            });
            held_as.push(value.clone());
            held_as.len() - 1
        });
        Expression::var(&parameter(at))
    };
    // `value` over the parameters: a part that is a parameter, else each coordinate it reads.
    let mut over = |value: &Expression, digits: &mut Vec<Digit>| -> Expression {
        if whole_parts.iter().any(|(part, ..)| part == value) {
            return place_of(value, digits);
        }
        let read: Vec<Name> = value.free_vars();
        let stated: HashMap<Name, Expression> = (read.iter())
            .map(|name| (*name, place_of(&Expression::var(name), digits)))
            .collect();
        value.substitute(&stated)
    };
    let mut arguments = Vec::with_capacity(passed.len());
    let mut offsets: Vec<(usize, i64, i64)> = Vec::new();
    for (row, (held, split)) in passed.iter().zip(split).enumerate() {
        let Some((terms, offset)) = split else {
            arguments.push(over(&held.value, &mut digits));
            continue;
        };
        // The sums of digits read together first, each by what this expression takes it by, then the other terms.
        let together = joined.iter().filter(|(_, taken, _)| taken[row] != 0);
        let mut read: Vec<(i64, Expression)> = together
            .map(|(_, taken, sum)| (taken[row], over(sum, &mut digits)))
            .collect();
        let other = |part: &Expression| !joined.iter().any(|(parts, ..)| parts.contains(part));
        let rest = terms.into_iter().filter(|(_, part)| other(part));
        read.extend(rest.map(|(by, part)| (by, over(&part, &mut digits))));
        let terms = read;
        let step = terms.iter().fold(0, |step, (by, _)| gcd(step, *by)).abs();
        match step > 1 {
            // The offset is a parameter after the coordinates: its place is given once those are all known.
            true => {
                offsets.push((arguments.len(), offset, step));
                arguments.push(sum_of(terms, 0));
            }
            false => arguments.push(sum_of(terms, offset)),
        }
    }
    let one = |digit: Digit| Parameter {
        sum: Affine {
            terms: [(digit.name, 1)].into(),
            constant: 0,
        },
        digits: vec![digit],
        within: None,
        beside: None,
    };
    let mut parameters: Vec<Parameter> = digits.into_iter().map(one).collect();
    // A parameter is what the first expression that reads it alone, by a step of one, reads: `7 - i` is a value over
    // the row it reads, and so is `i + 3`, with no offset and no sign left in the body.
    let empty = SimplifyCtx::empty();
    for place in 0..parameters.len() {
        if matches!(parameters[place].digits[0].span, Span::Axis(_)) {
            continue;
        }
        let name = parameter(place);
        let read = arguments.iter().find_map(|held| {
            let (terms, offset) = terms(held, &empty).ok()?;
            match &terms[..] {
                [(by, part)] if by.abs() == 1 && part.as_var() == Some(&name) => {
                    Some((*by, offset))
                }
                _ => None,
            }
        });
        let Some((by, offset)) = read.filter(|read| *read != (1, 0)) else {
            continue;
        };
        // `p' == by * p + offset`, so `p == by * (p' - offset)`.
        let moved = &mut parameters[place];
        moved.sum = moved.sum.scaled(by);
        moved.sum.constant += offset;
        let stated = HashMap::from([(name, sum_of([(by, Expression::var(&name))], -by * offset))]);
        for held in arguments.iter_mut() {
            let stood = held.substitute(&stated);
            *held = match terms(&stood, &empty) {
                Ok((terms, rest)) => sum_of(terms, rest),
                Err(_) => stood,
            };
        }
    }
    for (at, offset, step) in offsets {
        let (terms, rest) = terms(&arguments[at], &empty).ok()?;
        // The parameter the index takes by that step, where one is: `64 * b + k` goes by the block.
        let beside = terms.iter().find_map(|(by, part)| {
            let place = part.as_var()?.strip_prefix("_p")?.parse::<usize>().ok()?;
            (by.abs() == step).then_some((place, by.signum()))
        });
        parameters.push(Parameter {
            sum: Affine {
                terms: [].into(),
                constant: offset,
            },
            digits: Vec::new(),
            within: Some(step),
            beside,
        });
        let open = Expression::var(&parameter(parameters.len() - 1));
        arguments[at] = sum_of(terms.into_iter().chain([(1, open)]), rest);
    }
    Some((arguments, parameters))
}

/// The span of `range`, where its ends are sizes a kernel has.
fn cells_of(range: Interval) -> Option<Span> {
    let end = |value: i128| i64::try_from(value).ok().filter(|end| end.abs() < 1 << 40);
    Some(Span::Cells(end(range.lo)?, end(range.hi)?))
}
