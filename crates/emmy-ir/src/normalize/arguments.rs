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

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use super::mapping::{Sums, divided, ends, pair, start};
use super::outline::{Passed, sum_of, terms};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::elementwise::Operation;
use crate::expr::polyhedron::Affine;
use crate::expr::{Expr, ExprClass, Expression, Interval, SimplifyCtx, gcd};
use crate::normalize::affine_terms;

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
        })
    }

    /// Each digit with its multiple.
    fn terms(&self) -> impl Iterator<Item = (i64, &Digit)> {
        let digits = self.digits.iter();
        digits.map(|digit| (self.sum.terms[&digit.name], digit))
    }

    /// The parameter as one expression of the coordinates around the value.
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

    /// The values the parameter takes where they are one run: the least, the step, how many, and the digits that
    /// move it. `None` where they are no one run, or a digit is an axis read as it is.
    pub(super) fn run(&self) -> Option<(i64, i64, i64, Vec<Name>)> {
        let mut terms: Vec<(i64, i64, Name)> = Vec::new();
        for (by, digit) in self.terms() {
            let Span::Cells(lo, hi) = digit.span else {
                return None;
            };
            terms.push((by.abs(), hi - lo, digit.name));
        }
        terms.retain(|(by, more, _)| *by != 0 && *more != 0);
        terms.sort_unstable_by_key(|(by, more, _)| (*by, *more));
        // Each digit goes on where the ones below it end: no further than one step past them.
        let step = terms.first().map_or(1, |held| held.0);
        let mut far = 0;
        for (by, more, _) in &terms {
            if by % step != 0 || *by > far + step {
                return None;
            }
            far += by * more;
        }
        let digits = terms.into_iter().map(|(.., name)| name).collect();
        Some((self.ends().0, step, far / step + 1, digits))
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

    /// The quotient, as the multiples of `by` it is, and the remainder of the parameter by `by`, the remainder from
    /// `start` ([`pair`]). Whether they are those: the remainder stays within one `by` of `start`, and no digit goes
    /// into both.
    fn pair(&self, by: i64, start: i128) -> ([Parameter; 2], bool) {
        let ([above, rest], within) = pair(&self.sum, by, start, &|name| self.cells(name));
        let apart = !above.terms.keys().any(|name| rest.terms.contains_key(name));
        let part = |sum: Affine| {
            let read = |digit: &&Digit| sum.terms.contains_key(&digit.name);
            let digits = self.digits.iter().filter(read).cloned().collect();
            Parameter { sum, digits }
        };
        ([part(above.scaled(by)), part(rest)], within && apart)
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

/// The values several values of one way read of a parameter between them, `read` what each does, as a sum of sides.
/// Where every one reads it as a multiple of `by` and a remainder within one `by`, for a multiple `by` their digits
/// go by, the parameter is its quotient and its remainder by `by` ([`Parameter::pair`]), a side each: the first three
/// rows of every 64 are the blocks and three rows. The remainders start after the widest gap between them
/// ([`start`]), so three rows across every block's end are the blocks and three rows too. Remainders that take
/// every value within one `by` are one run with the multiples again. The sides may reach further than the values
/// read: a cut stores the subroutine at the cells its calls read.
pub(super) fn boxed(read: Vec<Parameter>) -> Vec<Side> {
    let multiples = read.iter().flat_map(|held| held.sum.terms.values());
    let multiples: BTreeSet<i64> = multiples.map(|by| by.abs()).collect();
    for by in multiples.into_iter().rev() {
        let rests = read.iter().map(|held| held.pair(by, 0).0[1].ends());
        let rests: Vec<(i128, i128)> = rests.map(|(lo, hi)| (lo.into(), hi.into())).collect();
        let from = start(&rests, by);
        let pairs = read.iter().map(|held| held.pair(by, from));
        let (pairs, within): (Vec<[Parameter; 2]>, Vec<bool>) = pairs.unzip();
        let (above, rest): (Vec<_>, Vec<_>) = pairs.into_iter().map(<[Parameter; 2]>::into).unzip();
        let run = side(&rest);
        if within.iter().all(|held| *held) && run.count > 1 && run.step * run.count != by {
            return boxed(above).into_iter().chain(boxed(rest)).collect();
        }
    }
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

/// The test of `left` against `right` as one of their difference against zero. An equality with the least or the
/// greatest value the difference takes is the inequality it is: the rows before the first are `r < 1` as the rows
/// before the second are `r < 2`, however a kernel spells the first.
pub(super) fn levelled(
    op: Operation,
    left: &Expression,
    right: &Expression,
    ctx: &SimplifyCtx,
) -> (Operation, Expression) {
    use Operation::{Equal, Less, LessEqual, NotEqual, Subtract};
    let less = |left: &Expression, right: &Expression| {
        Expression::binary(Subtract, left.clone(), right.clone())
    };
    if !matches!(op, Equal | NotEqual) {
        return (op, less(left, right));
    }
    // What is compared less what it is compared with: a bound above it is `x < c`, and one below it `c <= x`.
    let falls = |held: &Expression| {
        let first = affine_terms(held, ExprClass::Index).terms.first().cloned();
        first.is_some_and(|(by, _)| by < 0.0)
    };
    let (left, right) = match falls(&less(left, right)) {
        true => (right, left),
        false => (left, right),
    };
    let difference = less(left, right);
    let one = Expression::int(1);
    match (op, difference.range(ctx)) {
        (Equal, Some(range)) if range.lo == 0 => (Less, less(&difference, &one)),
        (Equal, Some(range)) if range.hi == 0 => (LessEqual, less(right, left)),
        (NotEqual, Some(range)) if range.lo == 0 => (LessEqual, less(&one, &difference)),
        (NotEqual, Some(range)) if range.hi == 0 => (Less, difference),
        _ => (op, difference),
    }
}

/// `passed`, expressions of the coordinates `axes`, over the parameters they are made of, and the parameters in
/// the order the arguments first read them. Two values whose arguments are one over their parameters are read the
/// same way, each at its own place.
pub(super) fn made_of(
    passed: &[Passed],
    axes: &HashMap<Name, Arc<Axis>>,
    ctx: &SimplifyCtx,
) -> (Vec<Expression>, Vec<Parameter>) {
    let mut reading = Reading {
        arguments: Vec::new(),
        coordinates: Vec::new(),
        made: 0,
        ctx: ctx.clone(),
    };
    for name in passed.iter().flat_map(|held| held.value.free_vars()) {
        if reading.coordinates.iter().all(|held| held.name != name) {
            let own = || Span::Axis(axes[&name].extent.clone());
            let cells = ctx
                .ranges
                .get(&name)
                .filter(|_| axes[&name].extent.is_static());
            reading.coordinates.push(Digit {
                name,
                value: Expression::var(&name),
                span: cells.and_then(|range| cells_of(*range)).unwrap_or_else(own),
            });
        }
    }
    reading.arguments = passed.iter().map(|held| held.value.clone()).collect();
    while reading.cut() || reading.closed() {}
    reading.parameters(passed)
}

/// The span of `range`, where its ends are sizes a kernel has.
fn cells_of(range: Interval) -> Option<Span> {
    let end = |value: i128| i64::try_from(value).ok().filter(|end| end.abs() < 1 << 40);
    Some(Span::Cells(end(range.lo)?, end(range.hi)?))
}

/// The arguments of one value, over the coordinates found so far.
#[derive(Clone)]
struct Reading {
    arguments: Vec<Expression>,
    coordinates: Vec<Digit>,
    /// How many coordinates were made: each is named by its number, so no two that ever stood share a name.
    made: usize,
    ctx: SimplifyCtx,
}

/// One sum the arguments read: the multiple of each coordinate, by its place, and the offset. `level` where it is the
/// difference a test holds against zero, which rises or falls with a coordinate as the test is spelled.
struct Row {
    multiples: Vec<(usize, i64)>,
    offset: i64,
    level: bool,
}

/// Digits the arguments read only together: the multiple of each in their sum, and the multiple of the sum in each
/// row.
struct Run {
    digits: Vec<(usize, i64)>,
    column: Vec<i64>,
}

/// The name of the row at `place` in an argument whose rows were taken out of it.
fn row_name(place: usize) -> Name {
    Name::new(&format!("_r{place}"))
}

/// Whether `expression` is a test and no number.
fn is_test(expression: &Expression) -> bool {
    use Operation::{LogicalAnd, LogicalOr};
    expression
        .operation()
        .is_some_and(|(op, _)| op.is_comparison() || matches!(op, LogicalAnd | LogicalOr))
}

impl Reading {
    /// `expression` in the one spelling of a sum ([`terms`]).
    fn spelled(&self, expression: &Expression) -> Expression {
        match is_test(expression) {
            true => expression.clone(),
            false => terms(expression, &self.ctx).map_or_else(
                |_| expression.clone(),
                |(terms, offset)| sum_of(terms, offset),
            ),
        }
    }

    /// The name of the coordinate made after `more` others.
    fn fresh(&self, more: usize) -> Name {
        Name::new(&format!("_d{:04}", self.made + more))
    }

    /// The reading with `arguments` for its own, which read `made`, coordinates of their own.
    fn replace(&mut self, arguments: Vec<Expression>, made: Vec<Digit>) {
        for held in &made {
            if let Span::Cells(lo, hi) = held.span {
                let range = Interval::new(lo.into(), hi.into());
                self.ctx = self.ctx.extend(&held.name, range, None);
            }
        }
        self.made += made.len();
        self.coordinates.extend(made);
        self.arguments = arguments.iter().map(|held| self.spelled(held)).collect();
        let read: BTreeSet<Name> = self
            .arguments
            .iter()
            .flat_map(Expression::free_vars)
            .collect();
        self.coordinates.retain(|held| read.contains(&held.name));
    }

    /// One division less: its quotient `q` and its remainder `r` are names of their own, and the coordinate the sum
    /// it divides reads is `by * q + r` less the rest of the sum, wherever it is read ([`Sums`]). The two are taken
    /// only where they stand for one coordinate and what the arguments then read of them is every value of each,
    /// the two apart: the two cut it into whole digits, or the arguments read the remainder no more, and no
    /// division still reads the two together, as one by a divisor that does not nest with this one does. A division
    /// whose pair is not taken stays, computed from what it reads. `false` where none is taken.
    fn cut(&mut self) -> bool {
        fn dividends(expression: &Expression, out: &mut Vec<Vec<Name>>) {
            out.extend(divided(expression).map(|(whole, ..)| whole.free_vars()));
            expression.each_child(&mut |child| dividends(child, out));
        }
        let cells = |held: &Digit| match held.span {
            Span::Cells(lo, hi) => Some((held.name, Interval::new(lo.into(), hi.into()))),
            Span::Axis(_) => None,
        };
        let coordinates = self.coordinates.iter();
        let values: HashMap<Name, Expression> = coordinates
            .map(|held| (held.name, held.value.clone()))
            .collect();
        let mut refused = Vec::new();
        let mut divided = Vec::new();
        (self.arguments.iter()).for_each(|held| dividends(held, &mut divided));
        while !divided.is_empty() {
            let mut sums = Sums::default();
            sums.ranges = self.coordinates.iter().filter_map(cells).collect();
            (sums.refused, sums.before, sums.alone) = (refused.clone(), self.made, true);
            let arguments = sums.spelled(&self.arguments);
            let Some((rest, by, [q, r])) = sums.pairs.pop() else {
                break;
            };
            let of = |name: &Name| sums.ranges.get(name).copied();
            let digit = |name: Name| {
                let (value, span) = (
                    sums.stands[&name].substitute(&values),
                    of(&name).and_then(cells_of)?,
                );
                Some(Digit { name, value, span })
            };
            let one = matches!(rest.terms.values().collect::<Vec<_>>()[..], [at] if at.abs() == 1);
            if let (true, Some(made), Some((lo, hi))) =
                (one, digit(q).zip(digit(r)), ends(&rest, &of))
            {
                let mut cut = self.clone();
                cut.replace(arguments, vec![made.0, made.1]);
                let mut divided = Vec::new();
                (cut.arguments.iter()).for_each(|held| dividends(held, &mut divided));
                let read = |name: Name| cut.coordinates.iter().any(|held| held.name == name);
                let whole = lo == 0 && (hi + 1) % i128::from(by) == 0;
                let apart = !divided
                    .iter()
                    .any(|read| read.contains(&q) && read.contains(&r));
                if apart && (whole || !read(r)) {
                    *self = cut;
                    return true;
                }
            }
            refused.push((rest, by));
        }
        false
    }

    /// One more expression with no affine form, or one that is divided, read as a coordinate: the first innermost
    /// that reads a coordinate nothing beside it reads, and that takes values between two ends. `false` where there
    /// is none.
    fn closed(&mut self) -> bool {
        fn candidates(expression: &Expression, dividend: bool, out: &mut Vec<Expression>) {
            let is_dividend = divided(expression).is_some();
            let mut place = 0;
            expression.each_child(&mut |child| {
                candidates(child, is_dividend && place == 0, out);
                place += 1;
            });
            let own = || matches!(&affine_terms(expression, ExprClass::Index).terms[..], [(_, term)] if term == expression);
            if !matches!(**expression, Expr::Var(_) | Expr::Literal(_))
                && !is_test(expression)
                && !expression.free_vars().is_empty()
                && (dividend || own())
                && !out.contains(expression)
            {
                out.push(expression.clone());
            }
        }
        let mut found = Vec::new();
        for argument in &self.arguments {
            candidates(argument, false, &mut found);
        }
        let name = self.fresh(0);
        let stands = Expression::var(&name);
        let values: HashMap<Name, Expression> = self
            .coordinates
            .iter()
            .map(|held| (held.name, held.value.clone()))
            .collect();
        for candidate in found {
            let read = candidate.free_vars();
            let beside: BTreeSet<Name> = self
                .arguments
                .iter()
                .flat_map(|argument| argument.replacing(&candidate, &stands).free_vars())
                .collect();
            if read.iter().all(|name| beside.contains(name)) {
                continue;
            }
            let Some(span) = candidate.exact_range(&self.ctx).and_then(cells_of) else {
                continue;
            };
            let value = candidate.substitute(&values);
            let arguments = self.arguments.iter();
            let arguments = arguments
                .map(|held| held.replacing(&candidate, &stands))
                .collect();
            self.replace(arguments, vec![Digit { name, value, span }]);
            return true;
        }
        false
    }

    /// `expression` with each sum of multiples of coordinates it reads, and the difference of the sides of each test,
    /// a row of `rows`. `level` where `expression` is such a difference.
    fn rows_of(&self, expression: &Expression, level: bool, rows: &mut Vec<Row>) -> Expression {
        if is_test(expression) {
            let Some((op, [left, right])) = expression.operation() else {
                return expression.clone();
            };
            if !op.is_comparison() || is_test(left) || is_test(right) {
                return expression.map_children(&mut |child| self.rows_of(child, false, rows));
            }
            let (op, difference) = levelled(op, left, right, &self.ctx);
            let held = self.rows_of(&self.spelled(&difference), true, rows);
            return Expression::binary(op, held, Expression::int(0));
        }
        let form = affine_terms(expression, ExprClass::Index);
        let mut multiples: Vec<(usize, i64)> = Vec::new();
        let mut rest: Vec<(i64, Expression)> = Vec::new();
        for (scale, term) in &form.terms {
            let scale = *scale as i64;
            let place = term
                .as_var()
                .and_then(|name| self.coordinates.iter().position(|held| held.name == *name));
            match place {
                Some(place) => multiples.push((place, scale)),
                None => rest.push((
                    scale,
                    term.map_children(&mut |child| self.rows_of(child, false, rows)),
                )),
            }
        }
        if multiples.is_empty() {
            return sum_of(rest, form.offset as i64);
        }
        rows.push(Row {
            multiples,
            offset: form.offset as i64,
            level,
        });
        rest.push((1, Expression::var(&row_name(rows.len() - 1))));
        sum_of(rest, 0)
    }

    /// The parameters the rows are sums of multiples of, in the order the rows first read them, the one of the larger
    /// multiple first. A parameter rises with the first row that reads it and is no test: the other way round, its
    /// least value would be the last of a range, and the subroutine would hold how long the range is.
    fn runs(&self, rows: &[Row]) -> Vec<Run> {
        let mut runs: Vec<Run> = Vec::new();
        for (place, held) in self.coordinates.iter().enumerate() {
            let multiple = |row: &Row| {
                row.multiples
                    .iter()
                    .filter(|(at, _)| *at == place)
                    .map(|(_, by)| by)
                    .sum()
            };
            let column: Vec<i64> = rows.iter().map(multiple).collect();
            let read = || column.iter().zip(rows).filter(|(by, _)| **by != 0);
            let Some((first, _)) = read().find(|(_, row)| !row.level).or(read().next()) else {
                continue;
            };
            let by = match held.span {
                Span::Axis(_) => 1,
                Span::Cells(..) => {
                    column.iter().fold(0, |held, by| gcd(held, *by)) * first.signum()
                }
            };
            // The digits of one direction: their multiples in every row are the same but for a factor each.
            let column: Vec<i64> = column.iter().map(|held| held / by).collect();
            let cells = |run: &Run| self.moves(run) && matches!(held.span, Span::Cells(..));
            match runs
                .iter_mut()
                .find(|run| run.column == column && cells(run))
            {
                Some(run) => run.digits.push((place, by)),
                None => runs.push(Run {
                    digits: vec![(place, by)],
                    column,
                }),
            }
        }
        let first_read = |run: &Run| {
            let by = |by: &i64| (*by == 0, Reverse(by.abs()), Reverse(*by));
            run.column.iter().map(by).collect::<Vec<_>>()
        };
        runs.sort_by_cached_key(first_read);
        runs
    }

    /// Whether `run` takes an offset: a coordinate that is read as it is takes none.
    fn moves(&self, run: &Run) -> bool {
        let (place, _) = run.digits[0];
        matches!(self.coordinates[place].span, Span::Cells(..))
    }

    /// The arguments over their parameters, and the parameters, each moved so that its first row has no offset but
    /// what no parameter takes.
    fn parameters(&self, passed: &[Passed]) -> (Vec<Expression>, Vec<Parameter>) {
        let mut rows = Vec::new();
        let read: Vec<Expression> = self
            .arguments
            .iter()
            .zip(passed)
            .map(|(argument, passed)| self.rows_of(argument, passed.level, &mut rows))
            .collect();
        let runs = self.runs(&rows);
        let mut offsets: Vec<i64> = rows.iter().map(|row| row.offset).collect();
        let moving: Vec<usize> = (0..runs.len())
            .filter(|place| self.moves(&runs[*place]))
            .collect();
        let columns: Vec<&[i64]> = moving
            .iter()
            .map(|place| &runs[*place].column[..])
            .collect();
        let moved: HashMap<usize, i64> = moving
            .iter()
            .copied()
            .zip(settled(&columns, &mut offsets))
            .collect();
        let parameters = runs
            .iter()
            .enumerate()
            .map(|(place, run)| {
                let digits = run.digits.iter();
                let terms = digits.map(|(place, by)| (self.coordinates[*place].name, *by));
                let constant = moved.get(&place).copied().unwrap_or(0);
                let digits = run.digits.iter();
                Parameter {
                    sum: Affine {
                        terms: terms.collect(),
                        constant,
                    },
                    digits: digits
                        .map(|(place, _)| self.coordinates[*place].clone())
                        .collect(),
                }
            })
            .collect();
        let stated: HashMap<Name, Expression> = offsets
            .iter()
            .enumerate()
            .map(|(row, offset)| {
                let terms = runs.iter().enumerate();
                let terms = terms.filter(|(_, run)| run.column[row] != 0);
                let terms =
                    terms.map(|(place, run)| (run.column[row], Expression::var(&parameter(place))));
                (row_name(row), sum_of(terms, *offset))
            })
            .collect();
        let arguments = read.iter().map(|held| held.substitute(&stated)).collect();
        (arguments, parameters)
    }
}

/// How far each of `columns`, what a step of one parameter adds to every row, is moved so that `offsets`, one a row,
/// are the least the rows can have, the first row first: what is left of them is the same wherever the rows are read.
fn settled(columns: &[&[i64]], offsets: &mut [i64]) -> Vec<i64> {
    let (rows, count) = (offsets.len(), columns.len());
    let less = |held: &mut [i64], times: i64, by: &[i64]| {
        let entries = held.iter_mut().zip(by);
        entries.for_each(|(held, by)| *held -= times * by);
    };
    // A move of the parameters: what it adds to each row, then how far it moves each parameter.
    let mut moves: Vec<Vec<i64>> = (columns.iter().enumerate())
        .map(|(place, column)| {
            let own = (0..count).map(|other| i64::from(other == place));
            column.iter().copied().chain(own).collect()
        })
        .collect();
    let mut held = offsets.to_vec();
    held.resize(rows + count, 0);
    for row in 0..rows {
        // One move left that changes this row, by the least a sum of them can.
        while let Some(least) = (0..moves.len())
            .filter(|at| moves[*at][row] != 0)
            .min_by_key(|at| moves[*at][row].abs())
        {
            let by = moves[least].clone();
            let mut alone = true;
            for (at, other) in moves.iter_mut().enumerate() {
                if at != least && other[row] != 0 {
                    let times = other[row].div_euclid(by[row]);
                    less(other, times, &by);
                    alone = false;
                }
            }
            if alone {
                moves.remove(least);
                let times = held[row].div_euclid(by[row].abs()) * by[row].signum();
                less(&mut held, times, &by);
                break;
            }
        }
    }
    offsets.copy_from_slice(&held[..rows]);
    held[rows..].iter().map(|moved| -moved).collect()
}
