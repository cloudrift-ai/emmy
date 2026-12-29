//! A kernel run with every trip kept free.
//!
//! One random number stands in place of each trip, and the body runs once for each stretch of a loop and each end the
//! trips are counted from. An index is computed from those numbers, so no formula is compared. A test, a minimum or a
//! quotient that one loop decides cuts that loop into stretches; one on two loops, or on a named size, is a value of
//! its operands. A loop of a few trips is run whole.
//!
//! - **Which number a loop takes.** Never that of a loop around it whose trip its body depends on, in whatever way
//!   ([`Run::level`]). A fold says which number its loop took, but where no trip moves its term.
//! - **Stores.** A loop around a store takes the number of the coordinate it moves, and the cells are told by a box
//!   beside the value ([`Item`]).
//! - **Refused.** A load of a buffer the kernel stores, and two stores that may meet in one cell.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::{
    Collection, Env, Run, Scope, Slot, Ty, Typed, Types, folds_over, object, on_a_loaded_value,
    outside,
};
use crate::body::{Body, Seed, Subroutine, exposed_defines, free_names};
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, Num};
use crate::fingerprint::model::{Code, Operands, Value, mix};
use crate::hash::WordMap;
use crate::statement::*;
use crate::{Error, Name, Result};

/// The ends of a number nothing is known of. An end that is one of the two stays it whatever is added to it and
/// however often it is taken ([`moved`], [`times`], [`parted`]), so no test is settled by it.
const UNKNOWN: (i64, i64) = (i64::MIN, i64::MAX);

/// A number past every index: a type that holds it holds a number whose ends are not known, and no two divisors are
/// made one past it.
const FAR: i64 = 1 << 44;

/// The most values a quotient may take over a stretch and still cut it.
const CUTS: i64 = 8;

/// The most trips a loop takes whole.
const WHOLE: i64 = 8;

/// The most stretches the tests of a loop may cut its range into.
const STRETCHES: usize = 1024;

/// One free number in a sum: how often, the number, and the least and the most it is.
#[derive(Clone, Copy, Debug)]
struct Term {
    by: i64,
    of: Value,
    low: i64,
    high: i64,
    /// Where the number is a quotient: which one of the run's.
    quotient: Option<usize>,
    /// Where it is a trip of a range whose ends are no numbers: what it is no less than and no more than, each a
    /// span of the run by its place.
    ends: Option<(usize, usize)>,
}

/// The one loop a number moves with, by its depth: over the trips `from..upto` it is `at + by * trip`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Line {
    loop_: usize,
    from: i64,
    upto: i64,
    at: i64,
    by: i64,
}

/// What is known of a whole number made of trips: a sum of free numbers, and its line where one loop moves it.
#[derive(Clone, Debug, Default)]
pub(super) struct Span {
    literal: i64,
    terms: Vec<Term>,
    line: Option<Line>,
    /// The least and the most it is known to be, where the terms say less.
    known: Option<(i64, i64)>,
}

fn floor(x: i64, by: i64) -> i64 {
    x.div_euclid(by)
}

fn is_unknown(end: i64) -> bool {
    end == UNKNOWN.0 || end == UNKNOWN.1
}

/// The end `end` of a number with `by` added to it, which may be an end itself.
fn moved(end: i64, by: i64) -> i64 {
    match (is_unknown(end), is_unknown(by)) {
        (true, _) => end,
        (_, true) => by,
        _ => end.saturating_add(by),
    }
}

/// The end `end` of a number taken `by` times, which may be an end itself.
fn times(end: i64, by: i64) -> i64 {
    match (
        is_unknown(end) || is_unknown(by),
        end.signum() * by.signum(),
    ) {
        (_, 0) => 0,
        (true, 1) => UNKNOWN.1,
        (true, _) => UNKNOWN.0,
        _ => end.saturating_mul(by),
    }
}

/// The end `end` of a number divided by `by`, rounded down.
fn parted(end: i64, by: i64) -> i64 {
    match is_unknown(end) {
        true => end,
        false => floor(end, by),
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    match b {
        0 => a.abs(),
        _ => gcd(b, a % b),
    }
}

impl Span {
    fn number(literal: i64) -> Span {
        Span {
            literal,
            ..Span::default()
        }
    }

    fn atom(of: Value, low: i64, high: i64) -> Span {
        let term = Term {
            by: 1,
            of,
            low,
            high,
            quotient: None,
            ends: None,
        };
        Span {
            literal: 0,
            terms: vec![term],
            ..Span::default()
        }
    }

    /// The same number, known to be no less than `low` and no more than `high`.
    fn within(mut self, low: i64, high: i64) -> Span {
        let ends = self.bounds();
        if !self.terms.is_empty() && (ends.0 < low || ends.1 > high) {
            self.known = Some((ends.0.max(low), ends.1.min(high)));
        }
        self
    }

    /// The least and the most it is.
    fn bounds(&self) -> (i64, i64) {
        if let Some(line) = self.line {
            let ends = [line.from, line.upto - 1].map(|trip| line.at + line.by * trip);
            return (ends[0].min(ends[1]), ends[0].max(ends[1]));
        }
        if let Some(known) = self.known {
            return known;
        }
        (self.terms.iter()).fold((self.literal, self.literal), |(low, high), term| {
            let ends = [term.low, term.high].map(|end| times(end, term.by));
            (
                moved(low, ends[0].min(ends[1])),
                moved(high, ends[0].max(ends[1])),
            )
        })
    }

    fn scaled(&self, by: i64) -> Span {
        if by == 0 {
            return Span::number(0);
        }
        let mut out = self.clone();
        out.literal *= by;
        (out.terms.iter_mut()).for_each(|term| term.by = term.by.saturating_mul(by));
        if let Some(line) = &mut out.line {
            (line.at, line.by) = (line.at * by, line.by * by);
        }
        if let Some((low, high)) = out.known {
            let ends = [low, high].map(|end| times(end, by));
            out.known = Some((ends[0].min(ends[1]), ends[0].max(ends[1])));
        }
        out
    }

    fn plus(&self, other: &Span) -> Span {
        let mut terms = self.terms.clone();
        for term in &other.terms {
            match terms.iter_mut().find(|held| held.of.word == term.of.word) {
                Some(held) => held.by += term.by,
                None => terms.push(*term),
            }
        }
        terms.retain(|term| term.by != 0);
        let line = match (self.line, other.line) {
            (Some(one), Some(two)) if one.loop_ == two.loop_ => Some(Line {
                at: one.at + two.at,
                by: one.by + two.by,
                ..one
            }),
            (Some(one), None) if other.terms.is_empty() => Some(Line {
                at: one.at + other.literal,
                ..one
            }),
            (None, Some(two)) if self.terms.is_empty() => Some(Line {
                at: two.at + self.literal,
                ..two
            }),
            _ => None,
        };
        let out = Span {
            literal: self.literal + other.literal,
            terms,
            line,
            known: None,
        };
        match self.known.or(other.known) {
            None => out,
            Some(_) => {
                let (one, two) = (self.bounds(), other.bounds());
                out.within(moved(one.0, two.0), moved(one.1, two.1))
            }
        }
    }

    /// The largest whole number that goes into every part of it.
    fn common(&self) -> i64 {
        (self.terms.iter()).fold(self.literal.abs(), |held, term| gcd(held, term.by))
    }

    /// The words of all it says. `spans` are those of the run.
    fn words(&self, spans: &[Span], out: &mut Vec<i64>) {
        out.extend([self.literal, self.terms.len() as i64]);
        for term in &self.terms {
            out.extend([term.by, term.low, term.high]);
            out.extend(term.of.word.map(|word| word as i64));
            out.push(i64::from(term.ends.is_some()));
            if let Some((first, last)) = term.ends {
                spans[first].words(spans, out);
                spans[last].words(spans, out);
            }
        }
        out.extend(self.known.iter().flat_map(|(low, high)| [*low, *high]));
        if let Some(line) = self.line {
            out.extend([line.loop_ as i64, line.from, line.upto, line.at, line.by]);
        }
    }
}

/// A loop around a store: the coordinate it moves and by how much a trip, the number that stood for its trip, its
/// first trip and how many there are. A step of nought is a loop that moves the cell through no sum.
#[derive(Clone, Debug)]
struct Side {
    coordinate: usize,
    step: i64,
    number: Value,
    first: Value,
    count: Value,
}

/// What one statement stores: its buffer, the coordinates and the value at the free numbers, and the box of the cells.
#[derive(Clone, Debug)]
pub(in crate::fingerprint) struct Item {
    pub output: Name,
    place: Vec<Value>,
    value: Value,
    sides: Vec<Side>,
}

/// The cells along one coordinate: where they start, and their runs, each a step and a count, the finest first.
type Runs = (Value, Vec<(i64, Value)>);

impl Item {
    fn same(&self, other: &Item) -> bool {
        let sides = |one: &Side, two: &Side| {
            one.coordinate == two.coordinate
                && one.step == two.step
                && one.number.word == two.number.word
                && one.first.word == two.first.word
                && one.count.word == two.count.word
        };
        self.value.word == other.value.word
            && self.same_cells(other)
            && self
                .sides
                .iter()
                .zip(&other.sides)
                .all(|(a, b)| sides(a, b))
    }

    fn same_cells(&self, other: &Item) -> bool {
        self.output == other.output
            && self.sides.len() == other.sides.len()
            && self.place.len() == other.place.len()
            && self
                .place
                .iter()
                .zip(&other.place)
                .all(|(a, b)| a.word == b.word)
    }

    /// The cells along `coordinate`, whatever loops they are written with: a turned loop from its other end, and a
    /// loop with the digits of it as one.
    fn runs(&self, coordinate: usize) -> Runs {
        let mut start = self.place[coordinate];
        let mut runs: Vec<(i64, Value)> = Vec::new();
        let own = |side: &&Side| side.coordinate == coordinate && side.step != 0;
        for side in self.sides.iter().filter(own) {
            let step = Value::whole(side.step);
            start = start.minus(&side.number.by_place(&step));
            let first = match side.step > 0 {
                true => side.first,
                false => side.first.plus(&side.count).minus(&Value::whole(1)),
            };
            start = start.plus(&first.by_place(&step));
            runs.push((side.step.abs(), side.count));
        }
        runs.sort_by_key(|(step, count)| (*step, count.word));
        let mut out: Vec<(i64, Value)> = Vec::new();
        for (step, count) in runs {
            match out.last_mut() {
                Some((fine, held)) if held.as_whole().is_some_and(|held| *fine * held == step) => {
                    *held = held.by_place(&count);
                }
                _ => out.push((step, count)),
            }
        }
        (start, out)
    }

    pub fn words(&self, seed: u64) -> Vec<u64> {
        let mut out = vec![seed, self.place.len() as u64];
        out.extend(self.value.word);
        for (at, place) in self.place.iter().enumerate() {
            let (start, runs) = self.runs(at);
            out.extend(place.word);
            out.extend(start.word);
            out.push(runs.len() as u64);
            for (step, count) in runs {
                out.push(step as u64);
                out.extend(count.word);
            }
        }
        for side in self.sides.iter().filter(|side| side.step == 0) {
            out.extend(side.number.word);
            out.extend(side.first.word);
            out.extend(side.count.word);
        }
        out
    }

    /// Whether no cell of it is one of `other`: along some coordinate the two never meet, in whole or in the part of
    /// it below one of the steps.
    fn apart(&self, other: &Item) -> bool {
        let along = |at: usize| -> Option<bool> {
            let ((start, one), (from, two)) = (self.runs(at), other.runs(at));
            // One range that starts where the other ends, whatever the sizes in them are.
            let follows = |ahead: Value, runs: &[(i64, Value)]| match runs {
                [(step, count)] => ahead.word == count.by_place(&Value::whole(*step)).word,
                _ => false,
            };
            if follows(from.minus(&start), &one) || follows(start.minus(&from), &two) {
                return Some(true);
            }
            let ahead = from.minus(&start).as_whole()?;
            let counted = |runs: Vec<(i64, Value)>| -> Option<Vec<(i64, i64)>> {
                let counts = runs
                    .into_iter()
                    .map(|(step, count)| Some((step, count.as_whole()?)));
                counts.collect()
            };
            let (one, two) = (counted(one)?, counted(two)?);
            // How far the cells reach by the runs that a block of `by` does not hold whole.
            let reach = |runs: &[(i64, i64)], by: i64| -> i64 {
                let own = runs.iter().filter(|(step, _)| by == 0 || step % by != 0);
                own.map(|(step, count)| step * (count - 1)).sum()
            };
            let whole = ahead > reach(&one, 0) || ahead + reach(&two, 0) < 0;
            let steps = one
                .iter()
                .chain(&two)
                .map(|(step, _)| *step)
                .filter(|step| *step > 1);
            Some(
                whole
                    || steps.into_iter().any(|by| {
                        let ahead = ahead.rem_euclid(by);
                        ahead > reach(&one, by) && ahead + reach(&two, by) < by
                    }),
            )
        };
        self.place.len() == other.place.len()
            && (0..self.place.len()).any(|at| along(at) == Some(true))
    }
}

/// The number a loop around a store takes, given where the first loop of its coordinate is met.
#[derive(Clone, Copy)]
struct Given {
    loop_: usize,
    number: Value,
    coordinate: usize,
    step: i64,
    /// Where the trip is the coordinate less what is no loop, or that turned: the coordinate and the rest.
    from: Option<(Value, Typed)>,
}

/// What a run with every trip free holds beside the rest of a run.
#[derive(Default)]
pub(in crate::fingerprint) struct Free {
    pub out: Vec<Item>,
    spans: Vec<Span>,
    /// The quotients that are numbers of their own: what was divided, and by what.
    quotients: Vec<(Span, i64)>,
    /// How many loops the run stands in that keep their trip free.
    depth: usize,
    /// The loop, by its depth, that a test cuts, and the trip its answer changes at.
    cut: Option<(usize, i64)>,
    /// The one store the run takes now, by its place in memory; nought takes none.
    only: Option<usize>,
    given: Vec<Given>,
    /// The recurrences whose step is being run at a free step, and what each is.
    open: Vec<usize>,
    recurrences: WordMap<usize, Value>,
    /// What a loop that only folds left in its names, by its shape and what they held.
    folded: WordMap<Vec<i64>, Vec<(usize, Slot)>>,
}

/// The loops of a kernel as its runs read them, by their places in memory.
#[derive(Default)]
pub(in crate::fingerprint) struct Loops {
    loops: RefCell<WordMap<usize, Rc<Facts>>>,
    levels: RefCell<WordMap<usize, u64>>,
    /// The shapes met, each with its number.
    shapes: RefCell<HashMap<String, usize>>,
}

/// What a run reads off one loop.
struct Facts {
    folds: Vec<Accum>,
    /// Whether its body reads what it folds.
    carried: bool,
    /// The folds that start anew where the loop does.
    started: Vec<Accum>,
    /// The stores in it, by their places in memory.
    writes: Vec<usize>,
    /// The names its body binds for itself.
    own: Vec<Name>,
    /// The number of its shape ([`shape_of`]), its names, and which of them it leaves behind.
    shape: usize,
    names: Vec<Name>,
    left: Vec<usize>,
}

impl Loops {
    fn facts(&self, l: &Loop, types: &Types) -> Result<Rc<Facts>> {
        if let Some(held) = self.loops.borrow().get(&address(l)) {
            return Ok(held.clone());
        }
        let crossing = l.body.escaping_states();
        let started = (l.body.accums().iter())
            .filter_map(|held| match &**held.stmt() {
                Statement::Accum(accum) if crossing.contains(&accum.name) => Some(accum.clone()),
                _ => None,
            })
            .filter(|_| l.seed)
            .collect();
        let writes: Vec<usize> = (l.body.iter_stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Write(write) => Some(address(write)),
                _ => None,
            })
            .collect();
        // The shape of a loop that stores is asked by nothing.
        let (shape, names) = match writes.is_empty() {
            true => shape_of(l, types)?,
            false => Default::default(),
        };
        let mut shapes = self.shapes.borrow_mut();
        let known = shapes.len();
        let facts = Rc::new(Facts {
            folds: folds_over(l),
            carried: crate::normalize::reads_a_fold_of(&l.body, l.axis.name),
            started,
            writes,
            own: Scope::own(&l.body),
            shape: *shapes.entry(shape).or_insert(known),
            left: (0..names.len())
                .filter(|at| crossing.contains(&names[*at]))
                .collect(),
            names,
        });
        self.loops.borrow_mut().insert(address(l), facts.clone());
        Ok(facts)
    }
}

/// What `l` is but for its names, and those names in the order they are met in: two loops of one shape leave the same
/// where their names hold the same. A loop that calls a subroutine is of a shape of its own.
fn shape_of(l: &Loop, types: &Types) -> Result<(String, Vec<Name>)> {
    let body = Body::new(vec![Arc::new(Statement::Loop(l.clone()))]);
    let mut names = HashSet::new();
    let mut buffers = HashSet::new();
    crate::identity::named(&body, &mut names, &mut buffers);
    names.extend(buffers);
    let (mut shape, values, buffers) =
        crate::identity::renamed(&crate::text::body_text(&body)?, &names);
    let values: Vec<Name> = values.iter().map(|name| Name::new(name)).collect();
    let calls = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Call(_) | Statement::Recur(_));
    let own = body.iter_stmts().iter().any(calls).then(|| address(l));
    let types: Vec<_> = values.iter().map(|name| types.get(name)).collect();
    shape += &format!("{buffers:?}{types:?}{own:?}");
    Ok((shape, values))
}

/// The words a place is hashed by.
fn spelled(place: &[Value]) -> Vec<i64> {
    let mut out = Vec::with_capacity(5 * place.len());
    for value in place {
        match value.as_whole() {
            Some(number) => out.extend([0, number]),
            None => {
                out.push(1);
                out.extend(value.word.map(|word| word as i64));
            }
        }
    }
    out
}

fn address<T>(of: &T) -> usize {
    of as *const T as usize
}

/// The loops of `body`, at any depth.
fn loops_in(body: &Body) -> Vec<Arc<Statement>> {
    let mut all = body.iter_stmts();
    all.retain(|stmt| matches!(&**stmt, Statement::Loop(_)));
    all
}

/// Whether `l` is known to take every trip by itself.
fn short(l: &Loop) -> bool {
    let number = |e: &Expression| match &**e {
        Expr::Literal(lit) => match lit.value {
            Num::Int(value) => Some(value),
            _ => None,
        },
        _ => None,
    };
    let trips = match &l.range {
        Some((first, last)) => number(last)
            .zip(number(first))
            .map(|(last, first)| last - first),
        None => l.axis.extent.as_static(),
    };
    trips.is_some_and(|trips| trips <= WHOLE)
}

/// `names` with every name of `body` that is computed from one of them.
fn spread(body: &Body, names: &mut HashSet<Name>) {
    let stmts = body.iter_stmts();
    loop {
        let before = names.len();
        for stmt in &stmts {
            let reads: Vec<Name> = match (&**stmt, stmt.nested().is_empty()) {
                (_, true) => free_names(stmt),
                (Statement::Loop(l), _) => {
                    let ends = l.range.iter().flat_map(|(first, last)| [first, last]);
                    let ends = ends.chain([&l.axis.extent.expression]);
                    ends.flat_map(|end| end.free_vars()).collect()
                }
                _ => (stmt.own_expressions().iter().flat_map(|e| e.free_vars()))
                    .chain(stmt.deps())
                    .collect(),
            };
            if reads.iter().any(|name| names.contains(name)) {
                names.extend(exposed_defines(stmt));
            }
        }
        if names.len() == before {
            return;
        }
    }
}

/// The parts of a range: the trips of each, the stretch its tests were answered on, and what the body gave there.
type Parts<R> = Vec<(i64, i64, (i64, i64), R)>;

impl Run<'_> {
    fn free(&mut self) -> &mut Free {
        self.free.as_mut().expect("a run with every trip free")
    }

    /// `value` as a whole number known by `span`: a plain number where it is a literal.
    fn on_span(&mut self, value: Value, span: Span, ty: Ty) -> Typed {
        let mut out = Typed::of(value, ty);
        if !value.is_literal() {
            let free = self.free();
            free.spans.push(span);
            out.trip = free.spans.len() as u32;
        }
        out
    }

    /// What is known of `typed`, where it is a number or a sum of trips.
    fn span(&self, typed: &Typed) -> Option<Span> {
        if typed.trip != 0 {
            let free = self.free.as_ref().expect("a run with every trip free");
            return Some(free.spans[typed.trip as usize - 1].clone());
        }
        match typed.ty.is_whole() && !typed.drawn {
            true => typed.value.as_whole().map(Span::number),
            false => None,
        }
    }

    /// What is known of the end of a range: nothing, where it is no sum of trips.
    fn known(&self, end: &Typed) -> Span {
        (self.span(end)).unwrap_or_else(|| Span::atom(end.value, UNKNOWN.0, UNKNOWN.1))
    }

    /// A named size where every trip is free: a number of its own that is one or more, and that nothing more is known
    /// of. So what is settled of it is settled for every size.
    pub(super) fn free_size(&mut self, place: usize) -> Typed {
        let of = Value::free(1107, &[place as u64]);
        self.on_span(of, Span::atom(of, 1, UNKNOWN.1), Ty::Of(DType::I64))
    }

    /// `span`, one free number, as a trip of the range from `first` up to `last` and no further.
    fn between(&mut self, mut span: Span, first: Span, last: Span) -> Span {
        let spans = &mut self.free().spans;
        spans.extend([first, last]);
        span.terms[0].ends = Some((spans.len() - 2, spans.len() - 1));
        span
    }

    /// The least and the most `span` is, a trip of a range with moving ends put at the end that says more: `a - N` is
    /// below nought where `a` runs up to `N`, whatever `N` is.
    fn reach(&self, span: &Span) -> (i64, i64) {
        let spans = &self
            .free
            .as_ref()
            .expect("a run with every trip free")
            .spans;
        let (mut low, mut high) = span.bounds();
        for upper in [false, true] {
            let mut held = Span {
                line: None,
                known: None,
                ..span.clone()
            };
            // The innermost range first: its ends read the loops around it.
            let inner = |held: &Span| {
                let moving = held.terms.iter().filter(|term| term.ends.is_some());
                moving.max_by_key(|term| term.ends).copied()
            };
            while let Some(term) = inner(&held) {
                let (first, last) = term.ends.expect("its ends");
                let end = if (term.by > 0) == upper { last } else { first };
                held.terms.retain(|other| other.of.word != term.of.word);
                held = held.plus(&spans[end].scaled(term.by));
                let ends = held.bounds();
                match upper {
                    true => high = high.min(ends.1),
                    false => low = low.max(ends.0),
                }
            }
        }
        (low, high)
    }

    /// Whether the whole number `value`, known by `span`, is below nought: a number where that is settled, else a
    /// cut of its loop, else a flag. `x < 0` is one less `-x - 1 < 0`, and a common factor says nothing.
    fn negative(&mut self, value: &Value, span: &Span) -> Result<Value> {
        let (low, high) = self.reach(span);
        if high < 0 || low >= 0 {
            return Ok(Value::whole((high < 0).into()));
        }
        if let Some(line) = span.line {
            return self.cut(line, &|x| x < 0);
        }
        let common = span.common().max(1);
        let value = value.part(common);
        let other = value.negated().minus(&Value::whole(1));
        let (held, turned) = match other.word < value.word {
            true => (other, true),
            false => (value, false),
        };
        let flag = self.model.applied(Code::of("below nought"), &[held]);
        self.flags.insert(flag.word);
        Ok(match turned {
            true => Value::whole(1).minus(&flag),
            false => flag,
        })
    }

    /// Cuts the loop of `line` at the first trip where `of` its number is not what it is at the first of all. The
    /// answer changes one way along the line.
    fn cut<T, A: PartialEq>(&mut self, line: Line, of: &dyn Fn(i64) -> A) -> Result<T> {
        let answer = |trip: i64| of(line.at + line.by * trip);
        let start = answer(line.from);
        let (mut same, mut other) = (line.from, line.upto - 1);
        while other - same > 1 {
            let middle = same + (other - same) / 2;
            match answer(middle) == start {
                true => same = middle,
                false => other = middle,
            }
        }
        self.free().cut = Some((line.loop_, other));
        outside("a cut that no loop took")
    }

    /// `op` on whole numbers of which one at least is made of free trips, or nothing where that is not what it is
    /// given.
    pub(super) fn on_trips(&mut self, op: Operation, given: &[Typed]) -> Result<Option<Typed>> {
        use Operation as O;
        if given.iter().all(|one| one.trip == 0) {
            return Ok(None);
        }
        let Some(spans) = (given.iter())
            .map(|one| self.span(one))
            .collect::<Option<Vec<Span>>>()
        else {
            return Ok(None);
        };
        let held: Vec<DType> = (given.iter())
            .filter_map(|one| match one.ty {
                Ty::Of(dtype) => Some(dtype),
                _ => None,
            })
            .collect();
        let ty = match held.is_empty() {
            true => Ty::Whole,
            false => Ty::Of(promote(Some(O::Add), &held)),
        };
        let value = |at: usize| given[at].value;
        let minus = |x: usize, y: usize| {
            let span = spans[x].plus(&spans[y].scaled(-1));
            (value(x).minus(&value(y)), span)
        };
        let flag = |value: Value| {
            let mut out = Typed::of(value, Ty::Of(DType::Bool));
            out.drawn = !value.is_literal();
            Ok(Some(out))
        };
        let one = Value::whole(1);
        let (value, span) = match (op, given.len()) {
            (O::Add | O::Sum, _) => (
                given[1..]
                    .iter()
                    .fold(value(0), |sum, term| sum.plus(&term.value)),
                spans[1..]
                    .iter()
                    .fold(spans[0].clone(), |sum, term| sum.plus(term)),
            ),
            (O::Subtract | O::Sub, 2) => minus(0, 1),
            (O::Negative, 1) => (value(0).negated(), spans[0].scaled(-1)),
            (O::Multiply | O::Prod, _) => {
                let (mut product, mut span) = (value(0), spans[0].clone());
                for (factor, by) in given[1..].iter().zip(&spans[1..]) {
                    product = product.by_place(&factor.value);
                    span = match (span.terms.is_empty(), by.terms.is_empty()) {
                        (true, _) => by.scaled(span.literal),
                        (_, true) => span.scaled(by.literal),
                        _ => {
                            let ((a, b), (c, d)) = (span.bounds(), by.bounds());
                            let ends = [a, b].map(|x| [c, d].map(|y| times(x, y)));
                            let ends = ends.concat();
                            let (low, high) = (ends.iter().min(), ends.iter().max());
                            Span::atom(product, *low.expect("ends"), *high.expect("ends"))
                        }
                    };
                }
                (product, span)
            }
            (O::Less, 2) => {
                let (x, span) = minus(0, 1);
                return flag(self.negative(&x, &span)?);
            }
            (O::Greater, 2) => {
                let (x, span) = minus(1, 0);
                return flag(self.negative(&x, &span)?);
            }
            (O::LessEqual, 2) => {
                let (x, span) = minus(1, 0);
                return flag(one.minus(&self.negative(&x, &span)?));
            }
            (O::GreaterEqual, 2) => {
                let (x, span) = minus(0, 1);
                return flag(one.minus(&self.negative(&x, &span)?));
            }
            (O::Equal | O::NotEqual, 2) => {
                let (x, span) = minus(0, 1);
                let less = self.negative(&x, &span)?;
                let more = self.negative(&x.negated(), &span.scaled(-1))?;
                let equal = match (less.as_whole(), more.as_whole()) {
                    (Some(1), _) | (_, Some(1)) => Value::whole(0),
                    (Some(0), Some(0)) => one,
                    _ => {
                        let x = x.part(span.common().max(1));
                        let held = if x.negated().word < x.word {
                            x.negated()
                        } else {
                            x
                        };
                        let equal = self.model.applied(Code::of("is nought"), &[held]);
                        self.flags.insert(equal.word);
                        equal
                    }
                };
                return flag(match op {
                    O::Equal => equal,
                    _ => one.minus(&equal),
                });
            }
            (O::Minimum | O::Maximum, _) => {
                let (mut held, mut known) = (value(0), spans[0].clone());
                for (other, span) in given[1..].iter().zip(&spans[1..]) {
                    let (mut x, mut y) = ((held, known), (other.value, span.clone()));
                    if y.0.word < x.0.word {
                        std::mem::swap(&mut x, &mut y);
                    }
                    let test = x.0.minus(&y.0);
                    let less = self.negative(&test, &x.1.plus(&y.1.scaled(-1)))?;
                    let (low, high) = match op {
                        O::Minimum => (x, y),
                        _ => (y, x),
                    };
                    (held, known) = match less.as_whole() {
                        Some(1) => low,
                        Some(_) => high,
                        None => {
                            let value = self.pick(&less, &low.0, &high.0);
                            let ((a, b), (c, d)) = (low.1.bounds(), high.1.bounds());
                            let ends = match op {
                                O::Minimum => (a.min(c), b.min(d)),
                                _ => (a.max(c), b.max(d)),
                            };
                            (value, Span::atom(value, ends.0, ends.1))
                        }
                    };
                }
                (held, known)
            }
            (O::Divide | O::FloorDivide | O::TruncDivide, 2) => {
                self.quotient(op, (value(0), &spans[0]), (value(1), &spans[1]))?
            }
            (O::Remainder | O::Mod | O::Fmod, 2) => {
                let by = match op {
                    O::Fmod => O::TruncDivide,
                    _ => O::FloorDivide,
                };
                let whole = self.quotient(by, (value(0), &spans[0]), (value(1), &spans[1]))?;
                let rest = value(0).minus(&whole.0.by_place(&value(1)));
                let mut span = match spans[1].terms.is_empty() {
                    true => spans[0].plus(&whole.1.scaled(-spans[1].literal)),
                    false => Span::atom(rest, UNKNOWN.0, UNKNOWN.1),
                };
                let (by, (low, high)) = (spans[1].bounds(), spans[0].bounds());
                // What a remainder is known to be, where the terms say less.
                if span.line.is_none() && by.0 >= 1 && (low >= 0 || op != O::Fmod) {
                    let most = match low >= 0 {
                        true => high.min(moved(by.1, -1)),
                        false => moved(by.1, -1),
                    };
                    span = span.within(0, most);
                }
                (rest, span)
            }
            _ => return Ok(None),
        };
        Ok(Some(self.on_span(value, span, ty)))
    }

    /// The whole quotient of `x` by `by`, rounded down or to nought as `op` says. Where it takes few values over a
    /// loop it cuts the loop. Where it takes many, the low digit of `x` is a number of its own and the quotient is
    /// what is left, so `8 * (c / 8) + c % 8` is `c`.
    fn quotient(
        &mut self,
        op: Operation,
        (x, span): (Value, &Span),
        (by, step): (Value, &Span),
    ) -> Result<(Value, Span)> {
        let (low, high) = span.bounds();
        let opaque = |run: &Self, ends: (i64, i64)| {
            let value = run.model.applied(Code::of(op.text()), &[x, by]);
            Ok((value, Span::atom(value, ends.0, ends.1)))
        };
        if !step.terms.is_empty() {
            return match low >= 0 && step.bounds().0 >= 1 {
                true => opaque(self, (0, high)),
                false => opaque(self, UNKNOWN),
            };
        }
        let by = step.literal;
        if by == 0 {
            return Err(Error::ZeroDivision);
        }
        if by < 0 {
            return self.quotient(
                op,
                (x.negated(), &span.scaled(-1)),
                (Value::whole(-by), &Span::number(-by)),
            );
        }
        if op == Operation::TruncDivide && low < 0 {
            if high <= 0 {
                let (value, span) = self.quotient(
                    op,
                    (x.negated(), &span.scaled(-1)),
                    (Value::whole(by), step),
                )?;
                return Ok((value.negated(), span.scaled(-1)));
            }
            if let Some(line) = span.line {
                return self.cut(line, &|x| x < 0);
            }
            return opaque(self, UNKNOWN);
        }
        // What `by` goes into comes out whole; the rest is divided by itself.
        let mut whole = Span::number(floor(span.literal, by));
        let mut rest = Span::number(span.literal.rem_euclid(by));
        for term in &span.terms {
            let one = Span {
                literal: 0,
                terms: vec![Term { by: 1, ..*term }],
                ..Span::default()
            };
            match term.by % by {
                0 => whole = whole.plus(&one.scaled(term.by / by)),
                _ => rest = rest.plus(&one.scaled(term.by)),
            }
        }
        let valued = |span: &Span| {
            (span.terms.iter()).fold(Value::whole(span.literal), |sum, term| {
                sum.plus(&term.of.by_place(&Value::whole(term.by)))
            })
        };
        if whole.terms.is_empty() {
            rest.known = (span.known).map(|(low, high)| {
                let literal = -by * whole.literal;
                (moved(low, literal), moved(high, literal))
            });
            rest.line = span.line.map(|line| Line {
                at: line.at - by * whole.literal,
                ..line
            });
        } else if rest.terms.is_empty() {
            whole.line = span.line.map(|line| Line {
                at: floor(line.at, by),
                by: line.by / by,
                ..line
            });
        }
        // The bounds of the quotient, from those of `x`.
        let ends = span.bounds();
        let ends = (parted(ends.0, by), parted(ends.1, by));
        let (rest, by) = self.one_quotient(rest, by);
        let (low, high) = rest.bounds();
        let blocks = (parted(low, by), parted(high, by));
        if blocks.0 == blocks.1 {
            let out = whole.plus(&Span::number(blocks.0)).within(ends.0, ends.1);
            return Ok((valued(&out), out));
        }
        if let Some(line) = rest.line
            && blocks.1 - blocks.0 < CUTS
        {
            return self.cut(line, &|x| floor(x, by));
        }
        let value = valued(&rest);
        let digit = low_digit(&value, by);
        let quotient = value.minus(&digit).part(by);
        let mut of = Span::atom(quotient, blocks.0, blocks.1);
        of.terms[0].quotient = Some(self.free().quotients.len());
        self.free().quotients.push((rest, by));
        let out = whole.plus(&of).within(ends.0, ends.1);
        Ok((valued(&out), out))
    }

    /// The quotient of `x` by `by`, rounded down, with its numbers as small as they get and no quotient in it:
    /// `(2 * a + 1) / 16` is `a / 8`, and `(a / 2 + b) / 8` is `(a + 2 * b) / 16`.
    fn one_quotient(&mut self, mut x: Span, mut by: i64) -> (Span, i64) {
        loop {
            let common = (x.terms.iter()).fold(by, |held, term| gcd(held, term.by));
            if common > 1 && x.line.is_none_or(|line| line.by % common == 0) {
                x.literal = floor(x.literal, common);
                x.known = (x.known).map(|(low, high)| (parted(low, common), parted(high, common)));
                (x.terms.iter_mut()).for_each(|term| term.by /= common);
                if let Some(line) = &mut x.line {
                    (line.at, line.by) = (floor(line.at, common), line.by / common);
                }
                by /= common;
            }
            let mut inner = (x.terms.iter().enumerate())
                .filter(|(_, term)| term.by == 1)
                .filter_map(|(at, term)| Some((at, term.quotient?)));
            let (Some((at, held)), None) = (inner.next(), inner.next()) else {
                return (x, by);
            };
            let (of, inside) = self.free().quotients[held].clone();
            let Some(product) = by.checked_mul(inside).filter(|product| *product < FAR) else {
                return (x, by);
            };
            let (low, high) = x.bounds();
            x.terms.remove(at);
            (x.known, x.line) = (None, None);
            x = of.plus(&x.scaled(inside));
            x = x.within(times(low, inside), moved(times(moved(high, 1), inside), -1));
            by = product;
        }
    }

    /// A sum of trips, or a loaded value that is no whole number, as a value of `to`.
    pub(super) fn free_converted(&self, typed: &Typed, from: DType, to: DType) -> Option<Typed> {
        if typed.trip == 0 {
            // A float as a whole number is a value of the float and of the two types.
            return (!from.is_whole() && to.is_whole()).then(|| {
                let code = Code::of(&format!("convert {from} to {to}"));
                Typed::of(self.model.applied(code, &[typed.value]), Ty::Of(to))
            });
        }
        let (low, high) = self.span(typed)?.bounds();
        let held = |end: i64| {
            if is_unknown(end) {
                FAR * end.signum()
            } else {
                end
            }
        };
        let (low, high) = (held(low), held(high));
        if to.is_whole() {
            return (to.holds(low as f64) && to.holds(high as f64)).then(|| Typed {
                trip: typed.trip,
                ..Typed::of(typed.value, Ty::Of(to))
            });
        }
        let digits = match to {
            DType::F64 => 53,
            DType::F32 => 24,
            DType::F16 => 11,
            DType::BF16 => 8,
            _ => return None,
        };
        let most = 1i64 << digits;
        (low >= -most && high <= most).then(|| Typed::of(typed.value, Ty::Of(to)))
    }

    /// The choice `value` between two sums of trips, which is a whole number of trips too.
    pub(super) fn chosen_trips(&mut self, value: Value, yes: &Typed, no: &Typed) -> Option<Typed> {
        let ((a, b), (c, d)) = (self.span(yes)?.bounds(), self.span(no)?.bounds());
        let span = Span::atom(value, a.min(c), b.max(d));
        Some(self.on_span(value, span, yes.ty))
    }

    /// Runs `stmt` where a run with free trips takes it its own way.
    pub(super) fn free_statement(
        &mut self,
        stmt: &Statement,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<bool> {
        match stmt {
            Statement::Loop(l) => self.free_loop(l, env, types, walk)?,
            Statement::Load(load) => self.free_load(load, env, types)?,
            Statement::Write(write) => self.free_store(write, env)?,
            Statement::Call(call) => {
                let walk = match &call.recur {
                    Some(recur) => Some(&recur.0),
                    None => walk,
                };
                let place = self.free_places(&call.args, env)?;
                let value = self.free_call(&call.target.0, &place, walk)?;
                env.insert(call.name, Slot::Value(value));
            }
            Statement::Recur(recur) => {
                let Some(walk) = walk else {
                    return Err(Error::Value("a step reads a recurrence".into()));
                };
                let place = self.free_places(&recur.args, env)?;
                let value = self.free_call(walk, &place, None)?;
                env.insert(recur.name, Slot::Value(value));
            }
            Statement::Cond(cond) => {
                let test = self.eval(&cond.cond, env, None)?;
                if !on_a_loaded_value(&test) {
                    return Ok(false);
                }
                self.free_choice(cond, &test, env, types, walk)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Both sides of a test that is not settled: each cell and each fold is the choice between what they leave.
    fn free_choice(
        &mut self,
        cond: &Cond,
        test: &Typed,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let flag = self.flag(test);
        let mut left: Vec<(Env, Vec<Item>)> = Vec::with_capacity(2);
        for body in [&cond.body, &cond.else_body] {
            let mut beside = env.clone();
            let around = std::mem::take(&mut self.free().out);
            let ran = self.body(body, &mut beside, types, walk);
            let stored = std::mem::replace(&mut self.free().out, around);
            ran?;
            left.push((beside, stored));
        }
        let (other, one) = (left.pop().expect("a side"), left.pop().expect("a side"));
        let cells = |a: &Item, b: &Item| {
            let named = |item: &Item| Item {
                value: Value::whole(0),
                ..item.clone()
            };
            named(a).same(&named(b))
        };
        for item in &one.1 {
            let no = match other.1.iter().find(|held| cells(held, item)) {
                Some(held) => held.value,
                None => self.came_in_at(item),
            };
            let value = self.pick(&flag, &item.value, &no);
            self.free().out.push(Item {
                value,
                ..item.clone()
            });
        }
        for item in (other.1.iter()).filter(|item| !one.1.iter().any(|held| cells(held, item))) {
            let yes = self.came_in_at(item);
            let value = self.pick(&flag, &yes, &item.value);
            self.free().out.push(Item {
                value,
                ..item.clone()
            });
        }
        let mut folds = cond.body.escaping_states();
        folds.extend(cond.else_body.escaping_states());
        let mut folds: Vec<Name> = folds.into_iter().collect();
        folds.sort();
        for name in folds {
            if let (Ok(yes), Ok(no)) = (self.read(&one.0, &name), self.read(&other.0, &name)) {
                let chosen = match yes.value.word == no.value.word {
                    true => yes,
                    false => self.chosen(test, yes, no)?,
                };
                env.insert(name, Slot::Value(chosen));
            }
        }
        Ok(())
    }

    fn came_in_at(&self, item: &Item) -> Value {
        let seed = mix(105, &[(self.seed)(item.output), self.run]);
        self.model.load(seed, &spelled(&item.place))
    }

    fn free_places(&mut self, index: &[Expression], env: &Env) -> Result<Vec<Typed>> {
        index.iter().map(|e| self.eval(e, env, None)).collect()
    }

    fn free_load(&mut self, load: &Load, env: &mut Env, types: &Types) -> Result<()> {
        if self.stores.contains(&load.input) {
            return outside("free trips of a kernel that loads a cell it stores");
        }
        let seed = mix(105, &[(self.seed)(load.input), self.run]);
        let index = self.free_places(&load.index, env)?;
        let declared = self.buffers.get(&load.input).copied();
        for (nth, name) in load.names.iter().enumerate() {
            let stated = load.dtype.or(types.get(name).copied());
            let dtype = declared.or(stated).unwrap_or(DType::F32);
            let mut place: Vec<Value> = index.iter().map(|at| at.value).collect();
            if let Some(last) = place.last_mut() {
                *last = last.plus(&Value::whole(nth as i64));
            }
            let mut typed = Typed::of(self.model.load(seed, &spelled(&place)), Ty::Of(dtype));
            typed.drawn = dtype.is_whole();
            if let Some(stated) = stated.filter(|stated| *stated != dtype) {
                typed = self.converted(typed, stated)?;
            }
            env.insert(*name, Slot::Value(typed));
        }
        Ok(())
    }

    fn free_store(&mut self, write: &Write, env: &Env) -> Result<()> {
        if self.free().only.is_some_and(|only| only != address(write)) {
            return Ok(());
        }
        if write.atomic {
            return outside("a store that adds to its cell");
        }
        let index = self.free_places(&write.index, env)?;
        for (nth, name) in write.values.iter().enumerate() {
            let mut place: Vec<Value> = index.iter().map(|at| at.value).collect();
            if let Some(last) = place.last_mut() {
                *last = last.plus(&Value::whole(nth as i64));
            }
            let mut stored = self.read(env, name)?;
            if let Some(declared) = self.buffers.get(&write.output) {
                stored = self.converted(stored, *declared)?;
            }
            self.free().out.push(Item {
                output: write.output,
                place,
                value: stored.value,
                sides: Vec::new(),
            });
        }
        Ok(())
    }

    fn free_call(
        &mut self,
        sub: &Arc<Subroutine>,
        place: &[Typed],
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<Typed> {
        let types = self.known.types(&sub.body);
        if let Some(seed) = &sub.seed {
            let step = place.first().and_then(|step| step.value.as_whole());
            if step.is_some_and(|step| step < 0) {
                return self.free_seed(seed, &place[1..]);
            }
            let ty = types
                .get(&sub.result)
                .map_or(Ty::Float, |dtype| Ty::Of(*dtype));
            let values: Vec<Value> = place.iter().map(|at| at.value).collect();
            if self.free().open.contains(&object(sub)) {
                if self.free().open.last() != Some(&object(sub)) {
                    return outside("free trips of a recurrence within itself");
                }
                return Ok(Typed::of(
                    self.model.applied(Code::of("a step before"), &values),
                    ty,
                ));
            }
            // A short recurrence with no loop of its own is run step by step.
            let few = step.is_some_and(|step| step < WHOLE);
            if !few || !loops_in(&sub.body).is_empty() {
                let recurrence = self.recurrence(sub, seed, &types)?;
                let of: Vec<Value> = std::iter::once(recurrence).chain(values).collect();
                return Ok(Typed::of(
                    self.model.applied(Code::of("at a step"), &of),
                    ty,
                ));
            }
        }
        let walk = if sub.seed.is_none() { walk } else { Some(sub) };
        let values: Vec<Value> = place.iter().map(|at| at.value).collect();
        let mut words = spelled(&values);
        for at in place {
            if let Some(span) = self.span(at).filter(|_| at.trip != 0) {
                span.words(&self.free().spans, &mut words);
            }
        }
        let key = (object(sub), walk.map_or(0, object), words);
        if let Some(value) = self.called.get(&key) {
            return Ok(*value);
        }
        let mut env = self.sizes.clone();
        for (param, at) in sub.params().into_iter().zip(place) {
            let ty = Ty::Of(DType::I32);
            env.insert(
                param,
                Slot::Value(Typed {
                    ty,
                    held: Some(DType::I32),
                    ..*at
                }),
            );
        }
        self.body(&sub.body, &mut env, &types, walk)?;
        let value = self.read(&env, &sub.result)?;
        self.called.insert(key, value);
        Ok(value)
    }

    fn free_seed(&mut self, seed: &Seed, cell: &[Typed]) -> Result<Typed> {
        match seed {
            Seed::Value(seed) => self.free_call(seed, cell, None),
            Seed::Number(literal) => self.eval(
                &Expression::literal(literal.value, literal.dtype),
                &Env::default(),
                None,
            ),
        }
    }

    /// What the recurrence `sub` is: its step at a free step and cell, the step before a value of where it is read,
    /// and its seed.
    fn recurrence(&mut self, sub: &Arc<Subroutine>, seed: &Seed, types: &Types) -> Result<Value> {
        if let Some(held) = self.free().recurrences.get(&object(sub)) {
            return Ok(*held);
        }
        let mut env = self.sizes.clone();
        let mut cell = Vec::new();
        for (at, axis) in sub.axes.iter().enumerate() {
            let of = Value::free(1106, &[at as u64]);
            let extent = self.eval(&axis.extent.expression, &env.clone(), None)?;
            let most = self.span(&extent).map_or(UNKNOWN.1, |span| span.bounds().1);
            let param = self.on_span(of, Span::atom(of, 0, moved(most, -1)), Ty::Of(DType::I32));
            env.insert(axis.name, Slot::Value(param));
            cell.push(param);
        }
        let start = self.free_seed(seed, &cell[1..])?;
        self.free().open.push(object(sub));
        self.body(&sub.body, &mut env, types, Some(sub))?;
        self.free().open.pop();
        let step = self.read(&env, &sub.result)?;
        let out = (self.model).applied(Code::of("a recurrence"), &[step.value, start.value]);
        self.free().recurrences.insert(object(sub), out);
        Ok(out)
    }

    /// Which number the trip of `l` takes: one more than that of every loop within that reads it, by whatever way,
    /// so two loops in one term never share one. A sum moved out of a loop that it does not read keeps its number.
    fn level(&self, l: &Loop) -> u64 {
        if let Some(level) = self.known.loops.levels.borrow().get(&address(l)) {
            return *level;
        }
        let mut names = HashSet::from([l.axis.name]);
        if crate::normalize::reads_a_fold_of(&l.body, l.axis.name) {
            names.extend(folds_over(l).iter().map(|accum| accum.name));
        }
        let level = self.level_within(&l.body, names);
        (self.known.loops.levels.borrow_mut()).insert(address(l), level);
        level
    }

    fn level_within(&self, body: &Body, mut names: HashSet<Name>) -> u64 {
        spread(body, &mut names);
        let mut most = 0;
        for stmt in body.iter_stmts() {
            match &*stmt {
                Statement::Loop(l) if !short(l) => {
                    let ends = l.range.iter().flat_map(|(first, last)| [first, last]);
                    let ends = ends.chain([&l.axis.extent.expression]);
                    let ends: Vec<Name> = ends.flat_map(|end| end.free_vars()).collect();
                    let reads = free_names(&stmt).into_iter().chain(ends);
                    if reads.into_iter().any(|name| names.contains(&name)) {
                        most = most.max(1 + self.level(l));
                    }
                }
                Statement::Call(call) if call.target.0.seed.is_none() => {
                    let sub = &call.target.0;
                    let read = |arg: &Expression| arg.free_vars().iter().any(|n| names.contains(n));
                    let params: HashSet<Name> = (sub.params().into_iter().zip(call.args.iter()))
                        .filter(|(_, arg)| read(arg))
                        .map(|(param, _)| param)
                        .collect();
                    if !params.is_empty() {
                        most = most.max(self.level_within(&sub.body, params));
                    }
                }
                _ => {}
            }
        }
        most
    }

    fn free_loop(
        &mut self,
        l: &Loop,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        if l.step.is_some() {
            return outside("a loop that steps");
        }
        let facts = self.known.loops.facts(l, types)?;
        for accum in &facts.started {
            env.insert(accum.name, self.nothing_folded(accum, types)?);
        }
        let ends = match &l.range {
            Some((first, last)) => [self.eval(first, env, None)?, self.eval(last, env, None)?],
            None => [
                Typed::whole(0),
                self.eval(&l.axis.extent.expression, env, None)?,
            ],
        };
        // An end that is a loaded value is a number nothing is known of.
        let ends = ends.map(|end| match self.span(&end) {
            Some(_) => end,
            None => self.on_span(
                end.value,
                Span::atom(end.value, UNKNOWN.0, UNKNOWN.1),
                Ty::Of(DType::I32),
            ),
        });
        let folds = !facts.folds.is_empty();
        if facts.writes.is_empty() {
            return match folds {
                true => self.fold_once(l, ends, env, types, walk),
                false => Ok(()),
            };
        }
        let only = self.free().only;
        for write in (facts.writes.iter()).filter(|write| only.is_none_or(|only| only == **write)) {
            self.free().only = Some(*write);
            self.store_loop(l, *write, ends, env, types, walk)?;
        }
        if folds {
            self.free().only = Some(0);
            self.fold_loop(l, ends, env, types, walk)?;
        }
        self.free().only = only;
        Ok(())
    }

    /// The body of `l` with its trip at `trip`, beside what is around it, and what is then stored. `states` is what
    /// its folds start from: nothing folded where it is not said.
    #[allow(clippy::too_many_arguments)]
    fn once(
        &mut self,
        l: &Loop,
        folds: &[Accum],
        states: Option<&[Typed]>,
        trip: Typed,
        env: &Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<(Vec<Slot>, Vec<Item>)> {
        let mut beside = env.clone();
        for (at, accum) in folds.iter().enumerate() {
            let slot = match states {
                Some(states) => Slot::Value(states[at]),
                None => self.nothing_folded(accum, types)?,
            };
            beside.insert(accum.name, slot);
        }
        beside.insert(l.axis.name, Slot::Value(trip));
        let around = std::mem::take(&mut self.free().out);
        let ran = self.body(&l.body, &mut beside, types, walk);
        let stored = std::mem::replace(&mut self.free().out, around);
        ran?;
        let left = (folds.iter())
            .map(|accum| match beside.get(&accum.name) {
                Some(slot) => Ok(slot.clone()),
                None => outside(format!("a fold with no value: {}", accum.name)),
            })
            .collect::<Result<Vec<Slot>>>()?;
        Ok((left, stored))
    }

    /// The trip of a loop at `depth`: the number `value`, known by `span`, on the stretch `on` where the ends are
    /// numbers.
    fn trip(
        &mut self,
        value: Value,
        mut span: Span,
        depth: usize,
        on: Option<(i64, i64)>,
    ) -> Typed {
        span.line = on.map(|(from, upto)| Line {
            loop_: depth,
            from,
            upto,
            at: 0,
            by: 1,
        });
        self.on_span(value, span, Ty::Of(DType::I32))
    }

    /// `work` on each stretch of the range that no test cuts, stretches side by side where it gives the same put
    /// together.
    #[allow(clippy::type_complexity)]
    fn cut_up<R>(
        &mut self,
        (first, last): (i64, i64),
        work: &mut dyn FnMut(&mut Self, (i64, i64)) -> Result<R>,
        same: &dyn Fn(&R, &R) -> bool,
    ) -> Result<Parts<R>> {
        let mut out: Parts<R> = Vec::new();
        let mut open = vec![(first, last)];
        let mut cuts = 0;
        while let Some((from, upto)) = open.pop() {
            let free = self.free();
            let depth = free.depth;
            let held = (free.only, free.given.len(), free.open.len());
            free.depth += 1;
            let found = work(self, (from, upto));
            let free = self.free();
            free.depth = depth;
            match found {
                Ok(found) => match out.last_mut() {
                    Some(behind) if same(&behind.3, &found) => behind.1 = upto,
                    _ => out.push((from, upto, (from, upto), found)),
                },
                Err(why) => {
                    let Some((_, at)) = free.cut.take_if(|(loop_, _)| *loop_ == depth) else {
                        return Err(why);
                    };
                    free.only = held.0;
                    free.given.truncate(held.1);
                    free.open.truncate(held.2);
                    cuts += 1;
                    if cuts >= STRETCHES {
                        return outside(
                            "free trips of a loop its tests cut into too many stretches",
                        );
                    }
                    open.extend([(at, upto), (from, at)]);
                }
            }
        }
        Ok(out)
    }

    fn states(&self, folds: &[Accum], level: u64, types: &Types) -> Vec<Typed> {
        (folds.iter().enumerate())
            .map(|(at, accum)| {
                let ty = types
                    .get(&accum.name)
                    .map_or(Ty::Float, |dtype| Ty::Of(*dtype));
                Typed::of(Value::free(1104, &[level, at as u64]), ty)
            })
            .collect()
    }

    /// [`Run::fold_loop`], run once for each set of values the names of the loop hold. A kernel written out holds one
    /// sum at every place that reads it, each under names of its own, and a loop around one runs it again though it
    /// reads no trip of that loop.
    fn fold_once(
        &mut self,
        l: &Loop,
        ends: [Typed; 2],
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let facts = self.known.loops.facts(l, types)?;
        let mut key = vec![facts.shape as i64, walk.map_or(0, object) as i64];
        key.push(self.free().open.len() as i64);
        key.extend(self.free().open.iter().map(|open| *open as i64));
        for (at, name) in facts.names.iter().enumerate() {
            if let Some(slot) = env.get(name) {
                let start = key.len();
                key.extend([at as i64, 0]);
                self.held(slot, &mut key);
                key[start + 1] = (key.len() - start) as i64;
            }
        }
        if let Some(left) = self.free().folded.get(&key) {
            env.extend(
                left.iter()
                    .map(|(at, slot)| (facts.names[*at], slot.clone())),
            );
            return Ok(());
        }
        self.fold_loop(l, ends, env, types, walk)?;
        let left = (facts.left.iter())
            .filter_map(|at| Some((*at, env.get(&facts.names[*at])?.clone())))
            .collect();
        self.free().folded.insert(key, left);
        Ok(())
    }

    /// The words of all that `slot` holds.
    fn held(&self, slot: &Slot, out: &mut Vec<i64>) {
        let value = |value: &Value, out: &mut Vec<i64>| {
            out.extend(value.word.map(|word| word as i64));
            if value.is_literal() {
                out.push(value.number.to_bits() as i64);
            }
        };
        let of = |ty: &Ty| match ty {
            Ty::Whole => 0,
            Ty::Float => 1,
            Ty::Of(dtype) => 2 + *dtype as i64,
        };
        match slot {
            Slot::Value(typed) => {
                out.extend([0, of(&typed.ty), typed.drawn.into()]);
                out.push(typed.held.map_or(-1, |held| held as i64));
                value(&typed.value, out);
                out.push(typed.collected.map_or(0, |(kind, _)| 1 + kind as i64));
                if let Some((_, exact)) = &typed.collected {
                    value(exact, out);
                }
                out.push(i64::from(typed.trip != 0));
                if typed.trip != 0 {
                    let free = self.free.as_ref().expect("a run with every trip free");
                    free.spans[typed.trip as usize - 1].words(&free.spans, out);
                }
            }
            Slot::Maximum(operands, ty, _) | Slot::Minimum(operands, ty, _) => {
                let least = matches!(slot, Slot::Minimum(..));
                out.extend([1 + i64::from(least), of(ty)]);
                operands.words(out);
            }
        }
    }

    fn fold_loop(
        &mut self,
        l: &Loop,
        ends: [Typed; 2],
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let facts = self.known.loops.facts(l, types)?;
        let (folds, carried) = (&facts.folds, facts.carried);
        let level = self.level(l);
        let number = Value::free(1100, &[level]);
        let states = carried.then(|| self.states(folds, level, types));
        let states = states.as_deref();
        let depth = self.free().depth;
        let fixed = ends[0].value.as_whole().zip(ends[1].value.as_whole());
        let Some((first, last)) = fixed else {
            // The ends move: nothing cuts the range.
            let spans = ends.map(|end| self.known(&end));
            let least = spans[1].plus(&spans[0].scaled(-1)).bounds();
            if least.1 <= 0 {
                return Ok(());
            }
            let count = ends[1].value.minus(&ends[0].value);
            // The trip counted from the first one, or from the last back.
            let one = Span::number(1);
            let last = spans[1].plus(&one.scaled(-1));
            let counted = Span::atom(number, 0, moved(least.1, -1));
            let most = last.plus(&spans[0].scaled(-1));
            let counted = self.between(counted, Span::number(0), most);
            let from_first = spans[0].plus(&counted);
            let from_last = last.plus(&counted.scaled(-1));
            let at = |run: &mut Self, value: Value, span: Span| {
                run.free().depth += 1;
                let trip = run.trip(value, span, depth, None);
                let out = run.once(l, folds, states, trip, env, types, walk);
                run.free().depth = depth;
                Ok::<_, Error>(out?.0)
            };
            let ahead = at(self, ends[0].value.plus(&number), from_first)?;
            if carried {
                return self.carry(folds, (&count, level), &ahead, env, types);
            }
            let behind = at(
                self,
                ends[1].value.minus(&Value::whole(1)).minus(&number),
                from_last,
            )?;
            let third = match some_same(&ahead, &behind) {
                true => {
                    let far = (spans[0].bounds().0, moved(spans[1].bounds().1, -1));
                    let other = Value::free(1105, &[level]);
                    let span = Span::atom(other, far.0, far.1);
                    let span = self.between(span, spans[0].clone(), last);
                    Some(at(self, other, span)?)
                }
                false => None,
            };
            return self.fold_ends(
                folds,
                (&count, least.0, level),
                [ahead, behind],
                third,
                env,
                types,
            );
        };
        let whole = WHOLE;
        if last - first <= whole {
            return self.each_trip(l, (first, last), env, types, walk);
        }
        // Each stretch at one number for its trip, so that two that give the same are one.
        let around = env.clone();
        let parts = self.cut_up(
            (first, last),
            &mut |run, on| {
                let span = Span::atom(number, on.0, on.1 - 1);
                let trip = run.trip(number, span, depth, Some(on));
                Ok(run.once(l, folds, states, trip, &around, types, walk)?.0)
            },
            &|one, two| one.iter().zip(two).all(|(one, two)| same_slots(one, two)),
        )?;
        for (from, upto, on, _) in parts {
            if upto - from <= whole {
                self.each_trip(l, (from, upto), env, types, walk)?;
                continue;
            }
            let around = env.clone();
            let at = |run: &mut Self, value: Value, span: Span| {
                run.free().depth += 1;
                let trip = run.trip(value, span, depth, Some(on));
                let out = run.once(l, folds, states, trip, &around, types, walk);
                run.free().depth = depth;
                Ok::<_, Error>(out?.0)
            };
            let count = Value::whole(upto - from);
            let ahead = Span::atom(number, on.0 - from, on.1 - 1 - from).plus(&Span::number(from));
            let ahead = at(self, Value::whole(from).plus(&number), ahead)?;
            if carried {
                self.carry(folds, (&count, level), &ahead, env, types)?;
                continue;
            }
            let behind = Span::atom(number, upto - on.1, upto - 1 - on.0).scaled(-1);
            let behind = behind.plus(&Span::number(upto - 1));
            let behind = at(self, Value::whole(upto - 1).minus(&number), behind)?;
            let third = match some_same(&ahead, &behind) {
                true => {
                    let other = Value::free(1105, &[level]);
                    Some(at(self, other, Span::atom(other, on.0, on.1 - 1))?)
                }
                false => None,
            };
            let count = (&count, upto - from, level);
            self.fold_ends(folds, count, [ahead, behind], third, env, types)?;
        }
        Ok(())
    }

    /// Every trip of `first..last`, one behind the other.
    fn each_trip(
        &mut self,
        l: &Loop,
        (first, last): (i64, i64),
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let facts = self.known.loops.facts(l, types)?;
        let scope = Scope::over(&facts.own, env);
        let around = env.get(&l.axis.name).cloned();
        for at in first..last {
            scope.closed(env);
            let trip = Typed::of(Value::whole(at), Ty::Of(DType::I32));
            env.insert(l.axis.name, Slot::Value(trip));
            self.body(&l.body, env, types, walk)?;
        }
        scope.closed(env);
        match around {
            Some(slot) => env.insert(l.axis.name, slot),
            None => env.remove(&l.axis.name),
        };
        Ok(())
    }

    /// What a fold that its own loop reads holds behind `count` trips: a value of the count, of what it starts from
    /// and of what one trip makes of a state that is not said.
    fn carry(
        &mut self,
        folds: &[Accum],
        (count, level): (&Value, u64),
        step: &[Slot],
        env: &mut Env,
        types: &Types,
    ) -> Result<()> {
        // The number the loop took says whose trips these are.
        let mut of = vec![*count, Value::whole(level as i64)];
        for (accum, step) in folds.iter().zip(step) {
            of.push(self.read(env, &accum.name)?.value);
            of.push(self.value_of(step).value);
        }
        for (at, accum) in folds.iter().enumerate() {
            of.push(Value::whole(at as i64));
            let value = self.model.applied(Code::of("carried"), &of);
            of.pop();
            let ty = types
                .get(&accum.name)
                .map_or(Ty::Float, |dtype| Ty::Of(*dtype));
            env.insert(accum.name, Slot::Value(Typed::of(value, ty)));
        }
        Ok(())
    }

    /// Folds into the totals of `env` what each of `folds` gives over `count` trips, of which there are `least` at
    /// least: from its term at a trip counted from each end, and at a third number where those two are one value.
    fn fold_ends(
        &mut self,
        folds: &[Accum],
        (count, least, level): (&Value, i64, u64),
        ends: [Vec<Slot>; 2],
        third: Option<Vec<Slot>>,
        env: &mut Env,
        types: &Types,
    ) -> Result<()> {
        use Operation as O;
        for (at, accum) in folds.iter().enumerate() {
            let slots = [&ends[0][at], &ends[1][at]];
            let known = accum.op.known();
            let term = match known {
                Some(O::Maximum | O::Minimum) => {
                    let least_of = known == Some(O::Minimum);
                    let mut sides = Vec::with_capacity(2);
                    let mut ty = Ty::Float;
                    for slot in slots {
                        let operands = match slot {
                            Slot::Maximum(held, of, _) if !least_of => {
                                ty = *of;
                                held.clone()
                            }
                            Slot::Minimum(held, of, _) if least_of => {
                                ty = *of;
                                held.clone()
                            }
                            _ => {
                                let held = self.value_of(slot);
                                ty = held.ty;
                                let mut operands = Operands::default();
                                let value = match least_of {
                                    true => held.value.negated(),
                                    false => held.value,
                                };
                                self.model.joined(&mut operands, &value);
                                operands
                            }
                        };
                        sides.push(operands);
                    }
                    let still = match &third {
                        Some(third) => match &third[at] {
                            Slot::Maximum(held, ..) | Slot::Minimum(held, ..) => Some(held),
                            Slot::Value(_) => None,
                        },
                        None => None,
                    };
                    let operands = self
                        .model
                        .over_trips(&sides, still, (count, level), least >= 1);
                    let value = self.model.packed(&operands);
                    Typed::of(if least_of { value.negated() } else { value }, ty)
                }
                _ => {
                    let [ahead, behind] = slots.map(|slot| self.value_of(slot));
                    let kind = match known {
                        Some(O::Add | O::Sum) => Some(Collection::Sum),
                        Some(O::Multiply | O::Prod) => Some(Collection::Product),
                        _ => None,
                    };
                    let part = |typed: &Typed| match kind {
                        Some(kind) => typed.part(typed.ty, kind),
                        None => typed.value,
                    };
                    let (one, two) = (part(&ahead), part(&behind));
                    // A term that no trip moves.
                    let still = one.word == two.word
                        && third.as_ref().is_some_and(|third| {
                            let third = self.value_of(&third[at]);
                            part(&third).word == one.word
                        });
                    // Which number the loop took says nothing of a term that no trip moves.
                    let number = Value::whole(if still { -1 } else { level as i64 });
                    let over = Code::of("over trips");
                    let value = match kind {
                        Some(Collection::Sum) if still && least >= 0 => {
                            self.model.times(count, &one)
                        }
                        Some(Collection::Sum) => one.plus(&two).summed(count, least >= 0),
                        Some(Collection::Product) => {
                            let one = self.model.applied(over, &[one, *count, number]);
                            let two = self.model.applied(over, &[two, *count, number]);
                            self.model.times(&one, &two)
                        }
                        None => {
                            let one = self.model.applied(over, &[one, *count, number]);
                            one.plus(&self.model.applied(over, &[two, *count, number]))
                        }
                    };
                    match (kind, ahead.ty) {
                        (Some(kind), Ty::Of(dtype)) if self.rounds(dtype) => {
                            self.rounded(value, dtype, Some((kind, value)))
                        }
                        (_, ty) => Typed::of(value, ty),
                    }
                }
            };
            self.folded(accum, term, env, types)?;
        }
        Ok(())
    }

    /// The loops from `l` down to the store `write`.
    fn path(l: &Loop, write: usize) -> Vec<&Loop> {
        fn down<'b>(body: &'b Body, write: usize, path: &mut Vec<&'b Loop>) -> bool {
            for stmt in body.stmts() {
                let found = match &**stmt {
                    Statement::Write(held) => address(held) == write,
                    Statement::Loop(l) => {
                        path.push(l);
                        let found = down(&l.body, write, path);
                        if !found {
                            path.pop();
                        }
                        found
                    }
                    Statement::Cond(cond) => {
                        down(&cond.body, write, path) || down(&cond.else_body, write, path)
                    }
                    _ => false,
                };
                if found {
                    return true;
                }
            }
            false
        }
        let mut path = vec![l];
        down(&l.body, write, &mut path);
        path
    }

    /// The number of the loop `l` around the store at `index`, and of the loops within it that move the same
    /// coordinate: the coordinate is a number of its own, and each loop is what is left of it, or one digit of that.
    fn give(
        &mut self,
        l: &Loop,
        path: &[&Loop],
        index: &[Expression],
        env: &Env,
    ) -> Result<Vec<Given>> {
        let looped = |name: Name| path.iter().any(|l| l.axis.name == name);
        for (coordinate, at) in index.iter().enumerate() {
            let Some((rest, by)) = crate::expr::affine_form(at, &looped) else {
                continue;
            };
            let step = by.get(&l.axis.name).copied().unwrap_or(0);
            if step == 0 || rest.free_vars().iter().any(|name| looped(*name)) {
                continue;
            }
            let Ok(rest) = self.eval(&rest, env, None) else {
                continue;
            };
            let number = Value::free(1101, &[coordinate as u64]);
            let mut left = number.minus(&rest.value);
            let mut own: Vec<(&Loop, i64)> = (path.iter())
                .filter_map(|l| by.get(&l.axis.name).map(|by| (*l, *by)))
                .filter(|(_, by)| *by != 0)
                .collect();
            if own.len() == 1 {
                return Ok(vec![Given {
                    loop_: address(l),
                    number: left.part(step),
                    coordinate,
                    step,
                    from: (step.abs() == 1).then_some((number, rest)),
                }]);
            }
            own.sort_by_key(|(_, by)| by.abs());
            // A coordinate of a few cells is run cell by cell, however many loops give it.
            let mut cells = Some(1i64);
            for (l, _) in &own {
                let count = match &l.range {
                    None => self
                        .eval(&l.axis.extent.expression, env, None)?
                        .value
                        .as_whole(),
                    Some(_) => None,
                };
                cells = cells
                    .zip(count)
                    .map(|(cells, count)| cells.saturating_mul(count));
            }
            if cells.is_some_and(|cells| cells <= WHOLE) {
                return Ok(Vec::new());
            }
            let finest = own[0].1;
            left = left.part(finest);
            let mut out = Vec::new();
            let mut block = finest;
            for (place, (l, step)) in own.iter().enumerate() {
                let ends = match &l.range {
                    None => (
                        0,
                        self.eval(&l.axis.extent.expression, env, None)?
                            .value
                            .as_whole(),
                    ),
                    Some(_) => (1, None),
                };
                let last = place + 1 == own.len();
                if *step != block || (ends.0 != 0) || (ends.1.is_none() && !last) {
                    return outside(
                        "free trips of a store at a coordinate of loops that are no digits",
                    );
                }
                let given = match last {
                    true => left,
                    false => {
                        let count = ends.1.expect("a count");
                        block *= count;
                        let digit = low_digit(&left, count);
                        left = left.minus(&digit).part(count);
                        digit
                    }
                };
                out.push(Given {
                    loop_: address(*l),
                    number: given,
                    coordinate,
                    step: *step,
                    from: None,
                });
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }

    #[allow(clippy::too_many_arguments)]
    fn store_loop(
        &mut self,
        l: &Loop,
        write: usize,
        ends: [Typed; 2],
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let facts = self.known.loops.facts(l, types)?;
        let folds = &facts.folds;
        let fixed = ends[0].value.as_whole().zip(ends[1].value.as_whole());
        let whole = WHOLE;
        let given = self.free().given.len();
        let mut own = (self.free().given.iter().rev())
            .find(|held| held.loop_ == address(l))
            .copied();
        let mut digits = own.is_some();
        let mut moves = own.is_some();
        if own.is_none() {
            let path = Self::path(l, write);
            let mut index = None;
            for stmt in l.body.iter_stmts() {
                if let Statement::Write(held) = &*stmt
                    && address(held) == write
                {
                    index = Some(held.index.clone());
                }
            }
            let index = index.expect("the store");
            let found = self.give(l, &path, &index, env)?;
            digits = found.len() > 1;
            own = found.iter().find(|held| held.loop_ == address(l)).copied();
            self.free().given.extend(found);
            let mut names = HashSet::from([l.axis.name]);
            spread(&l.body, &mut names);
            moves |= index
                .iter()
                .any(|at| at.free_vars().iter().any(|name| names.contains(name)));
        }
        if !moves {
            return outside("a cell stored twice");
        }
        let short = fixed.is_some_and(|(first, last)| last - first <= whole);
        if short && !digits {
            let (first, last) = fixed.expect("numbers");
            let mut beside = env.clone();
            let stored = self.free().out.len();
            self.each_trip(l, (first, last), &mut beside, types, walk)?;
            // Trips at a loaded place may store one cell, and then the order of them counts: such a loop is one.
            let out = &mut self.free().out;
            let meet = own.is_none()
                && (stored..out.len())
                    .any(|at| !out[stored..at].iter().all(|item| out[at].apart(item)));
            if !meet {
                self.free().given.truncate(given);
                return Ok(());
            }
            out.truncate(stored);
        }
        let level = self.level(l);
        let depth = self.free().depth;
        let spans = ends.map(|end| self.known(&end));
        let far = (spans[0].bounds().0, moved(spans[1].bounds().1, -1));
        if far.1 < far.0 {
            self.free().given.truncate(given);
            return Ok(());
        }
        let free = Value::free(1100, &[level]);
        let number = own.map_or(ends[0].value.plus(&free), |own| own.number);
        // What a trip starts from, where the loop reads what it folds: a value of the trip, of what the fold starts
        // from and of what one trip makes of it.
        let mut states: Option<Vec<Typed>> = None;
        if facts.carried {
            let unsaid = self.states(folds, level, types);
            let only = self.free().only.replace(0);
            self.free().depth += 1;
            let value = ends[0].value.plus(&free);
            let trip = self.trip(value, Span::atom(value, far.0, far.1), depth, fixed);
            let step = self.once(l, folds, Some(&unsaid), trip, env, types, walk);
            let free = self.free();
            (free.depth, free.only) = (depth, only);
            if free.cut.take_if(|(loop_, _)| *loop_ == depth).is_some() {
                return outside(
                    "free trips of a loop that stores what it carries, with a test of its trip",
                );
            }
            let mut of = vec![number.minus(&ends[0].value)];
            for (accum, step) in folds.iter().zip(&step?.0) {
                of.push(self.read(env, &accum.name)?.value);
                of.push(self.value_of(step).value);
            }
            let before = (unsaid.iter().enumerate()).map(|(at, state)| {
                of.push(Value::whole(at as i64));
                let value = self.model.applied(Code::of("carried so far"), &of);
                of.pop();
                Typed::of(value, state.ty)
            });
            states = Some(before.collect());
        }
        let states = states.as_deref();
        let around = env.clone();
        let at = |run: &mut Self, value: Value, on: Option<(i64, i64)>| {
            let (low, high) = on.map_or(far, |(from, upto)| (from, upto - 1));
            let mut span = Span::atom(value, low, high);
            let last = spans[1].plus(&Span::number(-1));
            if on.is_none() {
                span = run.between(span, spans[0].clone(), last.clone());
            }
            if let Some((step, (coordinate, rest))) =
                own.and_then(|own| Some((own.step, own.from?)))
                && let Some(rest) = run.span(&rest)
            {
                let moved = Span::atom(Value::whole(0), low, high)
                    .scaled(step)
                    .plus(&rest);
                let ends = moved.bounds();
                span = Span::atom(coordinate, ends.0, ends.1);
                if on.is_none() {
                    let [one, other] = [&spans[0], &last].map(|end| end.scaled(step).plus(&rest));
                    let (first, last) = if step > 0 { (one, other) } else { (other, one) };
                    span = run.between(span, first, last);
                }
                span = span.plus(&rest.scaled(-1)).scaled(step);
            }
            let trip = run.trip(value, span, depth, on);
            Ok::<_, Error>(run.once(l, folds, states, trip, &around, types, walk)?.1)
        };
        let same = |one: &Vec<Item>, two: &Vec<Item>| {
            one.len() == two.len() && one.iter().zip(two).all(|(one, two)| one.same(two))
        };
        let mut found: Vec<(Value, Value, Value, Vec<Item>)> = Vec::new();
        match fixed {
            Some(range) => {
                // A loop that moves the cell through no sum is told from its first trip, as a fold is.
                let probe = if own.is_some() { number } else { free };
                let parts = self.cut_up(range, &mut |run, on| at(run, probe, Some(on)), &same)?;
                for (from, upto, on, items) in parts {
                    let (first, count) = (Value::whole(from), Value::whole(upto - from));
                    let (number, items) = match own {
                        Some(_) => (number, items),
                        None => {
                            self.free().depth += 1;
                            let number = first.plus(&free);
                            let items = at(self, number, Some(on));
                            self.free().depth = depth;
                            (number, items?)
                        }
                    };
                    found.push((number, first, count, items));
                }
            }
            None => {
                self.free().depth += 1;
                let items = at(self, number, None);
                self.free().depth = depth;
                let count = ends[1].value.minus(&ends[0].value);
                found.push((number, ends[0].value, count, items?));
            }
        }
        for (number, first, count, items) in found {
            for mut item in items {
                item.sides.push(Side {
                    coordinate: own.map_or(0, |own| own.coordinate),
                    step: own.map_or(0, |own| own.step),
                    number,
                    first,
                    count,
                });
                self.free().out.push(item);
            }
        }
        self.free().given.truncate(given);
        Ok(())
    }

    /// Whether what the run stored is told: no two of its statements store one cell.
    pub(super) fn free_told(&mut self) -> Result<()> {
        let out = &self.free().out;
        let mut by_buffer: WordMap<Name, Vec<&Item>> = WordMap::default();
        for item in out {
            by_buffer.entry(item.output).or_default().push(item);
        }
        for items in by_buffer.values() {
            for (at, item) in items.iter().enumerate() {
                if !items[..at].iter().all(|other| item.apart(other)) {
                    return outside("free trips of two stores that may meet in one cell");
                }
            }
        }
        Ok(())
    }
}

/// The low digit of `value` to the base `by`: a number of its own.
fn low_digit(value: &Value, by: i64) -> Value {
    let [a, b, c, d] = value.word;
    Value::free(1103, &[a, b, c, d, by as u64])
}

fn same_slots(one: &Slot, two: &Slot) -> bool {
    match (one, two) {
        (Slot::Value(one), Slot::Value(two)) => {
            let exact = |typed: &Typed| typed.collected.map(|(_, exact)| exact.word);
            one.value.word == two.value.word && exact(one) == exact(two)
        }
        (Slot::Maximum(one, ..), Slot::Maximum(two, ..))
        | (Slot::Minimum(one, ..), Slot::Minimum(two, ..)) => one == two,
        _ => false,
    }
}

/// Whether some fold holds at both ends of its trips what may be read by no trip.
fn some_same(one: &[Slot], two: &[Slot]) -> bool {
    one.iter().zip(two).any(|(one, two)| match (one, two) {
        (Slot::Maximum(one, ..), Slot::Maximum(two, ..))
        | (Slot::Minimum(one, ..), Slot::Minimum(two, ..)) => one.meets(two),
        _ => same_slots(one, two),
    })
}

#[cfg(test)]
mod tests {
    use crate::fingerprint::{Buffers, Cells, Kernel, in_digits, key_of};
    use crate::text::parse_body;

    /// The key of `text` with every trip free, its loops in digits.
    fn free(text: &str) -> String {
        let body = in_digits(&parse_body(text).unwrap()).unwrap();
        let found = key_of(Kernel::of(&body, &Buffers::new(), 1_000_000, Cells::Free));
        found.unwrap().text()
    }

    /// A nest and the one loop that stores at its digits are one kernel, and so are a sum over one loop and the sums
    /// over its digits.
    #[test]
    fn a_loop_read_in_digits_is_the_nest_of_them() {
        let nest = "for i in 0..20:\n  for j in 0..30:\n    x = load X[j, i]\n    O[i, j] = x\n";
        let loop_ = "for a in 0..600:\n  x = load X[a % 30, a / 30]\n  O[a / 30, a % 30] = x\n";
        let other = "for a in 0..600:\n  x = load X[a % 30, a / 30]\n  O[a % 30, a / 30] = x\n";
        assert_eq!(free(nest), free(loop_));
        assert_ne!(free(nest), free(other));
        // Turned, or counted from another number, it is that nest still.
        let turned = "for a in 0..600:\n  x = load X[(599 - a) % 30, (599 - a) / 30]\n  O[(599 - a) / 30, (599 - a) % 30] = x\n";
        let moved = "for a in 2..602:\n  x = load X[(a - 2) % 30, (a - 2) / 30]\n  O[(a - 2) / 30, (a - 2) % 30] = x\n";
        assert_eq!(free(nest), free(turned));
        assert_eq!(free(nest), free(moved));
        let sum = "for a in 0..600:\n  x = load X[a / 30]\n  y = load Y[a]\n  v = x * y\n  s <- add(s, v) over a\nO[0] = s\n";
        let sums = "for i in 0..20:\n  for j in 0..30:\n    x = load X[i]\n    y = load Y[30 * i + j]\n    v = x * y\n    t <- add(t, v) over j\n  s <- add(s, t) over i\nO[0] = s\n";
        assert_eq!(free(sum), free(sums));
    }

    /// An inner loop that ends at a trip cut in digits ends at their sum.
    #[test]
    fn a_loop_that_ends_at_a_trip_in_digits_ends_at_their_sum() {
        let triangle = |test: &str| {
            format!(
                "for a in 0..10:\n  for b in 0..a + 1:\n    x = load X[b]\n    s <- add(s, x) over b\n  v = a % 2 {test} 1 ? s : 0.0\n  t <- add(t, v) over a\nO[0] = t\n"
            )
        };
        assert_ne!(free(&triangle("<")), free(&triangle(">=")));
        let nest = "for i in 0..5:\n  for j in 0..2:\n    for b in 0..2 * i + j + 1:\n      x = load X[b]\n      s <- add(s, x) over b\n    v = j < 1 ? s : 0.0\n    u <- add(u, v) over j\n  t <- add(t, u) over i\nO[0] = t\n";
        assert_eq!(free(&triangle("<")), free(nest));
    }

    /// A value from outside a loop that its body reads keeps the number of the loop it moves with: the outer sum of
    /// `x[a] * y[b]` is not that of `x[a] * y[a]` and `x[a] * y[11 - a]`.
    #[test]
    fn two_loops_in_one_term_take_two_numbers() {
        let product = "for a in 0..12:\n  x = load X[a]\n  for b in 0..12:\n    y = load Y[b]\n    v = x * y\n    s <- add(s, v) over b\n  t <- add(t, s) over a\nO[0] = t\n";
        let ends = "for a in 0..12:\n  x = load X[a]\n  y = load Y[a]\n  z = load Y[11 - a]\n  p = x * y\n  q = x * z\n  w = 0.5 * p + 0.5 * q\n  for b in 0..12:\n    s <- add(s, w) over b\n  t <- add(t, s) over a\nO[0] = t\n";
        assert_ne!(free(product), free(ends));
    }

    /// A fold says which number its loop took. Where a step drops the state, nothing else does.
    #[test]
    fn a_fold_says_which_number_its_loop_took() {
        let last = |read: &str| {
            format!(
                "for a in 0..12:\n  for b in 0..12:\n    for c in 0..12:\n      x = load X[{read}]\n      s <- add(s, x) over c\n    z = t - t\n    t <- add(z, s) over b\n  u = exp(t)\n  y = r - r\n  r <- add(y, u) over a\nO[0] = r\n"
            )
        };
        assert_ne!(free(&last("a, c")), free(&last("b, c")));
    }

    /// The count of trips is in the value of a fold, however many there are.
    #[test]
    fn a_long_sum_is_no_product() {
        let sum = "for a in 0..3000000:\n  x = load X[a]\n  s <- add(s, x) over a\nO[0] = s\n";
        assert_ne!(free(sum), free(&sum.replace("add(", "multiply(")));
        assert_ne!(free(sum), free(&sum.replace("3000000", "3000001")));
    }

    /// A loop that only folds is run once for what its names hold, whatever its names are: a kernel written out with
    /// one sum in every trip of a nest and at two places is told within a few statements. Another buffer, another
    /// trip and another start are another sum.
    #[test]
    fn a_sum_met_again_is_run_once_and_told_by_what_it_reads() {
        let two = |buffer: &str, at: &str| {
            let sum = |to: &str, buffer: &str, at: &str| {
                format!(
                    "    for {to}_k in 0..100:\n      {to}_x = load {buffer}[{at}, {to}_k]\n      {to} <- add({to}, {to}_x) over {to}_k\n"
                )
            };
            format!(
                "for i in 0..50:\n  for j in 0..60:\n{}{}    v = s / t\n    O[i, j] = v\n",
                sum("s", "X", "i"),
                sum("t", buffer, at)
            )
        };
        let found = |text: &str, limit: u64| {
            let body = parse_body(text).unwrap();
            key_of(Kernel::of(&body, &Buffers::new(), limit, Cells::Free)).unwrap()
        };
        let key = |text: &str| found(text, 1_000).key;
        let same = two("X", "i");
        assert_eq!(found(&same, 100).key, key(&same));
        assert_ne!(key(&same), key(&two("X", "j")));
        assert_ne!(key(&same), key(&two("Y", "i")));
        let going_on = same.replace("for t_k in 0..100:", "for t_k in 0..100 seed=false:");
        let started = going_on.replace("    for t_k", "    t = load T[i]\n    for t_k");
        assert_ne!(key(&going_on), key(&started));
    }
}
