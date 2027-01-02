//! A kernel run with every trip kept free.
//!
//! One symbol stands in place of each trip, and the body of a loop runs once at it. A test, a minimum or a quotient that
//! the ranges do not settle is a value of its operands. A loop of a few trips is run whole.
//!
//! - **Which symbol a trip is.** A loop takes the next number behind those of the loops open around it, so no two trips
//!   that one value may read are one. A fold gives the trip its last number ([`fold`]).
//! - **Stores.** A loop around a store takes the number of the coordinate it moves, and the cells are told by a box
//!   beside the value ([`Item`]).
//! - **One trip.** A loop of one trip is its body at that trip.
//! - **Refused.** A load of a buffer the kernel stores, and two stores that may meet in one cell.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::{
    Collection, Env, Rounding, Run, Scope, Slot, Ty, Typed, Types, ended, folds_over, object,
    on_a_loaded_value, outside,
};
use crate::body::{Body, Seed, Subroutine, exposed_defines, free_names};
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, Interval, Num, SimplifyCtx};
use crate::fingerprint::fold;
use crate::fingerprint::model::{Code, FAR, Operands, Value, Word, started};
use crate::fingerprint::order::Stored;
use crate::fingerprint::symbol::{self, Free as Symbol};
use crate::hash::WordMap;
use crate::statement::*;
use crate::{Error, Name, Result};

/// The ends of a number nothing is known of. An end that is one of the two stays it whatever is added to it and
/// however often it is taken ([`moved`], [`times`], [`parted`]), so no test is settled by it.
const UNKNOWN: (i64, i64) = (i64::MIN, i64::MAX);

/// A number past every index: a type that holds it holds a number whose ends are not known, and no two divisors are
/// made one past it.
const DISTANT: i64 = 1 << 44;

/// The most trips a loop takes whole.
pub(in crate::fingerprint) const WHOLE: i64 = 8;

/// One symbol in a sum: how often, the symbol, and the least and the most it is.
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

/// What is known of a whole number made of trips: a sum of symbols.
#[derive(Clone, Debug, Default)]
pub(super) struct Span {
    literal: i64,
    terms: Vec<Term>,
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
        if let Some(known) = self.known {
            return known;
        }
        if is_unknown(self.literal) {
            return UNKNOWN;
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
        out.literal = times(out.literal, by);
        (out.terms.iter_mut()).for_each(|term| term.by = times(term.by, by));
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
                Some(held) => held.by = moved(held.by, term.by),
                None => terms.push(*term),
            }
        }
        terms.retain(|term| term.by != 0);
        let out = Span {
            literal: moved(self.literal, other.literal),
            terms,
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

    /// Whether a number of it is past those a key tells apart ([`FAR`]).
    fn past(&self) -> bool {
        let mut held = (self.terms.iter().map(|term| term.by)).chain([self.literal]);
        held.any(|number| number.unsigned_abs() >= FAR as u64)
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

/// What one statement stores: its buffer, the coordinates and the value at the symbols of its trips, and the box of the cells.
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
    /// Whether it stores the cells of `other`, by the same loops.
    fn same_cells(&self, other: &Item) -> bool {
        let same = |a: &Value, b: &Value| a.word == b.word;
        self.output == other.output
            && self.place.len() == other.place.len()
            && self.sides.len() == other.sides.len()
            && (self.place.iter().zip(&other.place)).all(|(a, b)| same(a, b))
            && (self.sides.iter().zip(&other.sides)).all(|(a, b)| {
                (a.coordinate, a.step) == (b.coordinate, b.step)
                    && same(&a.number, &b.number)
                    && same(&a.first, &b.first)
                    && same(&a.count, &b.count)
            })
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

    /// What it says for a key: its values, and what else says which cells they are for.
    pub fn told(&self) -> Stored {
        let mut values = vec![fold::read_at_pins(&self.value)];
        let mut cells = String::new();
        for (at, place) in self.place.iter().enumerate() {
            let (start, runs) = self.runs(at);
            values.extend([*place, start]);
            cells += &format!("[along {at}");
            for (step, count) in runs {
                values.push(count);
                cells += &format!(" by {step}");
            }
            cells += "]";
        }
        for side in self.sides.iter().filter(|side| side.step == 0) {
            values.extend([side.number, side.first, side.count]);
            cells += "[loop]";
        }
        Stored {
            output: self.output,
            values,
            cells,
        }
    }

    /// The same with the open loop `level`, which moves it through no sum, under its last number.
    fn closed(mut self, level: u64) -> Item {
        let sides = self.sides.iter_mut();
        let sides = sides.flat_map(|side| [&mut side.number, &mut side.first, &mut side.count]);
        let held: Vec<&mut Value> = (self.place.iter_mut())
            .chain([&mut self.value])
            .chain(sides)
            .collect();
        let values: Vec<Value> = held.iter().map(|value| **value).collect();
        let own = fold::last_number(&values, level);
        for value in held {
            *value = fold::renumbered(value, level, own);
        }
        self
    }

    /// Whether no cell of it is one of `other`: along some coordinate the two never meet, in whole or in the part of
    /// it below one of the steps.
    fn apart(&self, other: &Item) -> bool {
        let moves = |item: &Item| item.sides.iter().any(|side| side.step == 0);
        let moved = moves(self) || moves(other);
        let along = |at: usize| -> Option<bool> {
            let ((start, one), (from, two)) = (self.runs(at), other.runs(at));
            // Where a loop moves the cells through no sum, a start that is no plain number may be another at another trip.
            if moved && !(start.is_literal() && from.is_literal()) {
                return None;
            }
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
        // Two places that are plain numbers, as those of a loop written out are.
        let numbers = |at: usize| {
            let still = |item: &Item| {
                let mut sides = item.sides.iter();
                item.place[at].is_literal()
                    && !sides.any(|side| side.coordinate == at && side.step != 0)
            };
            self.place[at].word != other.place[at].word && still(self) && still(other)
        };
        let mut places = 0..self.place.len();
        self.place.len() == other.place.len()
            && (places.clone().any(numbers) || places.any(|at| along(at) == Some(true)))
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

/// What each fold of a loop starts from, and what a trip makes of them.
struct Turns {
    starts: Vec<Value>,
    steps: Vec<Value>,
}

impl Turns {
    /// What the folds hold behind `count` trips of the loop `level`, which are `sure` to be no fewer than none.
    fn behind(&self, level: u64, count: &Value, sure: bool) -> Vec<Value> {
        self.behind_from(&self.starts, level, count, sure).0
    }

    /// [`Turns::behind`] where the folds start from `starts`, and whether they went on from where the same steps had left
    /// them.
    fn behind_from(
        &self,
        starts: &[Value],
        level: u64,
        count: &Value,
        sure: bool,
    ) -> (Vec<Value>, bool) {
        fold::carried_on(starts, &self.steps, level, (&Value::whole(0), count), sure)
    }
}

/// What a run with every trip free holds beside the rest of a run.
#[derive(Default)]
pub(in crate::fingerprint) struct Free {
    pub out: Vec<Item>,
    spans: Vec<Span>,
    /// The quotients that are numbers of their own: what was divided, and by what.
    quotients: Vec<(Span, i64)>,
    /// The one store the run takes now, by its place in memory; nought takes none.
    only: Option<usize>,
    given: Vec<Given>,
    /// The recurrences whose step is being run at a free step, and what each is.
    open: Vec<usize>,
    recurrences: WordMap<usize, Value>,
    /// How many loops are open around what is run now.
    depth: u64,
    /// What a loop that only folds left in its names, by its shape and what they held.
    folded: WordMap<Vec<i64>, Vec<(usize, Slot)>>,
    /// What a group of folds left in all of them, by what each of them holds as the total of its own group: a loop
    /// that goes on from those totals goes on from where the group stopped.
    together: WordMap<Vec<Word>, Vec<Value>>,
}

/// The loops of a kernel as its runs read them, by their places in memory.
#[derive(Default)]
pub(in crate::fingerprint) struct Loops {
    loops: RefCell<WordMap<usize, Rc<Facts>>>,
    /// The shapes met, each with its number.
    shapes: RefCell<HashMap<String, usize>>,
}

/// The folds that one fold of a loop is run with: itself and those its value is computed from.
struct Group {
    /// The folds, by their places in the loop's: the fold the group is of, then the others as they are written.
    folds: Vec<usize>,
    /// Whether what they are computed from reads what one of them folds.
    carried: bool,
    /// The statements of the loop that they are computed from: the others are not run with them.
    body: Body,
}

/// What a run reads off one loop.
struct Facts {
    folds: Vec<Accum>,
    /// Whether its body reads what it folds.
    carried: bool,
    /// The group each of its folds is run in ([`groups_of`]), fold by fold.
    groups: Vec<Group>,
    /// The folds that start anew where the loop does.
    started: Vec<Accum>,
    /// The stores in it, by their places in memory.
    writes: Vec<usize>,
    /// The names its body binds for itself.
    own: Vec<Name>,
    /// Those a trip binds anew and folds in a loop within ([`rebound`]): they end with the trip.
    ended: Vec<Name>,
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
        // The first update of a fold says what it starts from, so it stands last.
        let started = (l.body.accums().iter().rev())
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
        let folds = folds_over(l);
        let mut shapes = self.shapes.borrow_mut();
        let known = shapes.len();
        let facts = Rc::new(Facts {
            carried: carries(&l.body, &folds),
            groups: groups_of(l, &folds),
            folds,
            started,
            writes,
            own: Scope::own(&l.body),
            ended: rebound(l),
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
        crate::identity::renamed(&crate::text::body_text(&body)?, &names, &[]);
    let values: Vec<Name> = values.iter().map(|name| Name::new(name)).collect();
    let calls = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Call(_) | Statement::Recur(_));
    let own = body.iter_stmts().iter().any(calls).then(|| address(l));
    let types: Vec<_> = values.iter().map(|name| types.get(name)).collect();
    shape += &format!("{buffers:?}{types:?}{own:?}");
    Ok((shape, values))
}

/// The words of a place.
fn spelled(place: &[Value]) -> Vec<i64> {
    let words = place.iter().flat_map(|value| value.word);
    words.map(|word| word as i64).collect()
}

fn address<T>(of: &T) -> usize {
    of as *const T as usize
}

/// The trips of `l`, from the first up to the one behind the last, where they are written as numbers.
fn trips(l: &Loop) -> Option<(i64, i64)> {
    let number = |e: &Expression| match &**e {
        Expr::Literal(lit) => match lit.value {
            Num::Int(value) => Some(value),
            _ => None,
        },
        _ => None,
    };
    match &l.range {
        Some((first, last)) => number(first).zip(number(last)),
        None => l.axis.extent.as_static().map(|last| (0, last)),
    }
}

/// The trip of `l` where it has one alone. Such a loop is its body at that trip, whatever it stores and folds.
fn one_trip(l: &Loop) -> Option<i64> {
    trips(l)
        .filter(|(first, last)| last - first == 1)
        .map(|(first, _)| first)
}

/// The names `stmt` reads: by itself, where it holds a body.
fn read_by(stmt: &Statement) -> Vec<Name> {
    match (stmt, stmt.nested().is_empty()) {
        (_, true) => free_names(stmt),
        (Statement::Loop(l), _) => {
            let ends = l.range.iter().flat_map(|(first, last)| [first, last]);
            let ends = ends.chain([&l.axis.extent.expression]);
            ends.flat_map(|end| end.free_vars()).collect()
        }
        _ => (stmt.own_expressions().iter().flat_map(|e| e.free_vars()))
            .chain(stmt.deps())
            .collect(),
    }
}

/// Whether a trip of a loop of `body` reads what the trips ahead of it left in one of `folds`, folds it by a second
/// operation or starts it again in a loop within: its folds are then no fold of a term each.
fn carries(body: &Body, folds: &[Accum]) -> bool {
    let fold = |name: &Name| folds.iter().find(|accum| accum.name == *name);
    body.iter_stmts().iter().any(|stmt| match &**stmt {
        Statement::Accum(accum) => {
            let from = accum.base.filter(|from| *from != accum.name);
            fold(&accum.name).is_some_and(|held| held.op != accum.op || from.is_some())
                || (accum.value.free_vars().iter().chain(&from)).any(|name| fold(name).is_some())
        }
        Statement::Loop(l)
            if l.seed && (l.body.escaping_states().iter()).any(|name| fold(name).is_some()) =>
        {
            true
        }
        _ => read_by(stmt).iter().any(|name| fold(name).is_some()),
    })
}

/// The group each fold of `l` is run in. What a loop leaves in a fold is told by the folds that fold is computed from,
/// and by none of the others: a loop of two sums that both read a running maximum is, for each sum, the loop of that sum
/// and the maximum, and for the maximum the loop of it alone. So the group of a fold is the fold with those that the
/// statements it is computed from fold. Where a statement of those reads a fold that is not among them, every fold is
/// of the group of all, in the order written.
fn groups_of(l: &Loop, folds: &[Accum]) -> Vec<Group> {
    let all: Vec<usize> = (0..folds.len()).collect();
    let whole = || {
        let group = |_| Group {
            folds: all.clone(),
            carried: true,
            body: l.body.clone(),
        };
        all.iter().map(group).collect()
    };
    let at_of = |name: &Name| folds.iter().position(|accum| accum.name == *name);
    let mut groups: Vec<Group> = Vec::with_capacity(folds.len());
    for (at, accum) in folds.iter().enumerate() {
        let Ok(cone) = l.body.cone(&[accum.name]) else {
            return whole();
        };
        let (mut folded, mut read): (HashSet<usize>, HashSet<usize>) = Default::default();
        for stmt in cone.iter_stmts() {
            if let Statement::Accum(accum) = &*stmt {
                folded.extend(at_of(&accum.name));
                read.extend(
                    accum
                        .value
                        .free_vars()
                        .iter()
                        .chain(&accum.base)
                        .filter_map(at_of),
                );
            }
            read.extend(read_by(&stmt).iter().filter_map(at_of));
        }
        if !folded.contains(&at) || !read.is_subset(&folded) {
            return whole();
        }
        let others = all
            .iter()
            .filter(|fold| **fold != at && folded.contains(fold));
        let order: Vec<usize> = std::iter::once(at).chain(others.copied()).collect();
        let of: Vec<Accum> = order.iter().map(|fold| folds[*fold].clone()).collect();
        groups.push(Group {
            carried: carries(&cone, &of),
            folds: order,
            body: cone,
        });
    }
    groups
}

/// Whether `body` gives `name` a value by a statement of its own, or of a loop in it, ahead of all else that names it.
fn binds_first(body: &Body, name: Name) -> bool {
    for stmt in body.stmts() {
        let binds = match &**stmt {
            Statement::Loop(l) => {
                !l.seed && l.body.escaping_states().contains(&name) && binds_first(&l.body, name)
            }
            Statement::Accum(_) | Statement::Cond(_) => false,
            stmt => stmt.defines().contains(&name),
        };
        let reads = free_names(stmt).contains(&name);
        if binds || reads || exposed_defines(stmt).contains(&name) {
            return binds && !reads;
        }
    }
    false
}

/// The names that cross the trips of `l` as folds do and that its body also binds by a statement that is no fold.
fn bound_twice(l: &Loop) -> Vec<Name> {
    let mut names = l.body.escaping_states();
    if !names.is_empty() {
        let stmts = l.body.iter_stmts();
        let values = stmts
            .iter()
            .filter(|stmt| !matches!(&***stmt, Statement::Accum(_)));
        let values: HashSet<Name> = values.flat_map(|stmt| stmt.defines()).collect();
        names.retain(|name| values.contains(name));
    }
    names.into_iter().collect()
}

/// Those of them that are no fold of `l`: a trip gives such a name a value ahead of all else and folds into it over a
/// loop within, so nothing of it crosses to the next trip.
pub(super) fn rebound(l: &Loop) -> Vec<Name> {
    let mut names = bound_twice(l);
    names.retain(|name| {
        let over = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Accum(accum) => accum.name == *name && accum.axes.contains(&l.axis.name),
            _ => false,
        };
        !l.body.iter_stmts().iter().any(over) && binds_first(&l.body, *name)
    });
    names
}

/// Refuses a body with a loop that folds into a name one of its trips binds by another statement: it is read as no fold,
/// and what a trip finds in it is not told.
pub(in crate::fingerprint) fn bound_once(body: &Body, asked: &mut HashSet<usize>) -> Result<()> {
    for stmt in body.iter_stmts() {
        match &*stmt {
            Statement::Loop(l) => {
                let anew = rebound(l);
                if let Some(name) = bound_twice(l).iter().find(|name| !anew.contains(name)) {
                    return outside(format!("a name bound twice: {name}"));
                }
            }
            Statement::Call(call) => {
                let recurrence = call.recur.as_ref().map(|recur| recur.0.clone());
                let mut subs: Vec<_> = recurrence
                    .into_iter()
                    .chain([call.target.0.clone()])
                    .collect();
                while let Some(sub) = subs.pop() {
                    if asked.insert(object(&sub)) {
                        bound_once(&sub.body, asked)?;
                        subs.extend(sub.seed.as_ref().and_then(Seed::value).cloned());
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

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
    pub(super) fn span(&self, typed: &Typed) -> Option<Span> {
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

    /// A named size where every trip is free: a symbol that is one or more, and that nothing more is known of. So what is
    /// settled of it is settled for every size. `label` tells it from the other sizes.
    pub(super) fn free_size(&mut self, label: u64) -> Typed {
        let of = symbol::free(Symbol::Size(label));
        self.on_span(of, Span::atom(of, 1, UNKNOWN.1), Ty::Of(DType::I64))
    }

    /// `span`, one symbol, as a trip of the range from `first` up to `last` and no further.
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
                // What is known of the number is known of it with this trip in it.
                held.known = None;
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

    /// Whether the whole number `value`, known by `span`, is below nought: a number where that is settled, else a flag.
    /// `x < 0` is one less `-x - 1 < 0`, and `4 * a - 5 < 0` is `a - 2 < 0`: what goes into every number but the literal
    /// is divided out, and the literal rounded down.
    fn negative(&mut self, value: &Value, span: &Span) -> Result<Value> {
        let (low, high) = self.reach(span);
        if high < 0 || low >= 0 {
            return Ok(Value::whole((high < 0).into()));
        }
        let common = (span.terms.iter()).fold(0, |held, term| gcd(held, term.by));
        let value = match common > 1 && !span.past() {
            true => {
                let moving = value.minus(&Value::whole(span.literal)).part(common);
                moving.plus(&Value::whole(floor(span.literal, common)))
            }
            false => *value,
        };
        // At the last number it may be below nought is the test that it is that number.
        let by = common.max(1);
        let (low, high) = match common > 1 && !span.past() {
            true => (parted(low, by), parted(high, by)),
            false => (low, high),
        };
        let first = low == -1 && (high != 0 || symbol::leads_below(&value).0);
        if first || high == 0 {
            let at = match first {
                true => value.plus(&Value::whole(1)),
                false => value,
            };
            let equal = self.nought(&at);
            return Ok(match first {
                true => equal,
                false => Value::whole(1).minus(&equal),
            });
        }
        let below = fold::below(&value);
        let flag = match symbol::is_atom(&below) {
            true => below,
            false => Value::whole(1).minus(&below),
        };
        self.flags.insert(flag.word);
        Ok(below)
    }

    /// Whether `value` is nought, as a flag.
    fn nought(&mut self, value: &Value) -> Value {
        let equal = fold::is_nought(value);
        self.flags.insert(equal.word);
        equal
    }

    /// Refuses a quotient or a remainder by a whole number of trips and sizes that may be nought by all that is known of
    /// it. As a symbol it could fall out of a sum or a product, and a kernel that divides by nought at some size would
    /// have the key of one that does not.
    pub(super) fn divides(&self, op: Operation, given: &[Typed]) -> Result<()> {
        use Operation as O;
        let divides = matches!(
            op,
            O::Divide | O::FloorDivide | O::TruncDivide | O::Remainder
        );
        if let (true, [_, by]) = (divides, given)
            && by.value.as_whole().is_none_or(|by| by == 0)
            && let Some(span) = self.span(by)
            && let (low, high) = self.reach(&span)
            && low <= 0
            && high >= 0
        {
            return outside("a quotient by a number that may be nought");
        }
        Ok(())
    }

    /// `op` on whole numbers of which one at least is made of free trips, or nothing where that is not what it is
    /// given.
    pub(super) fn on_trips(&mut self, op: Operation, given: &[Typed]) -> Result<Option<Typed>> {
        use Operation as O;
        if given.iter().all(|one| one.trip == 0) {
            return Ok(None);
        }
        // A run at a row of the table answers by its numbers, and none is held past an index.
        let far = |one: &Typed| one.value.is_literal() && one.value.as_whole().is_none();
        if self.in_row && given.iter().any(|one| one.ty.is_whole() && far(one)) {
            return outside("a whole number past every index");
        }
        let Some(spans) = (given.iter())
            .map(|one| self.span(one))
            .collect::<Option<Vec<Span>>>()
        else {
            return Ok(None);
        };
        if spans.iter().any(Span::past) {
            return outside("a whole number past every index");
        }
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
            (O::Add, _) => (
                given[1..]
                    .iter()
                    .fold(value(0), |sum, term| sum.plus(&term.value)),
                spans[1..]
                    .iter()
                    .fold(spans[0].clone(), |sum, term| sum.plus(term)),
            ),
            (O::Subtract, 2) => minus(0, 1),
            (O::Negative, 1) => (value(0).negated(), spans[0].scaled(-1)),
            (O::Multiply, _) => {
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
                    _ => self.nought(&x),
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
                    let (turned, doubt) = symbol::leads_below(&x.0.minus(&y.0));
                    if turned {
                        std::mem::swap(&mut x, &mut y);
                    }
                    let test = x.0.minus(&y.0);
                    let ahead = x.1.plus(&y.1.scaled(-1));
                    // Which of the two is `x` says nothing: one no more than the other is the smaller either way.
                    let less = match self.reach(&ahead).1 <= 0 {
                        true => one,
                        false => self.negative(&test, &ahead)?,
                    };
                    if doubt {
                        symbol::doubted(&less);
                    }
                    let (low, high) = match op {
                        O::Minimum => (x, y),
                        _ => (y, x),
                    };
                    (held, known) = match less.as_whole() {
                        Some(1) => low,
                        Some(_) => high,
                        None => {
                            let value = self.pick(&less, &low.0, &high.0, true);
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
            (O::Remainder, 2) => {
                let (x, by) = ((value(0), &spans[0]), (value(1), &spans[1]));
                let whole = self.quotient(O::FloorDivide, x, by)?;
                let rest = value(0).minus(&whole.0.by_place(&value(1)));
                let mut span = match spans[1].terms.is_empty() {
                    true => spans[0].plus(&whole.1.scaled(-spans[1].literal)),
                    false => Span::atom(rest, UNKNOWN.0, UNKNOWN.1),
                };
                let (by, (low, high)) = (spans[1].bounds(), spans[0].bounds());
                // What a remainder is known to be, where the terms say less.
                if by.0 >= 1 {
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
        match span.past() {
            true => outside("a whole number past every index"),
            false => Ok(Some(self.on_span(value, span, ty))),
        }
    }

    /// The whole quotient of `x` by `by`, rounded down or to nought as `op` says. The low digit of `x` is a number of
    /// its own and the quotient is what is left, so `8 * (c / 8) + c % 8` is `c`.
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
        let value = valued(&rest);
        let digit = fold::low_digit(&value, &Value::whole(by));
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
            if common > 1 {
                x.literal = floor(x.literal, common);
                x.known = (x.known).map(|(low, high)| (parted(low, common), parted(high, common)));
                (x.terms.iter_mut()).for_each(|term| term.by /= common);
                by /= common;
            }
            let mut inner = (x.terms.iter().enumerate())
                .filter(|(_, term)| term.by == 1)
                .filter_map(|(at, term)| Some((at, term.quotient?)));
            let (Some((at, held)), None) = (inner.next(), inner.next()) else {
                return (x, by);
            };
            let (of, inside) = self.free().quotients[held].clone();
            let Some(product) = by.checked_mul(inside).filter(|product| *product < DISTANT) else {
                return (x, by);
            };
            if x.scaled(inside).past() {
                return (x, by);
            }
            let (low, high) = x.bounds();
            x.terms.remove(at);
            x.known = None;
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
                DISTANT * end.signum()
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

    /// `out`, what the choice `e` gives, known to go no further than the choice does: `i < 3 ? i : 0` is below 3, though `i` may
    /// be more.
    pub(super) fn as_far_as(&mut self, e: &Expression, out: Typed, env: &Env) -> Typed {
        if self.free.is_none() {
            return out;
        }
        let Some(span) = self.span(&out) else {
            return out;
        };
        let mut ctx = SimplifyCtx::empty();
        for name in e.free_vars() {
            let Some(Slot::Value(held)) = env.get(&name) else {
                return out;
            };
            let Some((low, high)) = self.span(held).map(|held| self.reach(&held)) else {
                return out;
            };
            if is_unknown(low) || is_unknown(high) {
                return out;
            }
            ctx = ctx.extend(&name, Interval::new(low.into(), high.into()), None);
        }
        let Some(range) = e.exact_range(&ctx) else {
            return out;
        };
        let (low, high) = span.bounds();
        let (Ok(least), Ok(most)) = (i64::try_from(range.lo), i64::try_from(range.hi)) else {
            return out;
        };
        if least <= low && most >= high {
            return out;
        }
        let known = Some((low.max(least), high.min(most)));
        self.on_span(out.value, Span { known, ..span }, out.ty)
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
        for item in &one.1 {
            let no = match other.1.iter().find(|held| held.same_cells(item)) {
                Some(held) => held.value,
                None => self.came_in_at(item),
            };
            let value = self.pick(&flag, &item.value, &no, false);
            self.free().out.push(Item {
                value,
                ..item.clone()
            });
        }
        for item in (other.1.iter()).filter(|item| !one.1.iter().any(|held| held.same_cells(item)))
        {
            let yes = self.came_in_at(item);
            let value = self.pick(&flag, &yes, &item.value, false);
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
        symbol::load((self.seed)(item.output), &item.place)
    }

    fn free_places(&mut self, index: &[Expression], env: &Env) -> Result<Vec<Typed>> {
        index.iter().map(|e| self.eval(e, env, None)).collect()
    }

    fn free_load(&mut self, load: &Load, env: &mut Env, types: &Types) -> Result<()> {
        if self.stores.contains(&load.input) {
            return outside("free trips of a kernel that loads a cell it stores");
        }
        let label = (self.seed)(load.input);
        let index = self.free_places(&load.index, env)?;
        let declared = self.buffers.get(&load.input).copied();
        for (nth, name) in load.names.iter().enumerate() {
            let stated = load.dtype.or(types.get(name).copied());
            let dtype = declared.or(stated).unwrap_or(DType::F32);
            let mut place: Vec<Value> = index.iter().map(|at| at.value).collect();
            if let Some(last) = place.last_mut() {
                *last = last.plus(&Value::whole(nth as i64));
            }
            let mut typed = Typed::of(symbol::load(label, &place), Ty::Of(dtype));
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
            self.in_range(sub, place)?;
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
            // A short recurrence is run step by step.
            if step.is_none_or(|step| step >= self.whole) {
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
        // What is read of a recurrence while its step is run is the step before.
        words.extend(self.free().open.iter().map(|open| *open as i64));
        let key = (object(sub), walk.map_or(0, object), words);
        if let Some(value) = self.called.get(&key) {
            return Ok(*value);
        }
        let mut env = self.sizes.clone();
        for (param, at) in sub.params().into_iter().zip(place) {
            let at = Typed {
                ty: Ty::Of(DType::I32),
                held: Some(DType::I32),
                ..*at
            };
            env.insert(param, Slot::Value(at));
        }
        self.body(&sub.body, &mut env, &types, walk)?;
        let value = self.read(&env, &sub.result)?;
        self.called.insert(key, value);
        Ok(value)
    }

    /// Refuses a read of the recurrence `sub` at a place that may lie outside the ranges it says its places have. Its step is
    /// told by what holds in those ranges, and no more is known of it anywhere else. A step ahead of the first is its seed.
    fn in_range(&mut self, sub: &Arc<Subroutine>, place: &[Typed]) -> Result<()> {
        // An extent may follow the places ahead of it.
        let mut env = self.sizes.clone();
        for (at, (axis, given)) in sub.axes.iter().zip(place).enumerate() {
            let extent = self.eval(&axis.extent.expression, &env, None)?;
            env.insert(axis.name, Slot::Value(*given));
            let given = self.known(given);
            let past = given.plus(&self.known(&extent).scaled(-1));
            if self.reach(&past).1 >= 0 || (at > 0 && self.reach(&given).0 < 0) {
                return outside("a recurrence read outside its range");
            }
        }
        Ok(())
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
            let of = symbol::free(Symbol::Step(at as u64));
            let extent = self.eval(&axis.extent.expression, &env.clone(), None)?;
            let most = self.known(&extent).plus(&Span::number(-1));
            let span = Span::atom(of, 0, most.bounds().1);
            let span = self.between(span, Span::number(0), most);
            let param = self.on_span(of, span, Ty::Of(DType::I32));
            env.insert(axis.name, Slot::Value(param));
            cell.push(param);
        }
        let start = self.free_seed(seed, &cell[1..])?;
        self.free().open.push(object(sub));
        self.body(&sub.body, &mut env, types, Some(sub))?;
        self.free().open.pop();
        let step = self.read(&env, &sub.result)?;
        // The step before is a number wherever it is read, and so is what a step gives.
        let infinite = step.value.may_be_infinite() || start.value.may_be_infinite();
        ended((!infinite).then_some(()))?;
        let out = (self.model).applied(Code::of("a recurrence"), &[step.value, start.value]);
        self.free().recurrences.insert(object(sub), out);
        Ok(out)
    }

    /// The number of a loop that is opened here: the next behind those of the loops around it.
    fn opened(&mut self) -> Result<u64> {
        let level = symbol::OPEN + self.free().depth;
        match level < symbol::CELLS {
            true => Ok(level),
            false => outside("more loops in each other than a key tells apart"),
        }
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
        let ran = self.loop_within(l, &facts, env, types, walk);
        for name in &facts.ended {
            env.remove(name);
        }
        ran
    }

    fn loop_within(
        &mut self,
        l: &Loop,
        facts: &Facts,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let ends = match &l.range {
            Some((first, last)) => [self.eval(first, env, None)?, self.eval(last, env, None)?],
            None => [
                Typed::whole(0),
                self.eval(&l.axis.extent.expression, env, None)?,
            ],
        };
        // Every reader takes a trip for no less than nought. A start that is a loaded value may be anything.
        let start = self.known(&ends[0]);
        if self.reach(&start).0 < 0 {
            return outside("a loop that may start below nought");
        }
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
        if let Some(trip) = one_trip(l) {
            return self.each_trip(l, (trip, trip + 1), env, types, walk);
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

    /// The body of the loop `l`, open under the number `level`, with its trip at `trip`, beside what is around it, and what
    /// is then stored. `states` is what its folds start from: nothing folded where it is not said.
    #[allow(clippy::too_many_arguments)]
    fn once(
        &mut self,
        (l, body, level): (&Loop, &Body, u64),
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
                None => self.unfolded(accum, env, types)?,
            };
            beside.insert(accum.name, slot);
        }
        beside.insert(l.axis.name, Slot::Value(trip));
        let around = std::mem::take(&mut self.free().out);
        let depth = std::mem::replace(&mut self.free().depth, level + 1 - symbol::OPEN);
        let ran = self.body(body, &mut beside, types, walk);
        self.free().depth = depth;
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

    /// What the terms of a fold are folded into where what `env` holds of it is folded in behind them: nothing. The number a
    /// maximum starts at is an operand of it, so it stands here only where `env` holds it too.
    fn unfolded(&self, accum: &Accum, env: &Env, types: &Types) -> Result<Slot> {
        let start = self.nothing_folded(accum, types)?;
        let (Slot::Maximum(of, ..) | Slot::Minimum(of, ..)) = &start else {
            return Ok(start);
        };
        let held = match env.get(&accum.name) {
            Some(Slot::Maximum(held, ..) | Slot::Minimum(held, ..)) => held.holds(of),
            _ => false,
        };
        let nothing = started(f64::NEG_INFINITY);
        Ok(match start {
            Slot::Maximum(_, ty, reads) if !held => Slot::Maximum(nothing, ty, reads),
            Slot::Minimum(_, ty, reads) if !held => Slot::Minimum(nothing, ty, reads),
            start => start,
        })
    }

    /// What is known of a trip of `l` that is `number` trips behind the first: `ends` are those of its range.
    fn counted(&mut self, number: Value, ends: &[Span; 2]) -> Span {
        let most = ends[1].plus(&Span::number(-1)).plus(&ends[0].scaled(-1));
        let trips = Span::atom(number, 0, most.bounds().1);
        ends[0].plus(&self.between(trips, Span::number(0), most))
    }

    /// The type each of `folds` folds at.
    fn types_of(folds: &[Accum], types: &Types) -> Vec<Ty> {
        let of = |accum: &Accum| {
            types
                .get(&accum.name)
                .map_or(Ty::Float, |dtype| Ty::Of(*dtype))
        };
        folds.iter().map(of).collect()
    }

    /// What `folds` hold where a trip of the loop `level` starts, unsaid.
    fn states(folds: &[Accum], level: u64, types: &Types) -> Vec<Typed> {
        (Self::types_of(folds, types).into_iter().zip(0..))
            .map(|(ty, at)| Typed::of(symbol::free(Symbol::State(level, at)), ty))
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
        let fixed = ends[0].value.as_whole().zip(ends[1].value.as_whole());
        if let Some((first, last)) = fixed.filter(|(first, last)| last - first <= self.whole) {
            return self.each_trip(l, (first, last), env, types, walk);
        }
        let spans = ends.map(|end| self.known(&end));
        let (least, most) = spans[1].plus(&spans[0].scaled(-1)).bounds();
        if most <= 0 {
            return Ok(());
        }
        let level = self.opened()?;
        let number = symbol::free(Symbol::Trip(level));
        let span = self.counted(number, &spans);
        let trip = self.on_span(ends[0].value.plus(&number), span, Ty::Of(DType::I32));
        let count = ends[1].value.minus(&ends[0].value);
        if !facts.carried {
            let (term, _) = self.once(
                (l, &l.body, level),
                &facts.folds,
                None,
                trip,
                env,
                types,
                walk,
            )?;
            return self.fold_over(&facts.folds, (&count, least, level), &term, env, types);
        }
        // The loop is run for each of its folds with the group of that fold, as it is run for each store: each run reads
        // what the names held where the loop starts, and a fold takes what its own group leaves in it.
        let sure = least >= 0;
        let mut runs: Vec<(&[usize], Vec<Value>)> = Vec::new();
        let mut carried: Vec<(Name, Typed)> = Vec::new();
        let mut plain: Vec<(Accum, Slot)> = Vec::new();
        for (accum, group) in facts.folds.iter().zip(&facts.groups) {
            let folds: Vec<Accum> = (group.folds.iter())
                .map(|fold| facts.folds[*fold].clone())
                .collect();
            let of = (l, &group.body, level);
            if !group.carried {
                let (term, _) = self.once(of, &folds, None, trip, env, types, walk)?;
                plain.extend(term.into_iter().next().map(|term| (accum.clone(), term)));
                continue;
            }
            let held = match runs.iter().find(|(held, _)| *held == &group.folds[..]) {
                Some((_, held)) => held.clone(),
                None => {
                    let states = Self::states(&folds, level, types);
                    let (term, _) = self.once(of, &folds, Some(&states), trip, env, types, walk)?;
                    let turns = self.turns(&folds, &term, env)?;
                    // Where the group left these totals in a loop ahead, the folds go on from what it left in each:
                    // the same numbers, told as that group tells them.
                    let words: Vec<Word> = turns.starts.iter().map(|start| start.word).collect();
                    let ahead = self.free().together.get(&words).cloned();
                    let on = ahead.map(|ahead| turns.behind_from(&ahead, level, &count, sure));
                    let held = match on {
                        Some((held, true)) => held,
                        _ => turns.behind(level, &count, sure),
                    };
                    runs.push((&group.folds, held.clone()));
                    held
                }
            };
            let own = folds
                .iter()
                .position(|of| of.name == accum.name)
                .expect("a fold of its group");
            let ty = Self::types_of(&folds, types)[own];
            carried.push((accum.name, Typed::of(held[own], ty)));
        }
        for (name, total) in carried {
            env.insert(name, Slot::Value(total));
        }
        for (accum, term) in plain {
            self.fold_over(&[accum], (&count, least, level), &[term], env, types)?;
        }
        // What each group left in all of its folds, by what each of them holds now.
        for (folds, held) in runs {
            let own = folds
                .iter()
                .map(|fold| self.read(env, &facts.folds[*fold].name));
            let own = own.collect::<Result<Vec<Typed>>>()?;
            let words: Vec<Word> = own.iter().map(|own| own.value.word).collect();
            self.free().together.insert(words, held);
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

    /// What each of `folds` starts from, as `env` holds it, and what a trip makes of them, for folds that their own loop
    /// reads.
    fn turns(&mut self, folds: &[Accum], steps: &[Slot], env: &Env) -> Result<Turns> {
        let starts = folds
            .iter()
            .map(|accum| Ok(self.read(env, &accum.name)?.value));
        let starts = starts.collect::<Result<Vec<Value>>>()?;
        let steps: Vec<Value> = steps.iter().map(|step| self.value_of(step).value).collect();
        // What the trips ahead left is a number wherever a trip reads it.
        let infinite = starts.iter().chain(&steps).any(Value::may_be_infinite);
        ended((!infinite).then_some(Turns { starts, steps }))
    }

    /// Folds into the totals of `env` what each of `folds` gives over `count` trips, of which there are `least` at least,
    /// from its term at the trip of the open loop `level`.
    fn fold_over(
        &mut self,
        folds: &[Accum],
        (count, least, level): (&Value, i64, u64),
        terms: &[Slot],
        env: &mut Env,
        types: &Types,
    ) -> Result<()> {
        use Operation as O;
        let first = Value::whole(0);
        for (accum, term) in folds.iter().zip(terms) {
            let known = accum.op.known();
            let term = match known {
                Some(O::Maximum | O::Minimum) => {
                    let least_of = known == Some(O::Minimum);
                    let (held, ty) = match term {
                        Slot::Maximum(held, ty, _) if !least_of => (held.clone(), *ty),
                        Slot::Minimum(held, ty, _) if least_of => (held.clone(), *ty),
                        _ => {
                            let typed = self.value_of(term);
                            let value = match least_of {
                                true => typed.value.negated(),
                                false => typed.value,
                            };
                            let mut held = Operands::default();
                            self.model.joined(&mut held, &value);
                            (held, typed.ty)
                        }
                    };
                    let held = self.model.over_trips(&held, level, (count, least));
                    let value = self.model.packed(&held);
                    Typed::of(if least_of { value.negated() } else { value }, ty)
                }
                Some(O::Add | O::Multiply) => {
                    let kind = match known {
                        Some(O::Add) => Collection::Sum,
                        _ => Collection::Product,
                    };
                    let term = self.value_of(term);
                    let term = self.at_fold(term, types.get(&accum.name).copied())?;
                    let part = term.part(term.ty, kind);
                    let ends = part.infinities();
                    // Two trips may give the two infinities.
                    ended((kind != Collection::Sum || ends != (true, true)).then_some(()))?;
                    let value = match kind {
                        // As the card adds them: an infinity in one trip is the sum of all.
                        Collection::Sum
                            if part.may_be_infinite() && part.is_literal() && least >= 1 =>
                        {
                            part
                        }
                        Collection::Sum => fold::summed(&part, level, &first, count, least >= 0),
                        Collection::Product => {
                            ended((!part.may_be_infinite()).then_some(()))?;
                            fold::multiplied(&part, level, &first, count)
                        }
                    };
                    let value = match part.may_be_infinite() {
                        true => value.ending(ends),
                        false => value,
                    };
                    match term.ty {
                        Ty::Of(dtype) if self.rounds(dtype) => {
                            self.rounded(value, dtype, Rounding::Operation(Some((kind, value))))
                        }
                        ty => Typed::of(value, ty),
                    }
                }
                _ => return outside(format!("a fold by {} over free trips", accum.op.name())),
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
    /// coordinate: the coordinate is a symbol of its own, and each loop is what is left of it, or one digit of that.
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
            let number = symbol::free(Symbol::Cell(coordinate as u64));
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
            if cells.is_some_and(|cells| cells <= self.whole) {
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
                        let digit = fold::low_digit(&left, &Value::whole(count));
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
        let given = self.free().given.len();
        let mut own = (self.free().given.iter().rev())
            .find(|held| held.loop_ == address(l))
            .copied();
        let mut digits = own.is_some();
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
            // A loop of one trip moves no coordinate.
            let units: HashMap<Name, Expression> = (path.iter())
                .filter_map(|l| Some((l.axis.name, Expression::int(one_trip(l)?))))
                .collect();
            let index: Vec<Expression> = (index.expect("the store").iter())
                .map(|at| at.substitute(&units))
                .collect();
            let found = self.give(l, &path, &index, env)?;
            digits = found.len() > 1;
            own = found.iter().find(|held| held.loop_ == address(l)).copied();
            self.free().given.extend(found);
        }
        let short = fixed.is_some_and(|(first, last)| last - first <= self.whole);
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
        let level = self.opened()?;
        let spans = ends.map(|end| self.known(&end));
        let far = (spans[0].bounds().0, moved(spans[1].bounds().1, -1));
        if far.1 < far.0 {
            self.free().given.truncate(given);
            return Ok(());
        }
        let free = symbol::free(Symbol::Trip(level));
        let number = own.map_or(ends[0].value.plus(&free), |own| own.number);
        // What a trip starts from, where the loop reads what it folds: what the trips ahead of it left.
        let mut held: Option<Vec<Typed>> = None;
        if facts.carried {
            let only = self.free().only.replace(0);
            let value = ends[0].value.plus(&free);
            let span = self.counted(free, &spans);
            let trip = self.on_span(value, span, Ty::Of(DType::I32));
            let unsaid = Self::states(folds, level, types);
            let step = self.once(
                (l, &l.body, level),
                folds,
                Some(&unsaid),
                trip,
                env,
                types,
                walk,
            );
            self.free().only = only;
            let turns = self.turns(folds, &step?.0, env)?;
            let states = turns.behind(level, &number.minus(&ends[0].value), true);
            let types = Self::types_of(folds, types).into_iter();
            held = Some(
                states
                    .into_iter()
                    .zip(types)
                    .map(|(of, ty)| Typed::of(of, ty))
                    .collect(),
            );
        }
        let mut span = match own {
            None => self.counted(free, &spans),
            Some(own) => {
                let last = spans[1].plus(&Span::number(-1));
                let turned = own
                    .from
                    .and_then(|(of, rest)| Some((of, self.span(&rest)?)));
                match turned {
                    None => {
                        let span = Span::atom(number, far.0, far.1);
                        self.between(span, spans[0].clone(), last)
                    }
                    Some((coordinate, rest)) => {
                        let [first, last] =
                            [&spans[0], &last].map(|end| end.scaled(own.step).plus(&rest));
                        let ends = match own.step > 0 {
                            true => (first, last),
                            false => (last, first),
                        };
                        let span = Span::atom(coordinate, ends.0.bounds().0, ends.1.bounds().1);
                        let span = self.between(span, ends.0, ends.1);
                        span.plus(&rest.scaled(-1)).scaled(own.step)
                    }
                }
            }
        };
        span = span.within(far.0, far.1);
        let trip = self.on_span(number, span, Ty::Of(DType::I32));
        let items = self.once(
            (l, &l.body, level),
            folds,
            held.as_deref(),
            trip,
            env,
            types,
            walk,
        )?;
        // Where no coordinate reads the trip of a loop that moves the cell through no sum, each trip stores the cell,
        // whatever names its index is written with.
        let moves = |at: &Value| symbol::reads(at) & symbol::bit(level) != 0;
        if own.is_none() && items.1.iter().any(|item| !item.place.iter().any(moves)) {
            return outside("a cell stored twice");
        }
        let count = ends[1].value.minus(&ends[0].value);
        for mut item in items.1 {
            item.sides.push(Side {
                coordinate: own.map_or(0, |own| own.coordinate),
                step: own.map_or(0, |own| own.step),
                number,
                first: ends[0].value,
                count,
            });
            self.free().out.push(match own {
                Some(_) => item,
                None => item.closed(level),
            });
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

#[cfg(test)]
mod tests {
    use crate::fingerprint::{Buffers, Cells, Kernel, key, key_of};
    use crate::text::parse_body;

    fn free(text: &str) -> String {
        key(&parse_body(text).unwrap(), 1_000_000).unwrap().text()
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

    /// A sum says which number its loop took, for its term may name the trip and not follow it: the inner sum of the
    /// first moves with its own trip, and that of the second with the trip of the loop around it.
    #[test]
    fn a_sum_says_which_number_its_loop_took() {
        let of = |read: &str, value: &str| {
            free(&format!(
                "for a in 0..13:\n  y = load X[a]\n  for b in 0..12:\n    for m in 0..9 seed=false:\n      x = load X[{read}]\n      s <- add(s, x) over b\n    w = b <= a ? y : y\n    r <- add(r, w) over b\n  v = {value}\n  t <- add(t, v) over a\nO[0] = t\n"
            ))
        };
        assert_ne!(of("b", "1.0 * s"), of("b", "9.0 * r"));
        let last = |read: &str| {
            free(&format!(
                "for a in 0..13:\n  for b in 0..12:\n    for c in 0..11:\n      x = load X[{read}]\n      s <- add(s, x) over c\n    z = b <= a ? s : s\n    t <- add(t, z) over b\n  r <- add(r, t) over a\nO[0] = r\n"
            ))
        };
        assert_ne!(last("a"), last("b"));
    }

    /// A trip of a loop updates every fold its body leaves behind, though the update names another loop.
    #[test]
    fn a_fold_updated_in_a_map_loop_is_updated_at_each_trip_of_it() {
        let of = |term: &str| {
            free(&format!(
                "for k in 0..40:\n  for d in 0..20 seed=false:\n    v = load V[k, d]\n    w = {term}\n    s <- add(s, w) over k\nO[0] = s\n"
            ))
        };
        assert_ne!(of("exp(v)"), of("sin(v)"));
        let whole = "for k in 0..40:\n  for d in 0..20 seed=false:\n    v = load V[k, d]\n    w = exp(v)\n    s <- add(s, w) over k, d\nO[0] = s\n";
        assert_eq!(of("exp(v)"), free(whole));
        // A fold that takes in itself is carried from trip to trip.
        let doubled =
            "s = load X[0]\nfor a in 0..12 seed=false:\n  s <- add(s, s) over a\nO[0] = s\n";
        assert_ne!(free(doubled), free("s = load X[0]\nO[0] = s\n"));
    }

    /// A short loop that stores at a loaded place is not run whole, so the loop around it takes another number.
    #[test]
    fn two_loops_around_a_store_at_a_loaded_place_take_two_numbers() {
        let of = |read: &str| {
            free(&format!(
                "x = load X[0]\nfor a in 0..80:\n  for b in 0..4:\n    i32 at = load I[{read}]\n    O[at] = x\n"
            ))
        };
        assert_ne!(of("a, b"), of("b, a"));
    }

    /// A loop whose trips all store one cell is refused, however the index names the trip, and whatever the loops around it
    /// are called.
    #[test]
    fn a_loop_that_moves_no_cell_stores_it_twice() {
        for (outer, inner) in [("20", "30"), ("20", "3"), ("3", "20"), ("N", "M")] {
            let nest = |place: &str, name: &str| {
                format!(
                    "for i in 0..{outer}:\n  for {name} in 0..{inner}:\n    i32 k = load K[{name}]\n    x = load X[{name}]\n    O[{place}] = x\n"
                )
            };
            for place in [
                "i - i",
                "k - k",
                "0 * i",
                "i - i + 7",
                "min(i, 0)",
                "(i - i) * k",
            ] {
                untold(&nest(place, "i"), "a cell stored twice");
                untold(&nest(place, "j"), "a cell stored twice");
                let alone = format!(
                    "for i in 0..{outer}:\n  i32 k = load K[i]\n  x = load X[i]\n  O[{place}] = x\n"
                );
                untold(&alone, "a cell stored twice");
                untold(
                    &format!("{}{alone}", alone.replace("O[", "P[").replace(place, "i")),
                    "a cell stored twice",
                );
            }
            // The loop around moves nothing, since the name is that of the loop within.
            for place in ["i", "k", "i, k", "i, i - i"] {
                asked(&nest(place, "i")).unwrap_err();
            }
        }
        // One name twice, of loops side by side and of one within the other, where each store has cells of its own.
        let beside = |last: &str| {
            free(&format!(
                "for i in 0..20:\n  x = load X[i]\n  O[i] = x\nfor {last} in 0..30:\n  y = load Y[{last}]\n  O[{last} + 20] = y\n"
            ))
        };
        assert_eq!(beside("i"), beside("j"));
        let within = |name: &str| {
            free(&format!(
                "for i in 0..20:\n  z = load Z[i]\n  for {name} in 0..30:\n    x = load X[{name}]\n    v = x * z\n    s <- add(s, v) over {name}\n  O[i] = s\n"
            ))
        };
        assert_eq!(within("i"), within("j"));
        // A range reads the loop around, and what stands in it the loop itself.
        let triangle = |name: &str| {
            free(&format!(
                "for i in 0..20:\n  for {name} in 0..i + 1:\n    x = load X[{name} // 4, {name} % 4]\n    for k in 0..{name} + 1:\n      y = load Y[k, {name}]\n      t <- add(t, y) over k\n    v = x * t\n    s <- add(s, v) over {name}\n  O[i] = s\n"
            ))
        };
        assert_eq!(triangle("i"), triangle("j"));
        // A loop that moves the cell by a value: of the trip, and of what the trips ahead left.
        let packed = "for i in 0..80:\n  i32 k = load K[i]\n  x = load X[i]\n  O[s] = x\n  i32 s <- add(s, k) over i\n";
        assert_ne!(free(packed), free(&packed.replace("K[i]", "K[79 - i]")));
    }

    /// A sum that is updated within a loop it does not name takes its term at every trip of that loop, and is told with
    /// what the loops around it read.
    #[test]
    fn a_sum_updated_within_a_loop_it_does_not_name_reads_its_term() {
        for (n, m, p) in [(8, 4, 2), (12, 10, 9), (12, 4, 9), (12, 10, 2), (8, 10, 9)] {
            let of = |at: &str| {
                free(&format!(
                    "for a0 in 0..{n}:\n  for a1 in 0..{m}:\n    in0 = load X[{at}]\n    for a2 in 0..{p} seed=false:\n      in1 = load V[a1, a2]\n      v1 = in0 * in1\n      acc0 <- add(acc0, v1) over a1\n  O[a0] = acc0\n"
                ))
            };
            let keys = ["a0, a1", "0, 0", "a0, 0", "0, a1"].map(of);
            for (at, key) in keys.iter().enumerate() {
                assert!(!keys[..at].contains(key), "{n}, {m}, {p}");
            }
        }
    }

    /// A maximum that goes on from a value holds that value and its terms. The number a maximum starts at is an operand,
    /// and stands only where the fold starts.
    #[test]
    fn a_maximum_that_goes_on_from_a_value_holds_no_start() {
        for op in ["maximum", "minimum"] {
            let of =
                |head: &str, last: &str| free(&format!("x = load X[1]\n{head}O[0] = {last}\n"));
            let on = format!("s = copy(x)\nfor i in 0..12 seed=false:\n  s <- {op}(s, x) over i\n");
            assert_eq!(of(&on, "s"), of("", "x"));
            let from = of(
                &on.replace("s = copy(x)\n", "").replace(" seed=false", ""),
                "s",
            );
            let start = if op == "maximum" { "-1e30" } else { "1e30" };
            assert_eq!(from, of(&format!("s = {op}(x, {start})\n"), "s"));
            assert_ne!(from, of("", "x"));
            // A fold of a loop within that goes on from the one around it is the fold over both.
            let within = |axes: &str| {
                free(&format!(
                    "for i in 0..12:\n  for j in 0..12 seed=false:\n    x = load X[i, j]\n    s <- {op}(s, x) over {axes}\nO[0] = s\n"
                ))
            };
            assert_eq!(within("i"), within("i, j"));
        }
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

    /// Why `text` has no key, or its key.
    fn asked(text: &str) -> Result<u128, String> {
        let body = parse_body(text).unwrap_or_else(|why| panic!("{why}:\n{text}"));
        (key(&body, 1_000_000).map(|found| found.key)).map_err(|why| why.to_string())
    }

    /// Holds two kernels to two keys, or to a refusal of one of them.
    fn apart(one: &str, other: &str) {
        if let (Ok(mine), Ok(its)) = (asked(one), asked(other)) {
            assert_ne!(mine, its, "{one}\nand\n{other}");
        }
    }

    /// Holds a kernel to a refusal that ends so.
    fn untold(text: &str, why: &str) {
        let found = asked(text).expect_err(text);
        assert!(found.ends_with(why), "{found}:\n{text}");
    }

    /// A call of a value of a step is remembered under the recurrences that are being run: within the step of one it is a
    /// value of the step before, and behind it a value of the whole recurrence.
    #[test]
    fn a_call_within_a_step_is_not_the_call_behind_it() {
        let step = |name: &str, buffer: &str, value: &str| {
            format!(
                "sub {name}(t in 0..20) -> z seed 0.5:\n  p = recur(t - 1)\n  x = load {buffer}[t]\n  for k in 0..min(t, 1):\n    u = call back[](0)\n    s <- add(s, u) over k\n  q = p * s\n  z = {value}\n"
            )
        };
        let back = "sub back(n in 0..20) -> u:\n  h = recur(n)\n  u = h * 2.0\n";
        let one = |value: &str| {
            let one = step("one", "X", value);
            format!(
                "{back}{one}a = call one[X](15)\nb = a - a\nc = load A[0]\ne = b + c\nO[0] = e\nd = call back[](0) recur one[X]\nP[0] = d\n"
            )
        };
        apart(&one("q + x"), &one("q * x"));
        let two = |last: &str| {
            let (one, two) = (step("one", "X", "q + x"), step("two", "Y", "q * x"));
            format!(
                "{back}{one}{two}a = call one[X](15)\nb = call two[Y](15)\nc = a + b\nO[0] = c\nd = call back[](0) recur {last}\nP[0] = d\n"
            )
        };
        apart(&two("one[X]"), &two("two[Y]"));
        // One kernel, with the call ahead of the recurrence or behind it.
        let ahead = one("q + x")
            .replace("d = call back[](0) recur one[X]\n", "")
            .replace(
                "a = call one",
                "d = call back[](0) recur one[X]\na = call one",
            );
        assert_eq!(free(&ahead), free(&one("q + x")));
    }

    /// A short recurrence is run step by step only where nothing it reaches holds a loop: not its step, nor what the step
    /// calls, nor its seed. The loop around the call and the loop within would take one number.
    #[test]
    fn a_loop_that_a_short_recurrence_reaches_shares_no_number() {
        let of = |head: &str, seed: &str, step: &str, last: &str| {
            format!(
                "{head}sub walk(t in 0..3, i in 0..12) -> z seed {seed}:\n  p = recur(t - 1, i)\n{step}for i in 0..12:\n  w = call walk[X, Y]({last}, i)\n  r <- maximum(r, w) over i\nO[0] = r\n"
            )
        };
        let row = |read: &str, value: &str| {
            format!(
                "sub row(i in 0..12) -> s:\n  for k in 0..12:\n    x = load X[i, k]\n    y = load Y[{read}]\n    v = {value}\n    s <- maximum(s, v) over k\n"
            )
        };
        let within = "sub out(i in 0..12) -> u:\n  o = call row[X, Y](i)\n  u = o * 2.0\n";
        let kernels = |read: &str, value: &str| {
            let row = row(read, value);
            [
                of(&row, "0.5", "  u = call row[X, Y](i)\n  z = p * u\n", "2"),
                of(
                    &format!("{row}{within}"),
                    "0.5",
                    "  u = call out[X, Y](i)\n  z = p * u\n",
                    "2",
                ),
                of(&row, "row[X, Y]", "  z = p * 2.0\n", "2"),
                of(&row, "row[X, Y]", "  z = p * 2.0\n", "0 - 1"),
            ]
        };
        for (one, other) in [
            (("k", "x * y"), ("i", "x * y")),
            (("k", "i < k ? x : y"), ("k", "i > k ? x : y")),
            (("max(i, k)", "x * y"), ("k", "x * y")),
        ] {
            for (one, other) in kernels(one.0, one.1).iter().zip(kernels(other.0, other.1)) {
                assert_ne!(
                    asked(one).unwrap(),
                    asked(&other).unwrap(),
                    "{one}\n{other}"
                );
            }
        }
    }

    /// Two stores at loaded places may meet in one cell at two trips, however far apart they are at one trip. Which of
    /// them stores it last is part of the kernel, and is not told.
    #[test]
    fn two_stores_at_loaded_places_may_meet() {
        let why = "two stores that may meet in one cell";
        let head = "for i in 0..80:\n  i32 k = load I[i]\n  x = load X[i]\n  y = load Y[i]\n";
        let together = format!("{head}  O[k] = x\n  O[k + 1] = y\n");
        let behind = format!("{head}  O[k] = x\n{head}  O[k + 1] = y\n");
        let turned = format!("{head}  O[k + 1] = y\n{head}  O[k] = x\n");
        for text in [&together, &behind, &turned] {
            untold(text, why);
        }
        // By a short loop, by a square and by a remainder of the trip, and beside a store at one cell.
        untold(
            "for i in 0..80:\n  i32 k = load I[i]\n  for j in 0..4:\n    x = load X[i, j]\n    O[k + j] = x\n",
            why,
        );
        for place in ["i * i", "i % 7", "k"] {
            untold(
                &format!("{head}  O[{place}] = x\nz = load Z[0]\nO[5] = z\n"),
                why,
            );
            untold(
                &format!("{head}  O[{place}] = x\n  O[{place} + 1] = y\n"),
                why,
            );
        }
        // Another coordinate tells them apart at every trip.
        let rows = |one: &str, other: &str| {
            free(&format!("{head}  O[{one}, k] = x\n  O[{other}, k] = y\n"))
        };
        assert_ne!(rows("0", "1"), rows("0", "2"));
        assert_ne!(rows("i", "i + 80"), rows("i", "i + 160"));
    }

    /// A comparison is settled where an end of the difference of its two sides, known at every trip and every size, settles
    /// it: the end that the ranges of its numbers give, or the one it has with a trip put at the end of its range.
    /// Where a trip is put at an end, what was known of the number with the trip in it is known no more.
    #[test]
    fn a_test_of_a_trip_is_settled_only_by_what_holds_at_every_trip() {
        let of = |(outer, inner): (&str, &str), value: &str| {
            free(&format!(
                "for a in {outer}:\n  for b in {inner}:\n    x = load X[a, b]\n    y = load Y[a, b]\n    v = {value}\n    O[a, b] = v\n"
            ))
        };
        let open = [
            ("5..N", "a % 3..M", "b < 2"),
            ("5..N", "a % 3..M", "b < 1"),
            ("5..N", "a % 3..M", "b >= 2"),
            ("5..N", "a % 3..M", "b == 0"),
            ("1..N", "a % 3..M", "b < 1"),
            ("N..2 * N", "a % 3..M", "b < 1"),
            ("N..2 * N", "a % 3..M", "b < 2"),
            ("5..100", "a % 3..90", "b < 2"),
            ("5..N", "a // 3..M", "b < 2"),
            ("5..N", "a // 3..M", "b < a"),
            ("5..N", "0..a % 3 + 1", "b < 2"),
            ("5..N", "0..a % 3 + 1", "b < a % 3"),
            ("N..2 * N", "2 * N - a..M", "b < 2"),
            ("N..2 * N", "2 * N - a..M", "b < N"),
            ("N..2 * N", "2 * N - a..M", "a + b < 2 * N + 1"),
            ("0..N", "min(a, 3)..M", "b < 3"),
            ("5..N", "a % 4 // 2..M", "b < 1"),
            ("5..N", "3 - a % 3..M", "b < 2"),
            // A range that starts above its end at some trips or sizes.
            ("0..N", "a..9", "b < 8"),
            ("0..N", "a..M", "b < N"),
            ("N..M", "a % 3..M", "b < 1"),
            ("N..M", "0..20", "a < 5"),
        ];
        for (outer, inner, test) in open {
            let chosen = of((outer, inner), &format!("{test} ? x : y"));
            for side in ["copy(x)", "copy(y)"] {
                assert_ne!(chosen, of((outer, inner), side), "{outer}, {inner}: {test}");
            }
        }
        let settled = [
            ("0..N", "0..M", "a < N", true),
            ("0..N", "0..M", "a - N < 0", true),
            ("0..100", "0..M", "a < 100", true),
            ("0..100", "0..M", "99 < a", false),
            ("5..N", "0..M", "a < 5", false),
            ("5..N", "a % 3..M", "b < 0", false),
            ("5..N", "a % 3..M", "b < M", true),
            ("5..N", "a % 3..M", "b < a % 3", false),
            ("5..N", "a // 3..M", "b < 1", false),
            ("5..N", "a // 3..M", "b < a // 3", false),
            ("5..N", "0..a % 3 + 1", "b < 3", true),
            ("5..N", "0..a % 3 + 1", "b <= a % 3", true),
            ("N..2 * N", "2 * N - a..M", "b < 1", false),
            ("N..2 * N", "2 * N - a..M", "a + b < 2 * N", false),
            ("N..2 * N", "0..M", "a < N", false),
            ("N..2 * N", "0..M", "a < 2 * N", true),
            ("0..N", "a..9", "b < 9", true),
            ("0..N", "a..M", "b < a", false),
        ];
        for (outer, inner, test, holds) in settled {
            let chosen = of((outer, inner), &format!("{test} ? x : y"));
            let side = if holds { "copy(x)" } else { "copy(y)" };
            assert_eq!(chosen, of((outer, inner), side), "{outer}, {inner}: {test}");
        }
        // The same in a fold.
        let folded = |value: &str| {
            free(&format!(
                "for a in N..2 * N:\n  for b in a % 3..M:\n    x = load X[a, b]\n    v = {value}\n    s <- add(s, v) over b\n  O[a] = s\n"
            ))
        };
        assert_ne!(folded("b < 1 ? x : 0.0"), folded("0.0 * x"));
    }

    /// What is known of the ends of a whole number is held in numbers that stop somewhere. One past every index is refused,
    /// spelled or computed, beside a trip and beside a loaded number.
    #[test]
    fn a_whole_number_past_every_index_has_no_key() {
        let why = "a whole number past every index";
        let prime = crate::fingerprint::model::P;
        let at = |place: &str| {
            format!("for a in 0..40:\n  i32 k = load K[a]\n  v = load X[{place}]\n  O[a] = v\n")
        };
        for prime in [prime, (1 << 61) - 1] {
            for place in [
                format!("a * {prime}"),
                format!("a + {prime}"),
                format!("k + {prime}"),
                format!("k * {prime}"),
                format!("a + {} + 1", prime - 1),
                format!("a + {}", prime + 5),
                format!("0 - {prime}"),
                format!("a - {prime}"),
            ] {
                untold(&at(&place), why);
            }
        }
        for place in [
            "a * 1073741824 * 2147483648",
            "a * 4503599627370496 * 512 - a",
            "1073741824 * 2147483648 + a",
        ] {
            untold(&at(place), why);
        }
        untold(&at("a").replace("O[a]", &format!("O[a * {prime}]")), why);
        // A number no index reaches, and one that an index may be.
        assert_ne!(free(&at("a + 4000000000000000")), free(&at("a")));
        apart(&at("k * 1073741824 * 2147483648"), &at("k"));
    }

    /// A loop that may start below nought is refused: a range lies within the trips of its axis, and to simplify takes a
    /// trip for no less than nought.
    #[test]
    fn a_loop_that_may_start_below_nought_has_no_key() {
        let of = |outer: &str, inner: &str| {
            format!(
                "for a in {outer}:\n  for b in {inner}:\n    x = load X[a, b + 3]\n    v = b < 0 ? x : 0.0\n    O[a, b + 3] = v\n"
            )
        };
        let folded = |outer: &str, inner: &str| {
            of(outer, inner).replace(
                "    O[a, b + 3] = v\n",
                "    s <- add(s, v) over b\n  O[a] = s\n",
            )
        };
        let why = "a loop that may start below nought";
        for (outer, inner) in [
            ("1..37", "a - 3..37"),
            ("1..N", "a - 3..N"),
            ("0..N", "0 - 3..37"),
            ("0..5", "0 - 3..2"),
            ("0..N", "N - M..N"),
            ("0..N", "N - 2..N"),
            ("0..N", "2 * a - N..N"),
        ] {
            untold(&of(outer, inner), why);
            untold(&folded(outer, inner), why);
        }
        // A start that is loaded says nothing of itself.
        untold(
            "i32 k = load K[0]\nfor i in k..80:\n  x = load X[i]\n  O[i] = x\n",
            why,
        );
        for (outer, inner) in [
            ("0..37", "a + 3..40"),
            ("3..37", "a - 3..37"),
            ("0..N", "5..N"),
            ("0..N", "a..N"),
            ("0..N", "N - 1 - a..N"),
            ("0..N", "max(a - 3, 0)..N"),
            ("0..N", "a % 3..N"),
            ("N..2 * N", "a - N..N"),
        ] {
            // Such a trip is never below nought.
            let nought = "v = 0.0 * x";
            for text in [of(outer, inner), folded(outer, inner)] {
                assert_eq!(
                    free(&text),
                    free(&text.replace("v = b < 0 ? x : 0.0", nought)),
                    "{outer}, {inner}"
                );
            }
        }
    }

    /// Two floats that are a power of two apart are two numbers, however large it is.
    #[test]
    fn a_float_is_told_from_a_power_of_two_of_it() {
        let of = |value: &str| {
            free(&format!(
                "for a in 0..9:\n  x = load X[a]\n  v = {value}\n  O[a] = v\n"
            ))
        };
        for (one, other) in [
            ("x * 2305843009213693952.0", "x * 1.0"),
            ("x * 1073741824.0 * 2147483648.0", "x * 1.0"),
            ("x * 2305843009213693952.0 - x", "0.0 * x"),
            ("x + 2305843009213693952.0", "x + 1.0"),
            ("maximum(x, 1.1754943508222875e-38)", "maximum(x, 0.0625)"),
        ] {
            assert_ne!(of(one), of(other), "{one}");
        }
    }

    /// A name that a trip binds by a value and folds over the loop is refused: it is no fold and no value of a trip. One
    /// that a trip binds ahead of a fold of a loop within is a value of the trip, and ends with it.
    #[test]
    fn a_value_bound_to_the_name_of_a_fold_is_refused() {
        let why = "a name bound twice: s";
        for trips in ["0..9", "0..4", "0..N"] {
            for op in ["add", "maximum"] {
                let of = |head: &str, last: &str| {
                    format!(
                        "for i in {trips}:\n{head}  x = load X[i]\n  s <- {op}(s, x) over i\n{last}"
                    )
                };
                untold(&of("  s = load Y[i]\n", "O[0] = s\n"), why);
                untold(&of("  s = load Y[i]\n", "  O[i] = s\n"), why);
                untold(&of("  if i < 3:\n    s = load Y[i]\n", "O[0] = s\n"), why);
                asked(&of("", "O[0] = s\n")).unwrap();
            }
        }
        // Where the loop is cut in digits too, and in a subroutine.
        let digits = "for i in 0..60:\n  s = load Y[i / 10, i % 10]\n  x = load X[i]\n  s <- add(s, x) over i\nO[0] = s\n";
        untold(digits, why);
        let called = "sub f(p in 0..9) -> s:\n  for i in 0..9:\n    s = load Y[i]\n    x = load X[p, i]\n    s <- add(s, x) over i\nv = call f[Y, X](3)\nO[0] = v\n";
        untold(called, why);
        let within = |head: &str, last: &str| {
            format!(
                "for i in 0..9:\n{head}  s = load Y[i]\n  for k in 0..9 seed=false:\n    x = load X[i, k]\n    s <- add(s, x) over k\n{last}"
            )
        };
        let spelled = "for i in 0..9:\n  y = load Y[i]\n  for k in 0..9:\n    x = load X[i, k]\n    t <- add(t, x) over k\n  s = y + t\n  O[i] = s\n";
        assert_eq!(free(&within("", "  O[i] = s\n")), free(spelled));
        // Read behind the loop it is what the last trip left. Read ahead of its value it is that value, since the order of
        // a scope says nothing.
        untold(&within("", "O[0] = s\n"), "a name with no value: s");
        let ahead = spelled.replace("  s = y", "  P[i] = y\n  s = y");
        assert_eq!(
            free(&within("  p = copy(s)\n  P[i] = p\n", "  O[i] = s\n")),
            free(&ahead)
        );
    }

    /// Short loops are run whole, however many copies of a statement they make: neither the order of a nest, nor whether a
    /// loop of 8 is one of 2 and one of 4, nor a subroutine around a part of it changes the key.
    #[test]
    fn short_loops_are_run_whole_however_many_they_are() {
        let of = |outer: &str, inner: &str| {
            free(&format!(
                "for a in 0..20:\n{outer}      for k in 0..30:\n        x = load X[a, i, j, k]\n        s <- add(s, x) over k\n{inner}"
            ))
        };
        let nest = |n: usize, m: usize, turned: bool| {
            let mut loops = [format!("i in 0..{n}"), format!("j in 0..{m}")];
            if turned {
                loops.reverse();
            }
            let [one, two] = loops;
            of(
                &format!("  for {one}:\n    for {two}:\n"),
                "      O[a, i, j] = s\n",
            )
        };
        for (n, m) in [(4, 8), (8, 8)] {
            assert_eq!(nest(n, m, false), nest(n, m, true), "{n} {m}");
        }
        // Three loops of 8 and a sum of 8 terms, in the ways to write it.
        let three = |loops: &[&str], at: &str| {
            let mut text = String::new();
            for (depth, range) in loops.iter().enumerate() {
                text += &format!("{}for {range}:\n", "  ".repeat(depth));
            }
            let tab = "  ".repeat(loops.len());
            free(&format!(
                "{text}{tab}for l in 0..8:\n{tab}  x = load X[{at}, l]\n{tab}  s <- add(s, x) over l\n{tab}O[i, j, k] = s\n"
            ))
        };
        let nest = three(&["i in 0..8", "j in 0..8", "k in 0..8"], "i, j, k");
        assert_eq!(
            nest,
            three(&["k in 0..8", "j in 0..8", "i in 0..8"], "i, j, k")
        );
        assert_ne!(
            nest,
            three(&["i in 0..8", "j in 0..8", "k in 0..8"], "k, j, i")
        );
        let digits = "for i in 0..8:\n  for j in 0..8:\n    for g in 0..2:\n      for h in 0..4:\n        for l in 0..8:\n          x = load X[i, j, 4 * g + h, l]\n          s <- add(s, x) over l\n        O[i, j, 4 * g + h] = s\n";
        assert_eq!(nest, free(digits));
        let call = "sub row(p in 0..8) -> s:\n  for k in 0..8:\n    x = load X[p, k]\n    s <- add(s, x) over k\n";
        let called = |outer: usize| {
            free(&format!(
                "{call}for i in 0..{outer}:\n  for j in 0..8:\n    v = call row[X](j)\n    w = load W[i, j]\n    y = v * w\n    O[i, j] = y\n"
            ))
        };
        let plain = |outer: usize| {
            free(&format!(
                "for i in 0..{outer}:\n  for j in 0..8:\n    for k in 0..8:\n      x = load X[j, k]\n      s <- add(s, x) over k\n    w = load W[i, j]\n    y = s * w\n    O[i, j] = y\n"
            ))
        };
        for outer in [2, 3, 8] {
            assert_eq!(called(outer), plain(outer), "{outer}");
        }
    }

    /// A recurrence is told by what holds in the ranges of its places, so one that is read outside them is refused: here the
    /// test of the first turns at the cell that only a read outside reaches. The range itself says nothing.
    #[test]
    fn a_recurrence_read_outside_its_range_has_no_key() {
        let of = |cells: &str, before: &str, value: &str, at: &str| {
            format!(
                "sub walk(t in 0..20, i in 0..{cells}) -> z seed 0.5:\n  p = recur(t - 1, {before})\n  x = load X[t, i]\n  q = p * x\n  z = {value}\nfor i in 0..12:\n  w = call walk[X]({at})\n  O[i] = w\n"
            )
        };
        let why = "a recurrence read outside its range";
        let test = "i < 12 ? q : 0.0";
        for text in [
            of("12", "i + 1", test, "15, i"),
            of("12", "i + 1", test, "3, i"),
            of("40", "i + 1", "copy(q)", "15, i"),
            of("12", "i - 1", "0 <= i ? q : 0.0", "15, i"),
            of("12", "i", test, "15, i + 1"),
            of("12", "i", test, "20, i"),
        ] {
            untold(&text, why);
        }
        let sized = |cells: &str| of("N", "i", "copy(q)", "15, i").replace("i in 0..12:", cells);
        asked(&sized("i in 0..N:")).unwrap();
        asked(&sized("i in 0..M:")).unwrap_err();
        let plain = free(&of("12", "i", "copy(q)", "15, i"));
        for text in [
            of("12", "i", test, "15, i"),
            of("40", "i", "copy(q)", "15, i"),
        ] {
            assert_eq!(plain, free(&text), "{text}");
        }
        asked(&of("12", "min(i + 1, 11)", test, "15, i")).unwrap();
        asked(&of("12", "(i + 1) % 12", test, "15, i")).unwrap();
        // A range may follow the step, or a coordinate ahead of it. The test is settled inside it and turns outside.
        let step = |before: &str, value: &str, at: &str| {
            of("t + 1", before, value, at).replace("0..20", "0..12")
        };
        let cell = |before: &str, value: &str, at: &str| {
            format!(
                "sub walk(t in 0..12, i in 0..12, j in 0..i + 1) -> z seed 0.5:\n  p = recur(t - 1, {before})\n  x = load X[t, i, j]\n  q = p * x\n  z = {value}\nfor i in 0..12:\n  for j in 0..i + 1:\n    w = call walk[X]({at})\n    O[i, j] = w\n"
            )
        };
        for value in ["i <= t ? q : 0.0", "copy(q)"] {
            untold(&step("i", value, "11, i"), why);
            untold(&step("min(i, max(t - 1, 0))", value, "9, i"), why);
        }
        for value in ["j <= i ? q : 0.0", "copy(q)"] {
            untold(&cell("11 - i, j", value, "11, i, j"), why);
            untold(&cell("i, j", value, "11, 11 - i, j"), why);
        }
        let inside = |value: &str| free(&cell("i, j", value, "11, i, j"));
        assert_eq!(inside("j <= i ? q : 0.0"), inside("copy(q)"));
    }

    /// A range of a known length that starts at a trip around it is read from nought: so it is where the loop is read in
    /// digits too, in a sum, in a maximum and in a store. A start of another length, and one that is loaded, is no such.
    #[test]
    fn a_range_that_starts_at_a_trip_around_is_read_from_nought() {
        let folded = |op: &str, range: &str, at: &str, by: &str| {
            free(&format!(
                "for a in 0..16:\n  for k in {range}:\n    x = load X[{at}]\n    y = load Y[({at}) {by}]\n    v = x * y\n    s <- {op}(s, v) over k\n  O[a] = s\n"
            ))
        };
        let from = "640 * a..640 * a + 640";
        for op in ["add", "maximum"] {
            for by in ["// 128", "% 128"] {
                let whole = folded(op, "0..640", "640 * a + k", by);
                assert_eq!(folded(op, from, "k", by), whole, "{op} {by}");
                assert_ne!(
                    folded(op, "640 * a..640 * a + 639", "k", by),
                    whole,
                    "{op} {by}"
                );
                assert_ne!(
                    folded(op, "641 * a..641 * a + 640", "k", by),
                    whole,
                    "{op} {by}"
                );
            }
        }
        let stored = |range: &str, at: &str| {
            free(&format!(
                "for a in 0..16:\n  for k in {range}:\n    x = load X[({at}) // 128, ({at}) % 128]\n    O[({at}) // 128, ({at}) % 128] = x\n"
            ))
        };
        assert_eq!(stored(from, "k"), stored("0..640", "640 * a + k"));
        // Two loops of one fold, the one within from the trip around.
        let both = |range: &str, at: &str| {
            free(&format!(
                "for a in 0..16:\n  for k in {range} seed=false:\n    x = load X[({at}) // 128, ({at}) % 128]\n    s <- add(s, x) over a, k\nO[0] = s\n"
            ))
        };
        assert_ne!(both(from, "k"), both("0..640", "k"));
        // A loaded start says nothing of itself, as before.
        let loaded = "for a in 0..16:\n  i32 f = load F[a]\n  for k in f..f + 640:\n    x = load X[k // 128]\n    s <- add(s, x) over k\n  O[a] = s\n";
        untold(loaded, "a loop that may start below nought");
    }

    /// What a loop is read as follows from what each fold and each store reads by itself: the key is one whether they share
    /// the loop or not, though one of them alone reads the trip by its digits.
    #[test]
    fn a_loop_shared_by_folds_and_stores_is_one_with_a_loop_for_each() {
        let sum = |name: &str, value: &str| {
            format!("    {name}x = load {value}\n    {name} <- add({name}, {name}x) over k\n")
        };
        let store = "    w = load W[k]\n    P[256 * a + k] = w\n".to_string();
        let of = |loops: &[&[&String]], last: &str| {
            let mut text = String::from("for a in 0..4:\n");
            for stmts in loops {
                text += "  for k in 0..256:\n";
                stmts.iter().for_each(|stmt| text += stmt);
            }
            free(&format!("{text}  v = {last}\n  O[a] = v\n"))
        };
        let (s, t, u) = (
            sum("s", "X[a, k]"),
            sum("t", "Y[k / 128]"),
            sum("u", "Z[k % 128]"),
        );
        let apart = of(&[&[&s], &[&t]], "s * t");
        assert_eq!(apart, of(&[&[&s, &t]], "s * t"));
        assert_eq!(apart, of(&[&[&t, &s]], "s * t"));
        assert_ne!(apart, of(&[&[&s, &sum("t", "Y[k / 64]")]], "s * t"));
        let three = of(&[&[&s], &[&t], &[&u]], "s * t * u");
        for loops in [
            &[&[&s, &t, &u][..]][..],
            &[&[&u, &s], &[&t]],
            &[&[&t], &[&u, &s]],
        ] {
            assert_eq!(three, of(loops, "s * t * u"));
        }
        let beside = of(&[&[&store], &[&t]], "copy(t)");
        assert_eq!(beside, of(&[&[&store, &t]], "copy(t)"));
        assert_eq!(beside, of(&[&[&t, &store]], "copy(t)"));
        // A sum that reads the sum so far of another is no sum by itself.
        let running = "    r = s * 2.0\n    t <- add(t, r) over k\n".to_string();
        let whole = "    r = load Y[k / 128]\n    t <- add(t, r) over k\n".to_string();
        let text = |last: &String| {
            format!("for a in 0..4:\n  for k in 0..256:\n{s}{last}  v = s * t\n  O[a] = v\n")
        };
        asked(&text(&whole)).unwrap();
        assert_ne!(asked(&text(&running)).ok(), asked(&text(&whole)).ok());
        // Two stores, each in a loop of its own and one loop around both.
        let two = "for a in 0..4:\n  for b in 0..256:\n    x = load X[b]\n    O[256 * a + b] = x\nfor c in 0..256:\n  y = load Y[c / 128]\n  P[c] = y\n";
        let one = "for b in 0..256:\n  x = load X[b]\n  for a in 0..4:\n    O[256 * a + b] = x\n  y = load Y[b / 128]\n  P[b] = y\n";
        assert_eq!(free(two), free(one));
        assert_ne!(free(two), free(&one.replace("/ 128", "/ 64")));
    }
}
