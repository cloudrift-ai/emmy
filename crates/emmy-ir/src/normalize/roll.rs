//! Copies rolled into one loop: a chain of steps that are one step taken again is one recurrence.
//!
//! Fusion joins a region as subroutines that call each other. A state of a chain is a subroutine whose value the next
//! step reads, or a value the kernel stores; what stands between two states is inside the step. A link is a state
//! written with what stands between it and the state before expanded, so that it calls that state and, beside it,
//! only what is no state and computed of none: the inputs of the chain, which every step may read. A step may hold
//! several states in turn; then every second or third of them is a link. Where a run of links is one body with one
//! whole number in it, the run is a recurrence: its step that body, its seed the state ahead of the run, and a call
//! of the k-th link a call of the recurrence at step k. Written out instead, a chain that reads the state before at
//! two cells doubles at every link.
//!
//! Links are one body with one whole number in it where their texts are the same once every name is replaced by the
//! order it is first met in, the call of the state before by a read of the recurrence, and every whole number on a
//! coordinate by a hole: in the index of a load, an argument, a test, a range and the extent of a loop. The numbers
//! of each hole move by one stride from link to link, and the step holds the start and the stride there. A link at an
//! end of a run whose number left its text is told by the key of the kernel that stores it.
//!
//! A chain inside the step of another is rolled first, and the recurrences that leaves, one a step, are one with the
//! step among its cells. What is not rolled here stays written out: a link that differs outside its holes, a step
//! that reads cells its state does not have, statements of the kernel itself that store nothing, and a chain that
//! computes no state twice.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::extend_simplify_ctx;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx, parse};
use crate::field::{Exprs, SubroutineRef};
use crate::statement::*;
use crate::{Name, Result};

/// The coordinate a rolled chain counts its steps by.
const STEP: &str = "t";

fn key(sub: &Arc<Subroutine>) -> usize {
    Arc::as_ptr(sub) as usize
}

/// Whether `sub` is a plain value of its parameters: no recurrence, and no value of a step of one.
fn plain(sub: &Subroutine) -> bool {
    sub.seed.is_none() && sub.open.is_none()
}

/// The subroutines `body` reaches, each once: what its own statements and its seed call, and its place in the order they
/// are met in, which is the order of the input.
type Called = HashMap<usize, (Arc<Subroutine>, Vec<Arc<Subroutine>>, usize)>;

fn met(sub: &Arc<Subroutine>, found: &mut Called) {
    if found.contains_key(&key(sub)) {
        return;
    }
    let mut called = calls_of(&sub.body);
    if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
        called.push(seed.clone());
    }
    let place = found.len();
    found.insert(key(sub), (sub.clone(), called.clone(), place));
    for sub in &called {
        met(sub, found);
    }
}

fn reached(body: &Body) -> Called {
    let mut found = Called::new();
    for sub in calls_of(body) {
        met(&sub, &mut found);
    }
    found
}

/// What the statements of `body` call, each once in the order they are met in.
fn calls_of(body: &Body) -> Vec<Arc<Subroutine>> {
    let mut called: Vec<Arc<Subroutine>> = Vec::new();
    for stmt in body.iter_stmts() {
        let Statement::Call(call) = &*stmt else {
            continue;
        };
        for sub in std::iter::once(&call.target).chain(&call.recur) {
            if !called.iter().any(|held| Arc::ptr_eq(held, &sub.0)) {
                called.push(sub.0.clone());
            }
        }
    }
    called
}

/// What a hole holds in the step: the number, or the sum that moves with the step.
type Number<'a> = &'a mut dyn FnMut(i64) -> Expression;

/// `given`, a coordinate, a test or what they are made of, with each whole number in it what `number` gives for that
/// hole. A sum has one hole, its offset, met behind its terms, and a sum of no offset has the offset zero: the first
/// chunk of a buffer is read at `i` where the next is read at `i + 4`. A term is asked the same of what it is made
/// of, so a factor, a divisor and a bound are holes too.
fn filled(given: &Expression, number: Number) -> Expression {
    /// The terms of the sum `e`, each with whether it is taken away, and its offset; `None` past what a number holds.
    fn sum(
        e: &Expression,
        away: bool,
        terms: &mut Vec<(bool, Expression)>,
        offset: i64,
    ) -> Option<i64> {
        if let Some(held) = e.int_literal() {
            return match away {
                true => offset.checked_sub(held),
                false => offset.checked_add(held),
            };
        }
        match e.as_binary() {
            Some((Operation::Add, left, right)) => {
                let offset = sum(left, away, terms, offset)?;
                sum(right, away, terms, offset)
            }
            Some((Operation::Subtract, left, right)) => {
                let offset = sum(left, away, terms, offset)?;
                sum(right, !away, terms, offset)
            }
            _ => {
                terms.push((away, e.clone()));
                Some(offset)
            }
        }
    }
    if ExprClass::Index.check(given).is_err() {
        return given.clone();
    }
    let mut terms = Vec::new();
    let Some(offset) = sum(given, false, &mut terms, 0) else {
        return given.clone();
    };
    let terms: Vec<(bool, Expression)> = (terms.into_iter())
        .map(|(away, term)| (away, term.map_children(&mut |held| filled(held, number))))
        .collect();
    let offset = number(offset);
    // The offset stands behind the terms, or ahead of them where the first is taken away.
    let ahead = terms.first().is_none_or(|(away, _)| *away);
    let start = ahead.then(|| offset.clone());
    let made = terms
        .into_iter()
        .fold(start, |made, (away, term)| match made {
            None => Some(term),
            Some(made) => {
                let operation = match away {
                    true => Operation::Subtract,
                    false => Operation::Add,
                };
                Some(Expression::binary(operation, made, term))
            }
        })
        .expect("an offset or a term");
    match ahead {
        true => made,
        false => plus(made, &offset),
    }
}

/// `sum` and `offset`: the sum itself where that is zero, and a difference where it is below.
fn plus(sum: Expression, offset: &Expression) -> Expression {
    match offset.as_literal().and_then(|lit| lit.value.int()) {
        Some(0) => sum,
        Some(below @ ..0) => Expression::binary(Operation::Subtract, sum, Expression::int(-below)),
        _ => Expression::binary(Operation::Add, sum, offset.clone()),
    }
}

/// What a call of a step is read as, given its arguments: `None` for one that stays the call it is.
pub(super) type Read<'a> = &'a dyn Fn(&Call, &[Expression]) -> Option<Statement>;

/// `written` as a step: each whole number on a coordinate what `number` gives for that hole, in the order the holes are met,
/// and each call what `read` makes of it. `extent` gives a loop its extent and, where that moves with the step, the end of
/// its range; `None` where the loop takes no trip.
fn as_step(
    written: &Body,
    read: Read,
    number: Number,
    extent: &mut dyn FnMut(i64) -> Option<(i64, Option<Expression>)>,
) -> Option<Body> {
    let mut stmts = Vec::with_capacity(written.len());
    for stmt in written.stmts() {
        let own = match &**stmt {
            Statement::Load(_)
            | Statement::Recur(_)
            | Statement::Select(_)
            | Statement::Cond(_)
            | Statement::Call(_) => {
                let own = Statement::map_expressions(stmt, &mut |given| filled(given, number));
                match &*own {
                    Statement::Call(call) => {
                        read(call, &call.args).map_or_else(|| own.clone(), Arc::new)
                    }
                    _ => own,
                }
            }
            Statement::Loop(l) => {
                let ranged = Statement::map_expressions(stmt, &mut |given| filled(given, number));
                match (l.axis.extent.as_static(), &l.range) {
                    (Some(trips), range) => {
                        let (fixed, end) = extent(trips)?;
                        let Statement::Loop(ranged) = &*ranged else {
                            unreachable!("a loop stays a loop")
                        };
                        let moved = match (end, range) {
                            (None, _) => ranged.range.clone(),
                            (Some(end), None) => Some((Expression::int(0), end)),
                            // A loop with a range whose extent moves is no loop of a step.
                            (Some(_), Some(_)) => return None,
                        };
                        Arc::new(Statement::Loop(Loop {
                            axis: Axis::new(
                                l.axis.name.as_str(),
                                Dim::static_(fixed),
                                l.axis.window.clone(),
                            ),
                            range: moved,
                            ..ranged.clone()
                        }))
                    }
                    (None, _) => ranged,
                }
            }
            _ => stmt.clone(),
        };
        let nested = own.nested();
        stmts.push(match nested.is_empty() {
            true => own,
            false => {
                let mut inner = Vec::with_capacity(nested.len());
                for held in &nested {
                    inner.push(as_step(held, read, number, extent)?);
                }
                super::with_bodies(&own, inner)
            }
        });
    }
    Some(Body::new(stmts))
}

/// A read of the state before at `args`, told apart from the reads of the values of a step by `which`.
fn mark(which: usize, name: Name, args: &[Expression]) -> Statement {
    Statement::Recur(Recur {
        name,
        args: std::iter::once(Expression::int(which as i64))
            .chain(args.iter().cloned())
            .collect(),
    })
}

/// A subroutine's text with every hole empty, and the numbers of its holes.
pub(super) type Shape = (String, Vec<i64>);

/// What tells two links apart but for their whole numbers: the parameters of `sub` and the statements `written` read as a
/// step with every hole empty, its names by the order they are first met in; and the numbers of its holes, those of the
/// extents of its loops among them. A call of what `marked` gives a number is told by that number. `cells` says whether the extents of the
/// parameters are part of the text: what stands between two states may grow with the step, as the rows of a triangle do.
pub(super) fn shape(
    sub: &Arc<Subroutine>,
    written: &Body,
    cells: bool,
    marked: &dyn Fn(&Arc<Subroutine>) -> Option<usize>,
) -> Option<Shape> {
    let numbers = std::cell::RefCell::new(Vec::new());
    let read = as_step(
        written,
        &|call, args| marked(&call.target.0).map(|which| mark(which, call.name, args)),
        &mut |number| {
            numbers.borrow_mut().push(number);
            Expression::int(0)
        },
        &mut |trips| {
            numbers.borrow_mut().push(trips);
            Some((1, None))
        },
    )?;
    let mut names = HashSet::new();
    crate::identity::named(&read, &mut names, &mut HashSet::new());
    names.extend(sub.params());
    names.insert(sub.result);
    // Its text holds the subroutines it calls: a name of its own is told apart from the same name inside one of those.
    let own: HashMap<Name, Name> = (names.into_iter())
        .map(|name| (name, Name::new(&format!("{name}__own"))))
        .collect();
    let read = (read.stmts().iter()).map(|stmt| Statement::rename(stmt, &own));
    let read = Body::new(read.collect());
    let params: Vec<String> = (sub.axes.iter())
        .map(|axis| match cells {
            true => format!("{} in {}", own[&axis.name], axis.extent.expression.text()),
            false => own[&axis.name].to_string(),
        })
        .collect();
    let text = crate::text::body_text(&read).ok()?;
    let text = format!("({}) -> {}\n{text}", params.join(", "), own[&sub.result]);
    let names = own.into_values().collect();
    Some((
        crate::identity::renamed(&text, &names, &[]).0,
        numbers.into_inner(),
    ))
}

/// The start and the stride of each hole of the bodies `shapes`, the first of them at place zero; `None` where they are no one body
/// whose numbers move by one stride each.
pub(super) fn strides(shapes: &[Shape]) -> Option<Vec<(i64, i64)>> {
    let [(text, first), (_, second), ..] = shapes else {
        return None;
    };
    let strides: Vec<(i64, i64)> = (first.iter().zip(second))
        .map(|(first, second)| (*first, second - first))
        .collect();
    (shapes.iter().enumerate())
        .all(|(at, shape)| moved(shape, text, &strides, at))
        .then_some(strides)
}

/// Whether the body of `shape` is the one of `text`, its numbers `strides` at the place `at`.
pub(super) fn moved(shape: &Shape, text: &str, strides: &[(i64, i64)], at: usize) -> bool {
    let (other, numbers) = shape;
    other == text
        && numbers.len() == strides.len()
        && (numbers.iter().zip(strides))
            .all(|(number, (first, stride))| *number == first + at as i64 * stride)
}

/// One body taken at several places in a row: `written` as it is at the first of them, which is the place `base`, and
/// where each hole starts there and how it moves.
#[derive(Clone)]
pub(super) struct Taken {
    pub(super) written: Body,
    pub(super) strides: Vec<(i64, i64)>,
    pub(super) base: i64,
}

impl Taken {
    /// The holes in order, each as its number at place zero and its stride.
    fn holes(&self) -> impl FnMut() -> (i64, i64) + '_ {
        let mut at = 0;
        move || {
            let (first, stride) = self.strides[at];
            at += 1;
            (first - self.base * stride, stride)
        }
    }

    /// The body over the coordinate `place`, which takes `count` places from zero. `None` where a loop cannot hold an
    /// extent that moves.
    pub(super) fn over(&self, place: Name, count: usize, read: Read) -> Option<Body> {
        let next = std::cell::RefCell::new(self.holes());
        let next = || (next.borrow_mut())();
        let moving = |start: i64, stride: i64| {
            let place = Expression::var(place.as_str());
            let moved = match stride.abs() {
                1 => place,
                by => Expression::binary(Operation::Multiply, Expression::int(by), place),
            };
            match stride {
                0 => Expression::int(start),
                1.. => plus(moved, &Expression::int(start)),
                _ => Expression::binary(Operation::Subtract, Expression::int(start), moved),
            }
        };
        as_step(
            &self.written,
            read,
            &mut |_| {
                let (start, stride) = next();
                moving(start, stride)
            },
            &mut |_| {
                let (start, stride) = next();
                let last = start + stride * (count as i64 - 1);
                let fixed = start.max(last);
                (start.min(last) >= 0 && fixed > 0)
                    .then(|| (fixed, (stride != 0).then(|| moving(start, stride))))
            },
        )
    }

    /// The body at the one place `at`, each read of the state before and of a value of the step marked.
    pub(super) fn at(&self, at: i64, read: Read) -> Option<Body> {
        let next = std::cell::RefCell::new(self.holes());
        let next = || {
            let (start, stride) = (next.borrow_mut())();
            start + at * stride
        };
        as_step(
            &self.written,
            read,
            &mut |_| Expression::int(next()),
            &mut |_| Some((next(), None)).filter(|(trips, _)| *trips > 0),
        )
    }
}

/// Whether every read of the state before by the link `written` is at a cell that state has. A coordinate as long as the
/// state's is inside it at any size, so an extent that is no number is read by that alone.
fn reads_its_cells(link: &Arc<Subroutine>, written: &Body, before: &Arc<Subroutine>) -> bool {
    fn within(
        body: &Body,
        ctx: &SimplifyCtx,
        axes: &HashMap<Name, &Dim>,
        before: &Arc<Subroutine>,
    ) -> bool {
        body.stmts().iter().all(|stmt| match &**stmt {
            Statement::Call(call) if Arc::ptr_eq(&call.target.0, before) => {
                call.args.len() == before.axes.len()
                    && call.args.iter().zip(before.axes.iter()).all(|(arg, axis)| {
                        let whole = arg.as_var().and_then(|name| axes.get(name));
                        if whole.is_some_and(|extent| **extent == axis.extent) {
                            return true;
                        }
                        match (arg.range(ctx), axis.extent.as_static()) {
                            (Some(range), Some(extent)) => {
                                range.lo >= 0 && range.hi < i128::from(extent)
                            }
                            _ => false,
                        }
                    })
            }
            Statement::Loop(l) => {
                let mut axes = axes.clone();
                match l.range {
                    None => axes.insert(l.axis.name, &l.axis.extent),
                    Some(_) => axes.remove(&l.axis.name),
                };
                within(&l.body, &extend_simplify_ctx(ctx, &l.axis), &axes, before)
            }
            _ => (stmt.nested().iter()).all(|inner| within(inner, ctx, axes, before)),
        })
    }
    let ctx = (link.axes.iter()).fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    let axes = link
        .axes
        .iter()
        .map(|axis| (axis.name, &axis.extent))
        .collect();
    within(written, &ctx, &axes, before)
}

/// The cells the loads of `body` read under the loops `axes`: along each dimension of a buffer the least and the greatest.
fn cells_read(body: &Body, axes: &[Arc<Axis>]) -> HashMap<(Name, usize), Interval> {
    fn read(body: &Body, ctx: &SimplifyCtx, out: &mut HashMap<(Name, usize), Interval>) {
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Load(load) => {
                    for (at, index) in load.index.iter().enumerate() {
                        if let Some(range) = index.range(ctx) {
                            let held = out.entry((load.input, at)).or_insert(range);
                            *held = held.hull(range);
                        }
                    }
                }
                Statement::Loop(l) => read(&l.body, &extend_simplify_ctx(ctx, &l.axis), out),
                _ => (stmt.nested().iter()).for_each(|inner| read(inner, ctx, out)),
            }
        }
    }
    let ctx = (axes.iter()).fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    let mut out = HashMap::new();
    read(body, &ctx, &mut out);
    out
}

/// Whether every cell `body` reads is one its buffer has, by those that `others` read, each under the loops `axes`: none is below
/// nought, or below theirs, and none is past theirs. A load runs where a test throws its value away too, and the key of a kernel does
/// not tell which cells it reads.
pub(super) fn reads_cells_there_are(body: &Body, others: &[&Body], axes: &[Arc<Axis>]) -> bool {
    let known: Vec<_> = others.iter().map(|other| cells_read(other, axes)).collect();
    cells_read(body, axes).iter().all(|(at, range)| {
        (known.iter().filter_map(|cells| cells.get(at)))
            .copied()
            .reduce(Interval::hull)
            .is_some_and(|held| range.lo >= held.lo.min(0) && range.hi <= held.hi)
    })
}

/// A value the kernel stores: its buffer, the value as a subroutine of its cell, and the cell it is stored at. The last
/// state of a chain may be read by no step and stored alone, and a state that is read may be stored too.
struct Stored {
    output: Name,
    value: Arc<Subroutine>,
    at: Exprs,
}

/// The values the statements of `body` store, each of a buffer it stores once. One that is a subroutine `body` reaches is
/// that object.
fn stored(body: &Body) -> Result<Vec<Stored>> {
    /// What a plain subroutine is but for the names in it: its text, its numbers, and the objects it calls.
    fn told(sub: &Arc<Subroutine>) -> Option<(Shape, Vec<usize>)> {
        let called = calls_of(&sub.body).iter().map(key).collect();
        Some((shape(sub, &sub.body, true, &|_| Some(0))?, called))
    }
    let mut subs: Vec<_> = reached(body).into_values().collect();
    if subs.is_empty() {
        return Ok(Vec::new());
    }
    subs.sort_by_key(|(_, _, place)| *place);
    let mut held = HashMap::new();
    for (sub, _, _) in subs.into_iter().filter(|(sub, _, _)| plain(sub)) {
        if let Some(told) = told(&sub) {
            held.entry(told).or_insert(sub);
        }
    }
    let mut out = Vec::new();
    for write in body.writes() {
        let Statement::Write(write) = &**write.stmt() else {
            continue;
        };
        if let Some((value, at)) = super::plain::stored_subroutine(body, write.output)? {
            let same = told(&value).and_then(|told| held.get(&told).cloned());
            out.push(Stored {
                output: write.output,
                value: same.unwrap_or(value),
                at,
            });
        }
    }
    Ok(out)
}

/// `body`, a kernel, with each value of `stored` that is one of `links` stored by a call of it, and what alone computed it
/// gone.
fn stored_by_calls(body: &Body, stored: &[Stored], links: &[Arc<Subroutine>]) -> Body {
    let mut taken: HashSet<Name> = body.defined().iter().copied().collect();
    let mut any = false;
    let out = body.map(&mut |stmt| {
        let Statement::Write(write) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        let store = (stored.iter()).find(|store| {
            store.output == write.output && links.iter().any(|link| Arc::ptr_eq(link, &store.value))
        });
        let Some(store) = store else {
            return Some(vec![stmt.clone()]);
        };
        let name = (0..)
            .map(|at| Name::new(&format!("{}__s{at}", write.values[0])))
            .find(|name| !taken.contains(name))
            .expect("a name is free");
        taken.insert(name);
        any = true;
        let write = Statement::Write(Write {
            values: Arc::from([name]),
            ..write.clone()
        });
        Some(vec![
            Call::of(name, &store.value, store.at.clone()),
            Arc::new(write),
        ])
    });
    match any {
        true => super::once::unread_dropped(&out),
        false => out,
    }
}

/// The subroutines `sub` reaches, itself not among them, by their keys.
fn reach(
    sub: &Arc<Subroutine>,
    found: &Called,
    known: &mut HashMap<usize, Arc<HashSet<usize>>>,
) -> Arc<HashSet<usize>> {
    if let Some(held) = known.get(&key(sub)) {
        return held.clone();
    }
    let mut all = HashSet::new();
    for called in found
        .get(&key(sub))
        .into_iter()
        .flat_map(|(_, called, _)| called)
    {
        all.insert(key(called));
        all.extend(reach(called, found, known).iter().copied());
    }
    let all = Arc::new(all);
    known.insert(key(sub), all.clone());
    all
}

/// The states `sub` may stand on as a step of a chain: the nearest subroutines of its parameters through which alone
/// `sub` and what stands between the two reach anything older that is a state or computed of one. A step may read
/// several, none through another: a first step adds what the chain starts from to what it adds itself, and which of the two
/// is the state only the next step tells. After these come the nearest for a step that also reads what the chain starts
/// from: a state with none behind it is an input to them. Read off the calls alone: nothing is written out, and whether
/// the link reads cells that state has is not asked here.
fn states_before(
    sub: &Arc<Subroutine>,
    found: &Called,
    known: &mut HashMap<usize, Arc<HashSet<usize>>>,
) -> Vec<Arc<Subroutine>> {
    if !plain(sub) {
        return Vec::new();
    }
    let all = reach(sub, found, known);
    let alike = |other: &Arc<Subroutine>| {
        plain(other)
            && other.axes.len() == sub.axes.len()
            && other
                .axes
                .iter()
                .zip(sub.axes.iter())
                .all(|(ours, theirs)| ours.extent == theirs.extent)
    };
    let mut states: Vec<(usize, &Arc<Subroutine>)> = (all.iter())
        .filter_map(|at| found.get(at).map(|(other, _, _)| other))
        .filter(|other| alike(other))
        .map(|other| (reach(other, found, known).len(), other))
        .collect();
    // What may be a state, and what is computed of one. Any other subroutine is an input of the chain, which every step
    // may read: the rows of a chunk, one for each step.
    let alike: HashSet<usize> = states.iter().map(|(_, other)| key(other)).collect();
    // What the chain starts from is a state with none behind it.
    let later: HashSet<usize> = (alike.iter().copied())
        .filter(|at| {
            let (state, _, _) = &found[at];
            !reach(state, found, known).is_disjoint(&alike)
        })
        .collect();
    // The nearest first: the one that reaches the most.
    states.sort_by_key(|(reached, other)| (std::cmp::Reverse(*reached), other.name));
    let mut out: Vec<Arc<Subroutine>> = Vec::new();
    for moving in [alike, later] {
        let of_a_state: HashSet<usize> = (all.iter())
            .filter(|at| {
                moving.contains(at)
                    || found
                        .get(at)
                        .is_some_and(|(sub, _, _)| !reach(sub, found, known).is_disjoint(&moving))
            })
            .copied()
            .collect();
        let mut nearest: Vec<Arc<Subroutine>> = Vec::new();
        for (_, state) in &states {
            if (nearest.iter()).any(|held| reach(held, found, known).contains(&key(state))) {
                continue;
            }
            let older = reach(state, found, known);
            let between = |at: &usize| *at != key(state) && !older.contains(at);
            let alone = std::iter::once(&key(sub))
                .chain(all.iter().filter(|at| between(at)))
                .filter_map(|at| found.get(at))
                .all(|(_, called, _)| {
                    (called.iter())
                        .all(|next| !older.contains(&key(next)) || !of_a_state.contains(&key(next)))
                });
            if alone {
                nearest.push((*state).clone());
            }
        }
        out.extend(nearest);
    }
    let mut met = HashSet::new();
    out.retain(|state| met.insert(key(state)));
    out
}

/// What `sub` computes from `state` on, told by its own statements and by what it calls: a number that two links of one
/// step share. What `state` reaches too is an input of the chain, told by the object it is where `inputs` says so: the second
/// part of a step may read a value its first part computed, which is another one in every step. Nothing is written out, so it is
/// asked of links whose state is far too.
fn skeleton(
    sub: &Arc<Subroutine>,
    state: &Arc<Subroutine>,
    older: &HashSet<usize>,
    inputs: bool,
    found: &Called,
    own: &mut HashMap<usize, String>,
    known: &mut HashMap<usize, u64>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    if let Some(held) = known.get(&key(sub)) {
        return *held;
    }
    let mut told = std::collections::hash_map::DefaultHasher::new();
    if older.contains(&key(sub)) {
        inputs.then(|| key(sub)).hash(&mut told);
    } else if !Arc::ptr_eq(sub, state) {
        own.entry(key(sub))
            .or_insert_with(|| {
                shape(sub, &sub.body, false, &|_| Some(0))
                    .unwrap_or_default()
                    .0
            })
            .hash(&mut told);
        for called in (found.get(&key(sub)))
            .into_iter()
            .flat_map(|(_, called, _)| called)
        {
            skeleton(called, state, older, inputs, found, own, known).hash(&mut told);
        }
    }
    let told = told.finish();
    known.insert(key(sub), told);
    told
}

/// How many links the longest chain on `sub` has, each standing on the one before.
fn depth(
    sub: &Arc<Subroutine>,
    after: &HashMap<usize, Vec<Arc<Subroutine>>>,
    known: &mut HashMap<usize, usize>,
) -> usize {
    if let Some(held) = known.get(&key(sub)) {
        return *held;
    }
    let on = after.get(&key(sub)).into_iter().flatten();
    let deep = on
        .map(|sub| 1 + depth(sub, after, known))
        .max()
        .unwrap_or(0);
    known.insert(key(sub), deep);
    deep
}

/// A run of links that are one step: the state ahead of it, the links in order, the step they are, and which of the links are
/// that step as they are written. A link ahead of those or behind them is the step at its place, written another way.
struct Run {
    seed: Arc<Subroutine>,
    links: Vec<Arc<Subroutine>>,
    step: Taken,
    written: std::ops::Range<usize>,
    /// How many subroutines of the state's parameters a step has.
    period: usize,
}

impl Run {
    /// The state ahead of the link `at`.
    fn before(&self, at: usize) -> &Arc<Subroutine> {
        match at {
            0 => &self.seed,
            at => &self.links[at - 1],
        }
    }

    /// The run with `link` ahead of its links, over the state `seed`.
    fn starts_at(&mut self, link: Arc<Subroutine>, seed: Arc<Subroutine>) {
        self.links.insert(0, link);
        self.seed = seed;
        self.step.base += 1;
        self.written = self.written.start + 1..self.written.end + 1;
    }
}

/// Links in a row that may be one step, by what each computes and calls alone.
struct Candidate {
    /// The state ahead of the first link, and the links.
    states: Vec<Arc<Subroutine>>,
    period: usize,
    /// How many subroutines a step holds.
    size: usize,
}

/// The chains of the subroutines a kernel reaches.
struct Chains {
    found: Called,
    known: HashMap<usize, Arc<HashSet<usize>>>,
    /// The links that stand on each state, and the states each link may stand on.
    after: HashMap<usize, Vec<Arc<Subroutine>>>,
    before: HashMap<usize, Vec<Arc<Subroutine>>>,
    /// What calls each subroutine, and what the kernel's own statements call or store.
    callers: HashMap<usize, Vec<usize>>,
    kernel: HashSet<usize>,
    /// A link written out over the state before it, with what tells it from another: made once.
    links: HashMap<(usize, usize), Option<(Body, Shape)>>,
}

impl Chains {
    fn of(body: &Body, stored: &[Stored]) -> Chains {
        let mut found = reached(body);
        for store in stored {
            met(&store.value, &mut found);
        }
        let mut callers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (at, (_, called, _)) in &found {
            for sub in called {
                callers.entry(key(sub)).or_default().push(*at);
            }
        }
        let own = calls_of(body);
        let values = stored.iter().map(|store| &store.value);
        Chains {
            kernel: own.iter().chain(values).map(key).collect(),
            callers,
            found,
            known: HashMap::new(),
            after: HashMap::new(),
            before: HashMap::new(),
            links: HashMap::new(),
        }
    }

    /// The subroutines `sub` reaches, and `sub`.
    fn upto(&mut self, sub: &Arc<Subroutine>) -> HashSet<usize> {
        let mut all = (*reach(sub, &self.found, &mut self.known)).clone();
        all.insert(key(sub));
        all
    }

    /// `link` with what stands between it and `before` written into it, its reads of that state and of what the state
    /// reads left as calls; and what tells it from another link.
    fn link(&mut self, link: &Arc<Subroutine>, before: &Arc<Subroutine>) -> Option<(Body, Shape)> {
        let at = (key(link), key(before));
        if !self.links.contains_key(&at) {
            let kept = self.upto(before);
            let written = super::plain::expand_calls_but(&link.body, kept).ok();
            let made = written.and_then(|written| {
                let state = |sub: &Arc<Subroutine>| Arc::ptr_eq(sub, before).then_some(0);
                let shape = shape(link, &written, true, &state)?;
                Some((written, shape))
            });
            self.links.insert(at, made);
        }
        self.links[&at].clone()
    }

    /// Whether `run` computes a state more than once where it is written out: a step reads the state before twice or at another
    /// cell than its own, or something beside the next step reads a state. One function taken again and again of one cell is
    /// the operations it is, as `x * x * x` is, and a sum of so many terms is that sum.
    fn walks(&mut self, run: &Run) -> bool {
        let link = &run.links[0];
        let reads: Vec<Arc<Statement>> = (run.step.written.iter_stmts().into_iter())
            .filter(|stmt| match &**stmt {
                Statement::Call(call) => Arc::ptr_eq(&call.target.0, &run.seed),
                _ => false,
            })
            .collect();
        let own = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Call(call) => (call.args.iter().zip(link.axes.iter())).all(|(at, axis)| {
                at.as_var() == Some(&axis.name)
                    || (at.is_zero() && axis.extent.as_static() == Some(1))
            }),
            _ => false,
        };
        if reads.len() != 1 || !own(&reads[0]) {
            return true;
        }
        (run.links.windows(2)).any(|pair| {
            let step = self.upto(&pair[1]);
            let callers = self.callers.get(&key(&pair[0]));
            self.kernel.contains(&key(&pair[0]))
                || callers.is_some_and(|callers| callers.iter().any(|at| !step.contains(at)))
        })
    }

    /// Every stretch of two links or more that may be one step.
    fn candidates(&mut self) -> Vec<Candidate> {
        // By their names, and two of one name in the order they are met in, which is the order of the input.
        let mut subs: Vec<(usize, Arc<Subroutine>)> = (self.found.values())
            .map(|(sub, _, place)| (*place, sub.clone()))
            .collect();
        subs.sort_by_key(|(place, sub)| (sub.name, *place));
        for (_, sub) in &subs {
            let states = states_before(sub, &self.found, &mut self.known);
            for state in &states {
                (self.after.entry(key(state)))
                    .or_default()
                    .push(sub.clone());
            }
            self.before.insert(key(sub), states);
        }
        let Chains {
            found,
            known,
            after,
            ..
        } = self;
        let mut deep: HashMap<usize, usize> = HashMap::new();
        let mut own: HashMap<usize, String> = HashMap::new();
        let mut skeletons: HashMap<(usize, usize, bool), u64> = HashMap::new();
        // What tells a link over the state before it.
        let mut skeleton = |sub: &Arc<Subroutine>, state: &Arc<Subroutine>, inputs: bool| {
            *(skeletons.entry((key(sub), key(state), inputs))).or_insert_with(|| {
                let older = reach(state, found, known);
                skeleton(
                    sub,
                    state,
                    &older,
                    inputs,
                    found,
                    &mut own,
                    &mut HashMap::new(),
                )
            })
        };
        let mut out = Vec::new();
        for (_, start) in &subs {
            if depth(start, after, &mut deep) < 2 {
                continue;
            }
            // The links from `start` on, each with its skeleton. What stands between two states may have their parameters and
            // stand on the first of them too, so several may stand on one: the next link is one of the skeleton of the link
            // before it where there is one, and of those the one the longest chain goes on from.
            let mut chain: Vec<(Arc<Subroutine>, u64)> = Vec::new();
            let mut held = start.clone();
            while let Some(on) = after.get(&key(&held)) {
                let last = chain.last().map(|(_, told)| *told);
                let next = (on.iter().rev())
                    .map(|sub| (sub.clone(), skeleton(sub, &held, false)))
                    .max_by_key(|(sub, told)| (Some(*told) == last, depth(sub, after, &mut deep)))
                    .expect("a state something stands on");
                held = next.0.clone();
                chain.push(next);
            }
            // A step of `period` subroutines of the state's parameters has a link at every `period`-th of the chain; the
            // other starts give the other places a link may stand at.
            for period in 1..=chain.len() / 2 {
                let steps: Vec<&[(Arc<Subroutine>, u64)]> = chain.chunks_exact(period).collect();
                let told = |at: usize| steps[at].iter().map(|(_, told)| *told);
                // Of several steps in a row that are one step, each alone is the link.
                let repeats = |at: usize| {
                    (1..period).filter(|by| period % by == 0).any(|by| {
                        (by..period).all(|place| steps[at][place].1 == steps[at][place - by].1)
                    })
                };
                let state = |at: usize| match at {
                    0 => start,
                    at => &steps[at - 1][period - 1].0,
                };
                let mut whole = |at: usize| skeleton(state(at + 1), state(at), true);
                let mut from = 0;
                while from < steps.len() {
                    let upto = (from + 1..steps.len())
                        .find(|at| !told(*at).eq(told(from)) || whole(*at) != whole(from))
                        .unwrap_or(steps.len());
                    if upto - from >= 2 && !repeats(from) {
                        let states: Vec<Arc<Subroutine>> =
                            (from..=upto).map(|at| state(at).clone()).collect();
                        out.push((states, period));
                    }
                    from = upto;
                }
            }
        }
        (out.into_iter())
            .map(|(states, period)| Candidate {
                size: reach(&states[1], found, known).len() - reach(&states[0], found, known).len(),
                states,
                period,
            })
            .collect()
    }

    /// The longest run of two links or more in the stretch `states`, the first of them where several are as long.
    fn run(&mut self, candidate: &Candidate) -> Option<Run> {
        let Candidate { states, period, .. } = candidate;
        let links: Vec<Option<(Body, Shape)>> = (1..states.len())
            .map(|at| self.link(&states[at], &states[at - 1]))
            .collect();
        let mut best: Option<Run> = None;
        let mut from = 0;
        while from + 1 < links.len() {
            let mut upto = from + 1;
            if let [Some((written, first)), Some((_, second))] = &links[from..from + 2]
                && let Some(strides) = strides(&[first.clone(), second.clone()])
            {
                let one = |at: usize| {
                    (links[at].as_ref())
                        .is_some_and(|(_, shape)| moved(shape, &first.0, &strides, at - from))
                };
                upto = (from + 2..links.len())
                    .find(|at| !one(*at))
                    .unwrap_or(links.len());
                // A link that reads a cell its state does not have is no link: the chain ends ahead of it, and one starts
                // on it. Asked of the links whose texts are one step alone, since the range of an index is the costly
                // question here.
                let count = best.as_ref().map_or(1, |run| run.links.len());
                if upto - from > count {
                    upto = (from..upto)
                        .find(|at| {
                            let (written, _) = links[*at].as_ref().expect("a link of the run");
                            !reads_its_cells(&states[at + 1], written, &states[*at])
                        })
                        .unwrap_or(upto);
                }
                if upto - from > count {
                    best = Some(Run {
                        seed: states[from].clone(),
                        links: states[from + 1..=upto].to_vec(),
                        step: Taken {
                            written: written.clone(),
                            strides,
                            base: 0,
                        },
                        written: 0..upto - from,
                        period: *period,
                    });
                }
            }
            from = upto.max(from + 1);
        }
        best
    }

    /// Whether links of `run` stand among the steps of `candidate`, no two of them in one step. Where a step holds two the run
    /// is a chain inside it.
    fn overlap(&mut self, run: &Run, candidate: &Candidate) -> bool {
        let held: Vec<usize> = (candidate.states.windows(2))
            .map(|pair| {
                let older = self.upto(&pair[0]);
                let within = self.upto(&pair[1]);
                (run.links.iter().map(key))
                    .filter(|link| within.contains(link) && !older.contains(link))
                    .count()
            })
            .collect();
        held.iter().any(|held| *held > 0) && held.iter().all(|held| *held < 2)
    }

    /// The run to roll next: one of the smallest step, so that a chain inside the step of another is rolled ahead of it. Of
    /// runs that overlap the longest is taken: two steps that are one another by chance stand in a longer chain.
    fn next(&mut self, every: &dyn Fn() -> bool) -> Option<Run> {
        let mut candidates = self.candidates();
        candidates.sort_by_key(|held| (held.size, std::cmp::Reverse(held.states.len())));
        let mut best: Option<Run> = None;
        for candidate in &candidates {
            let asked = match &best {
                None => true,
                Some(run) => {
                    candidate.states.len() > run.links.len() + 1 && self.overlap(run, candidate)
                }
            };
            if asked
                && let Some(run) = self.run(candidate)
                && (self.walks(&run) || every())
                && (best.as_ref()).is_none_or(|held| run.links.len() > held.links.len())
            {
                best = Some(run);
            }
        }
        let mut run = best?;
        self.extend(&mut run);
        Some(run)
    }

    /// The subroutines `period` states from `state` by `to`.
    fn away(
        to: &HashMap<usize, Vec<Arc<Subroutine>>>,
        state: &Arc<Subroutine>,
        period: usize,
    ) -> Vec<Arc<Subroutine>> {
        let mut at = vec![state.clone()];
        for _ in 0..period {
            let next = at
                .iter()
                .flat_map(|sub| to.get(&key(sub)).into_iter().flatten().cloned());
            at = next.collect();
        }
        at
    }

    /// `run` with each link at an end of it that is its step at that place, whatever its text: the first row of a triangle
    /// is one cell and has no loop, and the last one ends where the state does. Two values are one where they have one
    /// key as kernels that load the state before.
    ///
    /// A first step that starts from a buffer calls no state, so it is ahead of the run: it is the step where the step
    /// reading that buffer for the state is one with it.
    fn extend(&mut self, run: &mut Run) {
        let owner = run.links[0].clone();
        let (ahead, behind) = (self.before.clone(), self.after.clone());
        let of_state = |before: Arc<Subroutine>| {
            move |call: &Call, args: &[Expression]| {
                Arc::ptr_eq(&call.target.0, &before).then(|| back(call.name, args))
            }
        };
        let step_state = run.seed.clone();
        let step_reads = of_state(step_state.clone());
        // The first of `links`, each over the state before it, that is the step at the place `at`.
        let mut the_step = |links: Vec<[Arc<Subroutine>; 2]>, step: &Taken, at: i64| {
            if links.is_empty() {
                return None;
            }
            let taken = step.at(at, &step_reads)?;
            let next = step.at(if at < 0 { at + 1 } else { at - 1 }, &step_reads)?;
            let asked = value_key(&owner, taken.clone())?;
            links.into_iter().find(|[link, before]| {
                let mut same = |trips| Some((trips, None));
                let read = of_state(before.clone());
                self.link(link, before).is_some_and(|(written, _)| {
                    as_step(&written, &read, &mut Expression::int, &mut same)
                        .and_then(|body| value_key(link, body))
                        .is_some_and(|told| told == asked)
                        && reads_its_cells(link, &written, before)
                        && reads_cells_there_are(&taken, &[&next, &written], &owner.axes)
                })
            })
        };
        loop {
            let states = Chains::away(&ahead, &run.seed, run.period);
            let links = (states.into_iter()).map(|state| [run.seed.clone(), state]);
            let Some([link, state]) = the_step(links.collect(), &run.step, -1) else {
                break;
            };
            run.starts_at(link, state);
        }
        loop {
            let last = run.links[run.links.len() - 1].clone();
            let links = Chains::away(&behind, &last, run.period);
            let links = links.into_iter().map(|link| [link, last.clone()]);
            let count = run.links.len() as i64;
            let Some([link, _]) = the_step(links.collect(), &run.step, count) else {
                break;
            };
            run.links.push(link);
        }
        let start = run.seed.clone();
        let step = run.step.clone();
        let seed = (start.buffers.iter()).find_map(|buffer| {
            // The step computes at the type the start is read at: a sum of two f16 values is no f32 one.
            let dtype = (start.body.iter_stmts().iter()).find_map(|stmt| match &**stmt {
                Statement::Load(load) if load.input == *buffer => load.dtype,
                _ => None,
            });
            let load = |call: &Call, args: &[Expression]| {
                Arc::ptr_eq(&call.target.0, &step_state)
                    .then(|| load_of(*buffer, call.name, args, dtype))
            };
            let read = step.at(-1, &load)?;
            let every = read.iter_stmts().iter().any(|stmt| match &**stmt {
                Statement::Load(load) => load.input == *buffer && reads_every_cell(load, &owner),
                _ => false,
            });
            let first = step.at(0, &load)?;
            let same = every
                && reads_cells_there_are(&read, &[&first, &start.body], &owner.axes)
                && value_key(&owner, read)? == value_key(&start, start.body.clone())?;
            same.then(|| {
                let name = Name::new("_start");
                let cell: Vec<Expression> = (owner.params().iter())
                    .map(|name| Expression::var(name.as_str()))
                    .collect();
                let body = Body::new(vec![Arc::new(load_of(*buffer, name, &cell, dtype))]);
                Subroutine::new(name, owner.axes.clone(), body, name, None).ok()
            })?
        });
        if let Some(seed) = seed {
            run.starts_at(start, seed);
        }
    }
}

/// The buffer a step's read of the state before is a load of, where a step is read as a kernel.
const BACK: &str = "_back";

fn back(name: Name, args: &[Expression]) -> Statement {
    load_of(Name::from(BACK), name, args, None)
}

fn load_of(buffer: Name, name: Name, args: &[Expression], dtype: Option<DType>) -> Statement {
    Statement::Load(Load {
        names: Arc::from([name]),
        input: buffer,
        index: args.to_vec().into(),
        dtype,
        carried: Name::from(""),
    })
}

/// Whether `load` reads the buffer at the cell of `sub`: a buffer read so has every cell the state has.
fn reads_every_cell(load: &Load, sub: &Arc<Subroutine>) -> bool {
    load.index.len() == sub.axes.len()
        && (load.index.iter().zip(sub.axes.iter())).all(|(at, axis)| {
            at.as_var() == Some(&axis.name) || (at.is_zero() && axis.extent.as_static() == Some(1))
        })
}

/// The key of the value `written` computes over the cells of `sub`, as a kernel that stores it.
pub(super) fn value_key(
    sub: &Arc<Subroutine>,
    written: Body,
) -> Option<crate::fingerprint::Fingerprint> {
    /// How much work the key of one step may take. Loops of few trips are run whole, so a small step is no short one.
    const LIMIT: u64 = 2_000_000;
    let written = super::plain::expand_calls_but(&written, HashSet::new()).ok()?;
    let value = Subroutine::new(sub.name, sub.axes.clone(), written, sub.result, None).ok()?;
    let kernel = super::subroutines::nest(&value, super::subroutines::RETURN);
    crate::fingerprint::fingerprint(&kernel, &crate::fingerprint::by_name, LIMIT).ok()
}

/// A value a step computes beside its state that the rest of the kernel reads: the step's body of it, and the subroutine it is
/// at each link of the run that is written as the step.
struct Value {
    step: Taken,
    at: Vec<Arc<Subroutine>>,
}

/// The values of the steps of `run` that `body` reads outside them, each behind those it reads, and the step that reads them. A value is
/// told in every link by its place among the subroutines the link calls.
fn values(body: &Body, run: &Run) -> Option<(Taken, Vec<Value>)> {
    let found = reached(body);
    let mut known = HashMap::new();
    // What each link of the run computes of the state before, itself last.
    let mut steps: Vec<Vec<Arc<Subroutine>>> = Vec::new();
    for at in run.written.clone() {
        fn behind(
            sub: &Arc<Subroutine>,
            older: &HashSet<usize>,
            state: usize,
            found: &Called,
            known: &mut HashMap<usize, Arc<HashSet<usize>>>,
            out: &mut Vec<Arc<Subroutine>>,
        ) {
            let reads = |sub: &Arc<Subroutine>, known: &mut _| {
                key(sub) != state
                    && !older.contains(&key(sub))
                    && reach(sub, found, known).contains(&state)
            };
            if out.iter().any(|held| Arc::ptr_eq(held, sub)) || !reads(sub, known) {
                return;
            }
            for called in found
                .get(&key(sub))
                .into_iter()
                .flat_map(|(_, called, _)| called)
            {
                behind(called, older, state, found, known, out);
            }
            out.push(sub.clone());
        }
        let before = run.before(at);
        let older = reach(before, &found, &mut known);
        let mut out = Vec::new();
        behind(
            &run.links[at],
            &older,
            key(before),
            &found,
            &mut known,
            &mut out,
        );
        steps.push(out);
    }
    let count = steps[0].len();
    if steps.iter().any(|step| step.len() != count) {
        return None;
    }
    // Who reads each: a subroutine of the same step, or something else.
    let mut read: HashSet<usize> = calls_of(body).iter().map(key).collect();
    let within: HashMap<usize, usize> = (steps.iter().enumerate())
        .flat_map(|(at, step)| step.iter().map(move |sub| (key(sub), at)))
        .collect();
    for (at, (_, called, _)) in &found {
        for sub in called {
            if let Some(step) = within.get(&key(sub))
                && within.get(at) != Some(step)
            {
                read.insert(key(sub));
            }
        }
    }
    let places: Vec<usize> = (0..count.saturating_sub(1))
        .filter(|place| {
            let mut at = steps.iter().map(|step| &step[*place]);
            at.clone().any(|sub| read.contains(&key(sub)))
                && at.all(|sub| {
                    let axes = steps[0][*place].axes.iter().map(|axis| &axis.extent);
                    plain(sub) && sub.axes.iter().map(|axis| &axis.extent).eq(axes)
                })
        })
        .collect();
    if places.is_empty() {
        return None;
    }
    let mut taken = |place: usize| -> Option<Taken> {
        let mut first = None;
        let mut shapes = Vec::new();
        for (at, step) in run.written.clone().zip(&steps) {
            let before = run.before(at);
            let mut kept = (*reach(before, &found, &mut known)).clone();
            kept.insert(key(before));
            kept.extend(places.iter().map(|place| key(&step[*place])));
            let written = super::plain::expand_calls_but(&step[place].body, kept).ok()?;
            let marked = |sub: &Arc<Subroutine>| match Arc::ptr_eq(sub, before) {
                true => Some(0),
                false => (places.iter())
                    .position(|place| Arc::ptr_eq(sub, &step[*place]))
                    .map(|which| which + 1),
            };
            shapes.push(shape(&step[place], &written, true, &marked)?);
            first.get_or_insert(written);
        }
        Some(Taken {
            strides: strides(&shapes)?,
            written: first?,
            base: run.written.start as i64,
        })
    };
    let step = taken(count - 1)?;
    let mut out = Vec::new();
    for place in &places {
        out.push(Value {
            step: taken(*place)?,
            at: steps.iter().map(|step| step[*place].clone()).collect(),
        });
    }
    Some((step, out))
}

/// The subroutines of `body` that are `value` of the steps of `run` at a place no link of the run is written at, each with that
/// place: behind the last link, where a reader takes the value from the state the steps leave, and at the first, which reads what
/// the chain starts from. One is told by its key, as the ends of a run are ([`Chains::extend`]).
fn at_the_ends(body: &Body, run: &Run, value: &Value) -> Vec<(Arc<Subroutine>, i64)> {
    let found = reached(body);
    let mut known = HashMap::new();
    let mut upto = |sub: &Arc<Subroutine>| {
        let mut all = (*reach(sub, &found, &mut known)).clone();
        all.insert(key(sub));
        all
    };
    // The value with all it computes of the state before written into it.
    let mut whole = None;
    let mut shapes = Vec::new();
    for (at, sub) in run.written.clone().zip(&value.at) {
        let before = run.before(at);
        let read = |called: &Arc<Subroutine>| Arc::ptr_eq(called, before).then_some(0);
        let Ok(written) = super::plain::expand_calls_but(&sub.body, upto(before)) else {
            return Vec::new();
        };
        let Some(shape) = shape(sub, &written, true, &read) else {
            return Vec::new();
        };
        shapes.push(shape);
        whole.get_or_insert(written);
    }
    let (Some(written), Some(strides)) = (whole, strides(&shapes)) else {
        return Vec::new();
    };
    let base = run.written.start as i64;
    let whole = Taken {
        written,
        strides,
        base,
    };
    let one = &value.at[0];
    let state = run.before(run.written.start);
    let links: HashSet<usize> = run.links.iter().map(key).collect();
    let last = &run.links[run.links.len() - 1];
    let of_state = |state: &Arc<Subroutine>| {
        let state = state.clone();
        move |call: &Call, args: &[Expression]| {
            Arc::ptr_eq(&call.target.0, &state).then(|| back(call.name, args))
        }
    };
    let keyed = |written: Body| Some((value_key(one, written.clone())?, written));
    let behind = (whole.at(run.links.len() as i64, &of_state(state))).and_then(keyed);
    let from_the_start = |call: &Call, args: &[Expression]| {
        Arc::ptr_eq(&call.target.0, state).then(|| {
            Statement::Call(Call {
                name: call.name,
                target: SubroutineRef(run.seed.clone()),
                args: args.to_vec().into(),
                recur: None,
            })
        })
    };
    let first = (run.written.start > 0)
        .then(|| whole.at(0, &from_the_start))
        .flatten()
        .and_then(keyed);
    let buffers =
        |sub: &Arc<Subroutine>| -> HashSet<Name> { sub.buffers.iter().copied().collect() };
    let mut out = Vec::new();
    let mut subs: Vec<_> = found
        .values()
        .map(|(sub, _, place)| (*place, sub))
        .collect();
    subs.sort_by_key(|(place, _)| *place);
    for (_, sub) in subs {
        let extents = |sub: &Arc<Subroutine>| -> Vec<Dim> {
            sub.axes.iter().map(|axis| axis.extent.clone()).collect()
        };
        if !plain(sub)
            || links.contains(&key(sub))
            || value.at.iter().any(|held| Arc::ptr_eq(held, sub))
            || extents(sub) != extents(one)
            || buffers(sub) != buffers(one)
        {
            continue;
        }
        let reads = upto(sub);
        let (asked, kept, at) = match reads.contains(&key(last)) {
            true => (&behind, upto(last), run.links.len() as i64),
            false if reads.is_disjoint(&links) => (&first, HashSet::new(), 0),
            false => continue,
        };
        let Some((asked, there)) = asked else {
            continue;
        };
        let mut same = |trips| Some((trips, None));
        let told = (super::plain::expand_calls_but(&sub.body, kept).ok())
            .and_then(|written| as_step(&written, &of_state(last), &mut Expression::int, &mut same))
            .filter(|own| reads_cells_there_are(there, &[&whole.written, own], &one.axes))
            .and_then(|written| value_key(sub, written));
        if told.as_ref() == Some(asked) {
            out.push((sub.clone(), at));
        }
    }
    out
}

/// What a call of a subroutine becomes: a call of `target` with the number `at` put in ahead of the argument `behind`, naming the
/// recurrence `recur` where the target is a value of its steps.
#[derive(Clone)]
struct Place {
    target: Arc<Subroutine>,
    at: Option<i64>,
    behind: usize,
    recur: Option<Arc<Subroutine>>,
}

/// A body with the subroutines that became others: each call of one of `places` what its place says.
struct Calling {
    places: HashMap<usize, Place>,
    /// The subroutines made so far, each by the object it was: each is made once.
    made: HashMap<usize, Arc<Subroutine>>,
}

impl Calling {
    fn new(places: HashMap<usize, Place>) -> Calling {
        Calling {
            places,
            made: HashMap::new(),
        }
    }

    fn call(&self, name: Name, sub: &Arc<Subroutine>, args: &Exprs) -> Option<Arc<Statement>> {
        let place = self.places.get(&key(sub))?;
        let mut args = args.to_vec();
        if let Some(at) = place.at {
            args.insert(place.behind, Expression::int(at));
        }
        Some(Arc::new(Statement::Call(Call {
            name,
            target: SubroutineRef(place.target.clone()),
            args: args.into(),
            recur: place.recur.clone().map(SubroutineRef),
        })))
    }

    /// `body` with each such call, by its own statements and by the subroutines it reaches.
    fn body(&mut self, body: &Body) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            if let Some(call) = self.call(call.name, &call.target.0, &call.args) {
                return Ok(Some(call));
            }
            let target = self.sub(&call.target.0)?;
            let recur = match &call.recur {
                Some(recur) => Some(self.sub(&recur.0)?),
                None => None,
            };
            let same = Arc::ptr_eq(&target, &call.target.0)
                && (recur.iter().zip(&call.recur)).all(|(made, held)| Arc::ptr_eq(made, &held.0));
            Ok(Some(match same {
                true => stmt.clone(),
                false => Arc::new(Statement::Call(Call {
                    target: SubroutineRef(target),
                    recur: recur.map(SubroutineRef),
                    ..call.clone()
                })),
            }))
        })
    }

    /// `target`, none of `places`, with each such call in it and in its seed.
    fn sub(&mut self, target: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        if let Some(made) = self.made.get(&key(target)) {
            return Ok(made.clone());
        }
        let inner = self.body(&target.body)?;
        let seed = match &target.seed {
            Some(Seed::Value(seed)) => Some(Seed::Value(self.seed(seed)?)),
            other => other.clone(),
        };
        let made = target.with_parts(target.axes.clone(), inner, seed)?;
        self.made.insert(key(target), made.clone());
        Ok(made)
    }

    /// `seed`, what a recurrence starts from: where it is one of `places`, a subroutine that calls what that place says.
    fn seed(&mut self, seed: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let cell = (seed.params().iter())
            .map(|name| Expression::var(name.as_str()))
            .collect();
        match self.call(seed.result, seed, &cell) {
            Some(call) => seed.with_parts(seed.axes.clone(), Body::new(vec![call]), None),
            None => self.sub(seed),
        }
    }
}

/// `body` with each run of recurrences that are one but for whole numbers that move by one stride a single one, with its place
/// in the run a cell: the rows each chunk of a sequence solves are the rows of every chunk. None of a run reads another.
fn copies_merged(body: &Body) -> Result<Body> {
    struct Copy {
        sub: Arc<Subroutine>,
        step: (Body, Shape),
        seed: Option<(Body, Shape)>,
    }
    let found = reached(body);
    let mut known = HashMap::new();
    // A recurrence whose values are read beside its state is left: each value reads it at cells of its own.
    let named: HashSet<usize> = (found.values().map(|(sub, _, _)| &sub.body))
        .chain([body])
        .flat_map(|body| body.iter_stmts())
        .filter_map(|stmt| match &*stmt {
            Statement::Call(call) => call.recur.as_ref().map(|recur| key(&recur.0)),
            _ => None,
        })
        .collect();
    let mut subs: Vec<_> = (found.values())
        .filter(|(sub, called, _)| {
            sub.is_recurrence()
                && !named.contains(&key(sub))
                && called.iter().all(|called| !called.is_open())
        })
        .collect();
    subs.sort_by_key(|(_, _, place)| *place);
    let read = |sub: &Arc<Subroutine>, body: &Body| {
        let written = super::plain::expand_calls_but(body, HashSet::new()).ok()?;
        let shape = shape(sub, &written, true, &|_| None)?;
        Some((written, shape))
    };
    // The recurrences of one text, in the order of the input.
    let mut texts: Vec<(String, Vec<Copy>)> = Vec::new();
    for (sub, _, _) in subs {
        let seed = match sub.seed.as_ref() {
            Some(Seed::Value(seed)) => Some(match read(seed, &seed.body) {
                Some(seed) => seed,
                None => continue,
            }),
            _ => None,
        };
        let Some(step) = read(sub, &sub.body) else {
            continue;
        };
        let start = match (&seed, &sub.seed) {
            (None, Some(Seed::Number(number))) => format!("{number:?}"),
            (seed, _) => seed.iter().map(|(_, (text, _))| text.as_str()).collect(),
        };
        let text = format!("{}\nseed {start}", step.1.0);
        let copy = Copy {
            sub: sub.clone(),
            step,
            seed,
        };
        match texts.iter_mut().find(|(held, _)| *held == text) {
            Some((_, copies)) => copies.push(copy),
            None => texts.push((text, vec![copy])),
        }
    }
    let mut places: HashMap<usize, Place> = HashMap::new();
    for (_, mut copies) in texts {
        let numbers = |copy: &Copy| {
            let seed = copy.seed.iter().flat_map(|(_, (_, numbers))| numbers);
            copy.step
                .1
                .1
                .iter()
                .chain(seed)
                .copied()
                .collect::<Vec<i64>>()
        };
        copies.sort_by_key(|copy| numbers(copy));
        let all: HashSet<usize> = copies.iter().map(|copy| key(&copy.sub)).collect();
        let apart =
            (copies.iter()).all(|copy| reach(&copy.sub, &found, &mut known).is_disjoint(&all));
        // Two of the same numbers are one, and the rest stand at one stride.
        let mut each: Vec<Vec<&Copy>> = Vec::new();
        for copy in &copies {
            match each.last_mut() {
                Some(last) if numbers(last[0]) == numbers(copy) => last.push(copy),
                _ => each.push(vec![copy]),
            }
        }
        if copies.len() < 2 || !apart {
            continue;
        }
        if let [same] = &each[..] {
            for copy in &same[1..] {
                let place = Place {
                    target: same[0].sub.clone(),
                    at: None,
                    behind: 0,
                    recur: None,
                };
                places.insert(key(&copy.sub), place);
            }
            continue;
        }
        let first: Vec<_> = (each.iter().map(|same| same[0]))
            .map(|copy| (&copy.sub, &copy.step, copy.seed.as_ref()))
            .collect();
        if let Some(target) = one_copy(&first) {
            for (at, same) in each.iter().enumerate() {
                for copy in same {
                    let place = Place {
                        target: target.clone(),
                        at: Some(at as i64),
                        behind: 1,
                        recur: None,
                    };
                    places.insert(key(&copy.sub), place);
                }
            }
        }
    }
    match places.is_empty() {
        true => Ok(body.clone()),
        false => Calling::new(places).body(body),
    }
}

/// The one recurrence `copies` are, each with its step and its seed written out, with its place among them the cell ahead of
/// its others; `None` where they stand at no one stride.
#[allow(clippy::type_complexity)]
fn one_copy(
    copies: &[(&Arc<Subroutine>, &(Body, Shape), Option<&(Body, Shape)>)],
) -> Option<Arc<Subroutine>> {
    let taken = |bodies: Vec<&(Body, Shape)>| -> Option<Taken> {
        let shapes: Vec<Shape> = bodies.iter().map(|(_, shape)| shape.clone()).collect();
        Some(Taken {
            strides: strides(&shapes)?,
            written: bodies[0].0.clone(),
            base: 0,
        })
    };
    let step = taken(copies.iter().map(|(_, step, _)| *step).collect())?;
    let first = copies[0].0;
    let place = fresh("p", &[&step.written], first);
    let axis = Axis::new(place.as_str(), Dim::static_(copies.len() as i64), None);
    let own = step.over(place, copies.len(), &|_, _| None)?;
    // The read of the state before is at the same place.
    let own = own.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Recur(read) => {
                let mut args = read.args.to_vec();
                args.insert(1, Expression::var(place.as_str()));
                Arc::new(Statement::Recur(Recur {
                    name: read.name,
                    args: args.into(),
                }))
            }
            _ => stmt.clone(),
        })
    });
    let with = |axes: &[Arc<Axis>], behind: usize| {
        let mut axes = axes.to_vec();
        axes.insert(behind, axis.clone());
        axes.into()
    };
    let seed = match (&first.seed, copies[0].2) {
        (Some(Seed::Value(seed)), Some(_)) => {
            let start = taken(copies.iter().filter_map(|(_, _, seed)| *seed).collect())?;
            if start.written.defined().contains(&place)
                || start.written.axis_names().contains(&place)
            {
                return None;
            }
            let body = start.over(place, copies.len(), &|_, _| None)?;
            let value = Subroutine::new(seed.name, with(&seed.axes, 0), body, seed.result, None);
            Some(Seed::Value(value.ok()?))
        }
        (seed, _) => seed.clone(),
    };
    Subroutine::new(first.name, with(&first.axes, 1), own, first.result, seed).ok()
}

/// `name`, or it with a number, that is no name of `bodies` or parameter of `sub`.
pub(super) fn fresh(name: &str, bodies: &[&Body], sub: &Arc<Subroutine>) -> Name {
    let mut taken: HashSet<Name> = sub.params().into_iter().collect();
    for body in bodies {
        taken.extend(body.defined().iter().copied());
        taken.extend(body.axis_names().iter().copied());
    }
    (0..)
        .map(|at| match at {
            0 => Name::new(name),
            at => Name::new(&format!("{name}_{at}")),
        })
        .find(|name| !taken.contains(name))
        .expect("a name is free")
}

/// `body` with the links of `run` one recurrence, the `turn`-th of the kernel. `None` where a loop of the step cannot hold an
/// extent that moves.
fn rolled(body: &Body, run: &Run, turn: usize) -> Result<Option<Body>> {
    let (step, values) = values(body, run).unwrap_or_else(|| (run.step.clone(), Vec::new()));
    let count = run.links.len();
    let state = run.before(run.written.start);
    let owner = &run.links[run.written.start];
    let bodies: Vec<&Body> = std::iter::once(&step.written)
        .chain(values.iter().map(|value| &value.step.written))
        .collect();
    let place = fresh(STEP, &bodies, owner);
    if (values.iter()).any(|value| value.at[0].params().contains(&place)) {
        return Ok(None);
    }
    let axis = |count: usize| Axis::new(place.as_str(), Dim::static_(count as i64), None);
    let one_back = parse(&format!("{place} - 1"))?;
    let over = |sub: &Arc<Subroutine>, count: usize| {
        std::iter::once(axis(count))
            .chain(sub.axes.iter().cloned())
            .collect::<Vec<_>>()
    };
    // Each value ahead of what reads it.
    let mut made: Vec<Arc<Subroutine>> = Vec::new();
    let written = |taken: &Taken, made: &[Arc<Subroutine>], count: usize| {
        let read = |call: &Call, args: &[Expression]| {
            let with = |first: &Expression| -> Exprs {
                std::iter::once(first).chain(args).cloned().collect()
            };
            if Arc::ptr_eq(&call.target.0, state) {
                return Some(Statement::Recur(Recur {
                    name: call.name,
                    args: with(&one_back),
                }));
            }
            let which =
                (values.iter()).position(|value| Arc::ptr_eq(&call.target.0, &value.at[0]))?;
            Some(Statement::Call(Call {
                name: call.name,
                target: SubroutineRef(made[which].clone()),
                args: with(&Expression::var(place.as_str())),
                recur: None,
            }))
        };
        taken.over(place, count, &read)
    };
    // A value read behind the last step has a place more than the recurrence has steps, and so has what it reads.
    let ends: Vec<Vec<(Arc<Subroutine>, i64)>> = (values.iter())
        .map(|value| at_the_ends(body, run, value))
        .collect();
    let past = (ends.iter().flatten()).any(|(_, at)| *at == count as i64);
    for (which, value) in values.iter().enumerate() {
        let count = count + usize::from(past);
        let Some(body) = written(&value.step, &made, count) else {
            return Ok(None);
        };
        let name = Name::new(&format!("_value_{turn}_{which}"));
        let sub = &value.at[0];
        made.push(Subroutine::new(
            name,
            over(sub, count).into(),
            body,
            sub.result,
            None,
        )?);
    }
    let Some(own) = written(&step, &made, count) else {
        return Ok(None);
    };
    let walk = Subroutine::new(
        Name::new(&format!("_walk_{turn}")),
        over(owner, count).into(),
        own,
        owner.result,
        Some(Seed::Value(run.seed.clone())),
    )?;
    let mut places = HashMap::new();
    for (at, link) in run.links.iter().enumerate() {
        let place = Place {
            target: walk.clone(),
            at: Some(at as i64),
            behind: 0,
            recur: None,
        };
        places.insert(key(link), place);
    }
    for ((value, made), ends) in values.iter().zip(&made).zip(&ends) {
        let written = (run.written.clone().zip(&value.at)).map(|(at, sub)| (sub, at as i64));
        for (sub, at) in written.chain(ends.iter().map(|(sub, at)| (sub, *at))) {
            let place = Place {
                target: made.clone(),
                at: Some(at),
                behind: 0,
                recur: Some(walk.clone()),
            };
            places.insert(key(sub), place);
        }
    }
    // What reads a link reads the recurrence: the kernel's own statements and every subroutine they reach.
    Ok(Some(Calling::new(places).body(body)?))
}

/// `body` with each chain of values that are one step taken again one recurrence: each that computes a state more than once
/// where it is written out ([`Chains::walks`]), or, where `every` says so, each there is.
pub(super) fn chains_rolled(body: &Body, every: &dyn Fn() -> bool) -> Result<Body> {
    let mut held = body.clone();
    // Each turn takes one chain away or merges copies, and a kernel reaches only so many subroutines.
    for turn in 0..64 {
        let stored = stored(&held)?;
        let rolled = match Chains::of(&held, &stored).next(every) {
            None => None,
            Some(run) => rolled(&stored_by_calls(&held, &stored, &run.links), &run, turn)?,
        };
        // The chains inside a step are rolled in every step ahead of being one recurrence of them all.
        let next = match rolled {
            Some(next) => next,
            None => copies_merged(&held)?,
        };
        if next.ptr_eq(&held) {
            break;
        }
        held = next;
    }
    Ok(held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;
    use crate::text::body_text;

    /// A chain of `links` links over the seed `s0`, each written by `link` from its number and the call of the one
    /// before it; `loads` says whether a link loads `X` beside the seed's `B`.
    fn chain(links: usize, loads: bool, link: &dyn Fn(usize, &str) -> String) -> String {
        let bound = |at: usize| match loads && at > 0 {
            true => format!("s{at}[B, X]"),
            false => format!("s{at}[B]"),
        };
        let mut text = String::from("sub s0(i in 0..8) -> v:\n  v = load B[i]\n");
        for at in 1..=links {
            text += &format!("sub s{at}(i in 0..8) -> v:\n{}", link(at, &bound(at - 1)));
        }
        text + &format!("for i in 0..8:\n  y = call {}(i)\n  O[i] = y", bound(links))
    }

    /// Links that are one step are one recurrence however many, its numbers moving by their stride; and a chain
    /// whose links differ, or that reads cells its state does not have, stays as it is.
    #[test]
    fn a_chain_of_one_step_is_one_recurrence() {
        let step = |at: usize, before: &str| {
            let row = 2 * at + 1;
            format!(
                "  a = call {before}(i)\n  b = call {before}(7 - i)\n  x = load X[{row}, i]\n  u = a + b\n  v = u * x\n"
            )
        };
        let rolled =
            body_text(&chains_rolled(&body(&chain(5, true, &step)), &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(
            rolled.contains("a = recur(t - 1, i)") && rolled.contains("b = recur(t - 1, 7 - i)"),
            "{rolled}"
        );
        assert!(rolled.contains("x = load X[2 * t + 3, i]"), "{rolled}");
        assert!(rolled.contains("[X, B](4, i)"), "{rolled}");
        assert!(!rolled.contains("sub s3"), "{rolled}");
        // A link that differs parts the chain: the two ahead of it roll, and it calls the recurrence.
        let sine = |at: usize, before: &str| match at {
            3 => format!("  a = call {before}(7 - i)\n  v = sin(a)\n"),
            _ => format!("  a = call {before}(7 - i)\n  v = exp(a)\n"),
        };
        let parted =
            body_text(&chains_rolled(&body(&chain(5, false, &sine)), &|| false).unwrap()).unwrap();
        assert_eq!(parted.matches(" seed ").count(), 2, "{parted}");
        assert!(
            parted.contains("sub s3(i in 0..8) -> v:\n  a = call"),
            "{parted}"
        );
        // A link that reads past the cells of the one before is no step of a state.
        let past =
            |_: usize, before: &str| format!("  a = call {before}(2 * i + 1)\n  v = exp(a)\n");
        let given = body(&chain(4, false, &past));
        assert!(chains_rolled(&given, &|| false).unwrap().ptr_eq(&given));
        // Two strides in one hole end the roll.
        let uneven = |at: usize, before: &str| {
            format!(
                "  a = call {before}(7 - i)\n  x = load X[{}, i]\n  v = a * x\n",
                at * at
            )
        };
        let left =
            body_text(&chains_rolled(&body(&chain(4, true, &uneven)), &|| false).unwrap()).unwrap();
        assert!(left.contains("(t in 0..2, i in 0..8)"), "{left}");
    }

    /// A chain that reads each state once, at the cell it computes, holds no state twice written out, so it stays the
    /// operations it is, until something beside its next step reads one of its states.
    #[test]
    fn a_chain_that_computes_no_state_twice_stays_as_it_is() {
        let step = |at: usize, before: &str| {
            format!("  a = call {before}(i)\n  x = load X[{at}, i]\n  v = a + x\n")
        };
        let text = chain(4, true, &step);
        let given = body(&text);
        assert!(chains_rolled(&given, &|| false).unwrap().ptr_eq(&given));
        let every = body_text(&chains_rolled(&given, &|| true).unwrap()).unwrap();
        assert!(every.contains(" seed s0[B]:"), "{every}");
        let read = format!("{text}\nfor i in 0..8:\n  y = call s2[B, X](i)\n  P[i] = y");
        let rolled = body_text(&chains_rolled(&body(&read), &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
    }

    /// The first step is a step where the type its start is read at says what it computes, as a sum of two f16 values.
    #[test]
    fn a_chain_over_an_f16_buffer_starts_at_it() {
        let step = |at: usize, before: &str| {
            let first = match at {
                1 => "  f16 a = load B[i]\n  f16 b = load B[7 - i]\n".to_string(),
                _ => format!("  a = call {before}(i)\n  b = call {before}(7 - i)\n"),
            };
            format!(
                "{first}  f16 x = load X[{at}, i]\n  f32 p = a * b\n  f16 u = p * x\n  v = a + u\n"
            )
        };
        let text = chain(4, true, &step).replace("  v = load B[i]", "  f16 v = load B[i]");
        let rolled = body_text(&chains_rolled(&body(&text), &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed"),
            "{rolled}"
        );
        assert!(rolled.contains("f16 _start = load B[i]"), "{rolled}");
    }

    /// A step of two subroutines whose loop grows and whose test names the step is one recurrence: what stands
    /// between two states is written into the step, the loop runs over a range that grows inside its widest
    /// extent, and the test holds the step.
    #[test]
    fn a_step_of_several_subroutines_with_numbers_that_move_is_one_recurrence() {
        let mut text = String::from("sub s0(i in 0..8) -> v:\n  v = load B[i]\n");
        for at in 1..=4 {
            let (before, trips) = (at - 1, at + 2);
            text += &format!(
                "sub u{at}(_p in 0..1) -> acc:\n  for j in 0..{trips}:\n    x = call s{before}[B](j)\n    acc <- add(acc, x) over j\n"
            );
            text += &format!(
                "sub s{at}(i in 0..8) -> v:\n  a = call u{at}[B](0)\n  b = call s{before}[B](i)\n  v = select:\n    a when i == {at}\n    b when true\n"
            );
        }
        text += "for i in 0..8:\n  y = call s4[B](i)\n  O[i] = y";
        let rolled = body_text(&chains_rolled(&body(&text), &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("in 0..t + 3 of 6:"), "{rolled}");
        assert!(rolled.contains("when i == t + 1"), "{rolled}");
        assert!(
            rolled.contains("(3, i)") && !rolled.contains("sub u2"),
            "{rolled}"
        );
    }

    /// A chain of `steps` steps over the state `s0`, `made(at)` the subroutines of step `at`, the last of them `s{at}`.
    fn stepped_chain(
        ahead: &str,
        steps: usize,
        last: &str,
        made: &dyn Fn(usize) -> String,
    ) -> Body {
        let mut text = format!("{ahead}sub s0(i in 0..8) -> v:\n  v = load B[i]\n");
        for at in 1..=steps {
            text += &made(at);
        }
        text += &format!("for i in 0..8:\n  y = call s{steps}[{last}](i)\n  O[i] = y");
        body(&text)
    }

    /// What stands between two states may have their parameters and stand on the first of them too: a sum over the
    /// state, and its product by the row of the step. The chain goes on from the state all the same, to its end.
    #[test]
    fn a_step_with_values_of_its_own_beside_the_state_is_one_recurrence() {
        let given = stepped_chain("", 5, "B, W", &|at| {
            let held = if at > 1 { "B, W" } else { "B" };
            let before = at - 1;
            format!(
                "sub m{at}(i in 0..8) -> acc:\n  for j in 0..8:\n    w = load W[{at}, i, j]\n    x = call s{before}[{held}](j)\n    p = w * x\n    \
                 acc <- add(acc, p) over j\nsub c{at}(i in 0..8) -> v:\n  a = call m{at}[W, B](i)\n  v = a * 0.5\nsub s{at}(i in 0..8) -> v:\n  \
                 a = call s{before}[{held}](i)\n  b = call c{at}[W, B](i)\n  v = a + b\n"
            )
        });
        let rolled = body_text(&chains_rolled(&given, &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("load W[t + 1, i, j"), "{rolled}");
    }

    /// Two states in turn, each scaled by a sum of the other: a step is the two of them.
    #[test]
    fn a_step_of_two_states_in_turn_is_one_recurrence() {
        let given = stepped_chain("", 8, "B", &|at| {
            let (before, scale) = (at - 1, ["exp", "sin"][at % 2]);
            format!(
                "sub s{at}(i in 0..8) -> v:\n  a = call s{before}[B](i)\n  b = call s{before}[B](7 - i)\n  c = {scale}(b)\n  v = a * c\n"
            )
        });
        let rolled = body_text(&chains_rolled(&given, &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert_eq!(rolled.matches("recur(").count(), 4, "{rolled}");
    }

    /// A step may read what is no state and computed of none: here the rows of one subroutine, a row a step. The first
    /// step alone reaches it beside the state, and is a step of the chain all the same.
    #[test]
    fn a_step_reads_the_inputs_of_its_chain() {
        let ahead = "sub rows(r in 0..9, i in 0..8) -> v:\n  x = load X[r, i]\n  v = exp(x)\n";
        let given = stepped_chain(ahead, 4, "B, X", &|at| {
            let held = if at > 1 { "B, X" } else { "B" };
            format!(
                "sub s{at}(i in 0..8) -> v:\n  a = call s{before}[{held}](i)\n  b = call s{before}[{held}](7 - i)\n  u = a + b\n  \
                 r = call rows[X]({at}, i)\n  v = u * r\n",
                before = at - 1
            )
        });
        let rolled = body_text(&chains_rolled(&given, &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("call rows[X](t + 1, i)"), "{rolled}");
    }

    /// A row substitution reads a row of the matrix it starts from at every step, and that matrix is as large as the state.
    #[test]
    fn a_step_reads_what_its_chain_starts_from() {
        let given = stepped_chain("", 5, "B", &|at| {
            format!(
                "sub s{at}(i in 0..8) -> v:\n  a = call s{before}[B](i)\n  b = call s{before}[B](7 - i)\n  u = a + b\n  \
                 r = call s0[B]({at})\n  v = u * r\n",
                before = at - 1
            )
        });
        let rolled = body_text(&chains_rolled(&given, &|| false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed _start[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("call s0[B](t + 1)"), "{rolled}");
    }

    /// Two steps that read two inputs of their chain are two steps, however alike the reads are: the state they start
    /// from reads both, so the reads stay calls, told apart by the subroutine alone. So are two that load two buffers.
    #[test]
    fn steps_that_read_other_inputs_are_no_recurrence() {
        let link = |at: usize, read: &str, held: &str| {
            format!(
                "sub s{at}(i in 0..8) -> v:\n  a = call s{before}[{held}](i)\n  b = call s{before}[{held}](7 - i)\n  u = a + b\n  \
                 {read}\n  v = u * r\n",
                before = at - 1
            )
        };
        let mut text: String = (1..=4)
            .map(|at| format!("sub rows{at}(i in 0..8) -> v:\n  x = load X{at}[i]\n  v = exp(x)\n"))
            .collect();
        let held = "X1, X2, X3, X4";
        text += "sub s0(i in 0..8) -> v:\n";
        for at in 1..=4 {
            text += &format!("  r{at} = call rows{at}[X{at}](i)\n");
        }
        text += "  p = r1 + r2\n  q = r3 + r4\n  v = p + q\n";
        for at in 1..=4 {
            text += &link(at, &format!("r = call rows{at}[X{at}](i)"), held);
        }
        let called = body(&format!(
            "{text}for i in 0..8:\n  y = call s4[{held}](i)\n  O[i] = y"
        ));
        assert!(chains_rolled(&called, &|| false).unwrap().ptr_eq(&called));
        let buffers = |upto: usize| {
            let held: Vec<String> = (1..=upto).map(|at| format!("W{at}")).collect();
            [vec!["B".to_string()], held].concat().join(", ")
        };
        let loaded = stepped_chain("", 4, &buffers(4), &|at| {
            link(at, &format!("r = load W{at}[i]"), &buffers(at - 1))
        });
        assert!(chains_rolled(&loaded, &|| false).unwrap().ptr_eq(&loaded));
    }

    /// The key of an end does not tell which cells the step would read there. A first step with no load is by its key the step at the
    /// row minus one, whose test no cell passes, and a last one is the step a row past the end. The step is not taken there.
    #[test]
    fn an_end_where_the_step_reads_a_cell_outside_its_buffer_is_no_step() {
        // Every link but `plain` reads the row `at + row`, for the one cell of that number.
        let steps = |plain: usize, row: i64| {
            let given = stepped_chain("", 6, "B, X", &|at| {
                let bound = match (at - 1, plain) {
                    (0, _) | (1, 1) => "B",
                    _ => "B, X",
                };
                let before = format!("s{}[{bound}]", at - 1);
                let of = at as i64 + row;
                let added = match at == plain {
                    true => "  let f32 v = 0.0\n  v__ = u + v\n".replace("v__", "w"),
                    false => format!(
                        "  x = load X[{of}, i]\n  let f32 v = 0.0\n  p = select:\n    x when i == {of}\n    v when true\n  w = u + p\n"
                    ),
                };
                format!(
                    "sub s{at}(i in 0..8) -> w:\n  a = call {before}(i)\n  b = call {before}(7 - i)\n  u = a + b\n{added}"
                )
            });
            let rolled = body_text(&chains_rolled(&given, &|| false).unwrap()).unwrap();
            (0..8).find(|steps| rolled.contains(&format!("(t in 0..{steps}, i in 0..8)")))
        };
        assert_eq!(steps(0, -1), Some(6), "every link reads its row");
        assert_eq!(
            steps(1, -2),
            Some(5),
            "the step at the first link reads the row -1"
        );
        assert_eq!(
            steps(6, 2),
            Some(5),
            "the step at the last link reads the row past the others'"
        );
    }

    /// A value a step computes beside its state may be read behind the last step, where it is told by its key too. One that loads no
    /// row there is not the step's value, which would load the row past the last.
    #[test]
    fn a_value_behind_the_last_step_is_not_read_where_it_loads_a_row_past_the_end() {
        let bound = |at: usize| if at == 0 { "B" } else { "B, X" };
        let read = |at: usize| {
            let before = format!("s{at}[{}]", bound(at));
            format!(
                "  a = call {before}(i)\n  b = call {before}(7 - i)\n  u = a + b\n  let f32 z = 0.0\n"
            )
        };
        let past = {
            let mut text = String::from("sub s0(i in 0..8) -> v:\n  v = load B[i]\n");
            for at in 1..=5 {
                let (row, cell, before) = (at - 1, at + 2, bound(at - 1));
                text += &format!(
                    "sub q{at}(i in 0..8) -> v:\n{}  x = load X[{row}, i]\n  p = select:\n    x when i == {cell}\n    z when true\n  \
                     v = u + p\nsub s{at}(i in 0..8) -> v:\n  a = call q{at}[B, X](i)\n  c = call s{row}[{before}](i)\n  v = a * c\n",
                    read(at - 1)
                );
            }
            text += &format!("sub o(i in 0..8) -> v:\n{}  v = u + z\n", read(5));
            text += "for i in 0..8:\n  y = call q5[B, X](i)\n  P[i] = y\nfor i in 0..8:\n  y = call o[B, X](i)\n  O[i] = y";
            body_text(&chains_rolled(&body(&text), &|| false).unwrap()).unwrap()
        };
        assert!(
            past.contains("(t in 0..5, i in 0..8)") && !past.contains("(t in 0..6, i in 0..8)"),
            "{past}"
        );
    }
}
