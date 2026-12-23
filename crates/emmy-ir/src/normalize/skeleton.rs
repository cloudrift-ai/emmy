//! The roll by skeleton: a chain of subroutines of one skeleton, the numbers in its holes moving by one stride, is one
//! recurrence.
//!
//! The states of a chain are subroutines over cells alike, each reaching the one before. A step is what lies between
//! two of them: the later one written out, down to its reads of the earlier one, which are loads of one buffer. Its
//! skeleton is the kernel that stores it, in normal form, with every expression of coordinates a hole ([`holed`]).
//! Steps of one skeleton hold the same operations, and what tells them apart stands in the holes. Where each hole
//! moves by one number from every step to the next, and some hole moves, the steps are the skeleton with
//! `first + stride * step` in each hole: one recurrence, seeded by what the first step reads, a subroutine or a
//! buffer. Nothing is searched and nothing is proved apart: a step is the recurrence at its place by how the
//! recurrence is written.
//!
//! The length of a loop is a hole too, so a walk whose loop grows by a trip a step is one recurrence, its loop over
//! the range of its step. A step beside a run that holds another text is one of the run all the same where the
//! run's skeleton, filled as at its place, computes what that step does ([`placed`]): the first row of a walk
//! over rows sums over one row and holds no loop, and a test of the last row can be the end of a range.
//!
//! A chain no step of which reads the state before at more than one cell is left as it is until the kernel is written
//! out ([`roll_skeletons`]): it doubles nowhere, and a chain of additions is the terms of one sum there.
//!
//! Which subroutines are states is read off their kind: the skeleton of a subroutine as it stands, its calls of
//! values over cells like its own loads of the one buffer. The state before one is the nearest of its kind it
//! reaches, so the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::copies::is_copy;
use super::outline::{substituted, sum_of, terms};
use super::subroutines::{RETURN, nest, unnest};
use super::{expanded, operations, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, SimplifyCtx};
use crate::field::{Axes, Rewriter};
use crate::statement::{Call, INDEX, Let, Load, Loop, Recur, Roles, Statement};
use crate::text::body_text;
use crate::types::returned_type;
use crate::{Name, Result};

/// The buffer a step's read of the step before is a load of, while the steps are compared.
const BACK: &str = "_back";

/// The parameter a recurrence takes its place in the walk by.
const STEP: &str = "_step";

/// What turns the expressions of coordinates a body holds into holes ([`holed`]).
struct Holes<'a> {
    /// The values the body defines: an expression that reads one is no expression of coordinates.
    defined: &'a HashSet<Name>,
    slots: Vec<Expression>,
    /// The hole that is the length of each loop that states no range, by the loop's axis.
    lengths: HashMap<Name, usize>,
}

impl Holes<'_> {
    fn hole(&mut self, expression: &Expression) -> Expression {
        self.slots.push(expression.clone());
        Expression::var(&hole(self.slots.len() - 1))
    }

    /// `expression`, an entry of an index: a hole where it is a sum of coordinates and a number, and else its parts,
    /// each a hole in turn. A choice of two places is a test against zero and two holes, so a row read at
    /// `2 == i ? j : 0` moves with its step as one read at `i + 2` does.
    fn entry(&mut self, expression: &Expression) -> Expression {
        let test = expression.operation().is_some_and(|(op, _)| {
            op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        });
        if test {
            return self.tests(expression);
        }
        let sum = terms(expression, &SimplifyCtx::empty());
        match sum.is_ok_and(|(terms, _)| terms.iter().all(|(_, part)| part.as_var().is_some())) {
            true => self.hole(expression),
            false => expression.map_children(&mut |child| self.entry(child)),
        }
    }

    /// `expression`, a value's, with each test of coordinates a hole against zero: `l < r` is `l - r < 0`, and so
    /// each order and each equality, so a test is one expression however it is spelled.
    fn tests(&mut self, expression: &Expression) -> Expression {
        use Operation::{Equal, Greater, GreaterEqual, Less, LessEqual, NotEqual, Subtract};
        let test = expression.as_binary().filter(|(op, left, right)| {
            let read = expression.free_vars();
            op.is_comparison()
                && !read.is_empty()
                && !read.iter().any(|name| self.defined.contains(name))
                && ExprClass::Index.check(left).is_ok()
                && ExprClass::Index.check(right).is_ok()
        });
        let Some((op, left, right)) = test else {
            return expression.map_children(&mut |child| self.tests(child));
        };
        let less = |a: &Expression, b: &Expression, by: i64| {
            let held = Expression::binary(Subtract, a.clone(), b.clone());
            Expression::binary(Subtract, held, Expression::int(by))
        };
        let (held, op) = match op {
            Less => (less(left, right, 0), Less),
            LessEqual => (less(left, right, 1), Less),
            Greater => (less(right, left, 0), Less),
            GreaterEqual => (less(right, left, 1), Less),
            NotEqual => (less(left, right, 0), NotEqual),
            _ => (less(left, right, 0), Equal),
        };
        Expression::binary(op, self.hole(&held), Expression::int(0))
    }

    fn scope(&mut self, body: &Body) -> Body {
        let stmts = body.stmts().iter().map(|stmt| {
            let length = match &**stmt {
                Statement::Loop(l) if l.range.is_none() && l.step.is_none() => {
                    l.axis.extent.as_static().map(|length| (l, length))
                }
                _ => None,
            };
            let stmt = match length {
                // A loop of a number of trips walks `0.._s<n>`: its length is a hole, and its extent no part of
                // the skeleton.
                Some((l, length)) => {
                    let end = self.hole(&Expression::int(length));
                    self.lengths.insert(l.axis.name, self.slots.len() - 1);
                    Arc::new(Statement::Loop(Loop {
                        axis: Axis::new(&l.axis.name, Dim::static_(0), l.axis.window.clone()),
                        range: Some((Expression::int(0), end)),
                        ..l.clone()
                    }))
                }
                None => {
                    let fields = stmt.rewrite_fields(self);
                    match fields.same(stmt) {
                        true => stmt.clone(),
                        false => Arc::new(fields),
                    }
                }
            };
            let nested = stmt.nested();
            if nested.is_empty() {
                return stmt;
            }
            let bodies = nested.iter().map(|child| self.scope(child)).collect();
            with_bodies(&stmt, bodies)
        });
        body.rebuilt(stmts.collect())
    }
}

impl Rewriter for Holes<'_> {
    fn expression(&mut self, roles: Roles, expression: &Expression) -> Expression {
        // An entry that reads a value of the body (a place looked up in a table) is no expression of coordinates: it
        // stays in the skeleton, with the tests of coordinates it holds.
        let reads_a_value = (expression.free_vars().iter()).any(|name| self.defined.contains(name));
        match roles.contains_any(INDEX) && !reads_a_value {
            true => self.entry(expression),
            false => self.tests(expression),
        }
    }
}

/// The name of the `position`th hole of a skeleton.
fn hole(position: usize) -> Name {
    Name::new(&format!("_s{position}"))
}

/// `body` with every expression of coordinates a hole, what stood in each, in the order they stand, and which hole
/// is the length of which loop: every entry of an index, every bound of a loop that states its range, the length of
/// one that states none, every test of coordinates as its difference against zero. It is the skeleton of what `body`
/// computes: its operations, whatever places and numbers it reads at and however long its loops are.
fn holed(body: &Body) -> (Body, Vec<Expression>, HashMap<Name, usize>) {
    let stmts = body.iter_stmts();
    let defined: HashSet<Name> = stmts.iter().flat_map(|stmt| stmt.defines()).collect();
    let mut holes = Holes {
        defined: &defined,
        slots: Vec::new(),
        lengths: HashMap::new(),
    };
    let skeleton = holes.scope(body);
    (skeleton, holes.slots, holes.lengths)
}

/// Every subroutine `body` reaches, each once.
fn reached(body: &Body, out: &mut Vec<Arc<Subroutine>>) {
    for stmt in body.iter_stmts() {
        let Statement::Call(call) = &*stmt else {
            continue;
        };
        let target = &call.target.0;
        if out.iter().any(|held| Arc::ptr_eq(held, target)) {
            continue;
        }
        out.push(target.clone());
        reached(&target.body, out);
        if let Some(Seed::Value(seed)) = &target.seed
            && !out.iter().any(|held| Arc::ptr_eq(held, seed))
        {
            out.push(seed.clone());
            reached(&seed.body, out);
        }
    }
}

/// A step ready to compare: the text of its skeleton, the skeleton, what stands in each hole, the hole each loop's
/// length is, and the step as it is.
struct Step {
    text: String,
    skeleton: Body,
    slots: Vec<Expression>,
    lengths: HashMap<Name, usize>,
    plain: Body,
    /// The type its loads of the buffer it starts from say, where it starts from one.
    dtype: Option<DType>,
    /// Whether the buffer it starts from is read without the state's cells of one position.
    short: bool,
}

/// `stored`, a kernel that stores one value, as a step: in normal form, without what it computes and reads nowhere,
/// and holed.
fn form(stored: &Body, dtype: Option<DType>) -> Result<Step> {
    let normal = operations(stored)?.pruned(&[])?;
    let (skeleton, slots, lengths) = holed(&normal);
    Ok(Step {
        text: body_text(&skeleton)?,
        skeleton,
        slots,
        lengths,
        plain: normal,
        dtype,
        short: false,
    })
}

/// The number `expression` is, where it is one.
fn number(expression: &Expression) -> Option<i64> {
    let (terms, offset) = terms(expression, &SimplifyCtx::empty()).ok()?;
    terms.is_empty().then_some(offset)
}

/// What stands in each hole of `step` once every hole has moved on by `by` times `times`.
fn moved_on(step: &Step, by: &[i64], times: &Expression) -> Vec<Expression> {
    let empty = SimplifyCtx::empty();
    let moved = |(slot, by): (&Expression, &i64)| match (*by, terms(slot, &empty)) {
        (0, _) | (_, Err(_)) => slot.clone(),
        (by, Ok((mut terms, offset))) => match number(times) {
            Some(times) => sum_of(terms, offset + by * times),
            None => {
                terms.push((by, times.clone()));
                sum_of(terms, offset)
            }
        },
    };
    step.slots.iter().zip(by).map(moved).collect()
}

/// The skeleton of `step` with `stands` in its holes, each loop whose length is a hole a loop again: one of the
/// number of trips that stands there, or where no number stands there one over the range `0..` what stands, inside
/// the extent `most` gives. `None` where a loop is left no trip.
fn filled(step: &Step, stands: &[Expression], most: &dyn Fn(usize) -> i64) -> Option<Body> {
    fn sized(
        body: &Body,
        step: &Step,
        stands: &[Expression],
        most: &dyn Fn(usize) -> i64,
    ) -> Option<Body> {
        let mut stmts = Vec::with_capacity(body.stmts().len());
        for stmt in body.stmts() {
            let stmt = match &**stmt {
                Statement::Loop(l) if step.lengths.contains_key(&l.axis.name) => {
                    let position = step.lengths[&l.axis.name];
                    let trips = number(&stands[position]);
                    let extent = trips.unwrap_or_else(|| most(position));
                    if extent < 1 {
                        return None;
                    }
                    Arc::new(Statement::Loop(Loop {
                        axis: Axis::new(&l.axis.name, Dim::static_(extent), l.axis.window.clone()),
                        range: l.range.clone().filter(|_| trips.is_none()),
                        ..l.clone()
                    }))
                }
                _ => stmt.clone(),
            };
            let nested = stmt.nested();
            if nested.is_empty() {
                stmts.push(stmt);
                continue;
            }
            let bodies: Option<Vec<Body>> = (nested.iter())
                .map(|child| sized(child, step, stands, most))
                .collect();
            stmts.push(with_bodies(&stmt, bodies?));
        }
        Some(body.rebuilt(stmts))
    }
    let at: HashMap<Name, Expression> = (stands.iter().enumerate())
        .map(|(position, held)| (hole(position), held.clone()))
        .collect();
    sized(&substituted(&step.skeleton, &at), step, stands, most)
}

/// What each hole of `step` moves by, told from `beside` alone, the step `places` from it (one ahead or one back)
/// that holds another text: with no two steps alike, nothing says which holes move. The holes that hold one number
/// are tried, then all that hold any, then all but one, each moving by one up or down; a reading is the walk where
/// the skeleton filled at the place of `beside` computes what it does ([`placed`]).
fn alone(step: &Step, beside: &Step, places: i64) -> Result<Option<Vec<i64>>> {
    let empty = SimplifyCtx::empty();
    let offsets: Vec<i64> = (step.slots.iter())
        .map(|slot| terms(slot, &empty).map_or(0, |(_, offset)| offset))
        .collect();
    let mut held: Vec<i64> = offsets.iter().map(|offset| offset.abs()).collect();
    held.retain(|held| *held != 0);
    held.sort_unstable();
    held.dedup();
    let mut readings: Vec<Vec<i64>> = held.iter().map(|one| vec![*one]).collect();
    readings.push(held.clone());
    let without = |one: &i64| held.iter().copied().filter(|other| other != one).collect();
    readings.extend(held.iter().map(without));
    for moving in readings.iter().filter(|moving| !moving.is_empty()) {
        for way in [1, -1] {
            let moves = |offset: &i64| match moving.contains(&offset.abs()) {
                true => way * offset.signum(),
                false => 0,
            };
            let by: Vec<i64> = offsets.iter().map(moves).collect();
            if placed(step, &by, places, beside)? {
                return Ok(Some(by));
            }
        }
    }
    Ok(None)
}

/// Whether `step` reads the state before it at the cell it stores alone. Written out, a chain of such steps derives
/// no state again, and with nothing moving in them they are one function applied again and again to a cell.
fn own_cell(step: &Step) -> bool {
    let stmts = step.plain.iter_stmts();
    let mut stores = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Write(write) if write.output == Name::from(RETURN) => Some(&write.index),
        _ => None,
    });
    let (Some(cell), None) = (stores.next(), stores.next()) else {
        return false;
    };
    stmts.iter().all(|stmt| match &**stmt {
        Statement::Load(load) if load.input == Name::from(BACK) => load.index == *cell,
        _ => true,
    })
}

/// Whether `step` computes nothing of the state before it: it loads it, chooses among it and stores it. Such a state
/// is a choice among values that are there already, whatever step it is read at.
fn only_moves(step: &Step) -> bool {
    let mut moved: HashSet<Name> = HashSet::new();
    step.plain.iter_stmts().iter().all(|stmt| {
        let reads = match &**stmt {
            Statement::Load(load) => load.input == Name::from(BACK),
            _ => stmt.deps().iter().any(|name| moved.contains(name)),
        };
        if !reads {
            return true;
        }
        moved.extend(stmt.defines());
        match &**stmt {
            Statement::Load(_) | Statement::Select(_) | Statement::Write(_) => true,
            Statement::Assign(assign) => assign.value.as_var().is_some(),
            // A loop says what its statements say.
            _ => !stmt.nested().is_empty(),
        }
    })
}

/// Whether `held` is the step that stands `places` steps after `first` in a walk whose holes move by `by` a step:
/// the skeleton with what stands in each hole there is the kernel `held` is, and reads inside its buffers
/// ([`is_copy`]). Such a step is the recurrence at its place, whatever its skeleton is: a loop of one trip is no loop,
/// and a test of the last row can be the end of a range. It is none where a loop is left no trip there.
fn placed(first: &Step, by: &[i64], places: i64, held: &Step) -> Result<bool> {
    let stands = moved_on(first, by, &Expression::int(places));
    match filled(first, &stands, &|_| 0) {
        Some(there) => is_copy(&there, &held.plain, &[&first.plain]),
        None => Ok(false),
    }
}

/// The load of [`BACK`] a read of the state before is while steps are compared, of the type the state says: `f32`
/// where it says none, so the steps of one walk read one buffer whether the state is a value or a buffer.
fn back(name: Name, index: &Arc<[Expression]>, dtype: Option<DType>) -> Arc<Statement> {
    Arc::new(Statement::Load(Load {
        names: Arc::from([name]),
        input: Name::from(BACK),
        index: index.clone(),
        dtype: dtype.or(Some(DType::F32)),
        carried: Name::from(""),
    }))
}

/// `body` with each call that reads the state before a load of [`BACK`] at the cell `read` says it reads.
fn cut(body: &Body, read: &dyn Fn(&Call) -> Option<Arc<[Expression]>>) -> Body {
    body.map_stmts(&mut |stmt| {
        let cell = match &**stmt {
            Statement::Call(call) => read(call).map(|cell| (call, cell)),
            _ => None,
        };
        Some(match cell {
            Some((call, cell)) => back(call.name, &cell, returned_type(&call.target.0)),
            None => stmt.clone(),
        })
    })
}

/// What a step reads the state before it as: a subroutine, by its place among those of the body, a recurrence of
/// the body at one step, a buffer, or nothing, where the value is read whole.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Start {
    State(usize),
    Walk(usize, i64),
    Buffer(Name),
    Whole,
}

/// The step of `sub` from `before`, read at its step `at` where it is a recurrence: `sub` written out down to its
/// reads of that state.
fn step_from(sub: &Arc<Subroutine>, before: &Arc<Subroutine>, at: Option<i64>) -> Result<Step> {
    let read = |call: &Call| -> Option<Arc<[Expression]>> {
        if !Arc::ptr_eq(&call.target.0, before) {
            return None;
        }
        match at {
            None => Some(call.args.clone()),
            Some(at) => (number(&call.args[0]) == Some(at)).then(|| call.args[1..].into()),
        }
    };
    let down = sub.map_reached(&mut |target| match Arc::ptr_eq(&target, before) {
        true => Ok::<_, crate::Error>(target),
        false => target.with_parts(
            target.axes.clone(),
            cut(&target.body, &read),
            target.seed.clone(),
        ),
    })?;
    form(&expanded(&nest(&down, RETURN))?, None)
}

/// The state the recurrence `walk` holds at the step `at`, over the cells `cell`, as the value another walk starts
/// from.
fn at_step(cell: &Axes, walk: &Arc<Subroutine>, at: i64) -> Result<Arc<Subroutine>> {
    let result = Name::from("_seed");
    let mut args = vec![Expression::int(at)];
    args.extend(cell.iter().map(|axis| Expression::var(axis.name.as_ref())));
    let read = Call::of(result, walk, args.into());
    Subroutine::new(result, cell.clone(), Body::new(vec![read]), result, None)
}

/// The step of `sub` from the buffer `buffer`: `sub` written out, its loads of the buffer loads of [`BACK`]. A
/// buffer without the state's cells of one position is read at zero there.
fn step_from_buffer(sub: &Arc<Subroutine>, buffer: Name) -> Result<Step> {
    let single: Vec<bool> = (sub.axes.iter())
        .map(|axis| axis.extent.as_static() == Some(1))
        .collect();
    let several = single.iter().filter(|single| !**single).count();
    let (mut dtype, mut short) = (None, false);
    let written = expanded(&nest(sub, RETURN))?.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if load.input == buffer => {
                dtype = load.dtype;
                let mut read = load.index.iter();
                let index: Arc<[Expression]> = match load.index.len() == several {
                    true if several < single.len() => {
                        short = true;
                        let entry = |single: &bool| match single {
                            true => Expression::int(0),
                            false => read.next().expect("an entry a cell").clone(),
                        };
                        single.iter().map(entry).collect()
                    }
                    _ => load.index.clone(),
                };
                back(load.names[0], &index, load.dtype)
            }
            _ => stmt.clone(),
        })
    });
    let mut step = form(&written, dtype)?;
    step.short = short;
    Ok(step)
}

/// The buffer `buffer` read at a cell of `sub`, as the value a walk starts from: what `sub` reads where the steps
/// after it read the step before. Where the buffer is `short` of the state's cells of one position, it is read at the
/// others.
fn seed_of(sub: &Arc<Subroutine>, buffer: Name, early: &Step) -> Result<Arc<Subroutine>> {
    let result = Name::from("_seed");
    let several = |axis: &&Arc<Axis>| !early.short || axis.extent.as_static() != Some(1);
    let index = sub.axes.iter().filter(several);
    let load = Arc::new(Statement::Load(Load {
        names: Arc::from([result]),
        input: buffer,
        index: index
            .map(|axis| Expression::var(axis.name.as_ref()))
            .collect(),
        dtype: early.dtype,
        carried: Name::from(""),
    }));
    Subroutine::new(
        result,
        sub.axes.clone(),
        Body::new(vec![load]),
        result,
        None,
    )
}

/// The value a walk starts from where `whole`, the value `sub` its first step reads, is itself the step `places`
/// from `first`, taken from the neutral value of the operation that takes the state before: a running sum whose first
/// state is the first row is the running sum from zero. `None` where it is no such step.
fn neutral_seed(
    first: &Step,
    by: &[i64],
    places: i64,
    whole: &Step,
    sub: &Arc<Subroutine>,
) -> Result<Option<Arc<Subroutine>>> {
    let Some(dtype) = returned_type(sub) else {
        return Ok(None);
    };
    let stands = moved_on(first, by, &Expression::int(places));
    let Some(there) = filled(first, &stands, &|_| 0) else {
        return Ok(None);
    };
    let back =
        |stmt: &Statement| matches!(stmt, Statement::Load(load) if load.input == Name::from(BACK));
    let stmts = there.iter_stmts();
    let held: Vec<Name> = (stmts.iter().filter(|stmt| back(stmt)))
        .flat_map(|stmt| stmt.defines())
        .collect();
    let neutral = stmts.iter().find_map(|stmt| match &**stmt {
        Statement::Assign(takes) if stmt.deps().iter().any(|name| held.contains(name)) => {
            let (op, _) = takes.value.operation()?;
            op.info().neutral
        }
        _ => None,
    });
    let Some(neutral) = neutral else {
        return Ok(None);
    };
    let value = |name: Name| {
        Arc::new(Statement::Let(Let {
            name,
            value: Expression::float(neutral),
            dtype: Some(dtype),
        }))
    };
    // An operation on its neutral value is its other operand, which the normal form says.
    let from = expanded(&there.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if back(stmt) => value(load.names[0]),
            _ => stmt.clone(),
        })
    }))?;
    if !is_copy(&from, &whole.plain, &[&first.plain])? {
        return Ok(None);
    }
    let result = Name::from("_seed");
    let seed = Subroutine::new(
        result,
        sub.axes.clone(),
        Body::new(vec![value(result)]),
        result,
        None,
    )?;
    Ok(Some(seed))
}

/// What each hole of the `later` step stands above the same hole of the `earlier` one by; `None` where the two are
/// two skeletons, or some hole moves by no number.
fn strides(earlier: &Step, later: &Step) -> Option<Vec<i64>> {
    if earlier.text != later.text {
        return None;
    }
    let empty = SimplifyCtx::empty();
    let moved = |(from, to): (&Expression, &Expression)| {
        if from == to {
            return Some(0);
        }
        let (from, low) = terms(from, &empty).ok()?;
        let (to, high) = terms(to, &empty).ok()?;
        (from == to).then_some(high - low)
    };
    earlier.slots.iter().zip(&later.slots).map(moved).collect()
}

/// The recurrence of `count` steps of which `ahead` stand before `step`, each hole moving by `by` a step, seeded by
/// `seed`: the skeleton with `first + stride * step` in each hole, its loads of [`BACK`] reads of itself one step
/// back. A loop whose length moves walks the range of its step, inside the extent of its longest. `cells` are the
/// cells its states stand over: one of a single position has no loop left, and keeps its axis. `None` where the cell
/// it stores is not the loops around its store, each once, or a loop is left no trip at its longest.
fn recurrence(
    step: &Step,
    by: &[i64],
    count: usize,
    ahead: usize,
    name: Name,
    seed: &Arc<Subroutine>,
    cells: &Axes,
) -> Result<Option<Arc<Subroutine>>> {
    let at = Expression::var(STEP);
    let from = Expression::binary(
        Operation::Subtract,
        at.clone(),
        Expression::int(ahead as i64),
    );
    let stands = moved_on(step, by, &from.simplify(&SimplifyCtx::empty())?);
    // A loop is as long as at the step where it is longest: the first or the last.
    let ends = [-(ahead as i64), count as i64 - 1 - ahead as i64];
    let most = |position: usize| {
        let least = number(&step.slots[position]).unwrap_or(0);
        ends.map(|places| least + by[position] * places)
            .into_iter()
            .max()
            .unwrap()
    };
    let Some(stored) = filled(step, &stands, &most) else {
        return Ok(None);
    };
    let (flat, around, store) = unnest(&stored, &|name| *name == Name::from(RETURN))?;
    let looped = |entry: &Expression| {
        let name = entry.as_var()?;
        around.iter().find(|axis| axis.name == *name).cloned()
    };
    let cell: Option<Vec<Arc<Axis>>> = (store.index.iter().zip(cells.iter()))
        .enumerate()
        .map(|(position, (entry, given))| {
            let single = given.extent.as_static() == Some(1) && number(entry) == Some(0);
            let own = || Axis::new(&format!("_cell{position}"), given.extent.clone(), None);
            looped(entry).or_else(|| single.then(own))
        })
        .collect();
    let walked: Vec<Name> = (store.index.iter().filter_map(looped))
        .map(|axis| axis.name)
        .collect();
    let once: HashSet<Name> = walked.iter().copied().collect();
    let Some(cell) = cell.filter(|cell| {
        cell.len() == cells.len() && once.len() == walked.len() && once.len() == around.len()
    }) else {
        return Ok(None);
    };
    let before = Expression::binary(Operation::Subtract, at, Expression::int(1));
    let body = Body::new(flat).map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if load.input == Name::from(BACK) => {
                let mut args = vec![before.clone()];
                args.extend(load.index.iter().cloned());
                Arc::new(Statement::Recur(Recur {
                    name: load.names[0],
                    args: args.into(),
                }))
            }
            _ => stmt.clone(),
        })
    });
    let mut axes = vec![Axis::new(
        &Name::from(STEP),
        Dim::static_(count as i64),
        None,
    )];
    axes.extend(cell);
    let made = Subroutine::new(
        name,
        axes.into(),
        body,
        store.values[0],
        Some(Seed::Value(seed.clone())),
    )?;
    Ok(Some(made))
}

/// A run of steps that are one recurrence: one of its steps, how many of the run stand before that one, what each
/// hole moves by, the states the steps give, by their places among the subroutines of the body, and what the first
/// step starts from.
struct Run {
    step: Rc<Step>,
    ahead: usize,
    by: Vec<i64>,
    states: Vec<usize>,
    seed: Arc<Subroutine>,
}

/// `body` with one chain of its subroutines that is a recurrence rolled into it; `None` where it holds none. A chain
/// no step of which reads the state before at more than one cell is left unless `flat`.
fn rolled_once(body: &Body, flat: bool) -> Result<Option<Body>> {
    let mut subs = Vec::new();
    reached(body, &mut subs);
    let names: HashSet<Name> = subs.iter().map(|sub| sub.name).collect();
    if names.len() != subs.len() {
        return Ok(None);
    }
    let place = |sub: &Arc<Subroutine>| subs.iter().position(|held| Arc::ptr_eq(held, sub));
    // What each subroutine calls, and what it reaches through those.
    let called: Vec<Vec<usize>> = (subs.iter())
        .map(|sub| {
            let mut found = Vec::new();
            for stmt in sub.body.iter_stmts() {
                if let Statement::Call(call) = &*stmt
                    && let Some(at) = place(&call.target.0)
                    && !found.contains(&at)
                {
                    found.push(at);
                }
            }
            found
        })
        .collect();
    let reaches: Vec<HashSet<usize>> = (0..subs.len())
        .map(|at| {
            let (mut found, mut open) = (HashSet::new(), called[at].clone());
            while let Some(at) = open.pop() {
                if found.insert(at) {
                    open.extend(called[at].iter().copied());
                }
            }
            found
        })
        .collect();
    // A state stands over cells like those of the state before it, and neither is a recurrence or a value of a step.
    let plain = |at: usize| subs[at].seed.is_none() && subs[at].open.is_none();
    let alike = |one: usize, other: usize| {
        let (one, other) = (&subs[one], &subs[other]);
        one.axes.len() == other.axes.len()
            && (one.axes.iter().zip(other.axes.iter())).all(|(a, b)| a.extent == b.extent)
    };
    let read = |at: usize| -> Vec<usize> {
        let states = called[at].iter().copied();
        states
            .filter(|other| plain(at) && plain(*other) && alike(at, *other))
            .collect()
    };
    let mut kinds: Vec<Option<String>> = Vec::with_capacity(subs.len());
    for (at, sub) in subs.iter().enumerate() {
        let read = read(at);
        if read.is_empty() {
            kinds.push(None);
            continue;
        }
        let of_state = |call: &Call| {
            let state = place(&call.target.0).filter(|at| read.contains(at));
            state.map(|_| call.args.clone())
        };
        let as_it_stands = Subroutine::new(
            sub.name,
            sub.axes.clone(),
            cut(&sub.body, &of_state),
            sub.result,
            None,
        )?;
        kinds.push(Some(form(&nest(&as_it_stands, RETURN), None)?.text));
    }
    // The state before one: the nearest of its kind it reaches, or with none of its kind the one value over cells
    // like its own that it calls.
    let before: Vec<Option<usize>> = (0..subs.len())
        .map(|at| {
            let kind = kinds[at].as_ref()?;
            let earlier: Vec<usize> = (reaches[at].iter().copied())
                .filter(|other| kinds[*other].as_ref() == Some(kind))
                .collect();
            if earlier.is_empty() {
                return match read(at)[..] {
                    [one] => Some(one),
                    _ => None,
                };
            }
            let nearest = |one: &usize| {
                (earlier.iter()).all(|other| other == one || reaches[*one].contains(other))
            };
            earlier.iter().copied().find(nearest)
        })
        .collect();
    // Who reads each subroutine: the others that call it or start from it, and the body itself (`None`).
    let mut callers: Vec<Vec<Option<usize>>> = vec![Vec::new(); subs.len()];
    for (at, sub) in subs.iter().enumerate() {
        let seed = sub.seed.as_ref().and_then(Seed::value).and_then(place);
        for read in called[at].iter().copied().chain(seed) {
            callers[read].push(Some(at));
        }
    }
    for stmt in body.iter_stmts() {
        if let Statement::Call(call) = &*stmt
            && let Some(at) = place(&call.target.0)
        {
            callers[at].push(None);
        }
    }
    // Written out, a chain derives a state again where anything but the step after it reads that state.
    let read_outside = |run: &[usize]| {
        run.windows(2).any(|pair| {
            let (mut within, mut open) = (HashSet::from([pair[1]]), vec![pair[1]]);
            while let Some(at) = open.pop() {
                let further = called[at].iter().filter(|read| **read != pair[0]);
                open.extend(further.filter(|read| within.insert(**read)));
            }
            let outside = |caller: &Option<usize>| caller.is_none_or(|at| !within.contains(&at));
            callers[pair[0]].iter().any(outside)
        })
    };
    // What a value may start from: a buffer it loads, a value over cells like its own that it calls, or a recurrence
    // of such cells that it calls at one step.
    let starts_of = |at: usize, buffers: bool| -> Vec<Start> {
        let mut found: Vec<Start> = (subs[at].buffers.iter().filter(|_| buffers))
            .map(|buffer| Start::Buffer(*buffer))
            .collect();
        found.extend(read(at).into_iter().map(Start::State));
        for stmt in subs[at].body.iter_stmts() {
            let Statement::Call(call) = &*stmt else {
                continue;
            };
            let walk = &call.target.0;
            let cells = walk.seed.is_some()
                && walk.axes.len() == subs[at].axes.len() + 1
                && (walk.axes[1..].iter().zip(subs[at].axes.iter()))
                    .all(|(a, b)| a.extent == b.extent);
            if let (true, Some(walk), Some(step)) = (cells, place(walk), number(&call.args[0])) {
                let start = Start::Walk(walk, step);
                if !found.contains(&start) {
                    found.push(start);
                }
            }
        }
        found
    };
    let mut made: HashMap<(usize, Start), Rc<Step>> = HashMap::new();
    let mut step = |at: usize, start: Start| -> Result<Rc<Step>> {
        if let Some(found) = made.get(&(at, start.clone())) {
            return Ok(found.clone());
        }
        let found = Rc::new(match &start {
            Start::State(before) => step_from(&subs[at], &subs[*before], None)?,
            Start::Walk(walk, step) => step_from(&subs[at], &subs[*walk], Some(*step))?,
            Start::Buffer(buffer) => step_from_buffer(&subs[at], *buffer)?,
            Start::Whole => form(&expanded(&nest(&subs[at], RETURN))?, None)?,
        });
        made.insert((at, start), found.clone());
        Ok(found)
    };
    // The value a walk starts from, where its first step `at` reads `start`, and the state it is where it is one.
    let seed_of_start = |at: usize, start: &Start, early: &Step| match start {
        Start::Buffer(buffer) => Ok((Some(seed_of(&subs[at], *buffer, early)?), None)),
        Start::Walk(walk, step) => Ok((Some(at_step(&subs[at].axes, &subs[*walk], *step)?), None)),
        Start::State(state) => Ok::<_, crate::Error>((None, Some(*state))),
        Start::Whole => Ok((None, None)),
    };
    let mut best: Option<Run> = None;
    for end in 0..subs.len() {
        if before[end].is_none() || before.contains(&Some(end)) {
            continue;
        }
        // The chain that ends here, from the value its first step reads.
        let mut states = vec![end];
        while let Some(before) = before[states[0]] {
            states.insert(0, before);
        }
        let steps: Vec<Rc<Step>> = (states.windows(2))
            .map(|pair| step(pair[1], Start::State(pair[0])))
            .collect::<Result<_>>()?;
        let moves: Vec<Option<Vec<i64>>> = (steps.windows(2))
            .map(|pair| strides(&pair[0], &pair[1]))
            .collect();
        // The first value of a chain is a step too, where it reads a buffer as the next reads the state before: the
        // first of all, or the first of its kind.
        let starts = |at: usize| at == 0 || (at == 1 && kinds[states[0]] != kinds[states[1]]);
        for from in 0..steps.len() {
            let after = |by: &Vec<i64>, from: usize| {
                let alike = moves[from..]
                    .iter()
                    .take_while(|held| held.as_ref() == Some(by));
                alike.count()
            };
            // Two steps alike are the least of a run: the first value of the chain from what it starts from and the
            // step after it, or two steps from the states before them. The run is `states[lo..hi]`, `anchor` the
            // state of its `step`, `seed` what it starts from where that is settled, and `front` the state it
            // starts from where that may be a step itself.
            let mut found = None;
            for start in starts_of(states[from], true)
                .into_iter()
                .filter(|start| from == 0 || (starts(from) && matches!(start, Start::Buffer(_))))
            {
                let early = step(states[from], start.clone())?;
                if let Some(by) = strides(&early, &steps[from]) {
                    let (seed, front) = seed_of_start(states[from], &start, &early)?;
                    let hi = from + 2 + after(&by, from);
                    found = Some((early, by, from, from, hi, seed, front));
                    break;
                }
            }
            if found.is_none()
                && let Some(Some(by)) = moves.get(from)
            {
                let hi = from + 3 + after(by, from + 1);
                found = Some((
                    steps[from].clone(),
                    by.clone(),
                    from + 1,
                    from + 1,
                    hi,
                    None,
                    None,
                ));
            }
            // With no two steps alike, a step is told from the one beside it: the one after it, or the one before.
            if found.is_none()
                && let Some(next) = steps.get(from + 1).cloned()
            {
                if let Some(by) = alone(&next, &steps[from], -1)? {
                    found = Some((next.clone(), by, from + 2, from + 2, from + 3, None, None));
                } else if let Some(by) = alone(&steps[from], &next, 1)? {
                    found = Some((
                        steps[from].clone(),
                        by,
                        from + 1,
                        from + 1,
                        from + 2,
                        None,
                        None,
                    ));
                }
            }
            let Some((first, by, anchor, mut lo, mut hi, mut seed, mut front)) = found else {
                continue;
            };
            // A step beside the run that holds another text is one of it all the same, where it is the run's
            // skeleton at its place.
            let is_placed = |at: usize, held: &Step| -> Result<bool> {
                let places = at as i64 - anchor as i64;
                placed(&first, &by, places, held)
            };
            while hi < states.len() && is_placed(hi, &steps[hi - 1])? {
                hi += 1;
            }
            let chained = seed.is_none() && front.is_none();
            while chained && lo >= 2 && is_placed(lo - 1, &steps[lo - 2])? {
                lo -= 1;
            }
            let (mut run, mut ahead) = (states[lo..hi].to_vec(), anchor - lo);
            // What such a run starts from is a step too, where it is the run's skeleton at its place: read from a
            // buffer, from a recurrence at one step or from a value it calls (of a sum of two values either may be
            // what the walk starts from, and the steps after it say which), or taken from the neutral value.
            if chained {
                let value = states[lo - 1];
                front = Some(value);
                for start in starts_of(value, starts(lo - 1)) {
                    let early = step(value, start.clone())?;
                    if placed(&first, &by, -(ahead as i64) - 1, &early)? {
                        (seed, front) = seed_of_start(value, &start, &early)?;
                        run.insert(0, value);
                        ahead += 1;
                        break;
                    }
                }
            }
            if let (None, Some(value)) = (&seed, front) {
                let whole = step(value, Start::Whole)?;
                let places = -(ahead as i64) - 1;
                seed = neutral_seed(&first, &by, places, &whole, &subs[value])?;
                if seed.is_some() {
                    run.insert(0, value);
                    ahead += 1;
                }
            }
            let Some(seed) = seed.or_else(|| front.map(|value| subs[value].clone())) else {
                continue;
            };
            if run.len() < 2 {
                continue;
            }
            // A chain of steps that each read the state at the cell they store derives no state again when it is
            // written out, unless something else reads a state; and with nothing moving in them they are one
            // function applied again and again to a cell, the operations it is. A step that only moves its state
            // computes nothing.
            let still = by.iter().all(|by| *by == 0);
            if own_cell(&first) && (still || (!flat && !read_outside(&run))) {
                continue;
            }
            if only_moves(&first) {
                continue;
            }
            let found = Run {
                seed,
                step: first,
                ahead,
                by,
                states: run,
            };
            if best
                .as_ref()
                .is_none_or(|best| best.states.len() < found.states.len())
            {
                best = Some(found);
            }
        }
    }
    let Some(run) = best else {
        return Ok(None);
    };
    let name = subs[run.states[0]].name;
    let (count, cells) = (run.states.len(), &subs[run.states[0]].axes);
    let made = recurrence(&run.step, &run.by, count, run.ahead, name, &run.seed, cells)?;
    let Some(made) = made else {
        return Ok(None);
    };
    // Every read of a state is a call of the recurrence at its step, and a walk that starts from a state starts from
    // the recurrence at that step.
    let steps: HashMap<Name, usize> = (run.states.iter().enumerate())
        .map(|(step, state)| (subs[*state].name, step))
        .collect();
    let calls = |body: &Body| {
        body.map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Call(call) if steps.contains_key(&call.target.name) => {
                    let mut args = vec![Expression::int(steps[&call.target.name] as i64)];
                    args.extend(call.args.iter().cloned());
                    Call::of(call.name, &made, args.into())
                }
                _ => stmt.clone(),
            })
        })
    };
    let out = body.map_reached(&mut |target| {
        if steps.contains_key(&target.name) {
            return Ok::<_, crate::Error>(target);
        }
        let seed = match &target.seed {
            Some(Seed::Value(seed)) if steps.contains_key(&seed.name) => {
                let at = steps[&seed.name] as i64;
                Some(Seed::Value(at_step(&seed.axes, &made, at)?))
            }
            seed => seed.clone(),
        };
        target.with_parts(target.axes.clone(), calls(&target.body), seed)
    })?;
    Ok(Some(calls(&out)))
}

/// `body` with every chain of its subroutines that is a recurrence rolled into one. A chain no step of which reads
/// the state before at more than one cell is left as it is unless `flat`: written out it doubles nowhere, and a chain
/// of additions is the terms of one sum there. `flat` says the body is a kernel written out, its states made
/// subroutines to be read here.
pub(super) fn roll_skeletons(body: &Body, flat: bool) -> Result<Body> {
    let mut current = body.clone();
    // Each roll takes two subroutines or more out of the body, so the rolls end.
    while let Some(next) = rolled_once(&current, flat)? {
        current = next;
    }
    Ok(current)
}
