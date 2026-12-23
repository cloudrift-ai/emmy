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
use crate::field::Rewriter;
use crate::statement::{Call, INDEX, Load, Loop, Recur, Roles, Statement};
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

/// Whether `step` reads the state before it at more than one cell: at two places, or inside a loop of its own.
/// Written out, such a chain doubles at every link.
fn reads_twice(step: &Step) -> bool {
    fn reads(body: &Body, many: bool) -> usize {
        let stores = |body: &Body| {
            let stmts = body.iter_stmts();
            stmts
                .iter()
                .any(|stmt| matches!(&**stmt, Statement::Write(_)))
        };
        let of = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Load(load) if load.input == Name::from(BACK) => 1 + usize::from(many),
            Statement::Loop(l) => reads(&l.body, many || !stores(&l.body)),
            _ => stmt.nested().iter().map(|child| reads(child, many)).sum(),
        };
        body.stmts().iter().map(of).sum()
    }
    reads(&step.skeleton, false) > 1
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

/// `body` with each call of a subroutine `is_state` holds a load of [`BACK`] at the cell the call names.
fn cut(body: &Body, is_state: &dyn Fn(&Arc<Subroutine>) -> bool) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Call(call) if is_state(&call.target.0) => {
                back(call.name, &call.args, returned_type(&call.target.0))
            }
            _ => stmt.clone(),
        })
    })
}

/// What a step reads the state before it as: a subroutine, by its place among those of the body, or a buffer.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Start {
    State(usize),
    Buffer(Name),
}

/// The step of `sub` from `before`: `sub` written out down to its reads of `before`.
fn step_from(sub: &Arc<Subroutine>, before: &Arc<Subroutine>) -> Result<Step> {
    let is_state = |target: &Arc<Subroutine>| Arc::ptr_eq(target, before);
    let down = sub.map_reached(&mut |target| match is_state(&target) {
        true => Ok::<_, crate::Error>(target),
        false => target.with_parts(
            target.axes.clone(),
            cut(&target.body, &is_state),
            target.seed.clone(),
        ),
    })?;
    form(&expanded(&nest(&down, RETURN))?, None)
}

/// The step of `sub` from the buffer `buffer`: `sub` written out, its loads of the buffer loads of [`BACK`].
fn step_from_buffer(sub: &Arc<Subroutine>, buffer: Name) -> Result<Step> {
    let mut dtype = None;
    let written = expanded(&nest(sub, RETURN))?.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if load.input == buffer => {
                dtype = load.dtype;
                back(load.names[0], &load.index, load.dtype)
            }
            _ => stmt.clone(),
        })
    });
    form(&written, dtype)
}

/// The buffer `buffer` read at a cell of `sub`, as the value a walk starts from: what `sub` reads where the steps
/// after it read the step before.
fn seed_of(sub: &Arc<Subroutine>, buffer: Name, dtype: Option<DType>) -> Result<Arc<Subroutine>> {
    let result = Name::from("_seed");
    let load = Arc::new(Statement::Load(Load {
        names: Arc::from([result]),
        input: buffer,
        index: sub.its_cell(),
        dtype,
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

/// What each hole of the `later` step stands above the same hole of the `earlier` one by; `None` where the two are
/// two skeletons, some hole moves by no number, or no hole moves: steps of which none does walk over nothing, and
/// one function applied again and again to a cell is the operations it is.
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
    let by: Option<Vec<i64>> = earlier.slots.iter().zip(&later.slots).map(moved).collect();
    by.filter(|by| by.iter().any(|by| *by != 0))
}

/// The recurrence of `count` steps of which `ahead` stand before `step`, each hole moving by `by` a step, seeded by
/// `seed`: the skeleton with `first + stride * step` in each hole, its loads of [`BACK`] reads of itself one step
/// back. A loop whose length moves walks the range of its step, inside the extent of its longest. `None` where the
/// cell it stores is not the loops around its store, each once, or a loop is left no trip at its longest.
fn recurrence(
    step: &Step,
    by: &[i64],
    count: usize,
    ahead: usize,
    name: Name,
    seed: &Arc<Subroutine>,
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
    let cell: Option<Vec<Arc<Axis>>> = (store.index.iter())
        .map(|entry| {
            let name = entry.as_var()?;
            around.iter().find(|axis| axis.name == *name).cloned()
        })
        .collect();
    let Some(cell) = cell.filter(|cell| {
        let names: HashSet<Name> = cell.iter().map(|axis| axis.name).collect();
        names.len() == around.len() && cell.len() == around.len()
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
        let is_state =
            |target: &Arc<Subroutine>| place(target).is_some_and(|at| read.contains(&at));
        let as_it_stands = Subroutine::new(
            sub.name,
            sub.axes.clone(),
            cut(&sub.body, &is_state),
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
    let mut made: HashMap<(usize, Start), Rc<Step>> = HashMap::new();
    let mut step = |at: usize, start: Start| -> Result<Rc<Step>> {
        if let Some(found) = made.get(&(at, start.clone())) {
            return Ok(found.clone());
        }
        let found = Rc::new(match &start {
            Start::State(before) => step_from(&subs[at], &subs[*before])?,
            Start::Buffer(buffer) => step_from_buffer(&subs[at], *buffer)?,
        });
        made.insert((at, start), found.clone());
        Ok(found)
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
            // Two steps alike are the least of a run: the first value from a buffer and the step after it, or two
            // steps from the states before them. The run is `states[lo..hi]`, and `anchor` the state of its `step`.
            let mut found: Option<(Rc<Step>, Vec<i64>, usize, usize, Option<Arc<Subroutine>>)> =
                None;
            for buffer in subs[states[from]].buffers.iter().filter(|_| starts(from)) {
                let early = step(states[from], Start::Buffer(*buffer))?;
                if let Some(by) = strides(&early, &steps[from]) {
                    let seed = seed_of(&subs[states[from]], *buffer, early.dtype)?;
                    let hi = from + 2 + after(&by, from);
                    found = Some((early, by, from, hi, Some(seed)));
                    break;
                }
            }
            if found.is_none()
                && let Some(Some(by)) = moves.get(from)
            {
                let hi = from + 3 + after(by, from + 1);
                found = Some((steps[from].clone(), by.clone(), from + 1, hi, None));
            }
            // With no two steps alike, a step is told from the one beside it: the one after it, or the one before.
            if found.is_none()
                && let Some(next) = steps.get(from + 1).cloned()
            {
                if let Some(by) = alone(&next, &steps[from], -1)? {
                    found = Some((next.clone(), by, from + 2, from + 3, None));
                } else if let Some(by) = alone(&steps[from], &next, 1)? {
                    found = Some((steps[from].clone(), by, from + 1, from + 2, None));
                }
            }
            let Some((first, by, anchor, mut hi, mut seed)) = found else {
                continue;
            };
            if !flat && !reads_twice(&first) {
                continue;
            }
            // A step beside the run that holds another text is one of it all the same, where it is the run's
            // skeleton at its place.
            let is_placed = |at: usize, held: &Step| -> Result<bool> {
                let places = at as i64 - anchor as i64;
                placed(&first, &by, places, held)
            };
            while hi < states.len() && is_placed(hi, &steps[hi - 1])? {
                hi += 1;
            }
            let mut lo = anchor;
            while seed.is_none() && lo >= 2 && is_placed(lo - 1, &steps[lo - 2])? {
                lo -= 1;
            }
            // The state such a run starts from is a step too, where it reads a buffer as the run's skeleton does.
            if seed.is_none() && starts(lo - 1) {
                let front = states[lo - 1];
                for buffer in subs[front].buffers.iter() {
                    let early = step(front, Start::Buffer(*buffer))?;
                    if is_placed(lo - 1, &early)? {
                        seed = Some(seed_of(&subs[front], *buffer, early.dtype)?);
                        lo -= 1;
                        break;
                    }
                }
            }
            let seed = match seed {
                Some(seed) => seed,
                None => subs[states[lo - 1]].clone(),
            };
            if hi - lo < 2 {
                continue;
            }
            let found = Run {
                seed,
                step: first,
                ahead: anchor - lo,
                by,
                states: states[lo..hi].to_vec(),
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
    let count = run.states.len();
    let Some(made) = recurrence(&run.step, &run.by, count, run.ahead, name, &run.seed)? else {
        return Ok(None);
    };
    // Every read of a state is a call of the recurrence at its step.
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
    let out = body.map_reached(&mut |target| match steps.contains_key(&target.name) {
        true => Ok::<_, crate::Error>(target),
        false => target.with_parts(
            target.axes.clone(),
            calls(&target.body),
            target.seed.clone(),
        ),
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
