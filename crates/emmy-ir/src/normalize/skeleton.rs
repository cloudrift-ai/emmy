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
//! Which subroutines are states is read off their kind: the skeleton of a subroutine as it stands, its calls of
//! values over cells like its own loads of the one buffer. The state before one is the nearest of its kind it
//! reaches, so the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::outline::{substituted, sum_of, terms};
use super::subroutines::{RETURN, nest, unnest};
use super::{expanded, operations, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, SimplifyCtx};
use crate::field::Rewriter;
use crate::statement::{Call, INDEX, Load, Recur, Roles, Statement};
use crate::text::body_text;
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
}

impl Holes<'_> {
    fn hole(&mut self, expression: &Expression) -> Expression {
        self.slots.push(expression.clone());
        Expression::var(&hole(self.slots.len() - 1))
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
            let fields = stmt.rewrite_fields(self);
            let stmt = if fields.same(stmt) {
                stmt.clone()
            } else {
                Arc::new(fields)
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
            true => self.hole(expression),
            false => self.tests(expression),
        }
    }
}

/// The name of the `position`th hole of a skeleton.
fn hole(position: usize) -> Name {
    Name::new(&format!("_s{position}"))
}

/// `body` with every expression of coordinates a hole, and what stood in each, in the order they stand: every entry
/// of an index, every bound of a loop that states its range, every test of coordinates as its difference against
/// zero. It is the skeleton of what `body` computes: its operations, whatever places and numbers it reads at.
fn holed(body: &Body) -> (Body, Vec<Expression>) {
    let stmts = body.iter_stmts();
    let defined: HashSet<Name> = stmts.iter().flat_map(|stmt| stmt.defines()).collect();
    let mut holes = Holes {
        defined: &defined,
        slots: Vec::new(),
    };
    let skeleton = holes.scope(body);
    (skeleton, holes.slots)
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

/// A step ready to compare: the text of its skeleton, the skeleton, and what stands in each hole.
struct Step {
    text: String,
    skeleton: Body,
    slots: Vec<Expression>,
    /// The type its loads of the buffer it starts from say, where it starts from one.
    dtype: Option<DType>,
}

/// `stored`, a kernel that stores one value, as a step: in normal form, without what it computes and reads nowhere,
/// and holed.
fn form(stored: &Body, dtype: Option<DType>) -> Result<Step> {
    let (skeleton, slots) = holed(&operations(stored)?.pruned(&[])?);
    Ok(Step {
        text: body_text(&skeleton)?,
        skeleton,
        slots,
        dtype,
    })
}

/// The load of [`BACK`] a read of the state before is while steps are compared. It says no type: a recurrence is
/// read at the type that holds both its seed and its step.
fn back(name: Name, index: &Arc<[Expression]>) -> Arc<Statement> {
    Arc::new(Statement::Load(Load {
        names: Arc::from([name]),
        input: Name::from(BACK),
        index: index.clone(),
        dtype: None,
        carried: Name::from(""),
    }))
}

/// `body` with each call of a subroutine `is_state` holds a load of [`BACK`] at the cell the call names.
fn cut(body: &Body, is_state: &dyn Fn(&Arc<Subroutine>) -> bool) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Call(call) if is_state(&call.target.0) => back(call.name, &call.args),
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
                back(load.names[0], &load.index)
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

/// The recurrence of `count` steps that `first` is the first of, each hole moving by `by` a step, seeded by `seed`:
/// the skeleton with `first + stride * step` in each hole, its loads of [`BACK`] reads of itself one step back. `None`
/// where the cell it stores is not the loops around its store, each once.
fn recurrence(
    first: &Step,
    by: &[i64],
    count: usize,
    name: Name,
    seed: &Arc<Subroutine>,
) -> Result<Option<Arc<Subroutine>>> {
    let empty = SimplifyCtx::empty();
    let at = Expression::var(STEP);
    let mut stands: HashMap<Name, Expression> = HashMap::new();
    for (position, (slot, by)) in first.slots.iter().zip(by).enumerate() {
        let moved = match (*by, terms(slot, &empty)) {
            (0, _) | (_, Err(_)) => slot.clone(),
            (by, Ok((mut terms, offset))) => {
                terms.push((by, at.clone()));
                sum_of(terms, offset)
            }
        };
        stands.insert(hole(position), moved);
    }
    let stored = substituted(&first.skeleton, &stands);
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

/// A run of steps that are one recurrence: the first step, what each hole moves by, the states the steps give, by
/// their places among the subroutines of the body, and what the first step starts from.
struct Run {
    first: Rc<Step>,
    by: Vec<i64>,
    states: Vec<usize>,
    seed: Arc<Subroutine>,
}

/// `body` with one chain of its subroutines that is a recurrence rolled into it; `None` where it holds none.
fn rolled_once(body: &Body) -> Result<Option<Body>> {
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
        for from in 0..steps.len() {
            let after = |by: &Vec<i64>, from: usize| {
                let alike = moves[from..]
                    .iter()
                    .take_while(|held| held.as_ref() == Some(by));
                alike.count()
            };
            // The first value of a chain is a step too, where it reads a buffer as the next reads the state before:
            // the first of all, or the first of its kind.
            let first = from == 0 || (from == 1 && kinds[states[0]] != kinds[states[1]]);
            let mut found: Option<Run> = None;
            for buffer in subs[states[from]].buffers.iter().filter(|_| first) {
                let early = step(states[from], Start::Buffer(*buffer))?;
                if let Some(by) = strides(&early, &steps[from]) {
                    let count = 2 + after(&by, from);
                    found = Some(Run {
                        seed: seed_of(&subs[states[from]], *buffer, early.dtype)?,
                        first: early,
                        by,
                        states: states[from..from + count].to_vec(),
                    });
                    break;
                }
            }
            if found.is_none()
                && let Some(Some(by)) = moves.get(from)
            {
                let count = 2 + after(by, from + 1);
                found = Some(Run {
                    seed: subs[states[from]].clone(),
                    first: steps[from].clone(),
                    by: by.clone(),
                    states: states[from + 1..from + 1 + count].to_vec(),
                });
            }
            if let Some(found) = found
                && best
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
    let Some(made) = recurrence(&run.first, &run.by, run.states.len(), name, &run.seed)? else {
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

/// `body` with every chain of its subroutines that is a recurrence rolled into one.
pub(super) fn roll_skeletons(body: &Body) -> Result<Body> {
    let mut current = body.clone();
    // Each roll takes two subroutines or more out of the body, so the rolls end.
    while let Some(next) = rolled_once(&current)? {
        current = next;
    }
    Ok(current)
}
