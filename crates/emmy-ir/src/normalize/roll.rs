//! The roll: a chain of values that are one step taken again and again is one recurrence.
//!
//! A Python loop leaves the tracer unrolled: the value step `j` computes reads the value step `j - 1` computed.
//! Joined, each such value is a subroutine that calls the one before it, and written out the chain doubles at every
//! link a step reads at more than one cell. So the roll runs ahead of the writing out, on the body as it is given.
//!
//! It reads a body's values: the subroutines it reaches and the values it stores, each over its cells
//! ([`stored_subroutine`]). A body given with its repeated work named nowhere is read again once the rule for what is
//! a subroutine has named it ([`normalize_uncached`](super::normalize_uncached)), so a chain is one recurrence either
//! way. The states of a chain are values that are alike but for their integers, each reaching the one before. A step
//! is what lies between two of them: what the later one reaches and the earlier one does not. It is written out, with
//! its reads of the state before left as loads of one buffer, so how the step was cut into subroutines decides
//! nothing. What the state before reaches too is no part of the step, and the step reads it by the calls it has: a
//! value every step shares, computed over all of them at once.
//!
//! The steps are held to the proof that they are one body at a stride ([`prove`]). Where it holds they are one
//! recurrence: the step with its place in the walk as a parameter, each such load a read of itself one step back,
//! and its seed what the first step starts from: a value of the body, a buffer it loads, or the state another
//! recurrence of the body holds at one step. Every read of a state is then a call of the recurrence at its step.
//! A read of a step before the first is the seed, so a chain that starts from more than one value, a step reading two
//! steps back, would need a seed per step back; the roll writes reads one step back alone.
//!
//! A step beside the proved ones that holds another text is one of them all the same where it is their body at its
//! place ([`placed`]): the first row of a walk over rows sums over one row, and holds no loop. A walk that starts
//! from another walk's state is a recurrence whichever of the two rolls first: the one that rolls second finds the
//! first as a recurrence read at one step, or as the seed the other already starts from, and both leave one text.
//!
//! A chain no cell reads twice is left as it is until the kernel is written out: a chain of additions is the terms of one
//! sum there. What still stands as a chain then, its steps statements among the others, is rolled too
//! ([`roll_statements`]), so a walk is one recurrence at any number of steps, whichever of its states are read. Steps
//! that read every place where the step before reads it walk over nothing: one function applied again and again to a
//! cell is the operations it is, as `x * x * x` is.
//!
//! A walk whose first state is its step from the neutral value of the operation that takes the state before starts
//! from that value: a running sum whose first state is the first row is the running sum from zero.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;

use super::axes::stored_cells;
use super::calls::object;
use super::copies::{Content, computes, content, sites};
use super::demand::truth;
use super::expanded;
use super::outline::{outline_value, stored_subroutine};
use super::selects::{alone, lies_in, placed, placed_from, taken};
use super::subroutines::{RETURN, is_store, nest, unnest};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, Interval, SimplifyCtx, affine_form};
use crate::field::{Exprs, SubroutineRef};
use crate::numbering::{By, Proved, prove};
use crate::statement::{Call, Let, Load, Recur, Select, SelectBranch, Statement, Write};
use crate::types::{Returned, returned};
use crate::{Error, Name, Result};

/// The buffer a step's read of the state before it is spelled as a load of, while the steps are compared.
const BACK: &str = "_back";

/// The parameter a recurrence takes its place in the walk by.
const STEP: &str = "_step";

/// How far apart the states of a recurrence stand in a chain: one after another, or every second one.
const STRIDES: [usize; 2] = [1, 2];

/// `body` with every chain of values that is a recurrence rolled into one, and why each chain it left is none.
pub(crate) fn roll_chains(body: &Body) -> Result<(Body, Vec<String>)> {
    rolled(body, false)
}

/// [`roll_chains`], where `flat` says that the states are statements of a kernel written out ([`roll_statements`]).
fn rolled(body: &Body, flat: bool) -> Result<(Body, Vec<String>)> {
    let mut current = body.clone();
    // Each roll takes two states or more out of the body, so the rolls end. The chains left are the ones the last
    // round read, and their reasons are that round's.
    loop {
        let mut why = Vec::new();
        match rolled_once(&current, flat, &mut why)? {
            Some(next) => current = next,
            None => return Ok((current, why)),
        }
    }
}

/// `body`, a kernel written out, with a chain of its statements that is a recurrence rolled into one; `body` itself where
/// none is. A walk of which only the last state is read derives none again, so the roll left it as it was joined, and
/// written out its steps are statements among the others. The values that can be its states are made subroutines here
/// for the roll to read: those of one operation over the same kinds of values, some of them computed from others.
pub(super) fn roll_statements(body: &Body) -> Result<Body> {
    let stmts = body.iter_stmts();
    let mut places: HashMap<Name, usize> = HashMap::new();
    let mut reads: Vec<Vec<usize>> = Vec::with_capacity(stmts.len());
    let mut kinds: Vec<String> = Vec::with_capacity(stmts.len());
    let mut classes: HashMap<String, Vec<usize>> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        let read = stmt.deps();
        let read: Vec<usize> = (read.iter())
            .filter_map(|name| places.get(name).copied())
            .collect();
        let kind = match &**stmt {
            Statement::Assign(assign) => {
                format!("{:?}", assign.value.operation().map(|(op, _)| op))
            }
            Statement::Select(select) => format!("select {}", select.branches.len()),
            Statement::Load(load) => format!("load {}", load.input),
            other => format!("{:?}", other.ty()),
        };
        if matches!(&**stmt, Statement::Assign(_) | Statement::Select(_)) {
            let mut of: Vec<&str> = read.iter().map(|at| &kinds[*at][..]).collect();
            of.sort_unstable();
            let class = format!("{kind} of {of:?}");
            classes.entry(class).or_default().push(at);
        }
        kinds.push(kind);
        reads.push(read);
        places.extend(stmt.defines().into_iter().map(|name| (name, at)));
    }
    // What the value `at` is computed from, itself among them.
    let reach = |at: usize| -> HashSet<usize> {
        let mut found = HashSet::from([at]);
        let mut open = vec![at];
        while let Some(at) = open.pop() {
            open.extend(reads[at].iter().filter(|read| found.insert(**read)));
        }
        found
    };
    let mut found: Vec<Vec<usize>> = Vec::new();
    for class in classes.into_values().filter(|class| class.len() > 1) {
        // Two steps alike are the least of a chain: the one ahead holds what the later one does, and the first of a walk
        // what it starts from as well. A class without them is left out, which spares most of the work: no value of it
        // is read as a call.
        let reached: HashMap<usize, HashSet<usize>> =
            class.iter().map(|at| (*at, reach(*at))).collect();
        let before = |at: usize| {
            let ahead = class.iter().rev().filter(|held| **held < at);
            ahead.copied().find(|held| reached[&at].contains(held))
        };
        let holds = |at: usize| -> Vec<&str> {
            let before = before(at).map(|before| &reached[&before]);
            let own = |held: &&usize| before.is_none_or(|before| !before.contains(held));
            let held = reached[&at].iter().filter(own);
            let mut held: Vec<&str> = held.map(|held| &kinds[*held][..]).collect();
            held.sort_unstable();
            held
        };
        let steps = |at: &usize| {
            before(*at).is_some_and(|before| {
                let ahead = holds(before);
                let mut left = ahead.iter();
                (holds(*at).iter()).all(|kind| left.any(|other| other == kind))
            })
        };
        if class.iter().any(steps) {
            found.push(class);
        }
    }
    // A walk that starts from a step of another is read after it, as one from that step. Of two chains through the same
    // statements (`x = a * x + b` has its products and its sums) the states of the one are what the last of the other is
    // computed into.
    let reached: Vec<HashSet<usize>> = (found.iter())
        .map(|class| class.iter().flat_map(|at| reach(*at)).collect())
        .collect();
    let from = |one: usize, other: usize| found[other].iter().any(|at| reached[one].contains(at));
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_by_cached_key(|one| {
        let ahead = (0..found.len()).filter(|other| from(*one, *other) && !from(*other, *one));
        (
            ahead.count(),
            std::cmp::Reverse(found[*one].last().copied()),
        )
    });
    let found = order.into_iter().map(|one| found[one].clone());
    for class in found {
        // The first of a walk reads what it starts from where the others read the state before: it is of another kind
        // than they, and is offered with them, as what they read is.
        let mut offered: Vec<usize> = Vec::new();
        let mut open = class.clone();
        while let Some(at) = open.pop() {
            if offered.contains(&at) {
                continue;
            }
            offered.push(at);
            if kinds[at] == kinds[class[0]] {
                let computed = |at: &&usize| matches!(&*stmts[**at], Statement::Assign(_));
                open.extend(reads[at].iter().filter(computed));
            }
        }
        offered.sort_unstable();
        let mut called = body.clone();
        for name in offered.iter().flat_map(|at| stmts[*at].defines()) {
            if let Some((next, _)) = outline_value(&called, name, &[], &[])? {
                called = next;
            }
        }
        let (rolled, _) = rolled(&called, true)?;
        if !rolled.ptr_eq(&called) {
            return Ok(rolled);
        }
    }
    Ok(body.clone())
}

/// One value the roll reads: a subroutine the body reaches, or a value the body stores.
struct Value {
    sub: Arc<Subroutine>,
    /// Where the body stores it: the buffer, and the cell of the store as the subroutine's arguments.
    stored: Option<(Name, Exprs)>,
    /// Whether a call of it reaches the body: a value the body only stores has no call to read it by.
    called: bool,
    /// The values its body, and its seed, call.
    calls: Vec<usize>,
    /// The buffers its own statements load, each with how many coordinates it is loaded at.
    loads: Vec<(Name, usize)>,
}

impl Value {
    /// Whether it can be what a chain starts from: a value of its cells alone, with no seed and no recurrence it
    /// reads.
    fn plain(&self) -> bool {
        !self.sub.is_recurrence() && !self.sub.is_open()
    }

    /// Whether it can be a state: a plain value that computes. A load, a constant and a copy compute nothing, and
    /// what they copy is the state where there is one.
    fn computes(&self) -> bool {
        self.plain() && computes(&self.sub)
    }

    fn cells(&self) -> Vec<&Dim> {
        extents(&self.sub.axes)
    }
}

/// What a chain starts from: a value of the body, a buffer it loads, or the state a recurrence of the body holds
/// at one step.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Start {
    Value(usize),
    Buffer(Name),
    State(usize, i64),
    /// The neutral value of the operation that takes the state before, at the type of the states: a sum from zero.
    Neutral(Operation, DType),
}

impl Start {
    /// The value of the body the chain starts from, where it is one or a state of one.
    fn value(self) -> Option<usize> {
        match self {
            Start::Value(value) | Start::State(value, _) => Some(value),
            Start::Buffer(_) | Start::Neutral(..) => None,
        }
    }
}

/// The values of a body and which reaches which.
struct Values {
    values: Vec<Value>,
    /// Per value, every value it reaches, itself apart.
    reach: Vec<HashSet<usize>>,
    /// Per value, the values that call it.
    callers: Vec<HashSet<usize>>,
}

impl Values {
    fn of(body: &Body) -> Result<Values> {
        let mut values: Vec<Value> = Vec::new();
        let mut by_object: HashMap<usize, usize> = HashMap::new();
        fn loads(body: &Body) -> Vec<(Name, usize)> {
            let mut found = Vec::new();
            for stmt in body.iter_stmts() {
                if let Statement::Load(load) = &*stmt
                    && !found.contains(&(load.input, load.index.len()))
                {
                    found.push((load.input, load.index.len()));
                }
            }
            found
        }
        fn enter(
            sub: &Arc<Subroutine>,
            values: &mut Vec<Value>,
            by_object: &mut HashMap<usize, usize>,
        ) -> usize {
            if let Some(known) = by_object.get(&object(sub)) {
                return *known;
            }
            let mut calls = called(&sub.body, values, by_object);
            if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
                calls.push(enter(seed, values, by_object));
            }
            values.push(Value {
                sub: sub.clone(),
                stored: None,
                called: true,
                calls,
                loads: loads(&sub.body),
            });
            by_object.insert(object(sub), values.len() - 1);
            values.len() - 1
        }
        fn called(
            body: &Body,
            values: &mut Vec<Value>,
            by_object: &mut HashMap<usize, usize>,
        ) -> Vec<usize> {
            let mut calls = Vec::new();
            for stmt in body.iter_stmts() {
                if let Statement::Call(call) = &*stmt {
                    for sub in call.subroutines() {
                        let at = enter(sub, values, by_object);
                        if !calls.contains(&at) {
                            calls.push(at);
                        }
                    }
                }
            }
            calls
        }
        called(body, &mut values, &mut by_object);
        // The values the body stores. One a subroutine computes too is that subroutine: a region stores a state
        // its next step reads by a call.
        for output in body.buffers().1.clone() {
            let Some((sub, others)) = stored_subroutine(body, output)? else {
                continue;
            };
            let index = body.iter_stmts().iter().find_map(|stmt| match &**stmt {
                Statement::Write(write) if write.output == output => Some(write.index.clone()),
                _ => None,
            });
            let cell: Exprs = index
                .iter()
                .flat_map(|index| index.iter().cloned())
                .chain(others.iter().cloned())
                .collect();
            let of = content(&sub);
            let twin = values.iter().position(|held| {
                held.stored.is_none() && held.sub.seed.is_none() && content(&held.sub) == of
            });
            match twin {
                Some(at) => values[at].stored = Some((output, cell)),
                None => {
                    let calls = called(&sub.body, &mut values, &mut by_object);
                    let loads = loads(&sub.body);
                    values.push(Value {
                        sub,
                        stored: Some((output, cell)),
                        called: false,
                        calls,
                        loads,
                    });
                }
            }
        }
        // A value stands after the values it calls, but for a stored one, which may stand after a caller of its
        // twin: the reach is taken to a fixed point over the calls.
        let mut reach: Vec<HashSet<usize>> = vec![HashSet::new(); values.len()];
        let mut order: Vec<usize> = (0..values.len()).collect();
        let mut settled = false;
        while !settled {
            settled = true;
            for at in order.iter().copied() {
                let mut found = reach[at].clone();
                for callee in &values[at].calls {
                    found.insert(*callee);
                    found.extend(reach[*callee].iter().copied());
                }
                if found.len() != reach[at].len() {
                    reach[at] = found;
                    settled = false;
                }
            }
            order.reverse();
        }
        let mut callers: Vec<HashSet<usize>> = vec![HashSet::new(); values.len()];
        for (at, value) in values.iter().enumerate() {
            for callee in &value.calls {
                callers[*callee].insert(at);
            }
        }
        Ok(Values {
            values,
            reach,
            callers,
        })
    }

    /// How many entries an index of `buffer` has.
    fn entries(&self, buffer: Name) -> usize {
        let mut loads = self.values.iter().flat_map(|value| &value.loads);
        let found = loads.find(|(name, _)| *name == buffer);
        found.map_or(0, |(_, entries)| *entries)
    }

    /// The type the values' loads of `buffer` say, where one says any.
    fn said(&self, buffer: Name) -> Option<DType> {
        self.values.iter().find_map(|value| {
            value
                .sub
                .body
                .iter_stmts()
                .iter()
                .find_map(|stmt| match &**stmt {
                    Statement::Load(load) if load.input == buffer => load.dtype,
                    _ => None,
                })
        })
    }

    /// What lies between `before` and `at`: `at` and what it reaches that `before` neither is nor reaches. `None`
    /// where `at` does not reach `before`.
    fn between(&self, at: usize, before: usize) -> Option<HashSet<usize>> {
        self.reach[at].contains(&before).then(|| {
            self.reach[at]
                .iter()
                .copied()
                .filter(|held| *held != before && !self.reach[before].contains(held))
                .chain([at])
                .collect()
        })
    }

    /// How many values lie between `before` and `at`, and which values outside them they call, `before` apart, in
    /// order: what two steps that are one body agree on.
    fn outside(&self, at: usize, before: usize) -> Option<Shape> {
        let held = self.between(at, before)?;
        let mut outside: Vec<usize> = held
            .iter()
            .flat_map(|member| self.values[*member].calls.iter().copied())
            .filter(|callee| *callee != before && !held.contains(callee))
            .collect();
        outside.sort_unstable();
        outside.dedup();
        Some((held.len(), outside))
    }

    /// The buffers the values `held` load, by name.
    fn loaded(&self, held: Option<HashSet<usize>>) -> Vec<Name> {
        let held = held.iter().flatten();
        let mut found: Vec<Name> = held
            .flat_map(|member| self.values[*member].loads.iter().map(|(name, _)| *name))
            .collect();
        found.sort_unstable_by_key(|name| name.to_string());
        found.dedup();
        found
    }

    /// What lies between `before` and `at` where `at` is the first state of a chain and `next` the second. The
    /// first step has no state before it to tell what every step shares, so what the second step reads from
    /// outside itself, and what that reaches, is no part of the first one either.
    fn first(&self, at: usize, before: Start, next: usize) -> Option<HashSet<usize>> {
        let second = self.between(next, at)?;
        let mut shared: HashSet<usize> = HashSet::new();
        for member in &second {
            for callee in &self.values[*member].calls {
                if *callee != at && !second.contains(callee) {
                    shared.insert(*callee);
                    shared.extend(self.reach[*callee].iter().copied());
                }
            }
        }
        let mut found = match before.value() {
            Some(before) => self.between(at, before)?,
            None => self.reach[at].iter().copied().chain([at]).collect(),
        };
        found.retain(|held| *held == at || !shared.contains(held));
        Some(found)
    }

    /// The buffer a step reads the value `at` from, while the steps are compared: a value outside the step, which
    /// every step that reads it reads by the same name. The name says which value, for a refusal that names it.
    fn shared(&self, at: usize) -> Name {
        Name::new(&format!("{}__value{at}", self.values[at].sub.name))
    }
}

/// What a value is apart from its integers, the buffers it loads and the subroutines it calls, as one number: its
/// cells, and the statements of its body by their type and what they apply. The states of one chain agree in it. A
/// load and a call are one kind of read: the first step of a chain loads the buffer the next ones read by a call, or
/// calls the recurrence it goes on from.
fn shape(sub: &Subroutine) -> u64 {
    // Which of the value's own cells a read names, in its order: a row step and a column step differ in it. A cell of
    // one value is none, for a state's buffer may hold it or not.
    let cells: Vec<Name> = (sub.axes.iter())
        .zip(several(&extents(&sub.axes)))
        .filter_map(|(axis, several)| several.then_some(axis.name))
        .collect();
    let read = |at: &[Expression]| -> String {
        let own = |entry: &Expression| cells.iter().position(|name| entry.as_var() == Some(name));
        format!("read {:?}", at.iter().filter_map(own).collect::<Vec<_>>())
    };
    let mut tags: Vec<String> = sub
        .body
        .iter_stmts()
        .iter()
        .map(|stmt| match &**stmt {
            Statement::Load(load) => read(&load.index),
            // A read of a recurrence names the step ahead of the cell.
            Statement::Call(call) if call.target.is_recurrence() => read(&call.args[1..]),
            Statement::Call(call) => read(&call.args),
            Statement::Assign(assign) => match assign.value.operation() {
                Some((op, _)) => format!("assign {op:?} {:?}", assign.dtype),
                None => format!("assign {:?}", assign.dtype),
            },
            Statement::Accum(accum) => format!("accum {:?}", accum.op),
            Statement::Select(select) => format!("select {}", select.branches.len()),
            other => format!("{:?}", other.ty()),
        })
        .collect();
    tags.sort_unstable();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tags.hash(&mut hasher);
    for axis in sub.axes.iter() {
        format!("{:?}", axis.extent).hash(&mut hasher);
    }
    hasher.finish()
}

/// A step among the values of a body: the state it starts from, then the state it ends in.
type Link = (usize, usize);

/// What two steps that are one body agree on ([`Values::outside`]).
type Shape = (usize, Vec<usize>);

/// One way to read values as the states of a recurrence: the states in order, each reaching the one before.
struct Chain {
    states: Vec<usize>,
    /// How many values a step holds.
    step: usize,
    /// Every step among the values of the chain's shape that a path of such steps joins to the chain, its own
    /// among them, each from the state before to the state: what a longer reading of the same chain would hold.
    around: Rc<Vec<Link>>,
}

impl Chain {
    /// The most of the body the chain takes as a recurrence: every state a step, and what it starts from one more
    /// ([`Steps::neutral_start`]).
    fn most(&self) -> usize {
        (self.states.len() + 1) * self.step
    }
}

/// The chains among the values of one shape. A step leads from one of them to another it is reached by, one member
/// on or two: every state of a chain, or every second one where two bodies alternate (a row step, then a column
/// step). Steps that are one body hold as many values and read the same values from outside themselves, so a chain
/// is a run of such steps, each starting where the last ended. A step that reads a state before the last one reads
/// another value than the step ahead of it, and is no part of the run.
fn chains(all: &Values, class: &[usize]) -> Vec<Chain> {
    // The members each member reaches with no other member between the two.
    let nearest: HashMap<usize, Vec<usize>> = class
        .iter()
        .map(|at| {
            let among: Vec<usize> = class
                .iter()
                .copied()
                .filter(|other| all.reach[*at].contains(other))
                .collect();
            let nearest = among
                .iter()
                .copied()
                .filter(|held| !among.iter().any(|other| all.reach[*other].contains(held)))
                .collect();
            (*at, nearest)
        })
        .collect();
    let mut found = Vec::new();
    for stride in STRIDES {
        let mut steps: Vec<Link> = Vec::new();
        for at in class {
            let mut before = nearest[at].clone();
            for _ in 1..stride {
                before = before
                    .iter()
                    .flat_map(|held| nearest[held].iter().copied())
                    .collect();
            }
            before.sort_unstable();
            before.dedup();
            steps.extend(before.into_iter().map(|before| (before, *at)));
        }
        // The steps a path of steps joins, by the least member among them.
        let mut joined: HashMap<usize, usize> = class.iter().map(|at| (*at, *at)).collect();
        fn least(joined: &mut HashMap<usize, usize>, at: usize) -> usize {
            let held = joined[&at];
            if held == at {
                return at;
            }
            let found = least(joined, held);
            joined.insert(at, found);
            found
        }
        for (before, at) in &steps {
            let (left, right) = (least(&mut joined, *before), least(&mut joined, *at));
            joined.insert(left.max(right), left.min(right));
        }
        let mut around: HashMap<usize, Vec<Link>> = HashMap::new();
        for step in &steps {
            around
                .entry(least(&mut joined, step.0))
                .or_default()
                .push(*step);
        }
        let around: HashMap<usize, Rc<Vec<Link>>> = around
            .into_iter()
            .map(|(least, steps)| (least, Rc::new(steps)))
            .collect();
        let mut alike: HashMap<Shape, Vec<Link>> = HashMap::new();
        for (before, at) in &steps {
            if let Some(shape) = all.outside(*at, *before) {
                alike.entry(shape).or_default().push((*before, *at));
            }
        }
        for ((step, _), steps) in alike {
            let mut next: HashMap<usize, Vec<usize>> = HashMap::new();
            let mut led: HashMap<usize, usize> = HashMap::new();
            for (before, at) in &steps {
                next.entry(*before).or_default().push(*at);
                *led.entry(*at).or_default() += 1;
            }
            // A run starts where no one step leads on to this one, and ends where no one step follows.
            let through = |at: &usize| led.get(at) == Some(&1) && next[at].len() == 1;
            for (before, at) in &steps {
                if through(before) {
                    continue;
                }
                let mut states = vec![*before, *at];
                while let Some([only]) = next.get(states.last().unwrap()).map(|held| &held[..])
                    && led[only] == 1
                    && led.get(states.last().unwrap()) == Some(&1)
                {
                    states.push(*only);
                }
                found.push(Chain {
                    states,
                    step,
                    around: around[&least(&mut joined, *before)].clone(),
                });
            }
        }
    }
    found
}

fn rolled_once(body: &Body, flat: bool, why: &mut Vec<String>) -> Result<Option<Body>> {
    // A chain is states that call one another: a body that calls nothing holds none.
    if !body
        .iter_stmts()
        .iter()
        .any(|stmt| matches!(**stmt, Statement::Call(_)))
    {
        return Ok(None);
    }
    let all = Values::of(body)?;
    let mut classes: HashMap<u64, Vec<usize>> = HashMap::new();
    for (at, value) in all.values.iter().enumerate() {
        if value.computes() {
            classes.entry(shape(&value.sub)).or_default().push(at);
        }
    }
    let mut found: Vec<Chain> = classes
        .values()
        .filter(|class| class.len() > 1)
        .flat_map(|class| chains(&all, class))
        .collect();
    if found.is_empty() {
        return Ok(None);
    }
    // The chains stand in the order of what they take and hold, never the order they were met in: the one that
    // takes the most of the body first, and of two readings that end in one state the one of more states, then
    // the one that starts earlier. A chain is asked for its reading in that order, and so are the chains its
    // steps hold.
    let held = |chain: &Chain| {
        let last = &all.values[*chain.states.last().unwrap()].sub;
        (last.number(), last.buffers.clone())
    };
    found.sort_by_cached_key(|chain| {
        (
            std::cmp::Reverse(chain.most()),
            held(chain),
            std::cmp::Reverse(chain.states.len()),
            chain.states.clone(),
        )
    });
    // The chain that takes the most of the body rolls: a reading that starts from what the loop started from takes
    // a step more than one that starts a step late, and a short chain that shares a state with a long one (a
    // softmax's own division ahead of a row step) would leave the long one a step short. A chain waits for a
    // recurrence a step of it holds whole, any step a longer reading of it would have and what lies ahead of its
    // first state among them: the step is written out only once what it holds is rolled. What is left to tell two
    // chains apart is their content, never the order they were met in.
    let mut between: HashMap<Link, Rc<HashSet<usize>>> = HashMap::new();
    let mut regions: Vec<Vec<Rc<HashSet<usize>>>> = Vec::with_capacity(found.len());
    for chain in &found {
        let mut held = Vec::with_capacity(chain.around.len());
        for (before, at) in chain.around.iter() {
            let region = between
                .entry((*before, *at))
                .or_insert_with(|| Rc::new(all.between(*at, *before).unwrap_or_default()));
            held.push(region.clone());
        }
        // What lies ahead of the first state is a step too where the chain starts from a value of its own.
        let ahead = all.first(
            chain.states[0],
            Start::Buffer(Name::from(BACK)),
            chain.states[1],
        );
        held.extend(ahead.map(Rc::new));
        regions.push(held);
    }
    let holds: Vec<Vec<usize>> = (0..found.len())
        .map(|outer| {
            (0..found.len())
                .filter(|inner| {
                    // Its own states read every second one are another reading of the chain, and no recurrence a
                    // step of it holds.
                    let own = |state: &usize| found[outer].states.contains(state);
                    !Rc::ptr_eq(&found[*inner].around, &found[outer].around)
                        && !found[*inner].states.iter().all(own)
                        && regions[outer].iter().any(|region| {
                            region.contains(&found[*inner].states[0])
                                && region.contains(found[*inner].states.last().unwrap())
                        })
                })
                .collect()
        })
        .collect();
    let mut readings = Readings {
        steps: Steps {
            all: &all,
            flat,
            bodies: HashMap::new(),
            types: Returned::new(),
        },
        found: &found,
        holds: &holds,
        read: (0..found.len()).map(|_| None).collect(),
        why,
    };
    // The reading that takes the most of the body, and of two that take as much the one of more steps: a chain read
    // every second state takes what its states one after another take, in steps twice as long.
    let mut best: Option<((usize, usize), usize)> = None;
    for (at, chain) in found.iter().enumerate() {
        // No reading takes more than the most its chain can.
        if best.is_some_and(|((taken, _), _)| taken > chain.most()) {
            break;
        }
        if let Some(read) = readings.of(at)? {
            let size = (read.states.len() * chain.step, read.states.len());
            if best.is_none_or(|(taken, _)| taken < size) {
                best = Some((size, at));
            }
        }
    }
    let read = best.and_then(|(_, at)| readings.read[at].take().flatten());
    let Some(read) = read else {
        return Ok(None);
    };
    let first = &all.values[read.states[0]].sub;
    let rolled = recurrence(&read.walked, &all, first, read.states.len(), read.seed)?;
    let steps: HashMap<usize, i64> = read
        .states
        .iter()
        .enumerate()
        .map(|(step, state)| (*state, step as i64))
        .collect();
    // A recurrence a step held is the one closed over the steps, at that step, to whatever else reads it.
    let mut held: HashMap<usize, (Arc<Subroutine>, i64)> = HashMap::new();
    for (step, inner) in read.held.iter().enumerate() {
        for (place, given) in inner.iter().enumerate() {
            if let Some(over) = rolled.held.get(&place) {
                held.insert(object(given), (over.clone(), step as i64));
            }
        }
    }
    Ok(Some(retargeted(
        body,
        &all,
        &steps,
        &rolled.recurrence,
        &rolled.cells,
        &held,
    )?))
}

/// The chains of one body, each read as a recurrence once.
struct Readings<'a> {
    steps: Steps<'a>,
    found: &'a [Chain],
    /// Per chain, the chains that lie whole in a step of it, or of a longer reading of it.
    holds: &'a [Vec<usize>],
    /// Per chain, its reading once it was asked for: none where it is no recurrence, or waits for one.
    read: Vec<Option<Option<Read>>>,
    why: &'a mut Vec<String>,
}

impl Readings<'_> {
    /// The chain `at` as a recurrence, where it is one and no chain its steps hold is.
    fn of(&mut self, at: usize) -> Result<Option<&Read>> {
        if self.read[at].is_none() {
            // The mark ends a walk that comes back to a chain it is reading.
            self.read[at] = Some(None);
            let mut waits = false;
            for inner in self.holds[at].iter().copied() {
                if self.of(inner)?.is_some() {
                    waits = true;
                    break;
                }
            }
            if !waits {
                match self.steps.read(&self.found[at])? {
                    Ok(read) => {
                        self.why.extend(read.stopped.clone());
                        self.read[at] = Some(Some(read));
                    }
                    Err(reason) => self.why.push(reason),
                }
            }
        }
        Ok(self.read[at].as_ref().and_then(|read| read.as_ref()))
    }
}

/// A chain read as a recurrence: the states that are its steps, in order, what the first of them starts from, and
/// the kernel that stores a state at the step [`STEP`].
struct Read {
    seed: Start,
    states: Vec<usize>,
    walked: Body,
    /// Per step, the recurrences the step holds as the body holds them, in the order the step stores their seeds.
    held: Vec<Vec<Arc<Subroutine>>>,
    /// Why the state after the last of them is no further step, where the chain has one.
    stopped: Option<String>,
}

/// The steps of one body's chains, each written out once.
struct Steps<'a> {
    all: &'a Values,
    /// Whether the states are statements of a kernel written out ([`rolled`]).
    flat: bool,
    /// The step that takes what `before` holds to the state `at`, by `(at, before)` and the state after `at` where
    /// the step is read as a chain's first ([`Values::first`]): the kernel that stores it, or why it has none.
    bodies: HashMap<(usize, Start, Option<usize>), std::result::Result<Step, String>>,
    /// The types of what the body's subroutines return.
    types: Returned,
}

/// One step written out: the kernel that stores its state, and the recurrences it holds as the body holds them, in
/// the order the kernel stores their seeds.
#[derive(Clone)]
struct Step {
    body: Body,
    held: Vec<Arc<Subroutine>>,
}

impl Steps<'_> {
    /// The step from `before` to `at`: the kernel that stores `at`, with what lies between the two written out
    /// (as the first step of a chain whose second state is `next`, where one is given). Its reads of `before` are
    /// loads of [`BACK`] at the cell each names, and its calls of any other value outside the step are loads of
    /// that value's own buffer ([`Values::shared`]).
    fn step(
        &mut self,
        at: usize,
        before: Start,
        next: Option<usize>,
    ) -> std::result::Result<Step, String> {
        if let Some(known) = self.bodies.get(&(at, before, next)) {
            return known.clone();
        }
        let all = self.all;
        let name = all.values[at].sub.name;
        let held = match (next, before.value()) {
            (Some(next), _) => all.first(at, before, next),
            (None, Some(before)) => all.between(at, before),
            (None, None) => None,
        }
        .unwrap_or_default();
        let mut read: HashMap<usize, Name> = (0..all.values.len())
            .filter(|other| all.values[*other].called && !held.contains(other))
            .map(|other| (object(&all.values[other].sub), all.shared(other)))
            .collect();
        let (state, buffer) = match before {
            Start::Value(before) | Start::State(before, _) => {
                let state = object(&all.values[before].sub);
                read.insert(state, Name::from(BACK));
                (Some(state), None)
            }
            Start::Buffer(buffer) => (None, Some(buffer)),
            Start::Neutral(..) => unreachable!("no step is read from a neutral value"),
        };
        let mut reading = Reading {
            read: &read,
            types: &mut self.types,
            state,
            stepped: match before {
                Start::State(held, _) => Some(several(&all.values[held].cells()[1..])),
                _ => None,
            },
            buffer,
            cells: several(&all.values[at].cells()),
            done: HashMap::new(),
            seeds: Vec::new(),
            held: Vec::new(),
        };
        let written = reading
            .over(&all.values[at].sub)
            .and_then(|stored| {
                // The step stores the seed of each recurrence it holds, then its state.
                let mut stmts = Vec::new();
                for (place, seed) in reading.seeds.iter().enumerate() {
                    stmts.extend(nest(seed, &seed_buffer(place)).stmts().iter().cloned());
                }
                stmts.extend(nest(&stored, RETURN).stmts().iter().cloned());
                expanded(&Body::new(stmts))
            })
            .map(|body| Step {
                body,
                held: std::mem::take(&mut reading.held),
            })
            .map_err(|err| format!("the step that ends in {name} is not written out: {err}"));
        self.bodies.insert((at, before, next), written.clone());
        written
    }

    /// What the first step of `states` may start from: a value over the same cells with as much between the two as
    /// the next step holds, or a buffer of the state's cells the next step does not load.
    fn starts(&self, states: &[usize]) -> Vec<Start> {
        let all = self.all;
        let (first, second) = (states[0], states[1]);
        let Some(later) = all.between(second, first) else {
            return Vec::new();
        };
        let like = |before: Start| {
            all.first(first, before, second)
                .is_some_and(|held| held.len() == later.len())
        };
        let mut values: Vec<usize> = all.reach[first]
            .iter()
            .copied()
            .filter(|other| {
                let value = &all.values[*other];
                value.plain() && value.called && value.cells() == all.values[first].cells()
            })
            .collect();
        values.sort_unstable();
        let mut candidates: Vec<Start> = values
            .into_iter()
            .map(Start::Value)
            .filter(|before| like(*before))
            .collect();
        // A buffer the first step loads at a cell of the state, with or without the cells of one value, and the second
        // step does not load at all.
        let cells = several(&all.values[first].cells());
        let wide = cells.iter().filter(|several| **several).count();
        let loaded = |held: &HashSet<usize>| -> Vec<(Name, usize)> {
            let mut found: Vec<(Name, usize)> = held
                .iter()
                .flat_map(|member| all.values[*member].loads.iter().copied())
                .collect();
            found.sort_unstable_by_key(|(name, at)| (name.to_string(), *at));
            found.dedup();
            found
        };
        let again: HashSet<Name> = loaded(&later).into_iter().map(|(name, _)| name).collect();
        let mut buffers: Vec<Name> = Vec::new();
        for (buffer, at) in all
            .first(first, Start::Buffer(Name::from(BACK)), second)
            .map(|held| loaded(&held))
            .unwrap_or_default()
        {
            if (at == cells.len() || at == wide)
                && !again.contains(&buffer)
                && !buffers.contains(&buffer)
            {
                buffers.push(buffer);
            }
        }
        candidates.extend(
            buffers
                .into_iter()
                .map(Start::Buffer)
                .filter(|before| like(*before)),
        );
        // The state a recurrence over the same cells holds at one step, where what lies ahead of the first state
        // reads that recurrence at that step alone: the first step starts from where the other walk stood.
        let mut held: Vec<usize> = all.reach[first]
            .iter()
            .copied()
            .filter(|other| {
                let value = &all.values[*other];
                let (theirs, ours) = (value.cells(), all.values[first].cells());
                let told = |cells: &[&Dim]| -> Vec<Dim> {
                    let kept = cells.iter().zip(several(cells)).filter(|(_, kept)| *kept);
                    kept.map(|(cell, _)| (*cell).clone()).collect()
                };
                value.sub.is_recurrence() && value.called && told(&theirs[1..]) == told(&ours)
            })
            .collect();
        held.sort_unstable();
        for other in held {
            let target = object(&all.values[other].sub);
            let Some(ahead) = all.first(first, Start::State(other, 0), second) else {
                continue;
            };
            let mut steps: Vec<Option<i64>> = Vec::new();
            for member in &ahead {
                for stmt in all.values[*member].sub.body.iter_stmts() {
                    if let Statement::Call(call) = &*stmt
                        && object(&call.target.0) == target
                    {
                        steps.push(call.args[0].int_literal());
                    }
                }
            }
            if let Some(Some(step)) = steps.first().copied()
                && steps.iter().all(|read| *read == Some(step))
                && like(Start::State(other, step))
            {
                candidates.push(Start::State(other, step));
            }
        }
        candidates
    }

    /// What the first step of `states` starts from, of `candidates`, where reading it so leaves a step like the
    /// next.
    fn seed(
        &mut self,
        states: &[usize],
        candidates: &[Start],
    ) -> std::result::Result<Option<Start>, String> {
        let (first, second) = (states[0], states[1]);
        // Two states with nothing to start the first from are one step, which is no step taken again: nothing is
        // written out to find that.
        if candidates.is_empty() {
            return match states.len() {
                2 => Err("one step is no step taken again".to_string()),
                _ => Ok(None),
            };
        }
        let mut bodies = vec![self.step(second, Start::Value(first), None)?.body];
        let mut found: Vec<(Start, Body)> = Vec::new();
        for candidate in candidates.iter().copied() {
            let Ok(step) = self.step(first, candidate, Some(second)) else {
                continue;
            };
            if prove(&[step.body.clone(), bodies[0].clone()]).is_ok_and(|proved| proved.steps == 2)
            {
                found.push((candidate, step.body));
            }
        }
        // Of a sum of two values either may be what the walk starts from: the steps after the second say which.
        for pair in states[1..].windows(2) {
            if found.len() < 2 {
                break;
            }
            let Ok(step) = self.step(pair[1], Start::Value(pair[0]), None) else {
                break;
            };
            bodies.push(step.body);
            found.retain(|(_, first)| {
                let walk = [std::slice::from_ref(first), &bodies[..]].concat();
                prove(&walk).is_ok_and(|proved| proved.steps == walk.len())
            });
        }
        // Where they do not, it starts from the one that is a step of its own.
        if found.len() > 1 {
            let mut steps = Vec::new();
            for (start, body) in &found {
                let mut own = || -> Result<bool> {
                    let (Start::Value(value), Ok(proved)) =
                        (start, prove(&[body.clone(), bodies[0].clone()]))
                    else {
                        return Ok(false);
                    };
                    Ok(self.neutral_start(*value, first, &proved)?.is_some())
                };
                steps.push(own().map_err(|err| err.to_string())?);
            }
            if steps.iter().filter(|step| **step).count() == 1 {
                let mut steps = steps.into_iter();
                found.retain(|_| steps.next().unwrap_or_default());
            }
        }
        match &found[..] {
            [] => Ok(None),
            [(seed, _)] => Ok(Some(*seed)),
            _ => Err(format!(
                "{} values of the state's cells leave a first step like the others",
                found.len()
            )),
        }
    }

    /// The neutral value the state `first` is the proved step from, the one ahead of the state `next`, and that step: the
    /// first of a running sum is the row it adds, as a sum from zero has it.
    fn neutral_start(
        &mut self,
        first: usize,
        next: usize,
        proved: &Proved,
    ) -> Result<Option<(Start, Step)>> {
        let (all, start) = (self.all, Start::Buffer(Name::from(BACK)));
        // A state that loads a buffer no step does is no step, which its values tell ahead of writing it out.
        let (own, later) = (all.first(first, start, next), all.between(next, first));
        let (own, later) = (all.loaded(own), all.loaded(later));
        if own.iter().any(|buffer| !later.contains(buffer)) {
            return Ok(None);
        }
        let Ok(step) = self.step(first, start, Some(next)) else {
            return Ok(None);
        };
        let Some(dtype) = returned(&all.values[first].sub, &mut self.types) else {
            return Ok(None);
        };
        let Ok(there) = proved.at(&By::Step(-1), 0..1) else {
            return Ok(None);
        };
        let back = |stmt: &Statement| matches!(stmt, Statement::Load(load) if load.input == Name::from(BACK));
        let stmts = there.iter_stmts();
        let held: Vec<Name> = (stmts.iter().filter(|stmt| back(stmt)))
            .flat_map(|stmt| stmt.defines())
            .collect();
        let takes = stmts.iter().find_map(|stmt| match &**stmt {
            Statement::Assign(takes) if stmt.deps().iter().any(|name| held.contains(name)) => {
                let (op, _) = takes.value.operation()?;
                op.info().neutral.map(|neutral| (op, neutral))
            }
            _ => None,
        });
        let Some((op, neutral)) = takes else {
            return Ok(None);
        };
        // An operation on its neutral value is its other operand, which the normal form says.
        let from = |body: Body| {
            expanded(&body.map_stmts(&mut |stmt| {
                Some(match &**stmt {
                    Statement::Load(load) if back(stmt) => {
                        neutral_value(load.names[0], neutral, dtype)
                    }
                    _ => stmt.clone(),
                })
            }))
        };
        let same = placed_from(proved, -1, &step.body, &from)?;
        Ok(same.then_some((Start::Neutral(op, dtype), step)))
    }

    /// `chain` as a recurrence, or why it is none.
    fn read(&mut self, chain: &Chain) -> Result<std::result::Result<Read, String>> {
        let all = self.all;
        let named = |at: usize| all.values[at].sub.name;
        let last = named(*chain.states.last().unwrap());
        let mut reason = String::new();
        // Steps that load other buffers are other computations: the layers of a model, each with its weights. The
        // values of each step tell that, ahead of writing any out.
        let loaded = |at: usize, before: usize| all.loaded(all.between(at, before));
        let mut other: Option<String> = None;
        // The states ahead of the first step are no steps of it: the proof is taken from each state on until one
        // holds.
        'first: for first in 0..chain.states.len() - 1 {
            let states = &chain.states[first..];
            let read = loaded(states[1], states[0]);
            let alike = (2..states.len())
                .find(|at| loaded(states[*at], states[*at - 1]) != read)
                .unwrap_or(states.len());
            if alike < states.len() && other.is_none() {
                let only = |held: &[Name], than: &[Name]| {
                    let names: Vec<&str> = held
                        .iter()
                        .filter(|name| !than.contains(name))
                        .map(|name| name.as_ref())
                        .collect();
                    names.join(", ")
                };
                let loads = loaded(states[alike], states[alike - 1]);
                other = Some(format!(
                    "the step that ends in {} loads [{}] where the step that ends in {} loads [{}]",
                    named(states[alike]),
                    only(&loads, &read),
                    named(states[1]),
                    only(&read, &loads),
                ));
            }
            let states = &states[..alike];
            let starts = self.starts(states);
            let seed = match self.seed(states, &starts) {
                Ok(seed) => seed,
                Err(refused) => {
                    reason = refused;
                    continue;
                }
            };
            // With nothing to start from, the first state is what the recurrence starts from.
            let seeded = seed.is_some();
            let (mut seed, states) = match seed {
                Some(seed) => (seed, states),
                None => (Start::Value(states[0]), &states[1..]),
            };
            let mut bodies = Vec::with_capacity(states.len());
            let mut held = Vec::with_capacity(states.len());
            let mut before = seed;
            for (position, at) in states.iter().enumerate() {
                // The first step of a chain that starts from a value of its own is read beside the second.
                let next = (position == 0 && seeded).then(|| states[1]);
                match self.step(*at, before, next) {
                    Ok(step) => {
                        bodies.push(step.body);
                        held.push(step.held);
                    }
                    Err(refused) => {
                        reason = refused;
                        continue 'first;
                    }
                }
                before = Start::Value(*at);
            }
            let mut proof = prove(&bodies);
            // Where no two steps read alike as they stand, the one beside a step says what moves in it: the first of a
            // walk that sums over one row holds no loop, and what a test says of the last row folds.
            if let (Err(_), false, Start::Value(first)) = (&proof, seeded, seed) {
                let ahead = starts.iter().filter_map(|start| {
                    let step = self.step(first, *start, Some(states[0])).ok()?;
                    Some((step.body, -1))
                });
                let mut beside = ahead.collect::<Vec<_>>();
                beside.extend(bodies.get(1).map(|next| (next.clone(), 1)));
                for (other, by) in &beside {
                    if let Some(proved) = alone(&bodies[0], other, *by)? {
                        proof = Ok(proved);
                        break;
                    }
                }
            }
            let proved = match proof {
                Ok(proved) => proved,
                Err(refused) => {
                    reason = refused;
                    continue;
                }
            };
            // The state the proved steps start from is a step of its own where it is their body at its place
            // ([`placed`]), though the proof does not pair it with them: the first row of a walk over rows sums
            // over the one row before it, and holds no loop.
            // So is each state after the last of them: what a test says of the last row of all folds as no other
            // row's does.
            let mut steps = proved.steps;
            while steps < bodies.len() && placed(&proved, steps as i64, &bodies[steps])? {
                steps += 1;
            }
            let all_of_them = steps == bodies.len();
            let mut states = states[..steps].to_vec();
            held.truncate(steps);
            bodies.truncate(steps);
            let mut ahead = 0;
            if let (false, Start::Value(first)) = (seeded, seed) {
                let mut found = Vec::new();
                for start in starts.iter().copied() {
                    if let Ok(step) = self.step(first, start, Some(states[0]))
                        && placed(&proved, -1, &step.body)?
                    {
                        found.push((start, step));
                    }
                }
                if let [(start, step)] = &found[..] {
                    seed = *start;
                    states.insert(0, first);
                    held.insert(0, step.held.clone());
                    bodies.insert(0, step.body.clone());
                    ahead = 1;
                }
            }
            if let (0, Start::Value(first)) = (ahead, seed)
                && let Some((start, step)) = self.neutral_start(first, states[0], &proved)?
            {
                seed = start;
                states.insert(0, first);
                held.insert(0, step.held);
                bodies.insert(0, step.body);
                ahead = 1;
            }
            let states = &states[..];
            // Written out, a chain derives a state again only where a step reads it at another cell than the one
            // it stores, or where anything but the next step reads a state. Without either it is straight-line
            // code, and rolled it would only keep every state.
            let read_outside = states.iter().enumerate().any(|(position, at)| {
                let Some(next) = states.get(position + 1) else {
                    return false;
                };
                let within = all.between(*next, *at).unwrap_or_default();
                all.values[*at].stored.is_some()
                    || all.callers[*at]
                        .iter()
                        .any(|caller| !within.contains(caller))
            });
            if bodies[..states.len()].iter().all(reads_its_own_cell) {
                if !self.flat && !read_outside {
                    return Ok(Err(format!(
                        "the chain that ends in {last} derives no state again when it is written out"
                    )));
                }
                // Steps that read every place where the step before reads it walk over nothing: one function applied
                // again and again to a cell, as in a power. Each state is computed once, whoever reads it.
                if proved.moving().is_empty() {
                    return Ok(Err(format!(
                        "no step of the chain that ends in {last} reads another place than the one before it"
                    )));
                }
            }
            // A step that computes nothing of the state before it moves it: a window that goes on by one value. Such
            // a state is a choice among values that are there already, whatever step it is read at.
            if bodies[..states.len()].iter().all(moves_its_state) {
                return Ok(Err(format!(
                    "a step of the chain that ends in {last} only moves its state"
                )));
            }
            // The first of the proved steps stands `ahead` steps into the walk.
            let step = Expression::binary(
                Operation::Subtract,
                Expression::var(STEP),
                Expression::int(ahead),
            );
            match proved.at(&By::Walk(step), -ahead..states.len() as i64 - ahead) {
                Ok(walked) => {
                    let stopped = proved.stopped.clone().filter(|_| !all_of_them);
                    let stopped = stopped.or(other).map(|why| {
                        format!(
                            "the chain from {} to {last} is a recurrence as far as {}: {why}",
                            named(chain.states[0]),
                            named(*states.last().unwrap())
                        )
                    });
                    return Ok(Ok(Read {
                        seed,
                        states: states.to_vec(),
                        walked,
                        held,
                        stopped,
                    }));
                }
                Err(refused) => reason = refused,
            }
        }
        Ok(Err(format!(
            "the chain from {} to {last} is no recurrence: {}",
            named(chain.states[0]),
            other.unwrap_or(reason)
        )))
    }
}

/// `name`, the neutral value `neutral` of an operation, at the type `dtype`.
fn neutral_value(name: Name, neutral: f64, dtype: DType) -> Arc<Statement> {
    Arc::new(Statement::Let(Let {
        name,
        value: Expression::float(neutral),
        dtype: Some(dtype),
    }))
}

/// Whether `step`, the kernel that stores a state, reads the state before it only at the cell it stores.
fn reads_its_own_cell(step: &Body) -> bool {
    let stmts = step.iter_stmts();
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

/// Whether `step`, the kernel that stores a state, computes nothing of the state before it: what it reads of it goes
/// through choices and copies alone.
fn moves_its_state(step: &Body) -> bool {
    let mut moved: HashSet<Name> = HashSet::new();
    step.iter_stmts().iter().all(|stmt| {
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

/// A value that is another one moved on: in one range of the parameter `cell` it is `before`, `by` further on, and
/// in the others, as long together as it moves, it holds `rows` of its own.
struct Moved {
    before: Arc<Subroutine>,
    rows: Vec<Rows>,
    cell: usize,
    by: i64,
}

/// What a value holds from one place of a parameter to another: a value over the same cells, read at those alone.
struct Rows {
    value: Arc<Subroutine>,
    from: i128,
    to: i128,
}

/// What `sub` chooses its value with: the select, what is known where it stands and the range of one coordinate each
/// branch takes.
type Choice = (Select, SimplifyCtx, Vec<Option<(Name, i128, i128)>>);

fn choice(sub: &Subroutine) -> Option<Choice> {
    let result =
        |stmt: &Statement| matches!(stmt, Statement::Select(held) if held.name == sub.result);
    let site = sites(&nest(sub, RETURN), &result).pop()?;
    let Statement::Select(chosen) = &*site.stmt else {
        return None;
    };
    Some((chosen.clone(), site.ctx.clone(), taken(chosen, &site.ctx)))
}

/// What the branches of `choice` but `without` hold, each in its range of the parameter `cell` of `sub`, where every
/// one takes one range of it.
fn rows_of(
    sub: &Subroutine,
    (chosen, _, spans): &Choice,
    cell: usize,
    without: Option<usize>,
) -> Result<Option<Vec<Rows>>> {
    let mut rows = Vec::with_capacity(spans.len());
    for (at, (branch, span)) in chosen.branches.iter().zip(spans).enumerate() {
        if Some(at) == without {
            continue;
        }
        let Some((_, from, to)) = span.filter(|(name, ..)| *name == sub.axes[cell].name) else {
            return Ok(None);
        };
        let name = Name::new(&format!("{}__{at}", sub.name));
        let body = sub.body.pruned(&[branch.value])?;
        let value = Subroutine::new(name, sub.axes.clone(), body, branch.value, None)?;
        rows.push(Rows { value, from, to });
    }
    Ok(Some(rows))
}

/// `sub` as another value moved on, where it is one.
fn moved_on(sub: &Arc<Subroutine>) -> Result<Option<Moved>> {
    if sub.is_recurrence() || sub.is_open() {
        return Ok(None);
    }
    let Some(choice) = choice(sub) else {
        return Ok(None);
    };
    let (chosen, ctx, spans) = &choice;
    let extents = |sub: &Subroutine| -> Vec<Dim> {
        sub.axes.iter().map(|axis| axis.extent.clone()).collect()
    };
    for (at, span) in spans.iter().enumerate() {
        let value = chosen.branches[at].value;
        let defined = sub
            .body
            .definitions()
            .get(&value)
            .map(|at| at.stmt().clone());
        let (Some((name, lo, hi)), Some(Statement::Call(call))) = (span, defined.as_deref()) else {
            continue;
        };
        let before = &call.target.0;
        let Some(cell) = sub.axes.iter().position(|axis| axis.name == *name) else {
            continue;
        };
        let Some(extent) = sub.axes[cell].extent.as_static() else {
            continue;
        };
        if before.is_recurrence() || before.is_open() || extents(before) != extents(sub) {
            continue;
        }
        // Where the branch is read the cell moves by one amount, and every other parameter is its own.
        let mut ctx = ctx.clone();
        ctx.ranges.insert(*name, Interval::new(*lo, *hi));
        let mut moves = Vec::with_capacity(call.args.len());
        for (arg, axis) in call.args.iter().zip(sub.axes.iter()) {
            let arg = arg.simplify(&ctx)?;
            moves.push(match affine_form(&arg, &|name| name == axis.name) {
                Some((by, of)) if of.get(&axis.name) == Some(&1) => {
                    by.simplify(&ctx)?.int_literal()
                }
                _ => None,
            });
        }
        let Some(by) = moves[cell] else { continue };
        let stay = (moves.iter().enumerate()).all(|(at, by)| at == cell || *by == Some(0));
        // What is left of the window before lies at its far end, and the rows of its own fill the rest.
        let held = match by > 0 {
            true => (0, i128::from(extent - by) - 1),
            false => (i128::from(-by), i128::from(extent) - 1),
        };
        if by == 0 || !stay || (*lo, *hi) != held {
            continue;
        }
        if let Some(rows) = rows_of(sub, &choice, cell, Some(at))? {
            let before = before.clone();
            return Ok(Some(Moved {
                before,
                rows,
                cell,
                by,
            }));
        }
    }
    Ok(None)
}

/// `body` with the values that are one value moved on again and again one sequence, each read at its place in it: a
/// window that takes in a row and lets one go, step by step, is a window of the rows one after another. Written out,
/// each window is a choice of its own among the rows it holds, and no two of a short walk show what they share.
pub(super) fn windows_of_one(body: &Body) -> Result<Body> {
    let mut current = body.clone();
    // Each round takes the choices of one walk out of the body.
    while let Some(next) = one_sequence(&current)? {
        current = next;
    }
    Ok(current)
}

fn one_sequence(body: &Body) -> Result<Option<Body>> {
    let mut subs: Vec<Arc<Subroutine>> = Vec::new();
    body.map_reached(&mut |sub: Arc<Subroutine>| {
        subs.push(sub.clone());
        Ok::<_, Error>(sub)
    })?;
    // Each value that is moved on, by what it is moved on from: where two go on from one, they are two walks.
    let mut next: HashMap<Content, Vec<(Content, Moved)>> = HashMap::new();
    for sub in &subs {
        if let Some(moved) = moved_on(sub)? {
            let held = next.entry(content(&moved.before)).or_default();
            if !held.iter().any(|(known, _)| *known == content(sub)) {
                held.push((content(sub), moved));
            }
        }
    }
    let led: HashSet<Content> = next.values().flatten().map(|(to, _)| to.clone()).collect();
    for first in &subs {
        let start = content(first);
        if led.contains(&start) {
            continue;
        }
        let mut of = vec![start];
        let mut walk: Vec<&Moved> = Vec::new();
        while let Some([(to, moved)]) = next.get(&of[walk.len()]).map(|held| &held[..])
            && walk
                .first()
                .is_none_or(|one| one.cell == moved.cell && one.by.signum() == moved.by.signum())
        {
            of.push(to.clone());
            walk.push(moved);
        }
        // The definitions are told apart by name, so no other value may go by the name of one of these.
        let clash = (subs.iter().filter(|sub| of.contains(&content(sub)))).any(|sub| {
            (subs.iter()).any(|other| other.name == sub.name && !of.contains(&content(other)))
        });
        if walk.is_empty() || clash {
            continue;
        }
        let cell = walk[0].cell;
        let (whole, places) = sequence(first, &walk)?;
        let place: HashMap<Name, i64> = (subs.iter())
            .filter_map(|sub| {
                let at = of.iter().position(|held| *held == content(sub))?;
                Some((sub.name, places[at]))
            })
            .collect();
        // A row that reads a window of the walk is no row of one sequence.
        let mut reads = false;
        whole.map_reached(&mut |sub: Arc<Subroutine>| {
            reads |= of.contains(&content(&sub)) && place.contains_key(&sub.name);
            Ok::<_, Error>(sub)
        })?;
        if reads {
            continue;
        }
        return body
            .map_reached(&mut |sub: Arc<Subroutine>| {
                let Some(place) = place.get(&sub.name) else {
                    return Ok(sub);
                };
                let mut args = sub.its_cell().to_vec();
                args[cell] = moved_by(&args[cell], *place);
                let read = Call::of(sub.result, &whole, args.into());
                sub.with_parts(sub.axes.clone(), Body::new(vec![read]), None)
            })
            .map(Some);
    }
    Ok(None)
}

fn moved_by(at: &Expression, by: i64) -> Expression {
    Expression::binary(Operation::Add, at.clone(), Expression::int(by))
}

/// The sequence the values of `walk` are windows of, and where in it each of them starts, from `first` on: the rows
/// of the first, and past them, or ahead of them where the windows move down, the ones each next value brings.
fn sequence(first: &Arc<Subroutine>, walk: &[&Moved]) -> Result<(Arc<Subroutine>, Vec<i64>)> {
    let cell = walk[0].cell;
    let window = &first.axes[cell];
    let extent = window.extent.as_static().unwrap_or_default();
    let all: i64 = walk.iter().map(|moved| moved.by.abs()).sum();
    let mut places = vec![if walk[0].by > 0 { 0 } else { all }];
    for moved in walk {
        places.push(places[places.len() - 1] + moved.by);
    }
    // A first window that is no choice over its rows brings them as one value.
    let own = match choice(first) {
        Some(choice) => rows_of(first, &choice, cell, None)?,
        None => None,
    };
    let own = match own {
        Some(rows) => rows,
        None => vec![Rows {
            value: Subroutine::new(
                Name::new(&format!("{}__0", first.name)),
                first.axes.clone(),
                first.body.clone(),
                first.result,
                None,
            )?,
            from: 0,
            to: i128::from(extent) - 1,
        }],
    };
    let windows = std::iter::once(&own).chain(walk.iter().map(|moved| &moved.rows));
    let mut rows: Vec<(&Rows, i64)> = (windows.zip(&places))
        .flat_map(|(rows, place)| rows.iter().map(|rows| (rows, *place)))
        .collect();
    rows.sort_by_key(|(rows, place)| rows.from + i128::from(*place));
    let at = Expression::var(&window.name);
    let mut stmts = Vec::with_capacity(rows.len() + 1);
    let mut branches = Vec::with_capacity(rows.len());
    for (position, (held, place)) in rows.iter().enumerate() {
        let moved = i128::from(*place);
        let test = lies_in(&at, held.from + moved, held.to + moved);
        let mut args = first.its_cell().to_vec();
        // A row another value brings reads this one at the first cell it has.
        args[cell] = Expression::new(Expr::Ternary(
            test.clone(),
            moved_by(&at, -place),
            Expression::int(held.from as i64),
        ));
        let value = Name::new(&format!("_row{position}"));
        stmts.push(Call::of(value, &held.value, args.into()));
        let last = position + 1 == rows.len();
        branches.push(SelectBranch {
            value,
            select: match last {
                true => truth(true),
                false => test,
            },
        });
    }
    let result = Name::from("_rows");
    stmts.push(Arc::new(Statement::Select(Select {
        name: result,
        branches: branches.into(),
    })));
    let mut axes = first.axes.to_vec();
    axes[cell] = Axis::new(&window.name, Dim::static_(extent + all), None);
    let name = Name::new(&format!("{}__rows", first.name));
    let whole = Subroutine::new(name, axes.into(), Body::new(stmts), result, None)?;
    Ok((whole, places))
}

/// The buffer a step stores the seed of the `place`th recurrence it holds in, while the steps are compared.
fn seed_buffer(place: usize) -> Name {
    Name::new(&format!("_seed{place}"))
}

/// Which seed of its step a recurrence starts from, where it is one a step was read with ([`Reading::over`]).
fn seeded_from(sub: &Subroutine) -> Option<usize> {
    let seed = sub.seed.as_ref()?.value()?;
    let [stmt] = seed.body.stmts() else {
        return None;
    };
    let Statement::Load(load) = &**stmt else {
        return None;
    };
    load.input.strip_prefix("_seed")?.parse().ok()
}

/// One step as the proof reads it: what tells a read of what the step starts from, and of a value outside the
/// step, from what the step holds.
struct Reading<'a> {
    /// The buffer each subroutine outside the step is read from, by object: [`BACK`] for the state before.
    read: &'a HashMap<usize, Name>,
    /// The types of what those return.
    types: &'a mut Returned,
    /// The state before, where it is a value, and the buffer the step starts from, where it is one.
    state: Option<usize>,
    /// Where the state before is a recurrence's at one step, which of its cells hold more than one value: a read of it
    /// names the step ahead of the cell, and the step reads it at the state's cells.
    stepped: Option<Vec<bool>>,
    buffer: Option<Name>,
    /// Which of the state's cells hold more than one value.
    cells: Vec<bool>,
    done: HashMap<usize, Arc<Subroutine>>,
    /// The seed of each recurrence the step holds, in the order the step meets them: the step stores it, and the
    /// recurrence starts from the buffer ([`seed_buffer`]).
    seeds: Vec<Arc<Subroutine>>,
    /// Those recurrences as the body holds them, in the same order.
    held: Vec<Arc<Subroutine>>,
}

impl Reading<'_> {
    /// `body` with each call of a subroutine outside the step a load of its buffer, at the cell the call names,
    /// and each load of the buffer the step starts from a load of [`BACK`].
    fn body(&mut self, body: &Body) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| match &**stmt {
            Statement::Load(load) if Some(load.input) == self.buffer => {
                // A buffer without the state's cells of one value is read at zero there.
                let index = match load.index.len() == self.cells.len() {
                    true => load.index.clone(),
                    false => across(&load.index, &vec![true; load.index.len()], &self.cells).into(),
                };
                Ok(Some(Arc::new(Statement::Load(Load {
                    input: Name::from(BACK),
                    index,
                    ..load.clone()
                }))))
            }
            Statement::Call(call) => {
                let target = object(&call.target.0);
                // A value of another walk's step is read through that walk's recurrence: it stays the call.
                let read = (!call.target.is_open())
                    .then(|| self.read.get(&target))
                    .flatten();
                if let Some(buffer) = read {
                    let index = match &self.stepped {
                        Some(theirs) if Some(target) == self.state => {
                            across(&call.args[1..], theirs, &self.cells)
                        }
                        _ => call.args.to_vec(),
                    };
                    let dtype = returned(&call.target.0, self.types);
                    return Ok(Some(Load::of(call.name, *buffer, index.into(), dtype)));
                }
                call.try_map_subroutines(stmt, &mut |target| self.over(target))
                    .map(Some)
            }
            _ => Ok(Some(stmt.clone())),
        })
    }

    /// `sub`, a subroutine the step holds, read so in its body and in every subroutine it calls. A recurrence the
    /// step holds starts from a value of the step: the step stores that value, and the recurrence starts from the
    /// buffer, so the recurrences of two steps are one where their own steps are. One that reads what the step
    /// starts from has no such reading, since a recurrence reads one recurrence a step back, itself.
    fn over(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        if let Some(found) = self.done.get(&object(sub)) {
            return Ok(found.clone());
        }
        let found = match &sub.seed {
            None => {
                let inner = self.body(&sub.body)?;
                sub.with_parts(sub.axes.clone(), inner, None)?
            }
            Some(seed) => {
                if reads(sub, self.state, self.buffer, &mut HashSet::new()) {
                    return Err(Error::Value(format!(
                        "the recurrence {} reads the state of the step it stands in",
                        sub.name
                    )));
                }
                // From a number, and reading nothing of the step, it is the same recurrence at every step.
                let Seed::Value(seed) = seed else {
                    return Ok(sub.clone());
                };
                let inner = self.body(&sub.body)?;
                let start = self.over(seed)?;
                let stored = Body::new(vec![Load::of(
                    start.result,
                    seed_buffer(self.seeds.len()),
                    start.its_cell(),
                    returned(&start, self.types),
                )]);
                self.seeds.push(start.clone());
                self.held.push(sub.clone());
                let stored = start.with_parts(start.axes.clone(), stored, None)?;
                sub.with_parts(sub.axes.clone(), inner, Some(Seed::Value(stored)))?
            }
        };
        self.done.insert(object(sub), found.clone());
        Ok(found)
    }
}

/// Whether `sub` reads what a step starts from, by its body, its seed and the subroutines they call: the subroutine
/// `state`, or the buffer `buffer`.
fn reads(
    sub: &Subroutine,
    state: Option<usize>,
    buffer: Option<Name>,
    seen: &mut HashSet<usize>,
) -> bool {
    let within = |body: &Body, seen: &mut HashSet<usize>| {
        body.iter_stmts().iter().any(|stmt| match &**stmt {
            Statement::Load(load) => Some(load.input) == buffer,
            Statement::Call(call) => call.subroutines().any(|target| {
                Some(object(target)) == state
                    || (seen.insert(object(target)) && reads(target, state, buffer, seen))
            }),
            _ => false,
        })
    };
    within(&sub.body, seen)
        || (sub.seed.as_ref().and_then(Seed::value)).is_some_and(|seed| within(&seed.body, seen))
}

/// A chain as one recurrence ([`recurrence`]).
struct Rolled {
    recurrence: Arc<Subroutine>,
    /// Which of a state's parameters are cells of the recurrence.
    cells: Vec<bool>,
    /// The recurrences a step holds, closed over the steps, by the place of their seed among the step's stores.
    held: HashMap<usize, Arc<Subroutine>>,
}

/// The recurrence `walked` is the step of: the kernel that stores a state at the step [`STEP`], which reads the
/// state before it as a load of [`BACK`] and each value of `all` outside the step as a load of its own buffer
/// ([`Values::shared`]). Its parameters are the step and the cell of `first`, the first state, and it starts from
/// `seed`. A cell of one position is no cell of the recurrence: the kernel stores it at no coordinate, so which of
/// the first state's parameters are cells comes back too, for the reads of a state to name them alone.
///
/// A recurrence the step holds is a value of the step: the step is a cell of it, after its own step, and it starts
/// from the value the step stored for it ([`seed_buffer`]). Those come back as well, by the place of their seed
/// among the step's stores.
fn recurrence(
    walked: &Body,
    all: &Values,
    first: &Arc<Subroutine>,
    steps: usize,
    seed: Start,
) -> Result<Rolled> {
    let calls: HashMap<Name, &Arc<Subroutine>> = all
        .values
        .iter()
        .enumerate()
        .map(|(at, value)| (all.shared(at), &value.sub))
        .collect();
    let walk = Axis::new(STEP, Dim::static_(steps as i64), None);
    // The recurrences the step holds, each closed over the step.
    let mut held: Vec<Arc<Subroutine>> = Vec::new();
    for stmt in walked.iter_stmts() {
        if let Statement::Call(call) = &*stmt
            && seeded_from(&call.target).is_some()
            && !held.iter().any(|known| Arc::ptr_eq(known, &call.target.0))
        {
            held.push(call.target.0.clone());
        }
    }
    let mut closed: HashMap<usize, Arc<Subroutine>> = HashMap::new();
    let mut places: HashMap<usize, Arc<Subroutine>> = HashMap::new();
    let mut starts: HashMap<Name, Arc<Subroutine>> = HashMap::new();
    // What the step holds as it is outside the proof: a read of a value outside the step a call of it again, a call
    // of a recurrence the step holds a call of it at the step `at`, and a read of what such a recurrence starts
    // from a call of its seed there.
    fn back(
        body: &Body,
        at: &Expression,
        calls: &HashMap<Name, &Arc<Subroutine>>,
        closed: &HashMap<usize, Arc<Subroutine>>,
        starts: &HashMap<Name, Arc<Subroutine>>,
    ) -> Body {
        body.map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Load(load) if calls.contains_key(&load.input) => {
                    Call::of(load.names[0], calls[&load.input], load.index.clone())
                }
                Statement::Load(load) if starts.contains_key(&load.input) => {
                    let mut args = vec![at.clone()];
                    args.extend(load.index.iter().cloned());
                    Call::of(load.names[0], &starts[&load.input], args.into())
                }
                Statement::Call(call) if closed.contains_key(&object(&call.target.0)) => {
                    at_step(call, &closed[&object(&call.target.0)], at.clone())
                }
                _ => stmt.clone(),
            })
        })
    }
    for inner in &held {
        let place = seeded_from(inner).unwrap();
        let (flat, axes, result) = stored(walked, seed_buffer(place))?;
        // A cell of one position has no loop left: it keeps the axis the recurrence has for it.
        let axes: Vec<Arc<Axis>> = axes
            .into_iter()
            .zip(&inner.axes[1..])
            .map(|(bound, given)| bound.unwrap_or_else(|| given.clone()))
            .collect();
        if flat
            .iter_stmts()
            .iter()
            .any(|stmt| matches!(&**stmt, Statement::Load(load) if load.input == Name::from(BACK)))
        {
            return Err(Error::Value(format!(
                "the recurrence {} starts from the state of the step it stands in",
                inner.name
            )));
        }
        let mut cell = vec![walk.clone()];
        cell.extend(axes);
        let start = Subroutine::new(
            inner.seed.as_ref().and_then(Seed::value).unwrap().name,
            cell.into(),
            back(&flat, &Expression::var(STEP), &calls, &closed, &starts),
            result,
            None,
        )?;
        starts.insert(seed_buffer(place), start.clone());
        // The step is a cell of the recurrence, after its own step, under a name its body does not hold.
        let taken: HashSet<Name> = inner
            .axes
            .iter()
            .map(|axis| axis.name)
            .chain(inner.body.axis_names().iter().copied())
            .chain(inner.body.defined().iter().copied())
            .collect();
        let outer = (0..)
            .map(|n| Name::new(&format!("{STEP}{n}")))
            .find(|name| !taken.contains(name))
            .unwrap();
        let at = Expression::var(&outer);
        let body = back(&inner.body, &at, &calls, &closed, &starts).map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Recur(recur) => {
                    let mut args = vec![recur.args[0].clone(), at.clone()];
                    args.extend(recur.args[1..].iter().cloned());
                    Arc::new(Statement::Recur(Recur {
                        args: args.into(),
                        ..recur.clone()
                    }))
                }
                _ => stmt.clone(),
            })
        });
        let mut axes = vec![
            inner.axes[0].clone(),
            Axis::new(&outer, Dim::static_(steps as i64), None),
        ];
        axes.extend(inner.axes[1..].iter().cloned());
        let over = Subroutine::new(
            inner.name,
            axes.into(),
            body,
            inner.result,
            Some(Seed::Value(start)),
        )?;
        places.insert(place, over.clone());
        closed.insert(object(inner), over);
    }
    let (flat, cell, result) = stored(walked, Name::from(RETURN))?;
    let cells: Vec<bool> = cell.iter().map(Option::is_some).collect();
    let mut axes = vec![walk];
    axes.extend(cell.into_iter().flatten());
    // What the recurrence starts from, over its cells: the value the first step read, at `0` where that value has a
    // parameter of one position, or the buffer the first step loaded, cell for cell.
    let seed = {
        let given: Vec<Arc<Axis>> = first
            .axes
            .iter()
            .zip(&cells)
            .filter(|(_, cell)| **cell)
            .map(|(axis, _)| axis.clone())
            .collect();
        let at: Exprs = first
            .axes
            .iter()
            .zip(&cells)
            .map(|(axis, cell)| match cell {
                true => Expression::var(axis.name.as_ref()),
                false => Expression::int(0),
            })
            .collect();
        let name = Name::from("seed");
        let read = match seed {
            Start::Value(_) if cells.iter().all(|cell| *cell) => None,
            Start::Value(value) => Some(Call::of(name, &all.values[value].sub, at)),
            Start::State(value, step) => {
                let held = &all.values[value];
                let theirs = several(&held.cells()[1..]);
                let ours: Vec<&Dim> = first.axes.iter().map(|axis| &axis.extent).collect();
                let read = across(&at, &several(&ours), &theirs);
                Some(state_read(name, &held.sub, step, read.into_iter()))
            }
            Start::Neutral(op, dtype) => {
                let neutral = op.info().neutral.unwrap_or_default();
                Some(neutral_value(name, neutral, dtype))
            }
            // The load says the type the body's loads of the buffer say: one cell is one value to every reader.
            Start::Buffer(buffer) => Some(Arc::new(Statement::Load(Load {
                names: Arc::from([name]),
                input: buffer,
                index: match all.entries(buffer) == at.len() {
                    true => at,
                    false => among(&at, &cells).collect(),
                },
                dtype: all.said(buffer),
                carried: Name::from(""),
            }))),
        };
        match (read, seed) {
            (Some(read), _) => {
                // Named by the state it starts: a body may hold two recurrences, and a name stands for one thing.
                let called = Name::new(&format!("{}__seed", first.name));
                Subroutine::new(called, given.into(), Body::new(vec![read]), name, None)?
            }
            (None, Start::Value(value)) => all.values[value].sub.clone(),
            (None, _) => unreachable!("a buffer is read by a load, and a state by a call"),
        }
    };
    let before = Expression::binary(
        Operation::Subtract,
        Expression::var(STEP),
        Expression::int(1),
    );
    let body =
        back(&flat, &Expression::var(STEP), &calls, &closed, &starts).map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Load(load) if load.input == Name::from(BACK) => {
                    let mut args = vec![before.clone()];
                    args.extend(among(&load.index, &cells));
                    Arc::new(Statement::Recur(Recur {
                        name: load.names[0],
                        args: args.into(),
                    }))
                }
                _ => stmt.clone(),
            })
        });
    Ok(Rolled {
        recurrence: Subroutine::new(
            first.name,
            axes.into(),
            body,
            result,
            Some(Seed::Value(seed)),
        )?,
        cells,
        held: places,
    })
}

fn extents(axes: &[Arc<Axis>]) -> Vec<&Dim> {
    axes.iter().map(|axis| &axis.extent).collect()
}

/// Which of `cells` hold more than one value. A cell of one value is no cell of a recurrence the roll forms, and it
/// is one of a value the join stores and of a recurrence the lowering wrote, so two of them are read cell for cell
/// by the cells that tell one value from another.
fn several(cells: &[&Dim]) -> Vec<bool> {
    cells
        .iter()
        .map(|cell| cell.as_static() != Some(1))
        .collect()
}

/// `read`, the values at the cells of `theirs` that hold more than one value, at the cells of `ours` that do, and
/// `0` at every other cell of `ours`.
fn across(read: &[Expression], theirs: &[bool], ours: &[bool]) -> Vec<Expression> {
    let mut kept = (read.iter().zip(theirs)).filter(|(_, kept)| **kept);
    let mut next = || kept.next().map(|(value, _)| value.clone());
    let at = |held: &bool| held.then(&mut next).flatten().unwrap_or(Expression::int(0));
    ours.iter().map(at).collect()
}

/// The read of the state `recurrence` holds at `step`, at the cell `at`, under `name`.
fn state_read(
    name: Name,
    recurrence: &Arc<Subroutine>,
    step: i64,
    at: impl Iterator<Item = Expression>,
) -> Arc<Statement> {
    let mut args = vec![Expression::int(step)];
    args.extend(at);
    Call::of(name, recurrence, args.into())
}

/// `call`, the call of a recurrence a step holds, as the call of `over`, that recurrence over the steps, at `step`.
fn at_step(call: &Call, over: &Arc<Subroutine>, step: Expression) -> Arc<Statement> {
    let mut args = vec![call.args[0].clone(), step];
    args.extend(call.args[1..].iter().cloned());
    Arc::new(Statement::Call(Call {
        target: SubroutineRef(over.clone()),
        args: args.into(),
        ..call.clone()
    }))
}

/// The entries of `at`, a state's cell as its subroutine takes it, that are cells of its recurrence.
fn among(at: &Exprs, cells: &[bool]) -> impl Iterator<Item = Expression> {
    at.iter()
        .zip(cells)
        .filter(|(_, cell)| **cell)
        .map(|(entry, _)| entry.clone())
}

/// What a step's kernel stores to one buffer ([`stored`]): the statements, the axis of each index entry, the value.
pub(super) type Stored = (Body, Vec<Option<Arc<Axis>>>, Name);

/// What `walked`, the kernel of a step, stores to `output`: the statements it is computed with, the loops around
/// its store taken off, the axis of each entry of the store's index ([`stored_cells`]) and the name of the value. An
/// entry of one position has no loop left, and so no axis.
pub(super) fn stored(walked: &Body, output: Name) -> Result<Stored> {
    // The kernel with that store alone, as the kernel that stores a subroutine is.
    let alone = walked
        .map_stmts(&mut |stmt| match &**stmt {
            Statement::Write(write) if write.output == output => {
                Some(Arc::new(Statement::Write(Write {
                    output: Name::from(RETURN),
                    ..write.clone()
                })))
            }
            Statement::Write(_) => None,
            _ => Some(stmt.clone()),
        })
        .pruned(&[])?;
    let (flat, around, store) = unnest(&alone, &is_store)?;
    let called = |place| Name::new(&format!("_cell{place}"));
    let (axes, digit_of) = stored_cells(&store.index, &around, &called)?;
    let read = |stmt: &Arc<Statement>| Statement::substitute(stmt, &digit_of);
    let flat = Body::new(flat.iter().map(read).collect());
    Ok((flat, axes, store.values[0]))
}

/// `body` with each read of a state of `at` a call of `recurrence` at the step `at` gives it: a call of the state,
/// in the body and in every subroutine it reaches, and a store of the state by the body. `cells` says which of a
/// state's arguments are cells of the recurrence. A call of a recurrence of `held`, one a step held, is a call of
/// the recurrence `held` gives for it at its step.
fn retargeted(
    body: &Body,
    all: &Values,
    at: &HashMap<usize, i64>,
    recurrence: &Arc<Subroutine>,
    cells: &[bool],
    held: &HashMap<usize, (Arc<Subroutine>, i64)>,
) -> Result<Body> {
    let steps: HashMap<usize, i64> = at
        .iter()
        .filter(|(state, _)| all.values[**state].called)
        .map(|(state, step)| (object(&all.values[*state].sub), *step))
        .collect();
    let stored: HashMap<Name, (i64, &Exprs)> = at
        .iter()
        .filter_map(|(state, step)| {
            let (output, cell) = all.values[*state].stored.as_ref()?;
            Some((*output, (*step, cell)))
        })
        .collect();
    let read = |call: &Call| {
        let target = object(&call.target.0);
        if let Some(step) = steps.get(&target) {
            let at = among(&call.args, cells);
            return Some(state_read(call.name, recurrence, *step, at));
        }
        let (over, step) = held.get(&target)?;
        Some(at_step(call, over, Expression::int(*step)))
    };
    // A recurrence that starts from a state of the chain starts from the recurrence at that state's step: its seed
    // is that read, as it is where the other chain rolled first.
    let start = |seed: &Arc<Subroutine>| -> Result<Option<Arc<Subroutine>>> {
        let Some(step) = steps.get(&object(seed)) else {
            return Ok(None);
        };
        let read = state_read(
            seed.result,
            recurrence,
            *step,
            among(&seed.its_cell(), cells),
        );
        seed.with_parts(seed.axes.clone(), Body::new(vec![read]), None)
            .map(Some)
    };
    type Seeded<'a> = &'a dyn Fn(&Arc<Subroutine>) -> Result<Option<Arc<Subroutine>>>;
    fn over(
        sub: &Arc<Subroutine>,
        read: &dyn Fn(&Call) -> Option<Arc<Statement>>,
        start: Seeded<'_>,
        done: &mut HashMap<usize, Arc<Subroutine>>,
    ) -> Result<Arc<Subroutine>> {
        if let Some(found) = done.get(&object(sub)) {
            return Ok(found.clone());
        }
        let inner = calls(&sub.body, read, start, done)?;
        let seed = (sub.seed.as_ref())
            .map(|seed| {
                seed.map(|seed| match start(seed)? {
                    Some(read) => Ok(read),
                    None => over(seed, read, start, done),
                })
            })
            .transpose()?;
        let found = sub.with_parts(sub.axes.clone(), inner, seed)?;
        done.insert(object(sub), found.clone());
        Ok(found)
    }
    fn calls(
        body: &Body,
        read: &dyn Fn(&Call) -> Option<Arc<Statement>>,
        start: Seeded<'_>,
        done: &mut HashMap<usize, Arc<Subroutine>>,
    ) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            if let Some(rolled) = read(call) {
                return Ok(Some(rolled));
            }
            call.try_map_subroutines(stmt, &mut |sub| over(sub, read, start, done))
                .map(Some)
        })
    }
    let mut done = HashMap::new();
    let read_through = calls(body, &read, &start, &mut done)?;
    if stored.is_empty() {
        return Ok(read_through);
    }
    // A state the body stores is read from the recurrence where it is stored, and what computed it there goes.
    let stores = read_through.map(&mut |stmt| {
        let Statement::Write(write) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        let Some((step, cell)) = stored.get(&write.output) else {
            return Some(vec![stmt.clone()]);
        };
        let name = Name::new(&format!("{}__rolled", write.values[0]));
        Some(vec![
            state_read(name, recurrence, *step, among(cell, cells)),
            Arc::new(Statement::Write(Write {
                values: Arc::from([name]),
                ..write.clone()
            })),
        ])
    });
    stores.pruned(&[])
}

#[cfg(test)]
mod tests {
    use super::roll_chains;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// The states of a chain are its values whether the body names them or not.
    #[test]
    fn a_chain_is_one_recurrence_whether_or_not_its_values_are_named() {
        let named = "sub y0(p in 0..5) -> v:
  x = load X[0, p]
  v = exp(x)
sub s1(p in 0..5) -> v:
  a = call y0[X](p)
  x = load X[1, p]
  b = exp(x)
  v = a * b
for t in 0..3:
  for j in 0..5:
    y0 = call y0[X](j)
    s1 = call s1[X](j)
    x2 = load X[2, j]
    y2 = exp(x2)
    s2 = s1 * y2
    v = select:
      y0 when 0 == t
      s1 when 1 == t
      s2 when true
    out[t, j] = v";
        let plain = "for t in 0..3:
  for j in 0..5:
    x0 = load X[0, j]
    y0 = exp(x0)
    x1 = load X[1, j]
    y1 = exp(x1)
    s1 = y0 * y1
    x2 = load X[2, j]
    y2 = exp(x2)
    s2 = s1 * y2
    v = select:
      y0 when 0 == t
      s1 when 1 == t
      s2 when true
    out[t, j] = v";
        let once = normalize_body(&body(plain)).unwrap();
        let seen = text(&once);
        assert_eq!(seen.matches(" seed ").count(), 1, "{seen}");
        assert_eq!(text(&afresh(&seen)), seen);
        assert_eq!(text(&normalize_body(&body(named)).unwrap()), seen);
    }

    /// A state held in a buffer makes `b`, `b + u` and `b + 2 * u` a chain. The kernel written out is what the lift
    /// made of it, so only its normal form rolls one.
    #[test]
    fn a_body_written_out_gains_no_recurrence() {
        let held = body(
            "for t in 1..3:
  for i in 0..4:
    back = load state[t - 1, i]
    x = load a[t, i]
    u = x * back
    b = load b[t, i]
    s = u + b
    o = s + u
    state[t, i] = s
    out[t, i] = o",
        );
        let seen = text(&crate::normalize::written_out(&held).unwrap());
        assert!(!seen.contains("call "), "{seen}");
    }

    /// A state over four by four cells, each step a product of the state before with a matrix of the step: the
    /// state is read at other cells than the one a step stores, so written out every step derives the one before.
    fn products(steps: usize, seed: &str) -> String {
        let mut text = format!("sub start(i in 0..4, j in 0..4) -> z:\n  {seed}\n");
        let mut before = "start".to_string();
        let mut buffers = if seed.contains("load") { "S" } else { "" }.to_string();
        for step in 0..steps {
            text.push_str(&format!(
                "sub s{step}(i in 0..4, j in 0..4) -> v:
  for k in 0..4:
    x = call {before}[{buffers}](i, k)
    w = load W[{step}, k, j]
    y = x * w
    acc <- add(acc, y) over k
  u = load U[{step}, i, j]
  v = acc + u
"
            ));
            before = format!("s{step}");
            buffers = if seed.contains("load") {
                "S, W, U"
            } else {
                "W, U"
            }
            .to_string();
        }
        text.push_str(&format!(
            "for a in 0..4:
  for b in 0..4:
    p = call {before}[{buffers}](a, b)
    out[a, b] = p"
        ));
        text
    }

    #[test]
    fn a_chain_of_steps_that_read_the_state_at_other_cells_is_one_recurrence() {
        for (seed, steps) in [
            ("let f32 z = 0.0", 3),
            ("z = load S[i, j]", 3),
            ("let f32 z = 0.0", 2),
        ] {
            let given = body(&products(steps, seed));
            let (rolled, refused) = roll_chains(&given).unwrap();
            let spelled = text(&rolled);
            assert!(refused.is_empty(), "{refused:?}");
            assert_eq!(spelled.matches(" seed ").count(), 1, "{spelled}");
            assert!(
                spelled.contains(&format!("_step in 0..{steps}")),
                "{spelled}"
            );
            assert!(spelled.contains("recur(_step - 1, "), "{spelled}");
            // The body reads the recurrence at its last step, and the form is final.
            assert!(
                spelled.contains(&format!("({}, a, b)", steps - 1)),
                "{spelled}"
            );
            let normal = normalize_body(&given).unwrap();
            assert_eq!(
                text(&normal).matches(" seed ").count(),
                1,
                "{}",
                text(&normal)
            );
            let again = written_out_afresh(&text(&normal));
            assert!(again == normal, "{}\n{}", text(&normal), text(&again));
        }
    }

    /// A window of three values that takes one more at each step and drops its first. Each state is a choice among
    /// values that are there already, so the chain is none.
    #[test]
    fn a_chain_whose_steps_only_move_the_state_is_no_recurrence() {
        let mut text = "sub s0(p in 0..3) -> z:\n  z = load A[p]\n".to_string();
        for step in 1..5 {
            let before = step - 1;
            let given = if step == 1 { "A" } else { "A, X" };
            text.push_str(&format!(
                "sub s{step}(p in 0..3) -> v:
  a = call s{before}[{given}](p < 2 ? p + 1 : 0)
  b = load X[{before}]
  v = select:
    a when p < 2
    b when true
"
            ));
        }
        text.push_str("for i in 0..3:\n  v = call s4[A, X](i)\n  out[i] = v");
        let given = body(&text);
        let (_, refused) = roll_chains(&given).unwrap();
        assert!(
            refused
                .iter()
                .any(|why| why.contains("only moves its state")),
            "{refused:?}"
        );
        let normal = crate::normalize::testing::text(&normalize_body(&given).unwrap());
        assert!(!normal.contains("recur("), "{normal}");
        assert!(
            normal.contains("load X[i + 1]") || normal.contains("load X[a0 + 1]"),
            "{normal}"
        );
    }

    /// A forward substitution over the rows of a five by five matrix, a row a step: row `r` takes the rows before
    /// it. The step of the first row sums over one row, so it holds no loop where the others hold one.
    fn rows() -> String {
        let mut text =
            "sub start(i in 0..5, j in 0..5) -> z:\n  f32 z = load A[i, j]\n".to_string();
        let mut before = "start".to_string();
        for row in 1..5 {
            text.push_str(&format!(
                "sub s{row}(i in 0..5, j in 0..5) -> v:
  for m in 0..{row}:
    coef = call {before}[A]({row}, m)
    x = call {before}[A](m, j)
    p = coef * x
    acc <- add(acc, p) over m
  own = call {before}[A]({row}, j)
  new = acc + own
  old = call {before}[A](i, j)
  v = select:
    new when {row} == i && j < {row}
    old when true
"
            ));
            before = format!("s{row}");
        }
        text.push_str(&format!(
            "for a in 0..5:
  for b in 0..5:
    p = call {before}[A](a, b)
    out[a, b] = p"
        ));
        text
    }

    #[test]
    fn a_step_at_the_edge_of_a_walk_is_the_others_body_at_its_place() {
        let given = body(&rows());
        let (rolled, refused) = roll_chains(&given).unwrap();
        let spelled = text(&rolled);
        assert!(refused.is_empty(), "{refused:?}");
        // Every row is a step, the first among them, and the walk starts from the matrix.
        assert_eq!(spelled.matches(" seed ").count(), 1, "{spelled}");
        assert!(spelled.contains("_step in 0..4"), "{spelled}");
        assert!(spelled.contains("(3, a, b)"), "{spelled}");
        let normal = normalize_body(&given).unwrap();
        let again = written_out_afresh(&text(&normal));
        assert!(again == normal, "{}\n{}", text(&normal), text(&again));
    }

    /// A guard of the row a step writes is the end of a range at the last row, and no other row's.
    #[test]
    fn a_step_whose_guard_folds_at_the_last_row_is_a_step() {
        let mut guarded = rows()
            .replace("[A]", "[A, B]")
            .replace("start[A, B]", "start[A]");
        for row in 1..5 {
            let own = format!("({row}, j)\n");
            guarded = guarded.replace(&own, &format!("{own}  b = load B[{row} == i ? j : 0]\n"));
        }
        let guarded = guarded.replace("new = acc + own", "far = own * b\n  new = acc + far");
        let (rolled, refused) = roll_chains(&body(&guarded)).unwrap();
        assert!(refused.is_empty(), "{refused:?}");
        assert!(text(&rolled).contains("_step in 0..4"), "{}", text(&rolled));
    }

    /// A select of the values `r0`, `r1` and so on by the coordinate `t`.
    fn stacked(count: usize) -> String {
        let last = count - 1;
        let row = |t| format!("      r{t} when {t} == t\n");
        let rows: String = (0..last).map(row).collect();
        format!("    v = select:\n{rows}      r{last} when true\n")
    }

    #[test]
    fn a_cell_of_one_value_is_no_cell_of_a_walks_state() {
        // `s = a[t] * s + u[t]` from a row of `S`: states that are rows, as a stack takes them, and tables of one row, as
        // a concatenation does.
        let walk = |axis: &str, at: &str, start: &str| {
            let mut text = String::new();
            let mut before = format!("load S[{start}]");
            for t in 0..4 {
                text.push_str(&format!(
                    "sub s{t}({axis}j in 0..8) -> v:
  x = {before}
  a = load A[{t}, j]
  u = load U[{t}, j]
  y = a * x
  v = u + y
"
                ));
                before = format!("call s{t}[S, A, U]({at}j)");
            }
            let read = |t| format!("    r{t} = call s{t}[S, A, U]({at}j)\n");
            let reads: String = (0..4).map(read).collect();
            let given = format!(
                "{text}for t in 0..4:\n  for j in 0..8:\n{reads}{}    out[t, j] = v",
                stacked(4)
            );
            crate::normalize::testing::text(&normalize_body(&body(&given)).unwrap())
        };
        let stack = walk("", "", "j");
        assert_eq!(stack.matches(" = load A[").count(), 1, "{stack}");
        assert_eq!(walk("i in 0..1, ", "0, ", "j"), stack);
        // From the row turned around it is another walk: the first step reads no cell of the state.
        let turned = walk("i in 0..1, ", "0, ", "7 - j");
        assert_eq!(turned.matches(" = load A[").count(), 2, "{turned}");
    }

    #[test]
    fn the_later_steps_say_which_of_two_values_a_walk_starts_from() {
        // A running sum of rows of a product. Its first state is the sum of two of them: either could be the start.
        let sums = |rows: [usize; 5]| {
            let mut text = String::new();
            for row in rows {
                text.push_str(&format!(
                    "sub y{row}(j in 0..8) -> s:
  for k in 0..4:
    a = load A[{row}, k]
    b = load B[k, j]
    p = a * b
    s <- add(s, p) over k
"
                ));
            }
            let mut before = format!("y{}", rows[0]);
            for (t, row) in rows[1..].iter().enumerate() {
                text.push_str(&format!(
                    "sub t{t}(j in 0..8) -> v:
  x = call {before}[A, B](j)
  y = call y{row}[A, B](j)
  v = x + y
"
                ));
                before = format!("t{t}");
            }
            let read = |t| format!("    r{t} = call t{t}[A, B](j)\n");
            let reads: String = (0..4).map(read).collect();
            let given = format!(
                "{text}for t in 0..4:\n  for j in 0..8:\n{reads}{}    out[t, j] = v",
                stacked(4)
            );
            crate::normalize::testing::text(&roll_chains(&body(&given)).unwrap().0)
        };
        for (rows, start) in [([1, 0, 2, 4, 6], "y1"), ([5, 1, 2, 3, 4], "y5")] {
            let seen = sums(rows);
            assert!(seen.contains("_step in 0..4"), "{seen}");
            assert!(seen.contains(&format!(" seed {start}[")), "{seen}");
        }
        // The row ahead of the others is a step too: the walk starts from zero.
        assert!(sums([0, 1, 2, 3, 4]).contains("_step in 0..5"));
        // Rows at no stride are no steps of one walk, whichever of the two it would start from.
        let seen = sums([0, 1, 2, 4, 7]);
        assert!(!seen.contains("_step in 0..4"), "{seen}");
    }

    /// `steps` of `x = A[t] * x + B[t]` from `S`, of which the last `kept` states are stored, as statements.
    fn statements(steps: usize, kept: usize) -> String {
        let mut text = "for j in 0..8:\n  q = load S[j]\n".to_string();
        let mut before = "q".to_string();
        for t in 0..steps {
            text.push_str(&format!(
                "  a{t} = load A[{t}, j]\n  b{t} = load B[{t}, j]\n  p{t} = a{t} * {before}\n  q{t} = p{t} + b{t}\n"
            ));
            before = format!("q{t}");
        }
        for at in 0..kept {
            text.push_str(&format!("  out[{at}, j] = q{}\n", steps - 1 - at));
        }
        text
    }

    fn normal(given: &str) -> String {
        let once = normalize_body(&body(given)).unwrap();
        assert_eq!(afresh(&text(&once)), once, "{}", text(&once));
        text(&once)
    }

    #[test]
    fn a_walk_is_one_recurrence_at_any_number_of_steps_and_states_read() {
        let joined = |steps: usize, kept: usize| {
            let mut text = String::new();
            let mut before = "load S[j]".to_string();
            for t in 0..steps {
                text.push_str(&format!(
                    "sub q{t}(j in 0..8) -> q:\n  a = load A[{t}, j]\n  x = {before}\n  p = a * x\n  b = load B[{t}, j]\n  q = p + b\n"
                ));
                before = format!("call q{t}[A, S, B](j)");
            }
            text.push_str("for j in 0..8:\n");
            for at in 0..kept {
                let t = steps - 1 - at;
                text.push_str(&format!(
                    "  v{at} = call q{t}[A, S, B](j)\n  out[{at}, j] = v{at}\n"
                ));
            }
            text
        };
        for steps in [2, 3, 4, 6] {
            for kept in [1, 2] {
                let seen = normal(&statements(steps, kept));
                assert_eq!(seen, normal(&joined(steps, kept)), "{steps} steps, {kept}");
                assert_eq!(seen.matches(" = load A[").count(), 1, "{seen}");
            }
        }
        // Steps that each read a buffer of their own are no steps of one walk.
        let other = statements(3, 1).replace("load A[1", "load C[1");
        let seen = normal(&other.replace("load A[2", "load D[2"));
        assert!(!seen.contains("recur("), "{seen}");
    }

    #[test]
    fn every_walk_of_a_kernel_rolls_whichever_stands_first() {
        let one = statements(4, 1);
        let lines = |text: &str| text.split_once('\n').unwrap().1.to_string();
        let mut other = lines(&statements(6, 1));
        for (from, to) in [
            ("out[", "far["),
            ("load A", "load C"),
            (" b", " e"),
            (" a", " c"),
            (" p", " r"),
            (" q", " t"),
        ] {
            other = other.replace(from, to);
        }
        let both = normal(&(one.clone() + &other));
        assert_eq!(both.matches("recur(").count(), 2, "{both}");
        let turned = "for j in 0..8:\n".to_string() + &other + &lines(&one);
        assert_eq!(normal(&turned), both);
    }

    /// A walk that starts from one of the states of another starts from that state, whichever it is, and no step of the
    /// other is spelled again.
    #[test]
    fn a_walk_that_starts_from_a_step_of_another_is_read_after_it() {
        fn walk(
            text: &mut String,
            (name, buffer): (&str, &str),
            rows: usize,
            from: &str,
            step: &str,
        ) {
            let mut state = from.to_string();
            for row in 0..rows {
                let read = format!("{name}x{row}");
                let next = step.replace('s', &state).replace('y', &read);
                state = format!("{name}{row}");
                text.push_str(&format!(
                    "  {read} = load {buffer}[{row}, j]\n  {state} = {next}\n  {buffer}_out[{row}, j] = {state}\n"
                ));
            }
        }
        for at in 0..5 {
            let mut text = "for j in 0..5:\n  z = load Z[j]\n".to_string();
            walk(&mut text, ("a", "X"), 5, "z", "y + y * s");
            walk(&mut text, ("b", "Y"), 4, &format!("a{at}"), "maximum(s, y)");
            let seen = normal(&text);
            let counted = |what: &str| seen.matches(what).count();
            assert_eq!((counted(" seed "), counted(" = load X[")), (2, 1), "{seen}");
            assert!(seen.contains(&format!("({at}, p0)")), "{seen}");
        }
    }

    #[test]
    fn a_walk_whose_first_state_is_its_step_from_the_neutral_value_starts_there() {
        // Each row taken into the one state, every state stored: from the first row, and from a value before it.
        let walk = |op: &str, start: Option<&str>| {
            let taken =
                |before: &str, row: usize| op.replace('s', before).replace('y', &format!("y{row}"));
            let mut text = "for j in 0..8:\n".to_string();
            for row in 0..5 {
                text.push_str(&format!(
                    "  f32 x{row} = load X[{row}, j]\n  y{row} = exp(x{row})\n"
                ));
            }
            match start {
                None => text.push_str("  s0 = y0\n"),
                Some(start) => {
                    let first = taken("z", 0);
                    text.push_str(&format!("  let f32 z = {start}\n  s0 = {first}\n"));
                }
            }
            for row in 1..5 {
                let next = taken(&format!("s{}", row - 1), row);
                text.push_str(&format!("  s{row} = {next}\n"));
            }
            for row in 0..5 {
                text.push_str(&format!("  out[{row}, j] = s{row}\n"));
            }
            normal(&text)
        };
        for (op, neutral) in [
            ("s + y", "0.0"),
            ("y * s", "1.0"),
            ("maximum(s, y)", "-inf"),
        ] {
            let seen = walk(op, None);
            assert_eq!(seen, walk(op, Some(neutral)), "{op}");
            assert!(seen.contains("(p0 in 0..5, p1 in 0..8)"), "{seen}");
        }
        // Less each row, the first state is no step from zero: that is the first row with its sign turned.
        let seen = walk("s - y", None);
        assert!(seen.contains("(p0 in 0..4, p1 in 0..8)"), "{seen}");
        assert_ne!(seen, walk("s - y", Some("0.0")));
    }

    /// A triangular solve in place over `rows` rows: row `r` gains its product with the rows ahead of it, of which row 1
    /// has one, taken as `first` says.
    fn solve(rows: usize, first: &str) -> String {
        let mut text = "sub m0(r in 0..N, c in 0..N) -> v:\n  f32 v = load X[r, c]\n".to_string();
        for row in 1..rows {
            let before = row - 1;
            let sum = match row {
                1 => format!("  a = call m0[X](0, c)\n  b = call m0[X](1, 0)\n  s = {first}\n"),
                _ => format!(
                    "  for k in 0..{row}:
    a = call m{before}[X](k, c)
    b = call m{before}[X]({row}, k)
    p = a * b
    s <- add(s, p) over k
"
                ),
            };
            text.push_str(&format!(
                "sub t{row}(c in 0..{row}) -> v:
{sum}  x = call m{before}[X]({row}, c)
  v = x + s
sub m{row}(r in 0..N, c in 0..N) -> v:
  x = call m{before}[X](r, c)
  y = call t{row}[X](r == {row} && c < {row} ? c : 0)
  v = select:
    y when r == {row} && c < {row}
    x when true
"
            ));
        }
        text.push_str(&format!(
            "for r in 0..N:\n  for c in 0..N:\n    v = call m{}[X](r, c)\n    out[r, c] = v\n",
            rows - 1
        ));
        text.replace('N', &rows.to_string())
    }

    #[test]
    fn a_walk_of_two_steps_is_the_walk_of_more() {
        // The form with its integers and the names that follow from them left out.
        let bare = |text: &str| -> Vec<String> {
            text.split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|word| !word.starts_with("s_") && word.parse::<i64>().is_err())
                .map(str::to_owned)
                .collect()
        };
        let held = normal(&solve(5, "a * b"));
        for rows in [3, 4, 6] {
            let seen = normal(&solve(rows, "a * b"));
            assert_eq!(bare(&seen), bare(&held), "{rows} rows: {seen}");
        }
        // One whose first row is another computation is no walk of two steps.
        let seen = normal(&solve(3, "a + b"));
        assert!(!seen.contains("recur("), "{seen}");
    }

    #[test]
    fn a_step_that_would_read_one_row_twice_is_no_step_ahead() {
        // `s3` is `x7 - x5 + s1`, and `s1` is the start. `x0 - x0` added to the start is the start too, of a row the
        // kernel does not read.
        let mut source = "for j in 0..5:\n  s = load S[j]\n".to_string();
        for (at, row) in [3, 3, 5, 7].iter().enumerate() {
            let before = match at {
                0 => "s".to_string(),
                _ => format!("s{}", at - 1),
            };
            source.push_str(&format!(
                "  x{at} = load X[{row}, j]\n  s{at} = x{at} - {before}\n  out[{at}, j] = s{at}\n"
            ));
        }
        let seen = normal(&source);
        assert!(!seen.contains("* p0, p1]"), "{seen}");
    }

    /// Two walks, one after the other: `columns` steps that each divide a column by its sum, then `rows` steps that
    /// each divide a row by its sum, from where the first walk stood.
    fn walks(columns: usize, rows: usize, batch: bool) -> String {
        // The values a join stores stand over every cell of their buffer, a batch of one among them.
        let (cell, zero) = if batch {
            ("b in 0..1, ", "0, ")
        } else {
            ("", "")
        };
        let mut text =
            format!("sub start({cell}i in 0..4, j in 0..4) -> z:\n  z = load X[{zero}i, j]\n");
        let mut before = "start".to_string();
        for step in 0..columns + rows {
            let (at, name) = match step < columns {
                true => ("m, j", format!("c{step}")),
                false => ("i, m", format!("r{}", step - columns)),
            };
            text.push_str(&format!(
                "sub {name}({cell}i in 0..4, j in 0..4) -> v:
  for m in 0..4:
    x = call {before}[X]({zero}{at})
    acc <- add(acc, x) over m
  own = call {before}[X]({zero}i, j)
  v = own / acc
"
            ));
            before = name;
        }
        text.push_str(&format!(
            "for a in 0..4:
  for b in 0..4:
    p = call {before}[X]({zero}a, b)
    out[{zero}a, b] = p"
        ));
        text
    }

    #[test]
    fn a_walk_that_starts_from_another_walks_state_is_a_recurrence_whichever_rolls_first() {
        // The longer walk takes more of the body and rolls first: the columns, then the rows, and the rows first.
        // A state the join stores stands over a batch of one, which is no cell of the recurrence the first walk
        // rolls into: the second walk starts from that recurrence all the same.
        for (columns, rows, batch) in [
            (3, 2, false),
            (2, 3, false),
            (2, 2, false),
            (3, 2, true),
            (2, 3, true),
            (2, 2, true),
        ] {
            let given = body(&walks(columns, rows, batch));
            let (rolled, refused) = roll_chains(&given).unwrap();
            let spelled = text(&rolled);
            assert!(refused.is_empty(), "{columns} {rows}: {refused:?}");
            assert_eq!(
                spelled.matches(" seed ").count(),
                2,
                "{columns} {rows}: {spelled}"
            );
            for steps in [columns, rows] {
                assert!(
                    spelled.contains(&format!("_step in 0..{steps}")),
                    "{spelled}"
                );
            }
            // The rows start from the state the columns end in, and the body reads the rows' last state.
            let read = format!("({}, i, j)", columns - 1);
            assert_eq!(
                spelled.matches(&read).count(),
                1,
                "{columns} {rows}: {spelled}"
            );
            assert!(
                spelled.contains(&format!("({}, a, b)", rows - 1)),
                "{spelled}"
            );
            let normal = normalize_body(&given).unwrap();
            let again = written_out_afresh(&text(&normal));
            assert!(again == normal, "{}\n{}", text(&normal), text(&again));
        }
    }

    #[test]
    fn steps_that_read_every_place_where_the_one_before_does_are_no_recurrence() {
        // Four values, each `step` of the one before, given as statements and as subroutines, with every state stored.
        let given = |step: &dyn Fn(usize) -> String, joined: bool| {
            let mut text = String::new();
            let mut body = "for i in 0..4:\n  x0 = load S[i]\n".to_string();
            for at in 0..4 {
                if joined {
                    let before = match at {
                        0 => "load S[i]".to_string(),
                        _ => format!("call s{}[S, A](i)", at - 1),
                    };
                    let step = step(at).replace(&format!("x{at}"), "x");
                    text.push_str(&format!(
                        "sub s{at}(i in 0..4) -> v:\n  x = {before}\n  a = load A[{at}, i]\n  v = {step}\n"
                    ));
                    body.push_str(&format!("  x{} = call s{at}[S, A](i)\n", at + 1));
                } else {
                    let step = step(at).replace(" a ", &format!(" a{at} "));
                    body.push_str(&format!(
                        "  a{at} = load A[{at}, i]\n  x{} = {step}\n",
                        at + 1
                    ));
                }
                body.push_str(&format!("  out[{at}, i] = x{}\n", at + 1));
            }
            normal(&(text + body.trim_end()))
        };
        // One function applied again and again is the operations it is, whoever reads a state.
        for step in ["tanh(x{})", "x{} - 1.0"] {
            let step = |at: usize| step.replace("{}", &at.to_string());
            let seen = given(&step, false);
            assert!(!seen.contains("recur("), "{seen}");
            assert_eq!(seen, given(&step, true));
        }
        let power = given(&|at| format!("x{at} * x0"), false);
        assert!(!power.contains("recur("), "{power}");
        // With a row of its own each, they walk the rows.
        let rows = |at: usize| format!("x{at} * a + a ");
        let seen = given(&rows, false);
        assert_eq!(seen.matches("recur(").count(), 1, "{seen}");
        assert_eq!(seen, given(&rows, true));
    }

    #[test]
    fn a_step_whose_reads_are_alike_moves_each_to_the_one_it_was_checked_against() {
        // The second step reads rows 2 and 4 where the first read 2 and 1: one read stays and one moves by 3.
        let seen = text(
            &normalize_body(&body(
                "for j in 0..5:
  for k in 0..3:
    f32 x0 = load X[2, k + j]
    f32 x1 = load X[0, k + j]
    y1 = exp(x1)
    z1 = -y1
    s1 = x0 * z1
    f32 x2 = load X[1, k + j]
    s2 = s1 * x2
    f32 x3 = load X[2, k + j]
    s3 = s2 * x3
    f32 x4 = load X[4, k + j]
    s4 = s3 * x4
    acc <- maximum(acc, s4) over k
  out[j] = acc",
            ))
            .unwrap(),
        );
        assert!(seen.contains("load X[3 * p0 + 1, p1]"), "{seen}");
        assert!(seen.contains("load X[2, p1]"), "{seen}");
    }

    #[test]
    fn a_chain_read_at_a_digit_of_its_cell_keeps_every_cell() {
        // Each state is read at `(2 * i + 1) % 8`, a digit of the cell, so the loop of a step is cut into digits and
        // the cell a step stores at is spelled by two loops. It is one parameter of the recurrence all the same.
        let chain = |ahead: &str, cell: &str| {
            let mut given = "sub v0(p in 0..8) -> v:\n  v = load b[p]\n".to_string();
            for (back, at) in (0..3).zip(1..) {
                given += &format!(
                    "sub v{at}(p in 0..8) -> r:\n  c = call v{back}[b]((2 * p + 1) % 8)\n  r = c * c\n"
                );
            }
            given
                + &format!(
                    "{ahead}d = call v3[b]((2 * ({cell}) + 1) % 8)\n    w = d * d\n    O[{cell}] = w"
                )
        };
        for (ahead, cell) in [
            ("for i in 0..8:\n    ", "i"),
            ("for i in 0..2:\n  for j in 0..4:\n    ", "4 * i + j"),
        ] {
            crate::memo::clear_all();
            let form = text(&normalize_body(&body(&chain(ahead, cell))).unwrap());
            assert!(form.contains("recur(p0 - 1, 1, p1, p2)"), "{form}");
            assert!(form.contains("load b[p0 + 2 * p1 + 4 * p2]"), "{form}");
            crate::memo::clear_all();
            assert_eq!(text(&normalize_body(&body(&form)).unwrap()), form);
        }
    }
}
