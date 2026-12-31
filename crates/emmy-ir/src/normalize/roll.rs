//! Copies rolled into one loop: a chain of steps that are one step taken again is one recurrence.
//!
//! Fusion joins a region as subroutines that call each other. A state of a chain is a subroutine whose value the
//! next step reads; what stands between two states is inside the step. A link is a state written with what
//! stands between it and the state before expanded, so that it calls that state and, beside it, only what is no state
//! and computed of none: the inputs of the chain, which every step may read. A step may hold several states in turn;
//! then every second or third of them is a link. Where a run of links is one body with one whole number in it, the
//! run is a recurrence: its step that body, its seed the state ahead of the run, and a call of the k-th link a call of
//! the recurrence at step k. Written out instead, a chain that reads the state before at two cells doubles at every
//! link.
//!
//! A chain whose links are one subroutine each is always rolled. One whose step was put together from several is rolled
//! where the body does not end written out ([`written_out`](super::plain::written_out)): a kernel that does keeps the
//! form it has.
//!
//! Links are one body with one whole number in it where their texts are the same once every name is replaced by
//! the order it is first met in, the call of the state before by a read of the recurrence, and every whole number
//! on a coordinate by a hole: in the index of a load, an argument, a test, a range and the extent of a loop. The
//! numbers of each hole move by one stride from link to link, and the step holds the start and the stride there.
//! That is the plainest case of an exact comparison, and no hash is asked.
//!
//! What is not rolled here stays written out: a link that differs outside its holes, a step that reads cells its
//! state does not have, a link at an end of a run whose number has left its text, statements of the kernel itself,
//! and operands of one sum.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::extend_simplify_ctx;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::expr::{Expression, SimplifyCtx, parse};
use crate::field::SubroutineRef;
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

/// The subroutines `body` reaches through calls, each once, and for each the plain subroutines its own statements
/// call. `None` for one whose statements read a recurrence.
type Called = HashMap<usize, (Arc<Subroutine>, Option<Vec<Arc<Subroutine>>>, usize)>;

fn reached(body: &Body, found: &mut Called) {
    fn met(sub: &Arc<Subroutine>, found: &mut Called) {
        if found.contains_key(&key(sub)) {
            return;
        }
        // Each with its place in the order they are met in, which is the order of the input.
        let place = found.len();
        found.insert(key(sub), (sub.clone(), calls_of(&sub.body), place));
        reached(&sub.body, found);
        if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
            met(seed, found);
        }
    }
    for stmt in body.iter_stmts() {
        if let Statement::Call(call) = &*stmt {
            met(&call.target.0, found);
        }
    }
}

fn calls_of(body: &Body) -> Option<Vec<Arc<Subroutine>>> {
    let mut called: Vec<Arc<Subroutine>> = Vec::new();
    for stmt in body.iter_stmts() {
        match &*stmt {
            Statement::Recur(_) => return None,
            Statement::Call(call) => {
                if call.recur.is_some() || !plain(&call.target.0) {
                    return None;
                }
                if !called.iter().any(|held| Arc::ptr_eq(held, &call.target.0)) {
                    called.push(call.target.0.clone());
                }
            }
            _ => {}
        }
    }
    Some(called)
}

/// `text`, an index, with each whole number in it a hole: the text with `#` for each, and the numbers.
fn holes(text: &str) -> (String, Vec<i64>) {
    let chars: Vec<char> = text.chars().collect();
    let (mut out, mut found, mut at) = (String::new(), Vec::new(), 0);
    let word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    while at < chars.len() {
        let start = at;
        if chars[at].is_ascii_digit() && (at == 0 || !word(chars[at - 1])) {
            while at < chars.len() && chars[at].is_ascii_digit() {
                at += 1;
            }
            let number: String = chars[start..at].iter().collect();
            match (at < chars.len() && word(chars[at]), number.parse::<i64>()) {
                (false, Ok(number)) => {
                    found.push(number);
                    out.push('#');
                }
                _ => out.push_str(&number),
            }
            continue;
        }
        out.push(chars[at]);
        at += 1;
    }
    (out, found)
}

/// What a hole holds in the step: the number as text, or the sum that moves with the step.
type Number<'a> = &'a mut dyn FnMut(i64) -> String;

/// `given` with each whole number in it what `number` gives for that hole.
fn filled(given: &Expression, number: Number) -> Result<Expression> {
    let (text, found) = holes(&given.text());
    if found.is_empty() {
        return Ok(given.clone());
    }
    let mut found = found.into_iter();
    let text: String = (text.chars())
        .map(|c| match c {
            '#' => number(found.next().expect("a hole has its number")),
            other => other.to_string(),
        })
        .collect();
    parse(&text)
}

/// A link read as a step: its statements with the call of `before`, or every call where none is named, a read of the
/// recurrence one step back, and each whole number on a coordinate what `number` gives for that hole, in the order the holes are met. `extent`
/// gives a loop its extent and, where that moves with the step, the end of its range.
fn as_step(
    body: &Body,
    before: Option<&Arc<Subroutine>>,
    back: &Expression,
    number: Number,
    extent: &mut dyn FnMut(i64) -> (i64, Option<String>),
) -> Result<Body> {
    let mut stmts = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let own = match &**stmt {
            Statement::Call(call)
                if before.is_none_or(|before| Arc::ptr_eq(&call.target.0, before)) =>
            {
                let mut args = vec![back.clone()];
                for arg in call.args.iter() {
                    args.push(filled(arg, number)?);
                }
                Arc::new(Statement::Recur(Recur {
                    name: call.name,
                    args: args.into(),
                }))
            }
            Statement::Load(_)
            | Statement::Call(_)
            | Statement::Recur(_)
            | Statement::Select(_)
            | Statement::Cond(_) => {
                Statement::try_map_classed_expressions(stmt, &mut |_, given| filled(given, number))?
            }
            Statement::Loop(l) => {
                let ranged = Statement::try_map_classed_expressions(stmt, &mut |_, given| {
                    filled(given, number)
                })?;
                match (l.axis.extent.as_static(), &l.range) {
                    (Some(trips), range) => {
                        let (fixed, end) = extent(trips);
                        let Statement::Loop(ranged) = &*ranged else {
                            unreachable!("a loop stays a loop")
                        };
                        let moved = match (end, range) {
                            (None, _) => ranged.range.clone(),
                            (Some(end), None) => Some((Expression::int(0), parse(&end)?)),
                            (Some(_), Some(_)) => {
                                return Err(crate::Error::Value(
                                    "a loop with a range whose extent moves".into(),
                                ));
                            }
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
                    inner.push(as_step(held, before, back, number, extent)?);
                }
                super::with_bodies(&own, inner)
            }
        });
    }
    Ok(Body::new(stmts))
}

/// A link's text with every hole empty, and the numbers of its holes.
type Shape = (String, Vec<i64>);

/// What tells two links apart but for their whole numbers: the parameters and the statements of the link read as
/// a step with every hole empty, its names by the order they are first met in; and the numbers of its holes, those
/// of the extents of its loops among them.
fn shape(
    link: &Arc<Subroutine>,
    written: &Body,
    before: Option<&Arc<Subroutine>>,
) -> Option<Shape> {
    let numbers = std::cell::RefCell::new(Vec::new());
    let read = as_step(
        written,
        before,
        &Expression::int(0),
        &mut |number| {
            numbers.borrow_mut().push(number);
            "0".to_string()
        },
        &mut |trips| {
            numbers.borrow_mut().push(trips);
            (1, None)
        },
    );
    let read = read.ok()?;
    let mut names = HashSet::new();
    crate::identity::named(&read, &mut names, &mut HashSet::new());
    names.extend(link.params());
    let params: Vec<String> = (link.axes.iter())
        .map(|axis| match before {
            Some(_) => format!("{} in {}", axis.name, axis.extent.expression.text()),
            // What stands between two states may grow with the step, as the rows of a triangle do.
            None => axis.name.to_string(),
        })
        .collect();
    let text = crate::text::body_text(&read).ok()?;
    let text = format!("({}) -> {}\n{text}", params.join(", "), link.result);
    Some((
        crate::identity::renamed(&text, &names, &[]).0,
        numbers.into_inner(),
    ))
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

/// Whether `link` is a step of one subroutine: it calls `before` and nothing else.
fn alone(link: &Arc<Subroutine>, before: &Arc<Subroutine>) -> bool {
    link.body.iter_stmts().iter().all(|stmt| match &**stmt {
        Statement::Call(call) => Arc::ptr_eq(&call.target.0, before),
        _ => true,
    })
}

/// A run of links that are one step: the state ahead of it, the links, and the step they are.
struct Run {
    seed: Arc<Subroutine>,
    links: Vec<Arc<Subroutine>>,
    step: Name,
    stepped: Body,
}

/// The subroutines `sub` reaches through plain calls, itself not among them, by their keys.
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
        .and_then(|(_, called, _)| called.as_ref())
        .into_iter()
        .flatten()
    {
        all.insert(key(called));
        all.extend(reach(called, found, known).iter().copied());
    }
    let all = Arc::new(all);
    known.insert(key(sub), all.clone());
    all
}

/// The state ahead of `sub`, where it is a step of a chain: the nearest subroutine of its parameters through which
/// alone `sub` and what stands between the two reach anything older that is a state or computed of one. Read off the calls alone: nothing is written
/// out, and whether the link reads cells that state has is not asked here.
fn state_before(
    sub: &Arc<Subroutine>,
    found: &Called,
    known: &mut HashMap<usize, Arc<HashSet<usize>>>,
) -> Option<Arc<Subroutine>> {
    if !plain(sub) {
        return None;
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
    let of_a_state: HashSet<usize> = (all.iter())
        .filter(|at| {
            alike.contains(at)
                || found
                    .get(at)
                    .is_some_and(|(sub, _, _)| !reach(sub, found, known).is_disjoint(&alike))
        })
        .copied()
        .collect();
    // The nearest first: the one that reaches the most.
    states.sort_by_key(|(reached, other)| (std::cmp::Reverse(*reached), other.name));
    states
        .into_iter()
        .map(|(_, state)| state)
        .find(|state| {
            let older = reach(state, found, known);
            let between = |at: &usize| *at != key(state) && !older.contains(at);
            std::iter::once(&key(sub))
                .chain(all.iter().filter(|at| between(at)))
                .all(|at| match found.get(at).map(|(_, called, _)| called) {
                    Some(Some(called)) => (called.iter()).all(|next| {
                        !older.contains(&key(next)) || !of_a_state.contains(&key(next))
                    }),
                    _ => false,
                })
        })
        .cloned()
}

/// What `sub` computes from `state` on, told by its own statements and by what it calls, each call of `state` alike: a
/// number that two links of one step share. What `state` reaches too is an input of the chain, told by the object it is. Nothing is written out, so it is asked of links whose state is far too.
fn skeleton(
    sub: &Arc<Subroutine>,
    state: &Arc<Subroutine>,
    older: &HashSet<usize>,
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
        key(sub).hash(&mut told);
    } else if !Arc::ptr_eq(sub, state) {
        own.entry(key(sub))
            .or_insert_with(|| shape(sub, &sub.body, None).unwrap_or_default().0)
            .hash(&mut told);
        for called in (found.get(&key(sub)))
            .and_then(|(_, called, _)| called.as_ref())
            .into_iter()
            .flatten()
        {
            skeleton(called, state, older, found, own, known).hash(&mut told);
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

/// The longest run of two links or more in `body`, the first of them where several are as long.
fn longest(body: &Body, every: bool) -> Option<Run> {
    let mut found = Called::new();
    reached(body, &mut found);
    let mut known = HashMap::new();
    // By their names, and two of one name in the order they are met in, which is the order of the input.
    let mut subs: Vec<(usize, Arc<Subroutine>)> = (found.values())
        .map(|(sub, _, place)| (*place, sub.clone()))
        .collect();
    subs.sort_by_key(|(place, sub)| (sub.name, *place));
    let subs: Vec<Arc<Subroutine>> = subs.into_iter().map(|(_, sub)| sub).collect();
    // The links that stand on each state.
    let mut after: HashMap<usize, Vec<Arc<Subroutine>>> = HashMap::new();
    for sub in &subs {
        if let Some(state) = state_before(sub, &found, &mut known) {
            after.entry(key(&state)).or_default().push(sub.clone());
        }
    }
    let mut deep: HashMap<usize, usize> = HashMap::new();
    let mut own: HashMap<usize, String> = HashMap::new();
    let mut skeletons: HashMap<usize, u64> = HashMap::new();
    let mut best: Option<(usize, Run)> = None;
    let mut cells: HashMap<(usize, usize), bool> = HashMap::new();
    // A link written out, with what tells it from another: made once, and for a link of a chain alone. A candidate
    // that is no link of a chain is never written out, and its state may be far.
    let mut read: HashMap<(usize, usize), Option<(Body, Shape)>> = HashMap::new();
    for start in &subs {
        if depth(start, &after, &mut deep) < 2 {
            continue;
        }
        // The links from `start` on. What stands between two states may have their parameters and stand on the first of
        // them too, so several may stand on one: the next link is the one of the skeleton of the link before it, or
        // else the one the longest chain goes on from.
        let mut chain: Vec<(Arc<Subroutine>, u64)> = Vec::new();
        let mut held = start.clone();
        while let Some(on) = after.get(&key(&held)) {
            let told: Vec<(&Arc<Subroutine>, u64)> = (on.iter())
                .map(|sub| {
                    let told = *skeletons.entry(key(sub)).or_insert_with(|| {
                        let older = reach(&held, &found, &mut known);
                        skeleton(sub, &held, &older, &found, &mut own, &mut HashMap::new())
                    });
                    (sub, told)
                })
                .collect();
            let alike =
                (chain.last()).and_then(|(_, before)| told.iter().find(|(_, told)| told == before));
            let deepest = (told.iter().rev())
                .max_by_key(|(sub, _)| depth(sub, &after, &mut deep))
                .expect("a state something stands on");
            let (next, told) = alike.unwrap_or(deepest);
            chain.push(((*next).clone(), *told));
            held = (*next).clone();
        }
        // A step of `period` subroutines of the state's parameters has a link at every `period`-th of the chain; the
        // other starts give the other places a link may stand at.
        for period in 1..=chain.len() / 2 {
            let ends: Vec<&[(Arc<Subroutine>, u64)]> = chain.chunks_exact(period).collect();
            let told = |at: usize| ends.get(at).map(|part| part.iter().map(|(_, told)| *told));
            let same = |one: usize, other: usize| match (told(one), told(other)) {
                (Some(one), Some(other)) => one.eq(other),
                _ => false,
            };
            // Of several steps in a row that are one step, each alone is the link.
            let repeats = |at: usize| {
                (1..period)
                    .filter(|by| period % by == 0)
                    .any(|by| (by..period).all(|place| ends[at][place].1 == ends[at][place - by].1))
            };
            if !(1..ends.len()).any(|at| same(at - 1, at) && !repeats(at)) {
                continue;
            }
            // A link is written out where the one beside it has its skeleton: a link of no run may have a far state.
            let mut links: Vec<(Arc<Subroutine>, Body)> = Vec::new();
            let mut shapes: Vec<Shape> = Vec::new();
            for (at, part) in ends.iter().enumerate() {
                let next = &part[period - 1].0;
                let before = match at {
                    0 => start,
                    at => &ends[at - 1][period - 1].0,
                };
                let alike = (at > 0 && same(at - 1, at)) || same(at, at + 1);
                let made = match alike && !repeats(at) {
                    false => None,
                    true => (read.entry((key(next), key(before))))
                        .or_insert_with(|| {
                            let mut kept = (*reach(before, &found, &mut known)).clone();
                            kept.insert(key(before));
                            let written = super::plain::expand_calls_but(&next.body, kept).ok()?;
                            let shape = shape(next, &written, Some(before))?;
                            Some((written, shape))
                        })
                        .clone(),
                };
                // One that is not written out is like no other.
                let (written, shape) = made
                    .unwrap_or_else(|| (next.body.clone(), (format!("apart {at}"), Vec::new())));
                links.push((next.clone(), written));
                shapes.push(shape);
            }
            // The longest stretch of the chain whose links are one step with one stride a hole.
            let mut from = 0;
            while from + 1 < links.len() {
                let (text, first) = &shapes[from];
                let strides: Vec<(i64, i64)> = (first.iter().zip(&shapes[from + 1].1))
                    .map(|(first, second)| (*first, second - first))
                    .collect();
                let mut upto = from + 1;
                while upto < links.len() {
                    let (other, numbers) = &shapes[upto];
                    let step = (upto - from) as i64;
                    let moved = numbers.len() == first.len()
                        && (numbers.iter().zip(&strides))
                            .all(|(number, (first, stride))| *number == first + step * stride);
                    if other != text || !moved {
                        break;
                    }
                    upto += 1;
                }
                // A link that reads a cell its state does not have is no link: the chain ends ahead of it, and one
                // starts on it. Asked of the links whose texts are one step alone, since the range of an index is the
                // costly question here.
                let mut within = |at: usize| {
                    let before = match at {
                        0 => start,
                        at => &links[at - 1].0,
                    };
                    let pair = (key(&links[at].0), key(before));
                    *cells
                        .entry(pair)
                        .or_insert_with(|| reads_its_cells(&links[at].0, &links[at].1, before))
                };
                if upto - from >= 2 {
                    upto = (from..upto).find(|at| !within(*at)).unwrap_or(upto);
                }
                let count = upto - from;
                if count >= 2 && best.as_ref().is_none_or(|(held, _)| count > *held) {
                    let seed = match from {
                        0 => start.clone(),
                        _ => links[from - 1].0.clone(),
                    };
                    let (first, written) = &links[from];
                    if (every || alone(first, &seed))
                        && let Some((step, stepped)) =
                            stepped(first, written, &seed, &strides, count)
                    {
                        let links = links[from..upto]
                            .iter()
                            .map(|(link, _)| link.clone())
                            .collect();
                        best = Some((
                            count,
                            Run {
                                seed,
                                links,
                                step,
                                stepped,
                            },
                        ));
                    }
                }
                from = upto.max(from + 1);
            }
        }
    }
    best.map(|(_, run)| run)
}

/// The step of a run of `count` links that starts at `first`: the name of its coordinate, and `written` with each
/// hole the sum that moves with the step. `None` where a loop cannot hold an extent that moves.
fn stepped(
    first: &Arc<Subroutine>,
    written: &Body,
    seed: &Arc<Subroutine>,
    strides: &[(i64, i64)],
    count: usize,
) -> Option<(Name, Body)> {
    let mut taken: HashSet<Name> = written.defined().iter().copied().collect();
    taken.extend(written.axis_names().iter().copied());
    taken.extend(first.params());
    let step = (0..).map(|at| match at {
        0 => Name::new(STEP),
        at => Name::new(&format!("{STEP}_{at}")),
    });
    let step = step.into_iter().find(|name| !taken.contains(name))?;
    let back = parse(&format!("{step} - 1")).ok()?;
    let at = std::cell::Cell::new(0);
    let next = || {
        let held = strides[at.get()];
        at.set(at.get() + 1);
        held
    };
    let moving = |start: i64, stride: i64| match stride {
        1 => format!("({start} + {step})"),
        -1 => format!("({start} - {step})"),
        stride => format!("({start} + {stride} * {step})"),
    };
    let body = as_step(
        written,
        Some(seed),
        &back,
        &mut |_| match next() {
            (start, 0) => start.to_string(),
            (start, stride) => moving(start, stride),
        },
        &mut |_| match next() {
            (start, 0) => (start, None),
            (start, stride) => {
                let last = start + stride * (count as i64 - 1);
                (start.max(last), Some(moving(start, stride)))
            }
        },
    );
    Some((step, body.ok()?))
}

/// `body` with each call of a link of `run`, by its own statements and by the subroutines it reaches, a call of
/// `walk` at that link's step. A subroutine is told by its object, and each is made once.
fn calling(
    body: &Body,
    run: &Run,
    walk: &Arc<Subroutine>,
    made: &mut HashMap<usize, Arc<Subroutine>>,
) -> Result<Body> {
    body.try_map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Ok(Some(stmt.clone()));
        };
        let target = &call.target.0;
        if let Some(at) = run.links.iter().position(|link| Arc::ptr_eq(link, target)) {
            let step = Expression::int(at as i64);
            return Ok(Some(Arc::new(Statement::Call(Call {
                name: call.name,
                target: SubroutineRef(walk.clone()),
                args: std::iter::once(step)
                    .chain(call.args.iter().cloned())
                    .collect(),
                recur: None,
            }))));
        }
        let other = match made.get(&key(target)) {
            Some(other) => other.clone(),
            None => {
                let inner = calling(&target.body, run, walk, made)?;
                let seed = match &target.seed {
                    Some(Seed::Value(seed)) => {
                        // A seed is read as a subroutine is called.
                        let held = Body::new(vec![Arc::new(Statement::Call(Call {
                            name: seed.result,
                            target: SubroutineRef(seed.clone()),
                            args: seed
                                .params()
                                .iter()
                                .map(|name| Expression::var(name.as_str()))
                                .collect(),
                            recur: None,
                        }))]);
                        let held = calling(&held, run, walk, made)?;
                        match &*held.stmts()[0] {
                            Statement::Call(call) => Some(Seed::Value(call.target.0.clone())),
                            _ => unreachable!("a call stays a call"),
                        }
                    }
                    other => other.clone(),
                };
                let other = target.with_parts(target.axes.clone(), inner, seed)?;
                made.insert(key(target), other.clone());
                other
            }
        };
        Ok(Some(match Arc::ptr_eq(&other, target) {
            true => stmt.clone(),
            false => Arc::new(Statement::Call(Call {
                target: SubroutineRef(other),
                ..call.clone()
            })),
        }))
    })
}

/// `body` with each chain of subroutines that are one step taken again one recurrence, or, with `every`, each chain of
/// steps of several subroutines too.
pub(super) fn chains_rolled(body: &Body, every: bool) -> Result<Body> {
    let mut held = body.clone();
    // Each turn takes one chain away, and a kernel reaches only so many subroutines.
    for turn in 0..64 {
        let Some(run) = longest(&held, every) else {
            break;
        };
        let first = &run.links[0];
        let count = Dim::static_(run.links.len() as i64);
        let axes: Vec<Arc<Axis>> = std::iter::once(Axis::new(run.step.as_str(), count, None))
            .chain(first.axes.iter().cloned())
            .collect();
        let walk = Subroutine::new(
            Name::new(&format!("_walk_{turn}")),
            axes.into(),
            run.stepped.clone(),
            first.result,
            Some(Seed::Value(run.seed.clone())),
        )?;
        // What calls a link calls the recurrence: the kernel's own statements and every subroutine they reach.
        held = calling(&held, &run, &walk, &mut HashMap::new())?;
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
            body_text(&chains_rolled(&body(&chain(5, true, &step)), false).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(
            rolled.contains("a = recur(t - 1, i)") && rolled.contains("b = recur(t - 1, 7 - i)"),
            "{rolled}"
        );
        assert!(rolled.contains("x = load X[3 + 2 * t, i]"), "{rolled}");
        assert!(rolled.contains("[X, B](4, i)"), "{rolled}");
        assert!(!rolled.contains("sub s3"), "{rolled}");
        // A link that differs parts the chain: the two ahead of it roll, and it calls the recurrence.
        let sine = |at: usize, before: &str| match at {
            3 => format!("  a = call {before}(i)\n  v = sin(a)\n"),
            _ => format!("  a = call {before}(i)\n  v = exp(a)\n"),
        };
        let parted =
            body_text(&chains_rolled(&body(&chain(5, false, &sine)), false).unwrap()).unwrap();
        assert_eq!(parted.matches(" seed ").count(), 2, "{parted}");
        assert!(
            parted.contains("sub s3(i in 0..8) -> v:\n  a = call"),
            "{parted}"
        );
        // A link that reads past the cells of the one before is no step of a state.
        let past =
            |_: usize, before: &str| format!("  a = call {before}(2 * i + 1)\n  v = exp(a)\n");
        let given = body(&chain(4, false, &past));
        assert!(chains_rolled(&given, false).unwrap().ptr_eq(&given));
        // Two strides in one hole end the roll.
        let uneven = |at: usize, before: &str| {
            format!(
                "  a = call {before}(i)\n  x = load X[{}, i]\n  v = a * x\n",
                at * at
            )
        };
        let left =
            body_text(&chains_rolled(&body(&chain(4, true, &uneven)), false).unwrap()).unwrap();
        assert!(left.contains("(t in 0..2, i in 0..8)"), "{left}");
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
        let rolled = body_text(&chains_rolled(&body(&text), true).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("in 0..3 + t of 6:"), "{rolled}");
        assert!(rolled.contains("when i == 1 + t"), "{rolled}");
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
        let rolled = body_text(&chains_rolled(&given, true).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..5, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert!(rolled.contains("load W[1 + t, i, j"), "{rolled}");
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
        let rolled = body_text(&chains_rolled(&given, true).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..4, i in 0..8) -> v seed s0[B]:"),
            "{rolled}"
        );
        assert_eq!(rolled.matches("recur(").count(), 4, "{rolled}");
    }

    /// A step may read what is no state and computed of none: here the rows of one subroutine, a row a step. The first
    /// step alone reaches it beside the state, and stays ahead of the chain. A step of several subroutines is left to be
    /// written out where not every chain is asked for.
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
        assert!(chains_rolled(&given, false).unwrap().ptr_eq(&given));
        let rolled = body_text(&chains_rolled(&given, true).unwrap()).unwrap();
        assert!(
            rolled.contains("(t in 0..3, i in 0..8) -> v seed s1[B, X]:"),
            "{rolled}"
        );
        assert!(rolled.contains("call rows[X](2 + t, i)"), "{rolled}");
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
        assert!(chains_rolled(&called, true).unwrap().ptr_eq(&called));
        let buffers = |upto: usize| {
            let held: Vec<String> = (1..=upto).map(|at| format!("W{at}")).collect();
            [vec!["B".to_string()], held].concat().join(", ")
        };
        let loaded = stepped_chain("", 4, &buffers(4), &|at| {
            link(at, &format!("r = load W{at}[i]"), &buffers(at - 1))
        });
        assert!(chains_rolled(&loaded, true).unwrap().ptr_eq(&loaded));
    }
}
