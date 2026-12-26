//! The roll by skeleton: a chain of subroutines that are one step taken again and again is one recurrence.
//!
//! The states of a chain are subroutines over cells alike, each reaching the one before. A step is what lies between
//! two of them: the later one cut at its reads of the earlier one, which are loads of one buffer, as the kernel that
//! stores it. The skeleton of a step is that kernel with its integers left out, and the numbering reads it so
//! ([`prove`]): steps are one walk where they are one skeleton and every integer moves by one amount from each step
//! to the next, the integers in an order the skeleton fixes and no number in it does.
//!
//! The runs are found with every step as it stands, its calls left as calls: the numbering sees through a call, so a
//! step is compared without being written out, and a step that holds a chain not yet rolled costs no more than its
//! own statements. The run inside the step of another is taken first. Only the steps of the run that is taken are
//! written out, and the walk is proved again of them as written: the recurrence is the first of those with
//! `first + stride * step` for every integer that moves ([`Proved::at`]), seeded by the state before it, a subroutine
//! of the body called as it stands. The length of a loop is such an integer, so a walk whose loop grows by a trip a
//! step is one recurrence, its loop over the range of its step.
//!
//! Which subroutines are states is read off their kind: the skeleton of a subroutine as it stands, its calls of
//! values over cells like its own loads of the one buffer. The state before one is the nearest of its kind it
//! reaches, so the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use super::calls::{WRITTEN_OUT_RATIO, object, source_statements};
use super::roll::stored;
use super::subroutines::{RETURN, nest, storing_nest};
use super::{expand_calls, extend_simplify_ctx, inner_ctx, operations, reached_from};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx};
use crate::field::{Axes, AxisRef, SubroutineRef};
use crate::numbering::{By, Proved, Skeleton, prove};
use crate::statement::{Call, Let, Load, Recur, Statement};
use crate::types::returned_type;
use crate::{Name, Result};

/// The buffer a step's read of the step before is a load of, while the steps are compared.
const BACK: &str = "_back";

/// The parameter a recurrence takes its place in the walk by.
const STEP: &str = "_step";

/// Every subroutine `body` reaches, each once: the ones it calls, the recurrence a value of a step is read of, what a
/// recurrence starts from, and through the body and the seed of each the ones those reach.
fn reached(body: &Body, out: &mut Vec<Arc<Subroutine>>) {
    fn with(sub: &Arc<Subroutine>, out: &mut Vec<Arc<Subroutine>>) {
        if out.iter().any(|held| Arc::ptr_eq(held, sub)) {
            return;
        }
        out.push(sub.clone());
        reached(&sub.body, out);
        if let Some(Seed::Value(seed)) = &sub.seed {
            with(seed, out);
        }
    }
    for stmt in body.iter_stmts() {
        if let Statement::Call(call) = &*stmt {
            with(&call.target.0, out);
            if let Some(recurrence) = &call.recur {
                with(&recurrence.0, out);
            }
        }
    }
}

/// `stored`, a kernel that stores one value written out, as a step ready to compare: in normal form, without what it
/// computes and reads nowhere.
fn form(stored: &Body) -> Result<Body> {
    operations(stored)?.pruned(&[])
}

/// The buffer a call of the subroutine at `place` is a load of while steps are compared, where that value stands
/// outside the step.
fn outside(place: usize) -> Name {
    Name::new(&format!("{OUTSIDE}{place}"))
}

/// What the buffers of the values outside a step are called ([`outside`]).
const OUTSIDE: &str = "_out";

/// The load a call is while steps are compared: of `buffer`, at the cell `index`, of the type `dtype`, `f32` where
/// it says none, so the steps of one walk read one buffer whether the state is a value or a buffer.
fn read_of(
    name: Name,
    buffer: Name,
    index: &Arc<[Expression]>,
    dtype: Option<DType>,
) -> Arc<Statement> {
    Load::of(name, buffer, index.clone(), dtype.or(Some(DType::F32)))
}

/// What a call is read as while steps are compared: the buffer it is a load of and the cell, or `None` where it
/// stays a call.
type Read<'a> = dyn Fn(&Call) -> Option<(Name, Arc<[Expression]>)> + 'a;

/// `body` with each call `read` gives a buffer a load of that buffer at the cell.
fn cut(body: &Body, read: &Read<'_>) -> Body {
    body.map_stmts(&mut |stmt| {
        let held = match &**stmt {
            Statement::Call(call) => read(call).map(|held| (call, held)),
            _ => None,
        };
        Some(match held {
            Some((call, (buffer, cell))) => {
                read_of(call.name, buffer, &cell, returned_type(&call.target.0))
            }
            None => stmt.clone(),
        })
    })
}

/// `sub` with the calls of it and of every subroutine it reaches read as `read` says. A subroutine `read` turns into
/// a load is not entered: what lies behind the state before, and behind a value outside the step, is no part of the
/// step.
fn down(
    sub: &Arc<Subroutine>,
    read: &Read<'_>,
    state: Option<Name>,
    made: &mut HashMap<usize, Arc<Subroutine>>,
) -> Result<Arc<Subroutine>> {
    let key = object(sub);
    if let Some(found) = made.get(&key) {
        return Ok(found.clone());
    }
    let body = sub.body.try_map_stmts(&mut |stmt| {
        let call = match &**stmt {
            Statement::Call(call) => call,
            // A load of the buffer that stands in the state's place is a read of the state.
            Statement::Load(load) if Some(load.input) == state => {
                let read = read_of(load.names[0], Name::from(BACK), &load.index, load.dtype);
                return Ok(Some(read));
            }
            _ => return Ok::<_, crate::Error>(Some(stmt.clone())),
        };
        Ok(Some(match read(call) {
            Some((buffer, cell)) => {
                read_of(call.name, buffer, &cell, returned_type(&call.target.0))
            }
            None if call.target.is_recurrence() || call.target.is_open() => stmt.clone(),
            None => Arc::new(Statement::Call(Call {
                target: SubroutineRef(down(&call.target.0, read, state, made)?),
                ..call.clone()
            })),
        }))
    })?;
    let found = sub.with_parts(sub.axes.clone(), body, sub.seed.clone())?;
    made.insert(key, found.clone());
    Ok(found)
}

/// The step of `sub` from `before`: `sub` cut at its reads of that state, which are loads of one buffer. A first
/// state has no state before it: there the buffer `state` stands in the state's place, and its loads are those reads.
/// A value `apart` gives a place stands outside the step, and is read as a load of a buffer of its own: what the
/// state before reaches too is no part of the step. It is the kernel that stores the step, cut and not written out.
fn cut_from(
    sub: &Arc<Subroutine>,
    before: Option<&Arc<Subroutine>>,
    state: Option<Name>,
    apart: &dyn Fn(&Arc<Subroutine>) -> Option<usize>,
) -> Result<Body> {
    let read = |call: &Call| -> Option<(Name, Arc<[Expression]>)> {
        match before.is_some_and(|before| Arc::ptr_eq(&call.target.0, before)) {
            true => Some((Name::from(BACK), call.args.clone())),
            false => apart(&call.target.0).map(|place| (outside(place), call.args.clone())),
        }
    };
    let down = down(sub, &read, state, &mut HashMap::new())?;
    Ok(nest(&down, RETURN))
}

/// The buffers `body` loads, in itself and in the subroutines it calls that are no recurrence, each with the type
/// its first load says.
fn loaded(body: &Body) -> HashMap<Name, Option<DType>> {
    fn visit(body: &Body, seen: &mut HashSet<usize>, out: &mut HashMap<Name, Option<DType>>) {
        body.walk(&mut |here| match &**here.stmt() {
            Statement::Load(load) => {
                out.entry(load.input).or_insert(load.dtype);
            }
            Statement::Call(call)
                if !call.target.is_recurrence() && seen.insert(object(&call.target.0)) =>
            {
                visit(&call.target.body, seen, out);
            }
            _ => {}
        });
    }
    let mut out = HashMap::new();
    visit(body, &mut HashSet::new(), &mut out);
    out
}

/// The value the walk whose first state is `first` starts from, over the cells `cells`: the value `read` defines
/// under the name it is given. It is named after the first state, so the seeds of two walks are two names.
fn seed_of(
    first: Name,
    cells: &Axes,
    read: impl FnOnce(Name) -> Arc<Statement>,
) -> Result<Arc<Subroutine>> {
    let result = Name::from("_seed");
    Subroutine::new(
        Name::new(&format!("{first}_seed")),
        cells.clone(),
        Body::new(vec![read(result)]),
        result,
        None,
    )
}

/// The recurrence of `count` steps of which `ahead` stand before the first proved one, seeded by `seed`: the proved
/// step with every integer that moves at `first + stride * step`, its loads of [`BACK`] reads of itself one step
/// back. A loop whose length moves walks the range of its step, inside the extent of its longest. `cells` are the
/// cells its states stand over: one of a single position has no loop left, and keeps its axis. `subs` are the
/// subroutines of the body, by the places the buffers of the values outside the step name. `None` where the step
/// cannot be written over the steps of the walk.
fn recurrence(
    proved: &Proved,
    count: usize,
    ahead: usize,
    name: Name,
    seed: &Arc<Subroutine>,
    cells: &Axes,
    subs: &[Arc<Subroutine>],
) -> Result<Option<Arc<Subroutine>>> {
    let at = Expression::var(STEP);
    let (count, ahead) = (count as i64, ahead as i64);
    let from = match ahead {
        0 => at.clone(),
        _ => Expression::binary(Operation::Subtract, at.clone(), Expression::int(ahead)),
    };
    let Ok(walked) = proved.at(&By::Walk(from), -ahead..count - ahead) else {
        return Ok(None);
    };
    let (flat, axes, result) = stored(&walked)?;
    let cell = (axes.into_iter().zip(cells.iter())).enumerate();
    let cell = cell.map(|(position, (bound, given))| {
        bound.unwrap_or_else(|| Axis::new(&format!("_cell{position}"), given.extent.clone(), None))
    });
    let before = Expression::binary(Operation::Subtract, at, Expression::int(1));
    let body = flat.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if load.input == Name::from(BACK) => {
                let mut args = vec![before.clone()];
                args.extend(load.index.iter().cloned());
                Arc::new(Statement::Recur(Recur {
                    name: load.names[0],
                    args: args.into(),
                }))
            }
            // A value outside the step is the call it was.
            Statement::Load(load) => {
                let place = load.input.strip_prefix(OUTSIDE);
                match place.and_then(|place| place.parse::<usize>().ok()) {
                    Some(place) => Call::of(load.names[0], &subs[place], load.index.clone()),
                    None => stmt.clone(),
                }
            }
            _ => stmt.clone(),
        })
    });
    let mut axes = vec![Axis::new(STEP, Dim::static_(count), None)];
    axes.extend(cell);
    // The states stand over one box of cells, and every step reads the state before it inside that box: a read that
    // moves with the step may leave it. The first state of a convolution padded and then cut read its buffer one
    // cell on, and the recurrence read its seed past its last cell.
    let ranges = axes.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    if !reads_its_cells(&body, &axes[1..], &ranges) {
        return Ok(None);
    }
    let made = Subroutine::new(
        name,
        axes.into(),
        body,
        result,
        Some(Seed::Value(seed.clone())),
    )?;
    Ok(Some(made))
}

/// Whether every read of the recurrence a step back in `body` is at one of `cells`, whatever the step and the cell
/// are: each argument stays inside the extent of its cell, where the ranges `ctx` say what it takes. An argument of
/// no known range, and a cell of no static extent, are taken for inside.
fn reads_its_cells(body: &Body, cells: &[AxisRef], ctx: &SimplifyCtx) -> bool {
    body.stmts().iter().all(|stmt| match &**stmt {
        Statement::Recur(recur) => (recur.args[1..].iter().zip(cells)).all(|(at, cell)| {
            match (at.range(ctx), cell.extent.as_static()) {
                (Some(range), Some(extent)) => range.lo >= 0 && range.hi < i128::from(extent),
                _ => true,
            }
        }),
        _ => {
            let inner = inner_ctx(ctx, stmt);
            (stmt.nested().iter()).all(|held| reads_its_cells(held, cells, &inner))
        }
    })
}

/// Steps of a chain that are offered as one walk: the states of the whole chain, and which of its steps they are, the
/// step `at` from the state `at` to the one after it. The steps of the chain beside them are asked too.
#[derive(Clone)]
struct Run {
    states: Vec<usize>,
    steps: Range<usize>,
}

impl Run {
    /// The states the steps give.
    fn gives(&self) -> &[usize] {
        &self.states[self.steps.start + 1..=self.steps.end]
    }
}

/// A run of steps that are one recurrence: the proof of its steps, the states the steps give, by their places among
/// the subroutines of the body, and the state the first step starts from.
struct Walk {
    proved: Proved,
    /// How many of the states stand before the first proved step.
    ahead: usize,
    states: Vec<usize>,
    seed: Arc<Subroutine>,
}

/// The chains inside the chain of `states` whose steps `stood` come round again every few: where two values of one
/// step are alike, the chain takes both for states and its steps alternate, so no two that stand together are one
/// step. Every state that many apart is then a chain of its own, one for each place in the round, and the proof of
/// each is what decides.
///
/// Only the first rounds are read: a chain may hold two walks one after the other, and the proof reads the rest.
/// The first round is left out, since it starts from what the walk starts from, so three rounds are the least. A step is told as it stands, by the
/// buffers it reads and how much it holds, as the proof tells two that are no step ([`prove`]); which value outside
/// a step it reads is no part of that. Steps that are all alike so are told by their skeletons: two halves of one
/// step that hold the same statements, a sum over the rows and a sum over the columns.
fn apart_by(states: &[usize], stood: &[Body]) -> Vec<Vec<usize>> {
    // The least round of the steps, each told by `kind`: `Some(1)` where they are all alike so.
    fn round<K: PartialEq>(count: usize, kind: &mut dyn FnMut(usize) -> K) -> Option<usize> {
        (1..=count / 3).find(|round| {
            // The second round against the third, and the third against the fourth where the chain holds one whole:
            // what stands behind the last round is no step of the walk.
            let rounds = (count / round).min(4) - 1;
            (*round..rounds * round).all(|at| kind(at) == kind(at + round))
        })
    }
    let mut as_it_stands = |at: usize| {
        let read = stood[at]
            .buffers()
            .0
            .iter()
            .map(|name| match name.starts_with(OUTSIDE) {
                true => OUTSIDE.to_string(),
                false => name.to_string(),
            });
        let read: BTreeSet<String> = read.collect();
        (read, stood[at].statement_count())
    };
    let mut skeleton = |at: usize| -> Skeleton { stood[at].skeleton() };
    let found = match round(stood.len(), &mut as_it_stands) {
        // Fewer than six steps hold no three rounds of two.
        Some(1) if stood.len() >= 6 => round(stood.len(), &mut skeleton),
        found => found,
    };
    match found {
        Some(round) if round > 1 => (0..round)
            .map(|place| states[place..].iter().copied().step_by(round).collect())
            .collect(),
        _ => Vec::new(),
    }
}

/// How many statements `body` takes with its calls written in, each subroutine counted once and added at every call
/// of it.
fn written_size(body: &Body, counted: &mut HashMap<usize, usize>) -> usize {
    let mut count = 0usize;
    for stmt in body.iter_stmts() {
        count = count.saturating_add(1);
        if let Statement::Call(call) = &*stmt
            && !call.target.is_recurrence()
            && !call.target.is_open()
        {
            let key = object(&call.target.0);
            let held = match counted.get(&key) {
                Some(held) => *held,
                None => {
                    let held = written_size(&call.target.body, counted);
                    counted.insert(key, held);
                    held
                }
            };
            count = count.saturating_add(held);
        }
    }
    count
}

/// Whether a statement of a step computes: a loop, a store, a load, a choice among values, a number and a copy do
/// not, and a step of those alone only moves the state before it.
fn computes(stmt: &Arc<Statement>) -> bool {
    match &**stmt {
        Statement::Loop(_)
        | Statement::Write(_)
        | Statement::Load(_)
        | Statement::Select(_)
        | Statement::Let(_) => false,
        Statement::Assign(assign) => {
            assign.value.as_var().is_none() && assign.value.as_literal().is_none()
        }
        _ => true,
    }
}

/// Whether two steps may be one: they read the same buffers, in as many statements. One that does not is not written
/// in to be asked.
fn alike_as_read(one: &Body, other: &Body) -> bool {
    let read = |body: &Body| body.buffers().0.iter().copied().collect::<HashSet<_>>();
    one.statement_count() == other.statement_count() && read(one) == read(other)
}

/// `body` with one chain of its subroutines that is a recurrence rolled into it; `None` where it holds none. `walks`
/// is what it is to [`roll_skeletons`].
fn rolled_once(body: &Body, walks: bool) -> Result<Option<Body>> {
    let mut subs = Vec::new();
    reached(body, &mut subs);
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
        .map(|at| reached_from(at, |at| called[at].iter().copied()))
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
    // The values a walk whose first step gives the state `first` may start from: those it reaches over cells like its
    // own. A step takes the state through values of its own, so the fill of a state may stand behind one of them.
    let may_start = |first: usize| -> Vec<usize> {
        let mut found: Vec<usize> = (reaches[first].iter().copied())
            .filter(|value| plain(*value) && alike(first, *value))
            .collect();
        found.sort_unstable();
        found
    };
    let mut kinds: Vec<Option<Skeleton>> = Vec::with_capacity(subs.len());
    for (at, sub) in subs.iter().enumerate() {
        let read = read(at);
        if read.is_empty() {
            kinds.push(None);
            continue;
        }
        // Every call is a load here: of the one buffer where it reads a value over cells like its own, and of a
        // buffer its count of arguments names for any other. So the kind of a subroutine is read off its own
        // statements, and none it reaches is formed for it.
        let as_a_load = |call: &Call| {
            let state = place(&call.target.0).filter(|at| read.contains(at));
            let buffer = match state {
                Some(_) => Name::from(BACK),
                None => Name::new(&format!("_any{}", call.args.len())),
            };
            Some((buffer, call.args.clone()))
        };
        let as_it_stands = Subroutine::new(
            sub.name,
            sub.axes.clone(),
            cut(&sub.body, &as_a_load),
            sub.result,
            None,
        )?;
        let step = form(&nest(&as_it_stands, RETURN))?;
        kinds.push(Some(step.skeleton()));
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
    // The kernel that stores the value `at` as a step from the state `before`, cut and not yet written out: what the
    // state before reaches too stands outside the step.
    let stored_of = |at: usize, before: usize| -> Result<Body> {
        let apart =
            |target: &Arc<Subroutine>| place(target).filter(|at| reaches[before].contains(at));
        cut_from(&subs[at], Some(&subs[before]), None, &apart)
    };
    // The kernel that stores the first state `at` of a chain as a step from the value `from`, or from the buffer
    // `state`, whose loads are then its reads of the state: it holds outside what the step beside it, `beside`, holds
    // outside.
    let stored_from =
        |at: usize, from: Option<usize>, state: Option<Name>, beside: &Body| -> Result<Body> {
            let held = loaded(beside);
            let apart = |target: &Arc<Subroutine>| {
                place(target).filter(|place| held.contains_key(&outside(*place)))
            };
            cut_from(&subs[at], from.map(|from| &subs[from]), state, &apart)
        };
    // A step with its calls written in and nothing else done to it: what a recurrence is built from. The normal form
    // simplifies what it can at one integer (a loop of one trip is its body, a test one value passes is an equality),
    // so a step at the edge of a walk, in normal form, is another text than the steps beside it. Written in alone,
    // every step keeps the loops and the tests it stands with, and the normal form is taken once, of the recurrence.
    let written_in = |stored: Body| -> Result<Body> {
        // A step that holds a chain not yet rolled doubles at every link it reads twice, and the writing out
        // refuses one that takes too many statements. How many it would take is counted first: the refusal
        // comes to the same, without the statements being written to reach it.
        let bound =
            WRITTEN_OUT_RATIO.saturating_mul(source_statements(&stored, &mut HashSet::new()));
        if written_size(&stored, &mut HashMap::new()) > bound {
            return Err(crate::Error::Value(
                "a step written in takes too many statements".into(),
            ));
        }
        let mut written = stored;
        loop {
            let next = expand_calls(&written)?;
            if next.ptr_eq(&written) || next == written {
                return Ok(written);
            }
            written = next;
        }
    };
    let mut made: HashMap<(usize, usize), Rc<Body>> = HashMap::new();
    let mut step = |at: usize, before: usize| -> Result<Rc<Body>> {
        if let Some(found) = made.get(&(at, before)) {
            return Ok(found.clone());
        }
        let found = Rc::new(written_in(stored_of(at, before)?)?);
        made.insert((at, before), found.clone());
        Ok(found)
    };
    // The chain that ends at a value, from the first state of it.
    let chain_to = |end: usize| -> Vec<usize> {
        let mut states = vec![end];
        while let Some(before) = before[states[0]] {
            states.insert(0, before);
        }
        states
    };
    // The runs the chains hold, each read as it stands: a step is the kernel that stores a state, cut at the state
    // before, its calls left as calls. The numbering sees through a call, so no step is written out to be compared.
    let mut runs: Vec<Run> = Vec::new();
    // The chains of two steps or more that hold no run as they stand: their steps may be one step all the same,
    // each simplified at its own integers by the normal form of the kernel it came from.
    let mut chains: Vec<Run> = Vec::new();
    // The chains of one step.
    let mut pairs: Vec<Vec<usize>> = Vec::new();
    // The chains to read: each whole, and behind them the ones a whole chain gives where its steps come round
    // again every few ([`apart_by`]).
    let ends =
        (0..subs.len()).filter(|end| before[*end].is_some() && !before.contains(&Some(*end)));
    let mut open: Vec<(Vec<usize>, bool)> = ends.map(|end| (chain_to(end), true)).collect();
    let mut next = 0;
    while next < open.len() {
        let (states, whole) = open[next].clone();
        next += 1;
        let stood: Result<Vec<Body>> = (states.windows(2))
            .map(|pair| stored_of(pair[1], pair[0]))
            .collect();
        let Ok(stood) = stood else {
            continue;
        };
        // The steps a run found so far takes: a run from one of them is a part of that one.
        let mut taken = 0;
        let held = runs.len();
        for from in 0..stood.len() {
            if from < taken {
                continue;
            }
            // Two steps alike are the least of a run, and it starts from the state before the first of them.
            let Ok(proved) = prove(&stood[from..]) else {
                continue;
            };
            taken = from + proved.steps;
            runs.push(Run {
                states: states.clone(),
                steps: from..taken,
            });
        }
        if let (true, [first, last]) = (whole, &states[..]) {
            pairs.push(vec![*first, *last]);
        }
        if runs.len() == held && stood.len() > 1 {
            if whole {
                open.extend(
                    apart_by(&states, &stood)
                        .into_iter()
                        .map(|states| (states, false)),
                );
            }
            chains.push(Run {
                states,
                steps: 0..stood.len(),
            });
        }
    }
    // Where no chain holds a run: one step from a state to the only other of its kind is no run, and it is two steps
    // where the first state is one too, from a value it reaches.
    let mut starts: Vec<Run> = Vec::new();
    for states in chains.iter().map(|chain| &chain.states).chain(&pairs) {
        for pair in states.windows(2).filter(|_| runs.is_empty()) {
            let (first, last) = (pair[0], pair[1]);
            let of_kind = states.iter().filter(|at| kinds[**at] == kinds[last]);
            let Ok(step) = stored_of(last, first) else {
                continue;
            };
            if kinds[first] != kinds[last] || of_kind.count() != 2 {
                continue;
            }
            let from = may_start(first).into_iter().find(|value| {
                let own = stored_from(first, Some(*value), None, &step);
                own.is_ok_and(|own| {
                    let formed = |stood| written_in(stood).and_then(|held| form(&held));
                    alike_as_read(&own, &step)
                        && matches!(
                            [own, step.clone()].map(formed),
                            [Ok(own), Ok(next)] if prove(&[own.clone(), next.clone()]).is_ok()
                        )
                })
            });
            starts.extend(from.map(|value| Run {
                states: vec![value, first, last],
                steps: 0..2,
            }));
        }
    }
    chains.extend(starts);
    // The run inside the step of another rolls first: once it is a recurrence the step around it holds a call of it,
    // and is written out without it. Of two that stand so alike, the one of more steps. The states the steps of a
    // run give are all but its first.
    let ordered = |runs: &[Run]| -> Vec<Run> {
        let inside = |run: &Run| {
            let reached = |other: &&Run| {
                let read = |state: &usize| {
                    (other.gives().iter()).any(|held| reaches[*state].contains(held))
                };
                !std::ptr::eq(*other, run) && run.gives().iter().any(read)
            };
            runs.iter().filter(reached).count()
        };
        let mut order: Vec<&Run> = runs.iter().collect();
        order.sort_by_cached_key(|run| (inside(run), std::cmp::Reverse(run.steps.len())));
        order.into_iter().cloned().collect()
    };
    // The runs found as they stand are taken first, then the chains that hold none so, in the same order.
    let offered = ordered(&runs).into_iter().chain(ordered(&chains));
    for Run { states, steps: run } in offered {
        // The steps of the run that is taken have their calls written in, they alone, and the walk is proved of them
        // so: the recurrence is the first of them at any step.
        let steps: Result<Vec<Rc<Body>>> = (run.clone())
            .map(|at| step(states[at + 1], states[at]))
            .collect();
        let Ok(steps) = steps else {
            continue;
        };
        let plains: Vec<Body> = steps.iter().map(|step| (**step).clone()).collect();
        let gives = &states[1..];
        // A step the normal form has already simplified at its own integers is another text than the step beside it:
        // a loop of one trip is its body, a test one value passes is an equality. So whether a step is the proved
        // one at its place is asked of the normal form itself: the proved step, put at that step's integers and in
        // normal form, is that step in normal form.
        let mut is_at = |proved: &Proved, anchor: usize, at: usize| -> bool {
            let places = at as i64 - anchor as i64;
            let there = proved.at(&By::Step(places), 0..1).ok();
            let there = there.and_then(|there| form(&there).ok());
            let (Some(there), Ok(stood)) = (there, stored_of(states[at + 1], states[at])) else {
                return false;
            };
            // A step that does not read what the proved one reads there is another, and is not written in to be told.
            let held = loaded(&stood);
            if !loaded(&there).keys().all(|read| held.contains_key(read)) {
                return false;
            }
            let given = step(states[at + 1], states[at]).and_then(|given| form(&given));
            given.is_ok_and(|given| there.told() == given.told())
        };
        for from in run.clone() {
            // Two steps alike are the least a proof takes. With none, one step is told from the one beside it: which
            // of its integers move is read off that one, and the reading holds where the step put there is that one.
            let found = prove(&plains[from - run.start..])
                .ok()
                .map(|proved| (proved, from));
            let found = found.or_else(|| {
                let mut lone = |anchor: usize, beside: usize| {
                    let by = beside as i64 - anchor as i64;
                    let readings =
                        Proved::alone(&plains[anchor - run.start], &plains[beside - run.start], by);
                    readings
                        .into_iter()
                        .find(|proved| is_at(proved, anchor, beside))
                };
                let beside = from + 1;
                (beside < run.end).then_some(())?;
                (lone(beside, from).map(|proved| (proved, beside)))
                    .or_else(|| lone(from, beside).map(|proved| (proved, from)))
            });
            let Some((proved, anchor)) = found else {
                continue;
            };
            // What is no walk. A step that computes nothing only moves the state before it: a choice among values
            // and a copy compute nothing, and written out such a chain is the one read it comes to, however it was
            // given. And where the table holds no integer that is another at the next step, and a step reads the
            // state before at the cell it stores alone, the steps are one function applied again to a cell: written
            // out, they are the operations they are, whether the chain was given as subroutines or stands among
            // the statements.
            let stmts = plains[anchor - run.start].iter_stmts();
            let own = stmts.iter().find_map(|stmt| match &**stmt {
                Statement::Write(write) if write.output == Name::from(RETURN) => Some(&write.index),
                _ => None,
            });
            let at_its_own = stmts.iter().all(|stmt| match &**stmt {
                Statement::Load(load) if load.input == Name::from(BACK) => Some(&load.index) == own,
                _ => true,
            });
            let again = proved.moving().is_empty() && at_its_own;
            if !stmts.iter().any(computes) || again {
                continue;
            }
            // The steps beside the proved ones that are that step at their places are steps of the walk too. One that
            // computes nothing there, its test holding at no cell, only moves the state before it and is none.
            let mut beside = |at: usize| {
                let there = proved.at(&By::Step(at as i64 - anchor as i64), 0..1).ok();
                let there = there.and_then(|there| form(&there).ok());
                there.is_some_and(|there| there.iter_stmts().iter().any(computes))
                    && is_at(&proved, anchor, at)
            };
            let (mut lo, mut hi) = (anchor, anchor + proved.steps);
            while lo > 0 && beside(lo - 1) {
                lo -= 1;
            }
            while hi + 1 < states.len() && beside(hi) {
                hi += 1;
            }
            if hi - lo < 2 {
                continue;
            }
            // What the run starts from: the state before its first step.
            let before = states[lo];
            let mut seed = subs[before].clone();
            // What the step takes with the state before it, where it is one operation on the two: the operation
            // and the other operand.
            let (flat, cells, result) = stored(&plains[anchor - run.start])?;
            let cells: Option<Vec<Arc<Axis>>> = cells.into_iter().collect();
            let defined = |name: &Name| {
                flat.iter_stmts()
                    .into_iter()
                    .find(|stmt| stmt.defines().contains(name))
            };
            let is_state = |held: &Expression| {
                let read = held.as_var().and_then(defined);
                read.is_some_and(
                    |stmt| matches!(&*stmt, Statement::Load(load) if load.input == Name::from(BACK)),
                )
            };
            let taken = match defined(&result).as_deref() {
                Some(Statement::Assign(assign)) => match assign.value.operation() {
                    Some((op, [one, other])) => match (is_state(one), is_state(other)) {
                        (true, false) => other.as_var().map(|term| (op, *term)),
                        (false, true) => one.as_var().map(|term| (op, *term)),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            // The state the run starts from, as it stands with its calls written in.
            let start = written_in(nest(&subs[before], RETURN))
                .and_then(|stood| form(&stood))
                .ok();
            let mut ahead = anchor - lo;
            let mut run_states = gives[lo..hi].to_vec();
            if let (Some((op, term)), Some(cells), Some(start)) =
                (taken, cells.as_ref(), start.as_ref())
            {
                // A chain among the statements is no walk where each step is one associative operation on the
                // state before, the state it starts from is what a step takes at another place, and nothing reads
                // a state but the step after it: `a * c * d` is one product of three terms alike, whose partial
                // products are no values of the computation. A running sum whose every state is stored is a walk.
                let read_elsewhere = |state: usize, next: usize| {
                    let calls = |held: &Body| {
                        held.iter_stmts().iter().any(|stmt| match &**stmt {
                            Statement::Call(call) => Arc::ptr_eq(&call.target.0, &subs[state]),
                            _ => false,
                        })
                    };
                    calls(body)
                        || (0..subs.len()).any(|at| at != next && called[at].contains(&state))
                };
                let chain: Vec<usize> = [before]
                    .into_iter()
                    .chain(run_states.iter().copied())
                    .collect();
                let read = chain
                    .windows(2)
                    .any(|pair| read_elsewhere(pair[0], pair[1]));
                if walks && !read && op.info().commutative && op.info().associative {
                    let its_own = flat.pruned(&[term])?.stmts().to_vec();
                    let alone = storing_nest(its_own, cells, term, RETURN);
                    if form(&alone).is_ok_and(|term| term.skeleton() == start.skeleton()) {
                        continue;
                    }
                }
            }
            // The state the run starts from is a step too where the proved step, put at the place before, is it
            // with what the walk starts from in the state's place. That is a value over cells like its own that it
            // reaches, a buffer it loads and the step after it does not, or nothing, which is the neutral value of the
            // operation that takes the state: `y` where a step is `state + y`. The walk then starts from that, and
            // the state is a step of it. A step that computes nothing at that place is none: the state is what
            // it starts from. A value the walk starts from is a state like the one before, and is asked the same.
            let mut before = Some(before);
            while let Some(state) = before.take() {
                let place = -1 - ahead as i64;
                let there = proved.at(&By::Step(place), 0..1).ok();
                let fits = there.as_ref().and_then(|there| form(there).ok());
                let fits = fits.filter(|there| there.iter_stmts().iter().any(computes));
                let (Some(there), Some(fits)) = (there, fits.map(|there| Some(there.told())))
                else {
                    break;
                };
                let told = |stored: Result<Body>| {
                    let stored = stored.and_then(written_in);
                    stored
                        .and_then(|stored| form(&stored))
                        .ok()
                        .map(|stored| stored.told())
                };
                let first = &subs[state];
                // Only a step that reads what the one after it reads, in as many statements, is written in to be asked.
                let beside = stored_of(run_states[0], state);
                let is_it = |stood: Result<Body>| match (&stood, &beside) {
                    (Ok(one), Ok(next)) => alike_as_read(one, next) && told(stood) == fits,
                    _ => false,
                };
                let value = may_start(state).into_iter().find(|value| {
                    let beside = beside.as_ref();
                    beside.is_ok_and(|beside| is_it(stored_from(state, Some(*value), None, beside)))
                });
                let mut from: Option<Arc<Subroutine>> = value.map(|value| subs[value].clone());
                if from.is_none()
                    && let Ok(beside) = &beside
                {
                    let held = loaded(beside);
                    let buffer = first
                        .buffers
                        .iter()
                        .filter(|buffer| !held.contains_key(*buffer))
                        .find(|buffer| is_it(stored_from(state, None, Some(**buffer), beside)));
                    if let Some(buffer) = buffer {
                        // The type the first state reads the buffer at is the seed's.
                        let dtype = loaded(&first.body).get(buffer).copied().flatten();
                        from = Some(seed_of(first.name, &first.axes, |name| {
                            Load::of(name, *buffer, first.its_cell(), dtype)
                        })?);
                    }
                }
                if from.is_none()
                    && let (Some((op, _)), Some(start)) = (taken, told(Ok(nest(first, RETURN))))
                    && let Some(neutral) = op.info().neutral
                {
                    let alone = there.map_stmts(&mut |stmt| {
                        Some(match &**stmt {
                            Statement::Load(load) if load.input == Name::from(BACK) => {
                                Arc::new(Statement::Let(Let {
                                    name: load.names[0],
                                    value: Expression::float(neutral),
                                    dtype: load.dtype,
                                }))
                            }
                            _ => stmt.clone(),
                        })
                    });
                    if form(&alone).is_ok_and(|alone| alone.told() == start) {
                        let dtype = Some(returned_type(first).unwrap_or(DType::F32));
                        from = Some(seed_of(first.name, &first.axes, |name| {
                            Arc::new(Statement::Let(Let {
                                name,
                                value: Expression::float(neutral),
                                dtype,
                            }))
                        })?);
                    }
                }
                if let Some(from) = from {
                    seed = from;
                    ahead += 1;
                    run_states.insert(0, state);
                    before = value;
                }
            }
            let walk = Walk {
                seed,
                ahead,
                states: run_states,
                proved,
            };
            if let Some(rolled) = rolled(body, &subs, &walk)? {
                return Ok(Some(rolled));
            }
        }
    }
    Ok(None)
}

/// `body` with the run `run` of its subroutines `subs` one recurrence; `None` where the step cannot be written over
/// the steps of the walk, or the roll would leave a state of it read.
fn rolled(body: &Body, subs: &[Arc<Subroutine>], run: &Walk) -> Result<Option<Body>> {
    let name = subs[run.states[0]].name;
    let (count, cells) = (run.states.len(), &subs[run.states[0]].axes);
    let made = recurrence(&run.proved, count, run.ahead, name, &run.seed, cells, subs)?;
    let Some(made) = made else {
        return Ok(None);
    };
    // Every read of a state is a call of the recurrence at its step, and a walk that starts from a state starts from
    // the recurrence at that step.
    let steps: HashMap<Name, usize> = (run.states.iter().enumerate())
        .map(|(step, state)| (subs[*state].name, step))
        .collect();
    // A state may be called over other buffers too: one content, bound to the buffers of another walk. The same
    // name is then two subroutines of the body, and the recurrence is bound as each is. What the last state reads is
    // every buffer of the walk, so the subroutines of its name say the bindings there are.
    let last = &subs[run.states[count - 1]];
    let bindings: Vec<HashMap<Name, Name>> = (subs.iter())
        .filter(|sub| sub.name == last.name && sub.buffers.len() == last.buffers.len())
        .map(|sub| {
            (last
                .buffers
                .iter()
                .copied()
                .zip(sub.buffers.iter().copied()))
            .collect()
        })
        .collect();
    let mut bound: Vec<Option<Arc<Subroutine>>> = vec![None; bindings.len()];
    // The recurrence a call of the state at `step` bound as `target` is a call of.
    let mut walk_of = |step: usize, target: &Subroutine| -> Option<Arc<Subroutine>> {
        let own = &subs[run.states[step]];
        if own.buffers == target.buffers {
            return Some(made.clone());
        }
        let at = bindings.iter().position(|binding| {
            let mut given = own.buffers.iter().zip(target.buffers.iter());
            own.buffers.len() == target.buffers.len()
                && given.all(|(held, given)| binding.get(held) == Some(given))
        })?;
        if bound[at].is_none() {
            let over: Option<Vec<Name>> = (made.buffers.iter())
                .map(|name| bindings[at].get(name).copied())
                .collect();
            bound[at] = Some(made.with_buffers(over?.into()));
        }
        bound[at].clone()
    };
    // The states are told by their names below, so each subroutine of such a name is a state of the walk, bound some
    // way the walk is.
    let mut walks: HashMap<usize, Arc<Subroutine>> = HashMap::new();
    for sub in subs.iter().filter(|sub| steps.contains_key(&sub.name)) {
        match walk_of(steps[&sub.name], sub) {
            Some(walk) => walks.insert(object(sub), walk),
            None => return Ok(None),
        };
    }
    // The body and every subroutine it reaches, each read as it stood: a state is told by the object it was, which
    // says how it is bound, and a subroutine that is rebuilt around a call of the recurrence is another object.
    struct Calls<'a> {
        steps: &'a HashMap<Name, usize>,
        walks: &'a HashMap<usize, Arc<Subroutine>>,
        made: HashMap<usize, Arc<Subroutine>>,
    }
    impl Calls<'_> {
        fn walk(&self, state: &Arc<Subroutine>) -> Option<(&Arc<Subroutine>, i64)> {
            let walk = self.walks.get(&object(state))?;
            Some((walk, self.steps[&state.name] as i64))
        }

        fn of(&mut self, body: &Body) -> Result<Body> {
            body.try_map_stmts(&mut |stmt| {
                let Statement::Call(call) = &**stmt else {
                    return Ok::<_, crate::Error>(Some(stmt.clone()));
                };
                Ok(Some(match self.walk(&call.target.0) {
                    Some((walk, step)) => {
                        let mut args = vec![Expression::int(step)];
                        args.extend(call.args.iter().cloned());
                        Call::of(call.name, walk, args.into())
                    }
                    // A call of a subroutine nothing changed in is the statement it was.
                    None => match self.sub(&call.target.0)? {
                        target if Arc::ptr_eq(&target, &call.target.0) => stmt.clone(),
                        target => Arc::new(Statement::Call(Call {
                            target: SubroutineRef(target),
                            ..call.clone()
                        })),
                    },
                }))
            })
        }

        fn sub(&mut self, target: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
            let key = object(target);
            if let Some(found) = self.made.get(&key) {
                return Ok(found.clone());
            }
            let seed = match &target.seed {
                Some(Seed::Value(seed)) => Some(Seed::Value(match self.walk(seed) {
                    // The state the recurrence `walk` holds at that step.
                    Some((walk, step)) => seed_of(target.name, &seed.axes, |name| {
                        let step = std::iter::once(Expression::int(step));
                        let cell = seed.its_cell();
                        Call::of(name, walk, step.chain(cell.iter().cloned()).collect())
                    })?,
                    None => self.sub(seed)?,
                })),
                seed => seed.clone(),
            };
            let body = self.of(&target.body)?;
            let found = target.with_parts(target.axes.clone(), body, seed)?;
            self.made.insert(key, found.clone());
            Ok(found)
        }
    }
    let mut calls = Calls {
        steps: &steps,
        walks: &walks,
        made: HashMap::new(),
    };
    let out = calls.of(body)?;
    // A roll takes its states out of the body. One that leaves a state read would be found again, and again.
    let mut left = Vec::new();
    reached(&out, &mut left);
    let state = |sub: &Arc<Subroutine>| steps.contains_key(&sub.name) && sub.seed.is_none();
    if left.iter().any(state) {
        return Ok(None);
    }
    Ok(Some(out))
}

/// The places of the parameters of `target` that `call` passes, in the order its callee has them: where the callee is
/// a value over cells like `target`'s, and the call passes each parameter once and nothing else.
fn cells_passed(target: &Subroutine, call: &Call) -> Option<Vec<usize>> {
    let plain = |sub: &Subroutine| sub.seed.is_none() && sub.open.is_none();
    let cells = &call.target.axes;
    if !plain(target) || !plain(&call.target.0) || cells.len() != target.axes.len() {
        return None;
    }
    let place = |(arg, cell): (&Expression, &AxisRef)| {
        let name = arg.as_var()?;
        let at = target.axes.iter().position(|axis| axis.name == *name)?;
        (target.axes[at].extent == cell.extent).then_some(at)
    };
    let order: Vec<usize> = (call.args.iter().zip(cells.iter()))
        .map(place)
        .collect::<Option<_>>()?;
    let once = order.iter().collect::<HashSet<_>>().len() == order.len();
    once.then_some(order)
}

/// `body` with the cells of its subroutines in one order along every chain: a subroutine that calls a value over its
/// own cells in another order takes that value's order, and its calls pass their arguments so. A value so called that
/// calls none itself may be the first state of a chain, where a buffer it loads at its own cells stands in the
/// state's place: it takes the order the buffer has them in. The order of a subroutine's parameters is read off what
/// it computes, and a state holds the state before it, so the states of one chain take theirs in orders of their
/// own. A state stands over the cells of the state before it, and which of them a subroutine names first is no part
/// of that.
fn cells_in_one_order(body: &Body) -> Result<Body> {
    let mut subs = Vec::new();
    reached(body, &mut subs);
    // The values another calls over its own cells: the states before one.
    let mut before: HashSet<Name> = HashSet::new();
    for sub in &subs {
        for stmt in sub.body.iter_stmts() {
            if let Statement::Call(call) = &*stmt
                && cells_passed(sub, call).is_some()
            {
                before.insert(call.target.name);
            }
        }
    }
    if before.is_empty() {
        return Ok(body.clone());
    }
    // What a recurrence starts from stands over the recurrence's cells, in its order.
    let seeds: HashSet<Name> = (subs.iter())
        .filter_map(|sub| match &sub.seed {
            Some(Seed::Value(seed)) => Some(seed.name),
            _ => None,
        })
        .collect();
    // For each subroutine whose parameters moved, the place each one stood at before.
    let mut moved: HashMap<Name, Vec<usize>> = HashMap::new();
    let passed = |body: &Body, moved: &HashMap<Name, Vec<usize>>| {
        body.map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Call(call) if moved.contains_key(&call.target.name) => {
                    let stood = &moved[&call.target.name];
                    let args: Vec<Expression> =
                        stood.iter().map(|at| call.args[*at].clone()).collect();
                    Arc::new(Statement::Call(Call {
                        args: args.into(),
                        ..call.clone()
                    }))
                }
                _ => stmt.clone(),
            })
        })
    };
    let out = body.map_reached(&mut |target: Arc<Subroutine>| {
        let inner = passed(&target.body, &moved);
        let held = inner.iter_stmts();
        let calls = held.iter().filter_map(|stmt| match &**stmt {
            Statement::Call(call) => cells_passed(&target, call),
            _ => None,
        });
        let mut orders: Vec<Vec<usize>> = calls.collect();
        if orders.is_empty() && before.contains(&target.name) {
            let loads = held.iter().filter_map(|stmt| match &**stmt {
                Statement::Load(load) if load.index.len() == target.axes.len() => {
                    let place = |cell: &Expression| {
                        let name = cell.as_var()?;
                        target.axes.iter().position(|axis| axis.name == *name)
                    };
                    let order: Vec<usize> = load.index.iter().map(place).collect::<Option<_>>()?;
                    let once = order.iter().collect::<HashSet<_>>().len() == order.len();
                    once.then_some(order)
                }
                _ => None,
            });
            orders = loads.collect();
        }
        // One that reads such a value or buffer in its own order stands with it already.
        let stands = |order: &Vec<usize>| order.iter().copied().eq(0..order.len());
        let axes = match orders.first() {
            Some(order) if !orders.iter().any(stands) && !seeds.contains(&target.name) => {
                moved.insert(target.name, order.clone());
                order.iter().map(|at| target.axes[*at].clone()).collect()
            }
            _ => target.axes.clone(),
        };
        target.with_parts(axes, inner, target.seed.clone())
    })?;
    Ok(passed(&out, &moved))
}

/// `body` with every chain of its subroutines that is a recurrence rolled into one: its steps compute, and something
/// moves from one to the next or a step reads other cells of the state. With `walks`, the partial products or sums of
/// one associative operation that nothing else reads are left as they are too.
pub(super) fn roll_skeletons(body: &Body, walks: bool) -> Result<Body> {
    let mut current = body.clone();
    // Each roll takes two subroutines or more out of the body, so the rolls end. A body that holds no chain is the
    // body it was, the order of its subroutines' parameters with it.
    while let Some(next) = rolled_once(&cells_in_one_order(&current)?, walks)? {
        current = next;
    }
    Ok(current)
}
