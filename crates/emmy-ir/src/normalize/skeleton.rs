//! The roll by skeleton: a chain of subroutines that are one step taken again and again is one recurrence.
//!
//! The states of a chain are subroutines over cells alike, each reaching the one before. A step is what lies between
//! two of them: the later one written out, down to its reads of the earlier one, which are loads of one buffer, as
//! the kernel that stores it, in normal form. The skeleton of a step is that kernel with its integers left out, and
//! the numbering reads it so ([`prove`]): steps are one walk where they are one skeleton and every integer moves by
//! one amount from each step to the next, the integers in an order the skeleton fixes and no number in it does. The
//! recurrence is the first step with `first + stride * step` for every integer that moves ([`Proved::at`]), seeded by
//! what the first step reads. The length of a loop is such an integer, so a walk whose loop grows by a trip a step is
//! one recurrence, its loop over the range of its step.
//!
//! A run is seeded by the state before its first step: a subroutine of the body, called as it stands.
//!
//! A chain of steps that each read the state at the cell they store is left where nothing moves in it, and unless
//! something but the next step reads a state ([`roll_skeletons`]). Steps that only move their state are left.
//!
//! Which subroutines are states is read off their kind: the skeleton of a subroutine as it stands, its calls of
//! values over cells like its own loads of the one buffer. The state before one is the nearest of its kind it
//! reaches, so the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::calls::WRITTEN_OUT_RATIO;
use super::roll::stored;
use super::subroutines::{RETURN, nest};
use super::{expanded, operations};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::Expression;
use crate::field::{Axes, SubroutineRef};
use crate::numbering::{By, Number, Proved, prove, told};
use crate::statement::{Call, Load, Recur, Statement};
use crate::types::returned_type;
use crate::{Name, Result};

/// The buffer a step's read of the step before is a load of, while the steps are compared.
const BACK: &str = "_back";

/// The parameter a recurrence takes its place in the walk by.
const STEP: &str = "_step";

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

/// `stored`, a kernel that stores one value written out, as a step ready to compare: in normal form, without what it
/// computes and reads nowhere.
fn form(stored: &Body) -> Result<Body> {
    operations(stored)?.pruned(&[])
}

/// Whether `step` reads the state before it at the cell it stores alone. Written out, a chain of such steps derives
/// no state again, and with nothing moving in them they are one function applied again and again to a cell.
fn own_cell(step: &Body) -> bool {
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

/// Whether `step` computes nothing of the state before it: it loads it, chooses among it and stores it. Such a state
/// is a choice among values that are there already, whatever step it is read at.
fn only_moves(step: &Body) -> bool {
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
    Arc::new(Statement::Load(Load {
        names: Arc::from([name]),
        input: buffer,
        index: index.clone(),
        dtype: dtype.or(Some(DType::F32)),
        carried: Name::from(""),
    }))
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
    made: &mut HashMap<usize, Arc<Subroutine>>,
) -> Result<Arc<Subroutine>> {
    let key = Arc::as_ptr(sub) as usize;
    if let Some(found) = made.get(&key) {
        return Ok(found.clone());
    }
    let body = sub.body.try_map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Ok::<_, crate::Error>(Some(stmt.clone()));
        };
        Ok(Some(match read(call) {
            Some((buffer, cell)) => {
                read_of(call.name, buffer, &cell, returned_type(&call.target.0))
            }
            None if call.target.is_recurrence() || call.target.is_open() => stmt.clone(),
            None => Arc::new(Statement::Call(Call {
                target: SubroutineRef(down(&call.target.0, read, made)?),
                ..call.clone()
            })),
        }))
    })?;
    let found = sub.with_parts(sub.axes.clone(), body, sub.seed.clone())?;
    made.insert(key, found.clone());
    Ok(found)
}

/// How many statements `stored` holds written out, counted ahead: a call site is its subroutine's statements once
/// more. `None` where that is more than the writing out takes ([`WRITTEN_OUT_RATIO`]): a step that reaches a chain
/// the roll has not rolled is then refused without being written out, which costs the memory the count spares.
fn size(stored: &Body) -> Option<usize> {
    fn held(body: &Body, seen: &mut HashSet<usize>) -> usize {
        let mut count = 0;
        for stmt in body.iter_stmts() {
            count += 1;
            if let Statement::Call(call) = &*stmt
                && !call.target.is_recurrence()
                && seen.insert(Arc::as_ptr(&call.target.0) as usize)
            {
                count += held(&call.target.body, seen);
            }
        }
        count
    }
    fn spend(body: &Body, left: &mut usize) -> bool {
        for stmt in body.iter_stmts() {
            if *left == 0 {
                return false;
            }
            *left -= 1;
            if let Statement::Call(call) = &*stmt
                && !call.target.is_recurrence()
                && !spend(&call.target.body, left)
            {
                return false;
            }
        }
        true
    }
    let most = WRITTEN_OUT_RATIO * held(stored, &mut HashSet::new());
    let mut left = most;
    spend(stored, &mut left).then(|| most - left)
}

/// The step of `sub` from `before`: `sub` written out down to its reads of that state. A value `apart` gives a place
/// stands outside the step, and is read as a load of a buffer of its own: what the state before reaches too is no
/// part of the step. It is the kernel that stores the step, cut and not yet written out.
fn cut_from(
    sub: &Arc<Subroutine>,
    before: &Arc<Subroutine>,
    apart: &dyn Fn(&Arc<Subroutine>) -> Option<usize>,
) -> Result<Body> {
    let read = |call: &Call| -> Option<(Name, Arc<[Expression]>)> {
        match Arc::ptr_eq(&call.target.0, before) {
            true => Some((Name::from(BACK), call.args.clone())),
            false => apart(&call.target.0).map(|place| (outside(place), call.args.clone())),
        }
    };
    let down = down(sub, &read, &mut HashMap::new())?;
    Ok(nest(&down, RETURN))
}

/// The name of the value a walk starts from, after `first`, its first state: one name a walk, so the seeds of two
/// walks are two names.
fn seed_name(first: Name) -> Name {
    Name::new(&format!("{first}_seed"))
}

/// The state the recurrence `walk` holds at the step `at`, over the cells `cell`, as the value the walk whose first
/// state is `first` starts from.
fn at_step(first: Name, cell: &Axes, walk: &Arc<Subroutine>, at: i64) -> Result<Arc<Subroutine>> {
    let result = Name::from("_seed");
    let mut args = vec![Expression::int(at)];
    args.extend(cell.iter().map(|axis| Expression::var(axis.name.as_ref())));
    let read = Call::of(result, walk, args.into());
    Subroutine::new(
        seed_name(first),
        cell.clone(),
        Body::new(vec![read]),
        result,
        None,
    )
}

/// The recurrence of `count` steps, seeded by `seed`: the proved step with every integer that moves at
/// `first + stride * step`, its loads of [`BACK`] reads of itself one step back. A loop whose length moves walks the
/// range of its step, inside the extent of its longest. `cells` are the cells its states stand over: one of a single
/// position has no loop left, and keeps its axis. `subs` are the subroutines of the body, by the places the buffers
/// of the values outside the step name. `None` where the step cannot be written over the steps of the walk.
fn recurrence(
    proved: &Proved,
    count: usize,
    name: Name,
    seed: &Arc<Subroutine>,
    cells: &Axes,
    subs: &[Arc<Subroutine>],
) -> Result<Option<Arc<Subroutine>>> {
    let at = Expression::var(STEP);
    let count = count as i64;
    let Ok(walked) = proved.at(&By::Walk(at.clone()), 0..count) else {
        return Ok(None);
    };
    let (flat, axes, result) = stored(&walked, Name::from(RETURN))?;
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
    let made = Subroutine::new(
        name,
        axes.into(),
        body,
        result,
        Some(Seed::Value(seed.clone())),
    )?;
    Ok(Some(made))
}

/// A run of steps that are one recurrence: the proof of its steps, the states the steps give, by their places among
/// the subroutines of the body, and the state the first step starts from.
struct Run {
    proved: Proved,
    states: Vec<usize>,
    seed: Arc<Subroutine>,
}

/// `body` with one chain of its subroutines that is a recurrence rolled into it; `None` where it holds none. A chain
/// no step of which reads the state before at more than one cell is left.
fn rolled_once(body: &Body) -> Result<Option<Body>> {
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
    let mut kinds: Vec<Option<Number>> = Vec::with_capacity(subs.len());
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
        kinds.push(Some(told(&step).0));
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
    // The kernel that stores the value `at` as a step from the state `before`, cut and not yet written out: what the
    // state before reaches too stands outside the step.
    let stored_of = |at: usize, before: usize| -> Result<Body> {
        let apart =
            |target: &Arc<Subroutine>| place(target).filter(|at| reaches[before].contains(at));
        cut_from(&subs[at], &subs[before], &apart)
    };
    // How many statements that kernel holds written out, counted and not written.
    let mut sizes: HashMap<(usize, usize), Option<usize>> = HashMap::new();
    let mut size_of = |at: usize, before: usize| -> Option<usize> {
        let counted = || stored_of(at, before).ok().and_then(|stored| size(&stored));
        *sizes.entry((at, before)).or_insert_with(counted)
    };
    let mut made: HashMap<(usize, usize), Rc<Body>> = HashMap::new();
    let mut step = |at: usize, before: usize| -> Result<Rc<Body>> {
        if let Some(found) = made.get(&(at, before)) {
            return Ok(found.clone());
        }
        let stored = stored_of(at, before)?;
        if size(&stored).is_none() {
            return Err(crate::Error::Value(
                "a step written out takes more than the writing out does".into(),
            ));
        }
        let found = Rc::new(form(&expanded(&stored)?)?);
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
    // The chains, by the size of their largest step: the walk inside the step of another has the smaller steps, and
    // rolls first. Once it is a recurrence the step around it holds a call of it, and is small in its turn. So the
    // chains of the smallest steps that give a run are the only ones read, and a step that holds a walk not yet
    // rolled is not written out to find that it is none.
    let mut ends: Vec<(usize, usize)> = Vec::new();
    for end in 0..subs.len() {
        if before[end].is_none() || before.contains(&Some(end)) {
            continue;
        }
        let states = chain_to(end);
        let steps = states.windows(2);
        let largest = steps.map(|pair| size_of(pair[1], pair[0]).unwrap_or(usize::MAX));
        ends.push((largest.max().unwrap_or(usize::MAX), end));
    }
    ends.sort_unstable();
    let mut best: Option<Run> = None;
    let mut read = None;
    for (largest, end) in ends {
        if best.is_some() && read != Some(largest) {
            break;
        }
        read = Some(largest);
        let states = chain_to(end);
        // A step that cannot be written out is no step: its chain is left as it is.
        let steps: Result<Vec<Rc<Body>>> = (states.windows(2))
            .map(|pair| step(pair[1], pair[0]))
            .collect();
        let Ok(steps) = steps else {
            continue;
        };
        let plains: Vec<Body> = steps.iter().map(|step| (**step).clone()).collect();
        // The steps a run found so far takes: a run from one of them is a part of that one.
        let mut taken = 0;
        for from in 0..steps.len() {
            if from < taken {
                continue;
            }
            // Two steps alike are the least of a run, and it starts from the state before the first of them.
            let Ok(proved) = prove(&plains[from..]) else {
                continue;
            };
            let run = states[from + 1..from + 1 + proved.steps].to_vec();
            if run.len() < 2 {
                continue;
            }
            // A chain of steps that each read the state at the cell they store derives no state again when it is
            // written out, unless something else reads a state; and with nothing moving in them they are one
            // function applied again and again to a cell, the operations it is. A step that only moves its state
            // computes nothing.
            let still = proved.moving().is_empty();
            if own_cell(&steps[from]) && (still || !read_outside(&run)) {
                continue;
            }
            if only_moves(&steps[from]) {
                continue;
            }
            taken = from + proved.steps;
            let found = Run {
                seed: subs[states[from]].clone(),
                proved,
                states: run,
            };
            // The run of the most steps is rolled.
            if (best.as_ref()).is_none_or(|best| best.states.len() < found.states.len()) {
                best = Some(found);
            }
        }
    }
    let Some(run) = best else {
        return Ok(None);
    };
    let name = subs[run.states[0]].name;
    let (count, cells) = (run.states.len(), &subs[run.states[0]].axes);
    let made = recurrence(&run.proved, count, name, &run.seed, cells, &subs)?;
    let Some(made) = made else {
        return Ok(None);
    };
    // Every read of a state is a call of the recurrence at its step, and a walk that starts from a state starts from
    // the recurrence at that step.
    let steps: HashMap<Name, usize> = (run.states.iter().enumerate())
        .map(|(step, state)| (subs[*state].name, step))
        .collect();
    // The states are told by their names below, so each name is one subroutine of the body.
    let named = subs.iter().filter(|sub| steps.contains_key(&sub.name));
    if named.count() != run.states.len() {
        return Ok(None);
    }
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
                Some(Seed::Value(at_step(target.name, &seed.axes, &made, at)?))
            }
            seed => seed.clone(),
        };
        target.with_parts(target.axes.clone(), calls(&target.body), seed)
    })?;
    let out = calls(&out);
    // A roll takes its states out of the body. One that leaves a state read would be found again, and again.
    let mut left = Vec::new();
    reached(&out, &mut left);
    let state = |sub: &Arc<Subroutine>| steps.contains_key(&sub.name) && !Arc::ptr_eq(sub, &made);
    if left.iter().any(state) {
        return Ok(None);
    }
    Ok(Some(out))
}

/// `body` with every chain of its subroutines that is a recurrence rolled into one. A chain no step of which reads
/// the state before at more than one cell is left as it is: written out it doubles nowhere, and a chain of additions
/// is the terms of one sum there.
pub(super) fn roll_skeletons(body: &Body) -> Result<Body> {
    let mut current = body.clone();
    // Each roll takes two subroutines or more out of the body, so the rolls end.
    while let Some(next) = rolled_once(&current)? {
        current = next;
    }
    Ok(current)
}
