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
//! A step beside a run that holds another text is one of the run all the same where the run's step at its place is
//! the kernel that step is ([`placed`]): the first row of a walk over rows sums over one row and holds no loop, and a
//! test of the last row can be the end of a range. With no two steps alike, a step is told from the one beside it
//! alone ([`alone`]).
//!
//! What a run starts from is a step too where it is the run's step at its place: read from a buffer, from a value it
//! calls, from a recurrence of the body at one step, or taken from the neutral value of the operation that takes the
//! state before.
//!
//! A chain of steps that each read the state at the cell they store is left where nothing moves in it, and ahead of
//! the writing out unless something but the next step reads a state ([`roll_skeletons`]). Steps that only move their
//! state are left.
//!
//! Which subroutines are states is read off their kind: the skeleton of a subroutine as it stands, its calls of
//! values over cells like its own loads of the one buffer. The state before one is the nearest of its kind it
//! reaches, so the products and the sums of `x = a * x + b` are two chains, and the one of more steps is rolled.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::calls::WRITTEN_OUT_RATIO;
use super::roll::stored;
use super::selects::{alone, placed, placed_from};
use super::subroutines::{RETURN, nest};
use super::{expanded, operations};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expression, Num};
use crate::field::{Axes, SubroutineRef};
use crate::numbering::{By, Number, Proved, prove, told};
use crate::statement::{Call, Let, Load, Recur, Statement};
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

/// A step ready to compare: the kernel that stores it, in normal form, without what it computes and reads nowhere.
struct Step {
    plain: Body,
    /// How many statements it holds written out, counted ahead of the normal form ([`size`]). Steps of one skeleton
    /// are of one size, and a step at the edge of a walk holds no more: a value that holds more is no step of it.
    size: usize,
    /// The type its loads of the buffer it starts from say, where it starts from one.
    dtype: Option<DType>,
    /// Whether the buffer it starts from is read without the state's cells of one position.
    short: bool,
}

/// `stored`, a kernel that stores one value written out, as a step of `size`.
fn form(stored: &Body, dtype: Option<DType>, size: usize) -> Result<Step> {
    Ok(Step {
        plain: operations(stored)?.pruned(&[])?,
        size,
        dtype,
        short: false,
    })
}

/// The number `expression` is, where it is one.
fn number(expression: &Expression) -> Option<i64> {
    match expression.literal_value()? {
        Num::Int(value) => Some(value),
        _ => None,
    }
}

/// The buffers `step` loads.
fn loads(step: &Step) -> HashSet<Name> {
    let stmts = step.plain.iter_stmts();
    let loaded = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Load(load) => Some(load.input),
        _ => None,
    });
    loaded.collect()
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

/// What a step reads the state before it as: a subroutine, by its place among those of the body, a recurrence of
/// the body at one step, a buffer, or nothing, where the value is read whole. A value read from a buffer or whole
/// has no state before it to say what stands outside the step, so the places of those values go with it: the ones
/// the step beside it holds outside.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Start {
    State(usize),
    Walk(usize, i64),
    Buffer(Name, Rc<[usize]>),
    Whole(Rc<[usize]>),
}

/// The step of `sub` from `before`, read at its step `at` where it is a recurrence: `sub` written out down to its
/// reads of that state. A value `apart` gives a place stands outside the step, and is read as a load of a buffer of
/// its own: what the state before reaches too is no part of the step. It is the kernel that stores the step, cut
/// and not yet written out.
fn cut_from(
    sub: &Arc<Subroutine>,
    before: &Arc<Subroutine>,
    at: Option<i64>,
    apart: &dyn Fn(&Arc<Subroutine>) -> Option<usize>,
) -> Result<Body> {
    let read = |call: &Call| -> Option<(Name, Arc<[Expression]>)> {
        if !Arc::ptr_eq(&call.target.0, before) {
            return apart(&call.target.0).map(|place| (outside(place), call.args.clone()));
        }
        let cell: Option<Arc<[Expression]>> = match at {
            None => Some(call.args.clone()),
            Some(at) => (number(&call.args[0]) == Some(at)).then(|| call.args[1..].into()),
        };
        cell.map(|cell| (Name::from(BACK), cell))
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

/// The step of `sub` from the buffer `buffer`: `whole`, the kernel that stores `sub` written out, of `size`, with its
/// loads of the buffer loads of [`BACK`]. A buffer without the state's cells of one position is read at zero there.
fn step_from_buffer(
    sub: &Arc<Subroutine>,
    buffer: Name,
    whole: &Body,
    size: usize,
) -> Result<Step> {
    let single: Vec<bool> = (sub.axes.iter())
        .map(|axis| axis.extent.as_static() == Some(1))
        .collect();
    let several = single.iter().filter(|single| !**single).count();
    let (mut dtype, mut short) = (None, false);
    let written = whole.map_stmts(&mut |stmt| {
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
                read_of(load.names[0], Name::from(BACK), &index, load.dtype)
            }
            _ => stmt.clone(),
        })
    });
    let mut step = form(&written, dtype, size)?;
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
        seed_name(sub.name),
        sub.axes.clone(),
        Body::new(vec![load]),
        result,
        None,
    )
}

/// The value a walk starts from where `whole`, the value `sub` its first step reads, is itself the proved step
/// `places` from the first, taken from the neutral value of the operation that takes the state before: a running sum
/// whose first state is the first row is the running sum from zero. `None` where it is no such step.
fn neutral_seed(
    proved: &Proved,
    places: i64,
    whole: &Step,
    sub: &Arc<Subroutine>,
) -> Result<Option<Arc<Subroutine>>> {
    let Some(dtype) = returned_type(sub) else {
        return Ok(None);
    };
    let Ok(there) = proved.at(&By::Step(places), 0..1) else {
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
    let from = |there: Body| {
        expanded(&there.map_stmts(&mut |stmt| {
            Some(match &**stmt {
                Statement::Load(load) if back(stmt) => value(load.names[0]),
                _ => stmt.clone(),
            })
        }))
    };
    if !placed_from(proved, places, &whole.plain, &from)? {
        return Ok(None);
    }
    let result = Name::from("_seed");
    let seed = Subroutine::new(
        seed_name(sub.name),
        sub.axes.clone(),
        Body::new(vec![value(result)]),
        result,
        None,
    )?;
    Ok(Some(seed))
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

/// A run of steps that are one recurrence: the proof of its steps, how many of the run stand before the first
/// proved one, the states the steps give, by their places among the subroutines of the body, and what the first step
/// starts from.
struct Run {
    proved: Proved,
    ahead: usize,
    states: Vec<usize>,
    seed: Arc<Subroutine>,
    /// How many values of the chain the run takes: from the one after the state it starts from to its last.
    span: usize,
}

/// `body` with one chain of its subroutines that is a recurrence rolled into it; `None` where it holds none. A chain
/// no step of which reads the state before at more than one cell is left unless `flat`.
fn rolled_once(body: &Body, flat: bool) -> Result<Option<Body>> {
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
        let step = form(&nest(&as_it_stands, RETURN), None, 0)?;
        kinds.push(Some(told(&step.plain).0));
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
    // The values a step holds outside, by their places: what stands outside the value read beside it, where that
    // one starts from a buffer or is read whole.
    let outside_of = |beside: &Step| -> Rc<[usize]> {
        let loaded = loads(beside);
        let held = (0..subs.len()).filter(|at| loaded.contains(&outside(*at)));
        held.collect()
    };
    // What a value may start from: a buffer it loads, a value over cells like its own that it calls, or a recurrence
    // of such cells that it calls at one step.
    // A buffer is one the step `beside` does not load: a step reads the state before where the first reads what the
    // walk starts from, and a buffer every step loads is no state.
    let starts_of = |at: usize, beside: &Step| -> Vec<Start> {
        let (loaded, apart) = (loads(beside), outside_of(beside));
        let mut found: Vec<Start> = (subs[at].buffers.iter())
            .filter(|buffer| !loaded.contains(buffer))
            .map(|buffer| Start::Buffer(*buffer, apart.clone()))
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
            // A subroutine of no parameters is called with no arguments: it is read at no step.
            if !cells {
                continue;
            }
            if let (Some(walk), Some(step)) = (place(walk), number(&call.args[0])) {
                let start = Start::Walk(walk, step);
                if !found.contains(&start) {
                    found.push(start);
                }
            }
        }
        found
    };
    // The kernel that stores the value `at`, cut for what it starts from and not yet written out: what the state
    // before reaches too stands outside the step.
    let stored_of = |at: usize, start: &Start| -> Result<Body> {
        match start {
            Start::State(before) | Start::Walk(before, _) => {
                let apart = |target: &Arc<Subroutine>| {
                    place(target).filter(|at| reaches[*before].contains(at))
                };
                let walked = match start {
                    Start::Walk(_, step) => Some(*step),
                    _ => None,
                };
                cut_from(&subs[at], &subs[*before], walked, &apart)
            }
            Start::Buffer(_, apart) | Start::Whole(apart) => {
                let read = |call: &Call| {
                    let place = place(&call.target.0).filter(|at| apart.contains(at))?;
                    Some((outside(place), call.args.clone()))
                };
                let down = down(&subs[at], &read, &mut HashMap::new())?;
                Ok(nest(&down, RETURN))
            }
        }
    };
    // How many statements that kernel holds written out, counted and not written: what a value must not pass to be
    // a step of a walk.
    let mut sizes: HashMap<(usize, Start), Option<usize>> = HashMap::new();
    let mut size_of = |at: usize, start: &Start| -> Option<usize> {
        let counted = || stored_of(at, start).ok().and_then(|stored| size(&stored));
        *sizes.entry((at, start.clone())).or_insert_with(counted)
    };
    let mut made: HashMap<(usize, Start), Rc<Step>> = HashMap::new();
    let mut step = |at: usize, start: Start| -> Result<Rc<Step>> {
        if let Some(found) = made.get(&(at, start.clone())) {
            return Ok(found.clone());
        }
        let stored = stored_of(at, &start)?;
        let Some(count) = size(&stored) else {
            return Err(crate::Error::Value(
                "a step written out takes more than the writing out does".into(),
            ));
        };
        let whole = expanded(&stored)?;
        let found = Rc::new(match &start {
            Start::Buffer(buffer, _) => step_from_buffer(&subs[at], *buffer, &whole, count)?,
            _ => form(&whole, None, count)?,
        });
        made.insert((at, start), found.clone());
        Ok(found)
    };
    // The value a walk starts from, where its first step `at` reads `start`, and the state it is where it is one.
    let seed_of_start = |at: usize, start: &Start, early: &Step| match start {
        Start::Buffer(buffer, _) => Ok((Some(seed_of(&subs[at], *buffer, early)?), None)),
        Start::Walk(walk, step) => {
            let seed = at_step(subs[at].name, &subs[at].axes, &subs[*walk], *step)?;
            Ok((Some(seed), None))
        }
        Start::State(state) => Ok::<_, crate::Error>((None, Some(*state))),
        Start::Whole(_) => Ok((None, None)),
    };
    // The chain that ends at a value, from the value its first step reads.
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
        let largest =
            steps.map(|pair| size_of(pair[1], &Start::State(pair[0])).unwrap_or(usize::MAX));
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
        // The states of a walk stand one after another, or every second one: a step of two products reads the
        // state two values back.
        let every_second = |skipped: usize| -> Vec<usize> {
            let held = states.iter().rev().skip(skipped).step_by(2).copied();
            let mut held: Vec<usize> = held.collect();
            held.reverse();
            held
        };
        let (chain, walks) = (&states, [states.clone(), every_second(0), every_second(1)]);
        for states in walks.iter().filter(|states| states.len() > 1) {
            // A step that cannot be written out is no step: its chain is left as it is.
            let steps: Result<Vec<Rc<Step>>> = (states.windows(2))
                .map(|pair| step(pair[1], Start::State(pair[0])))
                .collect();
            let Ok(steps) = steps else {
                continue;
            };
            let plains: Vec<Body> = steps.iter().map(|step| step.plain.clone()).collect();
            // The first value of a chain is a step too, where it reads a buffer as the next reads the state before: the
            // first of all, or the first of its kind.
            let starts = |at: usize| at == 0 || (at == 1 && kinds[states[0]] != kinds[states[1]]);
            // The steps a run found so far takes: a run from one of them is a part of that one.
            let mut taken = 0;
            for from in 0..steps.len() {
                if from < taken {
                    continue;
                }
                // Two steps alike are the least of a run: the first value of the chain from what it starts from and the
                // step after it, or two steps from the states before them. The run is `states[lo..hi]`, `anchor` the
                // state of the first proved step, `seed` what it starts from where that is settled, and `front` the
                // state it starts from where that may be a step itself.
                let mut found = None;
                for start in starts_of(states[from], &steps[from])
                    .into_iter()
                    .filter(|start| {
                        from == 0 || (starts(from) && matches!(start, Start::Buffer(..)))
                    })
                {
                    // A value that holds more than the step after it is no step of its walk: it is not written out.
                    if size_of(states[from], &start).is_none_or(|size| size > steps[from].size) {
                        continue;
                    }
                    let Ok(early) = step(states[from], start.clone()) else {
                        continue;
                    };
                    if only_moves(&early) {
                        continue;
                    }
                    let walk: Vec<Body> = (std::iter::once(early.plain.clone()))
                        .chain(plains[from..].iter().cloned())
                        .collect();
                    if let Ok(proved) = prove(&walk) {
                        let (seed, front) = seed_of_start(states[from], &start, &early)?;
                        let hi = from + proved.steps;
                        found = Some((early, proved, from, hi, seed, front));
                        break;
                    }
                }
                if found.is_none()
                    && let Ok(proved) = prove(&plains[from..])
                {
                    let hi = from + 1 + proved.steps;
                    found = Some((steps[from].clone(), proved, from + 1, hi, None, None));
                }
                // With no two steps alike, a step is told from the one beside it: the one after it, or the one before.
                if found.is_none()
                    && let Some(next) = steps.get(from + 1).cloned()
                {
                    if let Some(proved) = alone(&next.plain, &plains[from], -1)? {
                        found = Some((next, proved, from + 2, from + 3, None, None));
                    } else if let Some(proved) = alone(&plains[from], &next.plain, 1)? {
                        found = Some((steps[from].clone(), proved, from + 1, from + 2, None, None));
                    }
                }
                let Some((first, proved, anchor, mut hi, mut seed, mut front)) = found else {
                    continue;
                };
                let mut lo = anchor;
                // A step beside the run that holds another text is one of it all the same, where it is the run's
                // skeleton at its place.
                let is_placed = |at: usize, held: &Step| -> Result<bool> {
                    placed(&proved, at as i64 - anchor as i64, &held.plain)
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
                    let offered = starts_of(value, &first).into_iter();
                    let offered = offered
                        .filter(|start| starts(lo - 1) || !matches!(start, Start::Buffer(..)));
                    for start in offered {
                        if size_of(value, &start).is_none_or(|size| size > first.size) {
                            continue;
                        }
                        let Ok(early) = step(value, start.clone()) else {
                            continue;
                        };
                        // A value that only moves what it starts from is no step: it computes nothing.
                        if !only_moves(&early)
                            && placed(&proved, -(ahead as i64) - 1, &early.plain)?
                        {
                            (seed, front) = seed_of_start(value, &start, &early)?;
                            run.insert(0, value);
                            ahead += 1;
                            break;
                        }
                    }
                }
                let whole = Start::Whole(outside_of(&first));
                if let (None, Some(value)) = (&seed, front)
                    && size_of(value, &whole).is_some_and(|size| size <= first.size)
                    && let Ok(whole) = step(value, whole)
                {
                    let places = -(ahead as i64) - 1;
                    seed = neutral_seed(&proved, places, &whole, &subs[value])?;
                    if seed.is_some() {
                        run.insert(0, value);
                        ahead += 1;
                    }
                }
                // How many values the run takes: those of the chain from the one after the state it starts from,
                // where that is one of the chain, to its last, and the states that are none of the chain's.
                let place = |value: usize| chain.iter().position(|held| *held == value);
                let before = front.filter(|_| seed.is_none()).and_then(place);
                let inside: Vec<usize> = run.iter().filter_map(|value| place(*value)).collect();
                let (Some(head), Some(last)) = (inside.first(), inside.last()) else {
                    continue;
                };
                let taken_of_chain = last + 1 - before.map_or(*head, |before| before + 1);
                let span = taken_of_chain + run.len() - inside.len();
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
                let still = proved.moving().is_empty();
                if own_cell(&first) && (still || (!flat && !read_outside(&run))) {
                    continue;
                }
                if only_moves(&first) {
                    continue;
                }
                taken = hi - 1;
                let found = Run {
                    seed,
                    proved,
                    ahead,
                    span,
                    states: run,
                };
                // The run that takes the most of its chain is rolled, and of two that take as much the one of
                // more steps.
                let size = |run: &Run| (run.span, run.states.len());
                if best.as_ref().is_none_or(|best| size(best) < size(&found)) {
                    best = Some(found);
                }
            }
        }
    }
    let Some(run) = best else {
        return Ok(None);
    };
    let name = subs[run.states[0]].name;
    let (count, cells) = (run.states.len(), &subs[run.states[0]].axes);
    let made = recurrence(&run.proved, count, run.ahead, name, &run.seed, cells, &subs)?;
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
