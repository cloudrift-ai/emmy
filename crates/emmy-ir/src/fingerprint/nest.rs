//! A loop whose trip is read by its quotients, as the nest it stands for.
//!
//! The key of a kernel is taken of its body in digits, so the loop and its nest have one key. A nest that a fold runs on
//! across is made its one loop first ([`running_as_loops`]), so that every nest of one loop is the same body before a
//! digit is cut.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::{Buffers, named_sizes};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine, exposed_defines, free_names};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Digit, Digits, Expr, Expression, QuasiAffine, SimplifyCtx};
use crate::normalize::blocks::{divisors, ranged};
use crate::normalize::{reads_a_fold_of, simplify_in};
use crate::order::topological_sort;
use crate::solver::digits::cut;
use crate::statement::{AXIS_NAME, Accum, Assign, DEFINING, Load, Loop, Statement};
use crate::types::{of_several_types, value_types};
use crate::{Error, Name, Result};

/// The digits each parameter of a subroutine was cut in, by the object the subroutine is.
type Cuts = HashMap<usize, Vec<Option<Digits>>>;

/// `body` with each loop whose trip is read as `trip / n` or `trip % n` written as the loops of those digits, inside
/// its subroutines too, and each parameter so read as those digits. One loop over 32 trips that stores at
/// `O[a / 8, a % 8]` and a nest of 4 by 8 that stores at `O[i, j]` are one kernel, and only the nest has a number for
/// each coordinate.
///
/// A body that spells an infinity has no such reading: to simplify one takes `z - z` for nought, whatever `z` is.
pub(super) fn in_digits(body: &Body) -> Result<Body> {
    let mut cuts = Cuts::new();
    let mut kept: Vec<Arc<Subroutine>> = Vec::new();
    let finite = |body: &Body| match spells_an_infinity(body) {
        true => Err(Error::NotTold(
            "the fingerprint is not told: digits of a body with an infinity".into(),
        )),
        false => Ok(()),
    };
    finite(body)?;
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        finite(&sub.body)?;
        let ranges = ranged(sub.axes.iter(), &SimplifyCtx::empty());
        let mut body = simplified(&quotients_typed(&sub.body), &ranges, &cuts)?;
        let mut axes: Vec<Arc<Axis>> = Vec::new();
        let mut of: Vec<Option<Digits>> = Vec::new();
        let mut at = HashMap::new();
        // The parameters of a recurrence are read a step back too, and stay as they are.
        let plain = sub.seed.is_none() && sub.open.is_none();
        let bound = body.axis_names().clone();
        for axis in sub.axes.iter() {
            let digits = (axis.extent.as_static())
                .filter(|_| plain && !bound.contains(&axis.name))
                .and_then(|extent| {
                    cut(
                        axis.name,
                        extent,
                        &divisors(&body, axis.name, &ranges),
                        false,
                    )
                });
            match &digits {
                Some(digits) => {
                    axes.extend(digits.iter().rev().map(counted));
                    at.insert(axis.name, digits.sum().expression());
                }
                None => axes.push(axis.clone()),
            }
            of.push(digits);
        }
        if !at.is_empty() {
            let ranges = ranged(axes.iter(), &SimplifyCtx::empty());
            body = simplify_in(&placed(&body, &at), &ranges)?;
        }
        let sub = sub.with_parts(axes.into(), body, sub.seed.clone())?;
        if !at.is_empty() {
            cuts.insert(Arc::as_ptr(&sub) as usize, of);
            kept.push(sub.clone());
        }
        Ok::<_, Error>(sub)
    })?;
    let nest = simplified(&quotients_typed(&made), &SimplifyCtx::empty(), &cuts)?;
    // A name that was cut and is still read somewhere would be taken for a size.
    let sizes = named_sizes(body)?;
    match named_sizes(&nest)?.iter().all(|name| sizes.contains(name)) {
        true => Ok(nest),
        false => Err(Error::NotTold(
            "the fingerprint is not told: a loop in digits whose trip is still read".into(),
        )),
    }
}

/// `body` with each loop as one loop for each of the ways that the things it does read its trip, inside its subroutines too. A
/// thing it does is a store, or the folds that read each other, each with the values that it is computed from. Two of them
/// read the trip one way where they divide it by the same numbers, and a fold whose own steps read it is one alone. So the
/// digits of a loop follow from the folds and stores in it that are read by them, and from nothing else that stood there.
/// The things that divide no trip stay in one loop, and what they share is not copied.
pub(super) fn one_by_one(body: &Body) -> Result<Body> {
    let divided = std::cell::RefCell::new(HashMap::new());
    let parted = |body: &Body| parted(body, &mut divided.borrow_mut());
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let body = parted(&sub.body);
        match body.ptr_eq(&sub.body) {
            true => Ok::<_, Error>(sub),
            false => sub.with_parts(sub.axes.clone(), body, sub.seed.clone()),
        }
    })?;
    Ok(parted(&made))
}

/// `body` with each nest of two loops whose folds run on from the outer loop into the inner one written as the one
/// loop it stands for: a loop over the trips of both, its trip divided by the trips of the inner loop in place of the
/// outer trip, and the rest of that in place of the inner one. The folds then take the trips in the order they took
/// them, so nothing is grouped anew. It stands ahead of every reading of digits, so that the loop and its nest are one
/// body before a digit is cut, whatever the number of blocks.
///
/// The nest is taken where the inner loop does not start its folds again, both loops run from nought and neither is a
/// slice, each fold of the inner loop is one over both, and what stands beside the inner loop is a value that reads no
/// fold.
pub(super) fn running_as_loops(body: &Body) -> Result<Body> {
    joined(body, &SimplifyCtx::empty())
}

fn joined(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    let mut changed = false;
    for stmt in body.stmts() {
        let Statement::Loop(l) = &**stmt else {
            out.push(stmt.clone());
            continue;
        };
        let inner = joined(&l.body, &ranged([&l.axis], ctx))?;
        let held = match inner.ptr_eq(&l.body) {
            true => l.clone(),
            false => Loop {
                body: inner,
                ..l.clone()
            },
        };
        let made = one_loop(&held, ctx)?;
        changed |= made.is_some() || !held.body.ptr_eq(&l.body);
        out.push(Arc::new(Statement::Loop(made.unwrap_or(held))));
    }
    Ok(match changed {
        true => body.rebuilt(out),
        false => body.clone(),
    })
}

/// The loop that `l` and the one loop in it stand for, where its folds run on across both.
fn one_loop(l: &Loop, ctx: &SimplifyCtx) -> Result<Option<Loop>> {
    let plain = |l: &Loop| l.range.is_none() && l.step.is_none() && l.axis.window.is_none();
    let stmts = l.body.stmts();
    let mut loops = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Loop(inner) => Some(inner),
        _ => None,
    });
    let (Some(inner), None) = (loops.next(), loops.next()) else {
        return Ok(None);
    };
    let Some(count) = inner.axis.extent.as_static().filter(|count| *count > 0) else {
        return Ok(None);
    };
    if inner.seed || !plain(l) || !plain(inner) {
        return Ok(None);
    }
    let (outer, within) = (l.axis.name, inner.axis.name);
    // Each fold of the nest is a statement of the inner loop, over both loops, the outer one first.
    let runs_on = |accum: &Accum| {
        let at = accum.axes.iter().position(|axis| *axis == outer);
        accum.base.is_none() && at.is_some_and(|at| accum.axes.get(at + 1) == Some(&within))
    };
    let mut folds: HashSet<Name> = HashSet::new();
    for stmt in inner.body.stmts() {
        if let Statement::Accum(accum) = &**stmt {
            if !runs_on(accum) {
                return Ok(None);
            }
            folds.insert(accum.name);
        }
    }
    let deeper = inner
        .body
        .iter_stmts()
        .into_iter()
        .filter(|stmt| match &**stmt {
            Statement::Accum(accum) => accum
                .axes
                .iter()
                .any(|axis| *axis == outer || *axis == within),
            _ => false,
        });
    if folds.is_empty() || deeper.count() != folds.len() {
        return Ok(None);
    }
    // What stands beside the inner loop is a value that reads no fold: it is computed in every trip then.
    let beside = stmts
        .iter()
        .filter(|stmt| !matches!(&***stmt, Statement::Loop(_)));
    for stmt in beside {
        let value = matches!(
            &**stmt,
            Statement::Load(_) | Statement::Assign(_) | Statement::Let(_)
        );
        if !value || free_names(stmt).iter().any(|name| folds.contains(name)) {
            return Ok(None);
        }
    }
    let name = Name::from(format!("{outer}__{within}__on"));
    let extent = match l.axis.extent.as_static() {
        Some(blocks) => Dim::static_(blocks * count),
        None => {
            let blocks = l.axis.extent.expression.clone();
            let trips = Expression::binary(Operation::Multiply, blocks, Expression::int(count));
            Dim::new(trips, l.axis.extent.hint.map(|hint| hint * count))
        }
    };
    let axis = Axis::new(name.as_str(), extent, None);
    let trip = || Expression::var(name.as_str());
    let at = HashMap::from([
        (
            outer,
            Expression::binary(Operation::FloorDivide, trip(), Expression::int(count)),
        ),
        (
            within,
            Expression::binary(Operation::Remainder, trip(), Expression::int(count)),
        ),
    ]);
    let mut all: Vec<Arc<Statement>> = Vec::new();
    for stmt in stmts {
        match &**stmt {
            Statement::Loop(inner) => all.extend(inner.body.stmts().iter().cloned()),
            _ => all.push(stmt.clone()),
        }
    }
    let body = placed(&Body::new(all), &at).map_stmts(&mut |stmt| match &**stmt {
        Statement::Accum(accum) if folds.contains(&accum.name) => {
            let mut accum = accum.clone();
            let mut axes: Vec<Name> = Vec::new();
            for axis in accum.axes.iter() {
                let axis = if *axis == outer || *axis == within {
                    name
                } else {
                    *axis
                };
                if axes.last() != Some(&axis) {
                    axes.push(axis);
                }
            }
            accum.axes = axes.into_iter().collect();
            Some(Arc::new(Statement::Accum(accum)))
        }
        _ => Some(stmt.clone()),
    });
    let body = simplify_in(&body, &ranged([&axis], ctx))?;
    Ok(Some(Loop {
        axis,
        body,
        ..l.clone()
    }))
}

/// The numbers that a subroutine divides by, by the object it is.
type Divided = HashMap<usize, BTreeSet<String>>;

/// The numbers that the statements `stmts`, and all in them, divide a value by that reads the loop `name`: as they are
/// spelled. A subroutine that is called at the trip may divide it, so all that it divides by is among them.
fn divided_by<'a>(
    stmts: impl IntoIterator<Item = &'a Arc<Statement>>,
    name: Option<Name>,
    subs: &mut Divided,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut follows: HashSet<Name> = name.into_iter().collect();
    for stmt in stmts {
        let mut within = vec![stmt.clone()];
        within.extend(stmt.nested().iter().flat_map(|body| body.iter_stmts()));
        for stmt in within {
            let reads = |e: &Expression| {
                name.is_none() || e.free_vars().iter().any(|read| follows.contains(read))
            };
            let mut of_trip = false;
            for read in stmt.own_expressions() {
                of_trip |= reads(&read);
                divided_in(&read, &reads, &mut out);
            }
            match &*stmt {
                // A loop that starts or ends at the trip reads it in its own.
                Statement::Loop(l) if of_trip => {
                    follows.insert(l.axis.name);
                }
                Statement::Call(call) if of_trip => {
                    out.extend(divided_within(&call.target.0, subs));
                }
                _ => {}
            }
        }
    }
    out
}

fn divided_in(e: &Expression, reads: &dyn Fn(&Expression) -> bool, out: &mut BTreeSet<String>) {
    if let Expr::Apply(op, of) = &**e
        && let [value, by] = &of[..]
        && matches!(
            op.known(),
            Some(
                Operation::Divide
                    | Operation::FloorDivide
                    | Operation::TruncDivide
                    | Operation::Remainder
            )
        )
        && reads(value)
    {
        out.insert(by.to_string());
    }
    e.children()
        .iter()
        .for_each(|child| divided_in(child, reads, out));
}

/// All that `sub` and the subroutines it calls divide by.
fn divided_within(sub: &Arc<Subroutine>, subs: &mut Divided) -> BTreeSet<String> {
    let at = Arc::as_ptr(sub) as usize;
    if let Some(held) = subs.get(&at) {
        return held.clone();
    }
    // A step that calls the recurrence it is of says nothing more.
    subs.insert(at, BTreeSet::new());
    let found = divided_by(sub.body.stmts(), None, subs);
    subs.insert(at, found.clone());
    found
}

fn parted(body: &Body, subs: &mut Divided) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let nested = stmt.nested();
        if nested.is_empty() {
            out.push(stmt.clone());
            continue;
        }
        let stmt =
            Statement::rebuild_bodies(stmt, nested.iter().map(|body| parted(body, subs)).collect());
        match &*stmt {
            Statement::Loop(l) => {
                out.extend(loops_of(l, subs).unwrap_or_else(|| vec![stmt.clone()]));
            }
            _ => out.push(stmt),
        }
    }
    body.rebuilt(out)
}

/// The loops that `l` is, where the things it does read its trip in more than one way.
fn loops_of(l: &Loop, subs: &mut Divided) -> Option<Vec<Arc<Statement>>> {
    let stmts = l.body.stmts();
    let crossing = l.body.escaping_states();
    // What stands behind a trip: a store, and a fold that crosses to the next one.
    let kept = |stmt: &Arc<Statement>| {
        let stores = matches!(&**stmt, Statement::Write(_))
            || stmt.nested().iter().any(|body| !body.writes().is_empty());
        stores
            || exposed_defines(stmt)
                .iter()
                .any(|name| crossing.contains(name))
    };
    let kept: Vec<bool> = stmts.iter().map(kept).collect();
    let mut defined: HashMap<Name, Vec<usize>> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        for name in exposed_defines(stmt) {
            defined.entry(name).or_default().push(at);
        }
    }
    let needs = |at: usize| {
        let names = free_names(&stmts[at])
            .into_iter()
            .chain(exposed_defines(&stmts[at]));
        let needs = names.filter_map(|name| defined.get(&name)).flatten();
        needs.copied().collect::<Vec<usize>>()
    };
    let needs: Vec<Vec<usize>> = (0..stmts.len()).map(needs).collect();
    // For each of those the statements it needs, itself one of them. Two that need one of the kept statements both are one: a
    // fold that another reads, or that goes on in two places.
    let mut made: Vec<BTreeSet<usize>> = Vec::new();
    let mut taken: HashSet<usize> = HashSet::new();
    let mut linked: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut cones: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for at in (0..stmts.len()).filter(|at| kept[*at]) {
        let (mut cone, mut open) = (BTreeSet::from([at]), vec![at]);
        while let Some(next) = open.pop() {
            for other in &needs[next] {
                if !cone.contains(other) && kept[*other] {
                    linked.entry(at).or_default().push(*other);
                    linked.entry(*other).or_default().push(at);
                } else if cone.insert(*other) {
                    open.push(*other);
                }
            }
        }
        cones.insert(at, cone);
    }
    for at in cones.keys() {
        let (mut part, mut open) = (BTreeSet::new(), vec![*at]);
        while let Some(at) = open.pop() {
            if taken.insert(at) {
                part.extend(&cones[&at]);
                open.extend(linked.get(&at).into_iter().flatten());
            }
        }
        if !part.is_empty() {
            made.push(part);
        }
    }
    if made.len() < 2 {
        return None;
    }
    // Of each statement, once: many parts may need one.
    let by: Vec<BTreeSet<String>> = (stmts.iter())
        .map(|stmt| divided_by([stmt], Some(l.axis.name), subs))
        .collect();
    let read = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Accum(accum) => accum.value.free_vars().to_vec(),
        _ => free_names(stmt),
    };
    let read: Vec<Vec<Name>> = stmts.iter().map(read).collect();
    // A loop within that goes on with a fold of this one keeps this one in its order, whatever divides it.
    let gone_on = |stmt: &Arc<Statement>| {
        let states = || exposed_defines(stmt);
        !stmt.nested().is_empty() && states().iter().any(|name| crossing.contains(name))
    };
    let gone_on: Vec<bool> = stmts.iter().map(gone_on).collect();
    let mut ways: BTreeMap<(BTreeSet<String>, usize), BTreeSet<usize>> = BTreeMap::new();
    for (at, part) in made.into_iter().enumerate() {
        // A fold that the loop reads as it goes: the state it carries is numbered in the loop it is in.
        let folds = part.iter().filter_map(|at| match &*stmts[*at] {
            Statement::Accum(accum) => Some(accum.name),
            _ => None,
        });
        let folds: HashSet<Name> = folds.collect();
        let carried = (part.iter()).any(|at| read[*at].iter().any(|name| folds.contains(name)));
        let by: BTreeSet<String> = part.iter().flat_map(|at| by[*at].iter().cloned()).collect();
        let alone = carried || (!by.is_empty() && part.iter().any(|at| gone_on[*at]));
        let way = (by, if alone { 1 + at } else { 0 });
        ways.entry(way).or_default().extend(part);
    }
    if ways.len() < 2 {
        return None;
    }
    let loops = ways.into_values().map(|part| {
        let body = part.into_iter().map(|at| stmts[at].clone()).collect();
        Arc::new(Statement::Loop(Loop {
            body: Body::new(body),
            ..l.clone()
        }))
    });
    Some(loops.collect())
}

/// `body` with the declared type of its buffer on each load that states none, inside its subroutines too. The type of a value
/// follows from the types of what it is computed from, and a square of an `f16` is an `f32`: so what is read of the types
/// of a body has to know what a load gives, as the compiler does.
pub(super) fn loads_typed(body: &Body, buffers: &Buffers) -> Result<Body> {
    let typed = |body: &Body| {
        body.map_stmts(&mut |stmt| match &**stmt {
            Statement::Load(load) if load.dtype.is_none() && buffers.contains_key(&load.input) => {
                Some(Arc::new(Statement::Load(Load {
                    dtype: buffers.get(&load.input).copied(),
                    ..load.clone()
                })))
            }
            _ => Some(stmt.clone()),
        })
    };
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let body = typed(&sub.body);
        match body.ptr_eq(&sub.body) {
            true => Ok::<_, Error>(sub),
            false => sub.with_parts(sub.axes.clone(), body, sub.seed.clone()),
        }
    })?;
    Ok(typed(&made))
}

/// `body` with a name of its own for each loop that has the name of a loop or a parameter around it, inside its
/// subroutines too. A range or an index then says which loop it reads.
pub(super) fn own_names(body: &Body) -> Result<Body> {
    fn within(body: &Body, around: &mut Vec<Name>, count: &mut usize) -> Body {
        body.map_each(&mut |stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                return stmt.clone();
            }
            let depth = around.len();
            around.extend(stmt.binds_axes());
            let bodies = nested.iter().map(|body| within(body, around, count));
            let made = Statement::rebuild_bodies(stmt, bodies.collect());
            around.truncate(depth);
            let Statement::Loop(l) = &*made else {
                return made;
            };
            let name = l.axis.name;
            if !around.contains(&name) {
                return made;
            }
            // No loop within has the name any more.
            *count += 1;
            let own = Name::new(&format!("{name}__own{count}"));
            let at = HashMap::from([(name, Expression::var(&own))]);
            let body = placed(&l.body, &at).map_stmts(&mut |stmt| match &**stmt {
                Statement::Accum(accum) if accum.axes.contains(&name) => {
                    let mut accum = accum.clone();
                    let axes = accum.axes.iter();
                    accum.axes = axes
                        .map(|axis| if *axis == name { own } else { *axis })
                        .collect();
                    Some(Arc::new(Statement::Accum(accum)))
                }
                _ => Some(stmt.clone()),
            });
            Arc::new(Statement::Loop(Loop {
                axis: Axis::new(&own, l.axis.extent.clone(), l.axis.window.clone()),
                body,
                ..l.clone()
            }))
        })
    }
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let body = within(&sub.body, &mut sub.params(), &mut 0);
        match body.ptr_eq(&sub.body) {
            true => Ok::<_, Error>(sub),
            false => sub.with_parts(sub.axes.clone(), body, sub.seed.clone()),
        }
    })?;
    Ok(within(&made, &mut Vec::new(), &mut 0))
}

/// `body` with a name of its own for each value whose name stands for values of other types too, inside its subroutines too.
/// A run reads the type of a value by its name, and two loops side by side may bind one name each. A fold is one value
/// wherever it is updated, and one that says two types is refused. Where no name is so the body is the one given.
pub(super) fn types_apart(body: &Body) -> Result<Body> {
    struct Apart<'a> {
        several: HashSet<Name>,
        /// The names bound so far, and every name the body holds.
        met: HashSet<Name>,
        taken: HashSet<Name>,
        /// The names no other value has any more.
        done: &'a mut HashSet<Name>,
    }
    impl Apart<'_> {
        /// The name of a value bound here under `name`, which reads behind it mean from here on.
        fn bind(&mut self, name: Name, now: &mut HashMap<Name, Name>) {
            if !self.several.contains(&name) {
                return;
            }
            let mut own = name;
            if !self.met.insert(name) {
                let mut count = 0;
                while !self.taken.insert(own) {
                    count += 1;
                    own = Name::new(&format!("{name}__value{count}"));
                }
                self.done.insert(own);
            }
            now.insert(name, own);
        }

        /// `body` where its names mean what `now` says, which is left as it stands behind the last statement, and `open`
        /// holds the folds of the loops around it.
        fn scope(&mut self, body: &Body, now: &mut HashMap<Name, Name>, open: &[Name]) -> Body {
            let stmts = body.stmts().iter().map(|stmt| {
                let reads = now.clone();
                let mut open = open.to_vec();
                match &**stmt {
                    // A fold is bound by the loop that starts it.
                    Statement::Accum(_) => {}
                    Statement::Loop(l) if l.seed => {
                        let mut folds: Vec<Name> = l.body.escaping_states().into_iter().collect();
                        folds.retain(|name| !open.contains(name));
                        folds.sort();
                        folds.iter().for_each(|name| self.bind(*name, now));
                        open.extend(folds);
                    }
                    _ => (stmt.defines().into_iter()).for_each(|name| self.bind(name, now)),
                }
                let nested = stmt.nested();
                let axes = stmt.binds_axes();
                let bare = Statement::rebuild_bodies(stmt, vec![Body::new(vec![]); nested.len()]);
                let named = Statement::rename_roles(&bare, &|roles, name| {
                    let means = match roles {
                        _ if roles.contains_any(AXIS_NAME) && axes.contains(&name) => return None,
                        _ if roles.contains_any(DEFINING) => &*now,
                        _ => &reads,
                    };
                    means.get(&name).copied()
                });
                // A rename leaves the length of a loop as it is.
                let named = match &*named {
                    Statement::Loop(l) if !l.axis.extent.is_static() => {
                        let length = l.axis.extent.expression.rename_by(&reads);
                        let extent = Dim::new(length, l.axis.extent.hint);
                        Arc::new(Statement::Loop(Loop {
                            axis: Axis::new(&l.axis.name, extent, l.axis.window.clone()),
                            ..l.clone()
                        }))
                    }
                    _ => named,
                };
                let bodies = nested.iter().map(|body| {
                    let mut within = now.clone();
                    for axis in &axes {
                        within.remove(axis);
                    }
                    self.scope(body, &mut within, &open)
                });
                Statement::rebuild_bodies(&named, bodies.collect())
            });
            Body::new(stmts.collect())
        }
    }
    /// The body with its values apart, and the name `result` has there.
    fn apart(body: &Body, result: Option<Name>) -> Result<(Body, Option<Name>)> {
        let (mut body, mut result) = (body.clone(), result);
        let mut done: HashSet<Name> = HashSet::new();
        // The type of a value follows from what it reads, so a name may turn out to be so once another one is not. What has
        // a name of its own is one value, whatever types it is updated at.
        loop {
            let (mut several, mut updated) = (of_several_types(&body), None);
            several.retain(|name, two| {
                let one = done.contains(name);
                if one && *two {
                    updated = Some(*name);
                }
                !one
            });
            if let Some(name) = updated {
                return Err(Error::NotTold(format!(
                    "the fingerprint is not told: one value of two types: {name}"
                )));
            }
            if several.is_empty() {
                return Ok((body, result));
            }
            body = topological_sort(&body)?;
            let around = body.axis_names().iter().chain(body.free());
            let met: HashSet<Name> = around.copied().collect();
            let bound = body.defined().iter().chain(body.defined_states());
            let taken = bound.copied().chain(met.iter().copied()).collect();
            let several: HashSet<Name> = several.into_keys().collect();
            done.extend(several.iter().copied());
            let mut of = Apart {
                several,
                met,
                taken,
                done: &mut done,
            };
            let mut now = HashMap::new();
            body = of.scope(&body, &mut now, &[]);
            result = result.map(|name| now.get(&name).copied().unwrap_or(name));
        }
    }
    let made = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let (body, result) = apart(&sub.body, Some(sub.result))?;
        match body.ptr_eq(&sub.body) {
            true => Ok::<_, Error>(sub),
            false => {
                let result = result.unwrap_or(sub.result);
                Subroutine::new(sub.name, sub.axes.clone(), body, result, sub.seed.clone())
            }
        }
    })?;
    Ok(apart(&made, None)?.0)
}

/// `body` with its type on each value that says none and is computed from a quotient. A quotient of whole numbers is held
/// as a float and a floor quotient as a whole number, which a digit in its place does not say.
fn quotients_typed(body: &Body) -> Body {
    // A test and what a cast takes give the value no type, and a quotient of literals alone has none.
    fn divides(e: &Expression, by: Operation) -> bool {
        let within = |e: &Expression| divides(e, by);
        match &**e {
            Expr::Ternary(_, yes, no) => within(yes) || within(no),
            Expr::Apply(op, sides) => match op.known() {
                Some(op) if op == by && !e.free_vars().is_empty() => true,
                Some(op) if op.is_comparison() => false,
                Some(Operation::LogicalAnd | Operation::LogicalOr) => false,
                Some(Operation::Where) => sides.iter().skip(1).any(within),
                _ => sides.iter().any(within),
            },
            _ => false,
        }
    }
    let types = value_types(body);
    body.map_stmts(&mut |stmt| {
        let Statement::Assign(assign) = &**stmt else {
            return Some(stmt.clone());
        };
        let [float, floor] =
            [Operation::Divide, Operation::FloorDivide].map(|by| divides(&assign.value, by));
        if assign.dtype.is_some() || !(float || floor) {
            return Some(stmt.clone());
        }
        let said = types.get(&assign.name).copied();
        Some(Arc::new(Statement::Assign(Assign {
            dtype: said.map(|dtype| match float && dtype.is_whole() {
                true => DType::F32,
                false => dtype,
            }),
            ..assign.clone()
        })))
    })
}

/// Whether a statement of `body` holds an infinity as a literal.
fn spells_an_infinity(body: &Body) -> bool {
    fn within(e: &Expression) -> bool {
        match &**e {
            Expr::Literal(literal) => literal.value.as_f64().is_infinite(),
            _ => e.children().iter().any(within),
        }
    }
    body.iter_stmts().iter().any(|stmt| match &**stmt {
        Statement::Init(init) => init.identity.0.is_infinite(),
        _ => stmt.own_expressions().iter().any(within),
    })
}

/// `body` with each name of `at` the expression it maps to, in the extents of its loops too, which a substitution
/// leaves as they are.
fn placed(body: &Body, at: &HashMap<Name, Expression>) -> Body {
    body.substitute(at).map_stmts(&mut |stmt| match &**stmt {
        Statement::Loop(l) if !l.axis.extent.is_static() => {
            let extent = Dim::new(l.axis.extent.expression.substitute(at), l.axis.extent.hint);
            Some(Arc::new(Statement::Loop(Loop {
                axis: Axis::new(&l.axis.name, extent, l.axis.window.clone()),
                ..l.clone()
            })))
        }
        _ => Some(stmt.clone()),
    })
}

/// The axis of a digit.
fn counted(digit: &Digit) -> Arc<Axis> {
    Axis::new(&digit.name, Dim::static_(digit.extent), None)
}

/// `body` with its calls at the digits of the parameters that were cut and its loops in digits, simplified where
/// that changed one: a quotient that is one digit now reads the loop of that digit alone.
fn simplified(body: &Body, ctx: &SimplifyCtx, cuts: &Cuts) -> Result<Body> {
    let called = body.map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Some(stmt.clone());
        };
        let Some(of) = cuts.get(&(Arc::as_ptr(&call.target.0) as usize)) else {
            return Some(stmt.clone());
        };
        let mut args: Vec<Expression> = Vec::new();
        for (arg, digits) in call.args.iter().zip(of) {
            let Some(digits) = digits else {
                args.push(arg.clone());
                continue;
            };
            let by = |op, of: Expression, by: i64| Expression::binary(op, of, Expression::int(by));
            args.extend(digits.iter().rev().enumerate().map(|(place, digit)| {
                let quotient = by(Operation::FloorDivide, arg.clone(), digit.by);
                match place {
                    0 => quotient,
                    _ => by(Operation::Remainder, quotient, digit.extent),
                }
            }));
        }
        let mut call = call.clone();
        call.args = args.into();
        Some(Arc::new(Statement::Call(call)))
    });
    let nested = nested(&called, ctx);
    match nested.ptr_eq(body) {
        true => Ok(nested),
        false => simplify_in(&nested, ctx),
    }
}

/// Whether `body` stores at a place it computes: which trip stores a cell last is then part of the kernel.
fn stores_where_loaded(body: &Body) -> bool {
    let axes = body.axis_names();
    let computed = |name: &Name| body.defined().contains(name) && !axes.contains(name);
    body.iter_stmts().iter().any(|stmt| match &**stmt {
        Statement::Write(write) => {
            (write.index.iter()).any(|place| place.free_vars().iter().any(&computed))
        }
        _ => false,
    })
}

/// `l` over as many trips as a number says, from a start that is not nought, with its trips counted from nought. The start may
/// follow the loops around where the ranges in `ctx` say that it is no less than nought.
fn from_nought(l: &Loop, ctx: &SimplifyCtx) -> Option<Loop> {
    let (first, last) = l.range.as_ref()?;
    let count = Expression::binary(Operation::Subtract, last.clone(), first.clone());
    let count = QuasiAffine::with_others(&count, ctx)?;
    let count = count.expression().int_literal()?;
    let clear = l.step.is_none() && !l.body.axis_names().contains(&l.axis.name);
    if !clear || count <= 0 || first.range(ctx)?.lo < 0 {
        return None;
    }
    let trip = Expression::var(&l.axis.name);
    let at = HashMap::from([(
        l.axis.name,
        Expression::binary(Operation::Add, trip, first.clone()),
    )]);
    // To put a sum in the place of a trip names what the sum reads as the loops of a fold over it: the start is none.
    let around = first.free_vars();
    let over = |stmt: &Arc<Statement>| {
        let Statement::Accum(accum) = &**stmt else {
            return false;
        };
        accum.axes.iter().any(|axis| around.contains(axis))
    };
    if l.body.iter_stmts().iter().any(over) {
        return None;
    }
    let body = placed(&l.body, &at).map_stmts(&mut |stmt| match &**stmt {
        Statement::Accum(accum) => {
            let mut accum = accum.clone();
            accum.axes = (accum.axes.iter().copied())
                .filter(|axis| !around.contains(axis))
                .collect();
            Some(Arc::new(Statement::Accum(accum)))
        }
        _ => Some(stmt.clone()),
    });
    Some(Loop {
        axis: Axis::new(&l.axis.name, Dim::static_(count), None),
        body,
        range: None,
        ..l.clone()
    })
}

/// Whether a loop or a branch in `body` folds into one of `folds` too: a trip then starts it again or goes on with it, and
/// what it leaves is no term of `body` alone.
fn folded_within(body: &Body, folds: &[Accum]) -> bool {
    let nested = body.stmts().iter().flat_map(|stmt| stmt.nested());
    let states: Vec<Name> = nested.flat_map(|body| body.escaping_states()).collect();
    folds.iter().any(|accum| states.contains(&accum.name))
}

/// `body` with each loop its trips are divided in as the loops of its digits.
fn nested(body: &Body, ctx: &SimplifyCtx) -> Body {
    body.map_each(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            let inner = stmt.nested();
            return match inner.is_empty() {
                true => stmt.clone(),
                false => Statement::rebuild_bodies(
                    stmt,
                    inner.iter().map(|body| nested(body, ctx)).collect(),
                ),
            };
        };
        let started = from_nought(l, ctx);
        let l = started.as_ref().unwrap_or(l);
        let ctx = ranged([&l.axis], ctx);
        let inner = nested(&l.body, &ctx);
        // A fold its own loop reads runs through every trip in order, so its loop stays one.
        let folds: Vec<Accum> = (inner.stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(accum) => Some(accum.clone()),
                _ => None,
            })
            .collect();
        let whole = l.range.is_none()
            && l.step.is_none()
            && folds.len() == super::run::folds_over(l).len()
            && folds
                .iter()
                .all(|accum| *accum.axes == [l.axis.name] && accum.base.is_none())
            && !reads_a_fold_of(&inner, l.axis.name)
            && !folded_within(&inner, &folds)
            && !inner.axis_names().contains(&l.axis.name);
        let name = l.axis.name;
        let turned = (l.axis.extent.as_static()).map(|extent| {
            let last = Expression::int(extent - 1);
            Expression::binary(Operation::Subtract, last, Expression::var(&name))
        });
        let digits = (l.axis.extent.as_static().filter(|_| whole)).and_then(|extent| {
            let of = |body: &Body| cut(name, extent, &divisors(body, name, &ctx), false);
            of(&inner).map(|digits| (digits, false)).or_else(|| {
                // Read as digits from its other end alone, the loop runs from there, where its order is nothing.
                let at = HashMap::from([(name, turned.clone()?)]);
                let digits = of(&placed(&inner, &at)).filter(|_| !stores_where_loaded(&inner))?;
                Some((digits, true))
            })
        });
        let Some((digits, turn)) = digits else {
            return match inner.ptr_eq(&l.body) && started.is_none() {
                true => stmt.clone(),
                false => Arc::new(Statement::Loop(Loop {
                    body: inner,
                    ..l.clone()
                })),
            };
        };
        let sum = digits.sum().expression();
        let sum = match turned.filter(|_| turn) {
            Some(turned) => turned.substitute(&HashMap::from([(name, sum)])),
            None => sum,
        };
        let at = HashMap::from([(name, sum)]);
        // Each digit's loop folds into a name of its own, which the loop around it folds again.
        let named = |accum: &Accum, place: usize| match place + 1 == digits.len() {
            true => accum.name,
            false => Name::new(&format!("{}_d{place}", accum.name)),
        };
        let fold = |place: usize, stmts: &mut Vec<Arc<Statement>>| {
            stmts.extend(folds.iter().map(|accum| {
                let mut out = accum.clone();
                out.name = named(accum, place);
                out.axes = [digits[place].name].into_iter().collect();
                if place > 0 {
                    out.value = Expression::var(&named(accum, place - 1));
                }
                Arc::new(Statement::Accum(out))
            }));
        };
        let mut inner: Vec<Arc<Statement>> = (placed(&inner, &at).stmts().iter())
            .filter(|stmt| !matches!(&***stmt, Statement::Accum(_)))
            .cloned()
            .collect();
        // The digits stand the least significant first, so the last is the outermost loop.
        for (place, digit) in digits.iter().enumerate() {
            fold(place, &mut inner);
            inner = vec![Arc::new(Statement::Loop(Loop {
                axis: counted(digit),
                body: Body::new(inner),
                ..l.clone()
            }))];
        }
        inner.remove(0)
    })
}

#[cfg(test)]
mod tests {
    use super::{one_by_one, types_apart};
    use crate::text::parse_body;
    use crate::text::print::body_text;

    /// What [`types_apart`] makes of `text`.
    fn apart(text: &str) -> String {
        body_text(&types_apart(&parse_body(text).unwrap()).unwrap()).unwrap()
    }

    /// A name of one type stays wherever it is bound, and the body is the one given.
    #[test]
    fn names_of_one_type_stay() {
        let text = "for a in 0..4:\n  f32 v = load X[a]\n  O[a] = v\nfor b in 0..4:\n  f32 v = load Y[b]\n  P[b] = v\n";
        let body = parse_body(text).unwrap();
        assert!(types_apart(&body).unwrap().ptr_eq(&body));
    }

    /// What reads a value reads it under its new name: in a test, in the length of a loop, and behind the loop that folds it.
    /// The same name ahead of it, or of an axis, is another value.
    #[test]
    fn a_read_follows_its_value() {
        let given = "for a in 0..4:
  f32 v = load X[a]
  O[a] = v
for v in 0..4:
  P[v] = v
for b in 0..4:
  i64 v = load Y[b]
  for k in 0..v:
    f32 x = load X[k]
    f32 s <- add(s, x) over k
  if v < 2:
    Q[b] = s
  for j in v..8:
    Q[j] = s";
        let (ahead, behind) = given.split_once("for b").unwrap();
        let behind = (behind.replace("i64 v", "i64 v__value2"))
            .replace("0..v:", "0..v__value2:")
            .replace("if v ", "if v__value2 ")
            .replace("in v..", "in v__value2..");
        let ahead =
            (ahead.replace("f32 v", "f32 v__value1")).replace("O[a] = v", "O[a] = v__value1");
        assert_eq!(apart(given), format!("{ahead}for b{behind}"));
    }

    /// A fold that a loop around it updates on is one value with it.
    #[test]
    fn a_fold_updated_in_two_loops_is_one_value() {
        let text = |name: &str| {
            format!(
                "for a in 0..4:\n  f16 s = load Z[a]\n  W[a] = s\nfor r in 0..4:\n  for k in 0..8:\n    f32 x = load X[r, k]\n    f32 {name} <- add({name}, x) over k\n  f32 {name} <- add({name}, 1.0) over r\nO[0] = {name}"
            )
        };
        assert_eq!(apart(&text("s")), text("s__value1"));
    }

    /// One value said to have two types has no key.
    #[test]
    fn a_fold_of_two_types_is_refused() {
        let text = "for k in 0..4:\n  f32 x = load X[k]\n  f32 s <- add(s, x) over k\n  f32 y = load Y[k]\n  bf16 s <- add(s, y) over k\nO[0] = s\n";
        let refused = types_apart(&parse_body(text).unwrap()).unwrap_err();
        assert!(
            refused.to_string().contains("one value of two types: s"),
            "{refused}"
        );
    }

    /// The result of a subroutine is the value it was.
    #[test]
    fn a_subroutine_returns_the_value_it_returned() {
        let text = "sub f(p0 in 0..4) -> v:
  for k in 0..4:
    f32 v = load X[p0, k]
    f32 s <- add(s, v) over k
  bf16 v = exp(s)
for a in 0..4:
  w = call f[X](a)
  O[a] = w
";
        let made = apart(text);
        assert!(
            made.contains("-> v__value1:") && made.contains("bf16 v__value1 = exp(s)"),
            "{made}"
        );
        assert!(made.contains("f32 v = load X"), "{made}");
    }

    /// `count` sums over one loop, and as many over the loop around it that each read two of those, `deep` loops in each other.
    fn sums(count: usize, deep: usize) -> String {
        let pad = |level: usize| "  ".repeat(level + 1);
        let mut out = "for i in 0..64:\n".to_string();
        for level in 0..deep {
            out += &format!("{}for k{level} in 0..{}:\n", pad(level), 32 + level);
        }
        for level in (0..deep).rev() {
            for at in 0..count {
                let pad = pad(level + 1);
                let next = (at + 1) % count;
                let term = match level + 1 == deep {
                    true => format!("load x[i, k{level}, {at}]"),
                    false => format!("s{}_{at} * s{}_{next}", level + 1, level + 1),
                };
                out += &format!(
                    "{pad}v{level}_{at} = {term}\n{pad}s{level}_{at} <- add(s{level}_{at}, v{level}_{at}) over k{level}\n"
                );
            }
        }
        for at in 0..count {
            out += &format!("  o[i, {at}] = s0_{at}\n");
        }
        out
    }

    /// To read each fold by itself copies no loop that is read by no digit, so many folds in nested loops stay as many
    /// statements as they are.
    #[test]
    fn many_folds_in_nested_loops_are_not_copied() {
        let made = |count: usize, deep: usize| {
            let body = parse_body(&sums(count, deep)).unwrap();
            let made = one_by_one(&body).unwrap();
            (body.iter_stmts().len(), made.iter_stmts().len())
        };
        for (count, deep) in [(32, 2), (64, 2), (128, 2), (8, 4), (8, 8)] {
            let (given, held) = made(count, deep);
            assert!(
                held <= 2 * given,
                "{count} sums, {deep} deep: {held} of {given}"
            );
        }
    }
}
