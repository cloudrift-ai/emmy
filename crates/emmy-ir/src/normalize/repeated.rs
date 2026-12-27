//! The rule for what is a subroutine: a value is one only where it names repeated work.
//!
//! The rule reads a kernel written out, where every operation stands at the outermost loop that binds what it reads
//! and equal values are one value. Repeated work there is a value that goes into more than one of the computations
//! made of it, the kernel's own nest or a subroutine each, and a value a loop repeats that placement cannot move out
//! of that loop: it reads a coordinate bound further in, and that loop's not at all or only as a quotient or a
//! remainder that takes fewer values than the loop has trips (a key head read at half the query head). How many
//! statements read a value is not asked: what one computation holds it computes once. A reduction over two weights is
//! two readings of one computation, as a value at two places is. A copy passes its readers on to what it copies, and a
//! conversion that loses nothing is a copy; one that rounds to a narrower type computes. A load, a constant and a copy
//! compute nothing and are never a subroutine. A recurrence and its seed stay what they are, each read as a
//! computation of its own.
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads. A subroutine that is made is a computation like the kernel's own nest and is read the same
//! way: a value at two places in it is a subroutine it calls.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::calls::object;
use super::cells::cells_by_their_reads;
use super::outline::{Site, Sites, by_value, outline_matched, outline_value, stands_over};
use super::roll::roll_walks;
use super::subroutines::canonical_calls;
use super::{canonical_subroutine, folded, reached_from, with_bodies, without_accum};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::dtype::DType;
use crate::expr::Expression;
use crate::statement::{Assign, Load, Statement};
use crate::{Name, Result};

/// `body`, a kernel in its normal form, with every reduction a subroutine: each one `body` or a subroutine it reaches
/// folds itself, read once, becomes a call too. A reduction is made one as its reader takes it, with the rounding to a
/// narrower type ([`narrows`]) where that is its one reader. It is the kernel a cut reads: each of its seams is a call.
pub fn reductions_outlined(body: &Body) -> Result<Body> {
    fn outlined(body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Result<Body> {
        let (reading, types) = (Readers::of(body), said(body));
        let mut made = body.clone();
        for folded in body.defined_states() {
            let taken = match reading.reader(*folded) {
                Some((place, Some(name))) => match &*reading.stmts[place] {
                    Statement::Assign(assign) if narrows(assign, &types) => name,
                    _ => *folded,
                },
                _ => *folded,
            };
            if !roots.contains(&taken)
                && let Some((kept, _)) = outline_value(&made, taken, around, roots)?
            {
                made = kept;
            }
        }
        Ok(made)
    }
    let called = body.map_reached(&mut |target| {
        let body = outlined(&target.body, &target.axes, &[target.result])?;
        canonical_subroutine(&target.with_parts(target.axes.clone(), body, target.seed.clone())?)
    })?;
    // A subroutine that calls a recurrence was just formed again and has its cells by their reads. The kernel's own
    // calls take them so too: one recurrence is one subroutine wherever it is read.
    let called = canonical_calls(&cells_by_their_reads(&called)?)?;
    outlined(&called, &[], &[])
}

/// Whether `stmt` computes a value: it folds, selects, applies an operation, or rounds a value to a narrower type.
/// `types` are the types the values of the body say.
fn computes(stmt: &Statement, types: &HashMap<Name, DType>) -> bool {
    match stmt {
        Statement::Accum(_) | Statement::Select(_) => true,
        Statement::Assign(assign) => match assign.value.as_var() {
            Some(_) => narrows(assign, types),
            None => assign.value.as_literal().is_none(),
        },
        _ => false,
    }
}

/// Whether `assign`, which defines its value as another, rounds it: it says a type that holds less than the type the
/// other is computed at, which is `f32` where the other says none. Such a conversion is part of the value it gives:
/// a square rounded to `bf16` is the rounded square to every reader, and so is a sum rounded to `f16`. A conversion
/// that loses nothing is a copy.
fn narrows(assign: &Assign, types: &HashMap<Name, DType>) -> bool {
    let (Some(to), Some(from)) = (assign.dtype, assign.value.as_var()) else {
        return false;
    };
    let from = types.get(from).copied().unwrap_or(DType::F32);
    match (held(to), held(from)) {
        (Some(to), Some(from)) => to.0 != from.0 || to.1 < from.1,
        _ => to != from,
    }
}

/// What a type holds: whether it is a float, and in how many bits. `None` for a pair packed in one element.
fn held(dtype: DType) -> Option<(bool, u8)> {
    use DType::*;
    Some(match dtype {
        F64 => (true, 64),
        F32 => (true, 32),
        F16 | BF16 => (true, 16),
        F8E4M3 | F8E5M2 => (true, 8),
        I64 | U64 => (false, 64),
        I32 | U32 => (false, 32),
        I16 | U16 => (false, 16),
        U8 => (false, 8),
        Bool => (false, 1),
        F16x2 | F4E2M1x2 => return None,
    })
}

/// The type each value of `body` says, at any depth.
fn said(body: &Body) -> HashMap<Name, DType> {
    let mut types = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Some(dtype) = stmt.dtype() {
            types.extend(stmt.defines().into_iter().map(|name| (name, *dtype)));
        }
    }
    types
}

/// Who reads the values of one body.
struct Readers {
    /// Per value, each statement that reads it: the value a copy defines, which passes its own readers on, or the
    /// statement's place in the pre-order walk.
    by: HashMap<Name, Vec<Reader>>,
    /// The statements of the body, pre-order.
    stmts: Vec<Arc<Statement>>,
    /// The extent of each coordinate that has a static one.
    extents: HashMap<Name, i64>,
}

#[derive(Clone, Copy)]
enum Reader {
    Copy(Name),
    Statement(usize),
}

impl Readers {
    /// The readers of `body`.
    fn of(body: &Body) -> Readers {
        let defined: HashSet<Name> = body.defined().iter().copied().collect();
        let stmts = body.iter_stmts();
        let types = said(body);
        let mut by: HashMap<Name, Vec<Reader>> = HashMap::new();
        for (ordinal, stmt) in stmts.iter().enumerate() {
            let own = match &**stmt {
                Statement::Accum(accum) => Some(accum.name),
                _ => None,
            };
            let reader = match &**stmt {
                Statement::Assign(assign)
                    if assign.value.as_var().is_some() && !narrows(assign, &types) =>
                {
                    Reader::Copy(assign.name)
                }
                _ => Reader::Statement(ordinal),
            };
            let read: HashSet<Name> = stmt
                .deps()
                .into_iter()
                .filter(|name| defined.contains(name) && Some(*name) != own)
                .collect();
            for name in read {
                by.entry(name).or_default().push(reader);
            }
        }
        let extents: HashMap<Name, i64> = stmts
            .iter()
            .flat_map(|stmt| stmt.bound_axes())
            .filter_map(|axis| Some((axis.name, axis.extent.as_static()?)))
            .collect();
        Readers { by, stmts, extents }
    }

    /// The statements that read `name`, through the copies of it.
    fn of_value(&self, name: Name, out: &mut Vec<usize>) {
        for reader in self.by.get(&name).into_iter().flatten() {
            match reader {
                Reader::Copy(copy) => self.of_value(*copy, out),
                Reader::Statement(ordinal) => out.push(*ordinal),
            }
        }
    }

    /// The one statement that reads `name`, where one does: its place and the value it defines.
    fn reader(&self, name: Name) -> Option<(usize, Option<Name>)> {
        let mut read_from = Vec::new();
        self.of_value(name, &mut read_from);
        match read_from[..] {
            [place] => Some((place, self.stmts[place].defines().first().copied())),
            _ => None,
        }
    }
}

// --- a chain among the statements --------------------------------------------------------------------------

/// What a read of the value `name` is a load of, while each value of its kind is read cut at the others
/// ([`chain_among_the_statements`]).
fn back(name: Name) -> Name {
    Name::new(&format!("{BACK}{name}"))
}

/// What the buffers of [`back`] are called.
const BACK: &str = "_back_";

/// `scope` with every read of a value of `members` a read of a load of that value's own buffer, at the coordinates
/// around the value: each of them is then a value cut at the others of its kind. `seen` are the members bound
/// outside the scope.
fn cut_at_its_kind(
    scope: &Body,
    members: &HashSet<Name>,
    types: &HashMap<Name, DType>,
    around: &mut Vec<Name>,
    seen: &HashSet<Name>,
) -> Body {
    let mut seen = seen.clone();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(scope.len());
    for stmt in scope.stmts() {
        // The members the statement gives its scope: what it defines, or the reductions a loop folds.
        let gives: Vec<Name> = match &**stmt {
            Statement::Loop(l) if l.seed => {
                let folds = l.body.defined_states().iter().copied();
                folds.filter(|name| folded(l, *name).is_some()).collect()
            }
            _ if stmt.nested().is_empty() => stmt.defines(),
            _ => Vec::new(),
        };
        let gives: Vec<Name> = (gives.into_iter())
            .filter(|name| members.contains(name))
            .collect();
        let nested = stmt.nested();
        out.push(match nested.is_empty() {
            true => Statement::rename_with(stmt, &|name| {
                (seen.contains(&name) && !gives.contains(&name)).then(|| loaded(name))
            }),
            false => {
                let bound = stmt.binds_axes();
                around.extend(bound.iter().copied());
                let bodies = nested.iter();
                let bodies =
                    bodies.map(|inner| cut_at_its_kind(inner, members, types, around, &seen));
                let bodies = bodies.collect();
                around.truncate(around.len() - bound.len());
                with_bodies(stmt, bodies)
            }
        });
        for name in gives {
            let cell: Vec<Expression> = match around.is_empty() {
                true => vec![Expression::int(0)],
                false => around
                    .iter()
                    .map(|axis| Expression::var(axis.as_ref()))
                    .collect(),
            };
            let dtype = types.get(&name).copied();
            out.push(Load::of(loaded(name), back(name), cell.into(), dtype));
            seen.insert(name);
        }
    }
    scope.rebuilt(out)
}

/// The name a value of a kind is read by where it is a load of its own buffer ([`cut_at_its_kind`]).
fn loaded(name: Name) -> Name {
    Name::new(&format!("{name}__back"))
}

/// `body`, a kernel written out, with one chain among its statements rolled into a recurrence; `None` where it holds
/// none. The states of such a chain are values no subroutine names, each computed from the one before it.
///
/// They are found by the rule's own reading. Each value of a kind is read cut at the others of its kind, a read of
/// one a load of a buffer of its own, and the values that are then one computation, whatever buffers each reads, are
/// one group ([`by_value`]): the values a step gives at one place of it. A step may hold several values of the kind,
/// so the values of one group are read again cut at one another alone. A chain is a run of them, each reading the
/// one before it. Its values are made subroutines from the first, so each calls the one before it, and the roll
/// takes them as it takes any chain of subroutines: it proves the steps one step, and refuses what is no walk.
pub(crate) fn chain_among_the_statements(body: &Body) -> Result<Option<Body>> {
    let (reading, types) = (Readers::of(body), said(body));
    let (computing, _, keyed) = kinds(body, &[], &reading, &types);
    // The states of the walks the body holds already, each a call of a recurrence: a value is cut at them as it is at
    // the others of its kind, so a step from one is the step it is from any state.
    let states: HashSet<Name> = (reading.stmts.iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Call(call) if call.target.is_recurrence() => Some(call.name),
            _ => None,
        })
        .collect();
    /// Which values of a set each value reads.
    type Reads = HashMap<Name, Vec<Name>>;
    // Each of `names` as a site of `body` cut at the values `among`, and which of those it reads.
    let read = |names: &[Name], among: &[Name]| -> Result<(Vec<Site>, Reads)> {
        let members: HashSet<Name> = among.iter().chain(&states).copied().collect();
        let cut = cut_at_its_kind(body, &members, &types, &mut Vec::new(), &HashSet::new());
        let sites_of = Sites::of(&cut, &[]);
        let mut sites = Vec::with_capacity(names.len());
        for name in names {
            sites.extend(sites_of.at(*name)?);
        }
        let reads = sites.iter().map(|site| {
            let loads = site.loads();
            let held = among.iter().copied();
            let held = held.filter(|other| loads.contains(&back(*other)));
            (site.name(), held.collect())
        });
        let reads = reads.collect();
        Ok((sites, reads))
    };
    // What the statement of each value reads, and what it is but for the names: its kind of statement and its
    // operation.
    let mut read_by = HashMap::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let operation = match &**stmt {
            Statement::Assign(assign) => assign.value.operation().map(|(op, _)| op),
            _ => None,
        };
        let shape = (std::mem::discriminant(&**stmt), operation);
        for name in stmt.defines() {
            read_by.insert(name, (stmt.deps(), shape));
        }
    }
    for names in keyed.iter().filter(|names| names.len() > 1) {
        // A chain takes one step again: two values of the kind that are one statement but for their names, one
        // reading the other through the values between them. A kind that holds no such two is not read again.
        let reached = |from: Name| {
            reached_from(from, |at| {
                (read_by.get(&at).into_iter()).flat_map(|held| held.0.iter().copied())
            })
        };
        let shape = |name: &Name| read_by.get(name).map(|held| held.1);
        let again = names.iter().any(|name| {
            let reached = reached(*name);
            let alike = |other: &&Name| *other != name && shape(other) == shape(name);
            names
                .iter()
                .filter(alike)
                .any(|other| reached.contains(other))
        });
        if !again {
            continue;
        }
        let (sites, reads) = read(names, names)?;
        if reads.values().all(Vec::is_empty) {
            continue;
        }
        // The values of the kind a value reaches through the ones it reads.
        let reaches =
            |name: Name| reached_from(name, |at| reads.get(&at).into_iter().flatten().copied());
        let read_by_none = |name: &Name| !reads.values().any(|held| held.contains(name));
        let mut groups: Vec<Vec<Name>> = (by_value(sites, true)?.iter())
            .map(|group| group.iter().flatten().map(Site::name).collect())
            .collect();
        // The group of the value the chain ends in first: no other of the kind reads it.
        groups.sort_by_key(|group: &Vec<Name>| !group.iter().any(read_by_none));
        for group in groups.iter().filter(|group| group.len() > 1) {
            if !group
                .iter()
                .any(|name| group.iter().any(|other| reaches(*name).contains(other)))
            {
                continue;
            }
            let (_, between) = read(group, group)?;
            let before = |name: &Name| match between.get(name).map(|held| &held[..]) {
                Some([one]) => Some(*one),
                _ => None,
            };
            let after = |name: &Name| {
                let mut next = group.iter().filter(|other| before(other) == Some(*name));
                next.next().filter(|_| next.next().is_none()).copied()
            };
            let firsts = group
                .iter()
                .filter(|name| between.get(*name).is_some_and(Vec::is_empty));
            for first in firsts {
                let mut chain: Vec<Name> = vec![*first];
                while let Some(next) = after(&chain[chain.len() - 1]) {
                    chain.push(next);
                }
                if chain.len() < 2 {
                    continue;
                }
                // The first state of the chain may be a step too, from a value it reads: each value it reads is
                // offered as the state before it, and the roll says which it is a step from. Of the readings the
                // roll takes, the one of more steps stands.
                let read = read_by.get(first).map(|held| held.0.clone());
                let heads = read.unwrap_or_default().into_iter();
                // A state of another walk is such a value: a call of that recurrence at one step.
                let heads = heads.filter(|name| {
                    (computing.contains(name) || states.contains(name)) && !chain.contains(name)
                });
                let mut best: Option<(i64, Body)> = None;
                for head in heads.map(Some).chain([None]) {
                    let mut made = body.clone();
                    for name in head.iter().chain(&chain) {
                        match outline_value(&made, *name, &[], &[])? {
                            Some((kept, _)) => made = kept,
                            None => break,
                        }
                    }
                    let rolled = roll_walks(&made)?;
                    let steps = steps_walked(&rolled)?;
                    if !rolled.ptr_eq(&made) && best.as_ref().is_none_or(|held| steps > held.0) {
                        best = Some((steps, rolled));
                    }
                }
                if let Some((_, rolled)) = best {
                    return Ok(Some(rolled));
                }
            }
        }
    }
    Ok(None)
}

/// How many steps the recurrences `body` reaches take between them.
fn steps_walked(body: &Body) -> Result<i64> {
    let mut steps = 0;
    body.map_reached(&mut |target| {
        if target.is_recurrence() {
            steps += target.axes[0].extent.as_static().unwrap_or(0);
        }
        Ok::<_, crate::Error>(target)
    })?;
    Ok(steps)
}

/// The values of `body` that compute, but for `roots`, in the order they stand; the loops that fold what each reads;
/// and the values by their kind: a call is of the value's type, over loops of the same extents.
#[allow(clippy::type_complexity)]
fn kinds(
    body: &Body,
    roots: &[Name],
    reading: &Readers,
    types: &HashMap<Name, DType>,
) -> (Vec<Name>, HashMap<Name, BTreeSet<Name>>, Vec<Vec<Name>>) {
    // Every value that computes.
    let mut values: Vec<Name> = Vec::new();
    let mut consider = |name: Name, stmt: &Statement| {
        if computes(stmt, types) && !roots.contains(&name) {
            values.push(name);
        }
    };
    fn walk(scope: &Body, consider: &mut dyn FnMut(Name, &Statement)) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Loop(l) => {
                    walk(&l.body, consider);
                    // A reduction is read after the loop that folds it. A loop that does not seed its accumulators
                    // folds onto what they held before: no value to name. Nor is an accumulator another statement
                    // reads while it runs.
                    for name in l.body.defined_states().iter().filter(|_| l.seed) {
                        if let Some(accum) = folded(l, *name)
                            && without_accum(stmt, *name).is_some()
                        {
                            consider(*name, &Statement::Accum(accum.clone()));
                        }
                    }
                }
                Statement::Accum(_) => {}
                _ if stmt.nested().is_empty() => {
                    for name in stmt.defines() {
                        consider(name, stmt);
                    }
                }
                // A value under a condition is no subroutine.
                _ => {}
            }
        }
    }
    walk(body, &mut consider);
    // The loops that fold what each value reads.
    let mut loops_of: HashMap<Name, BTreeSet<Name>> = HashMap::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let mut held: BTreeSet<Name> = BTreeSet::new();
        if let Statement::Accum(accum) = &**stmt {
            held.extend(accum.axes.iter().copied());
        }
        for loops in stmt.deps().iter().filter_map(|name| loops_of.get(name)) {
            held.extend(loops.iter().copied());
        }
        for name in stmt.defines() {
            loops_of.insert(name, held.clone());
        }
    }
    // The key: a call is of the value's type, over loops of the same extents.
    let key = |name: &Name| {
        let mut loops: Vec<Option<i64>> = (loops_of[name].iter())
            .map(|axis| reading.extents.get(axis).copied())
            .collect();
        loops.sort();
        (types.get(name).copied(), loops)
    };
    let mut keyed: Vec<Vec<Name>> = Vec::new();
    let mut at: HashMap<_, usize> = HashMap::new();
    for name in &values {
        let place = *at.entry(key(name)).or_insert(keyed.len());
        match keyed.get_mut(place) {
            Some(held) => held.push(*name),
            None => keyed.push(vec![*name]),
        }
    }
    (values, loops_of, keyed)
}

/// The values of `body` that are one computation at two or more places, each group the values that are one
/// subroutine, in the order their first values stand: every one of a group but one is a call of that one
/// ([`by_value`]), the buffers of each its own.
fn heads(
    body: &Body,
    around: &[Arc<Axis>],
    roots: &[Name],
    step: bool,
    boxes: bool,
) -> Result<Vec<Vec<Vec<Site>>>> {
    let (reading, types) = (Readers::of(body), said(body));
    let (values, loops_of, keyed) = kinds(body, roots, &reading, &types);
    let sites_of = match (around.is_empty(), step) {
        (true, _) => Sites::of(body, around),
        (false, true) => Sites::of_step(body, around),
        (false, false) => Sites::of_subroutine(body, around),
    };
    // What a store of the kernel writes is a subroutine over the box of its cells, at one place too, where `boxes`
    // asks for those.
    let stored: HashSet<Name> = (reading.stmts.iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Write(write) if boxes => Some(write.values.iter().copied()),
            _ => None,
        })
        .flatten()
        .collect();
    let mut kinds: Vec<Vec<Site>> = Vec::new();
    for names in keyed {
        let mut sites = Vec::with_capacity(names.len());
        for name in names {
            // Repeated work is work: a value that only loads, or picks among loads, is none but where a store
            // writes it.
            let site = sites_of.at(name)?;
            sites.extend(site.filter(|site| site.works() || stored.contains(&site.name())));
        }
        kinds.push(sites);
    }
    let mut groups: Vec<Vec<Vec<Site>>> = Vec::new();
    for sites in kinds {
        // The one reading: which of them is which at another place, whatever buffers each reads.
        let folds = sites
            .first()
            .is_some_and(|site| !loops_of[&site.name()].is_empty());
        if sites.is_empty() {
            continue;
        }
        let held = by_value(sites, true)?;
        groups.extend(
            held.into_iter()
                .filter_map(|group| repeated_among(group, folds, &stored)),
        );
    }
    let places: HashMap<Name, usize> = values.iter().copied().zip(0..).collect();
    // The value that reads the others first: what it takes with it is one computation then.
    groups.sort_by_key(|group: &Vec<Vec<Site>>| {
        let names = group.iter().flatten().map(Site::name);
        std::cmp::Reverse(names.map(|name| places[&name]).max())
    });
    Ok(groups)
}

/// The values of `groups` to make ahead of the others, where there are any: the values of one subroutine that go
/// into more than one computation, as the group and the place in it. The groups are made the value that reads the
/// others first, and a value goes into the subroutine of the value that reads it. Where two read it that are
/// subroutines of their own, or one and the body, it would be written out in both: one computation at two places.
/// Made first, each of them calls it. Of several they are the ones that read none of the others. Values of
/// `refused` are none.
fn read_beside(
    body: &Body,
    groups: &[Vec<Vec<Site>>],
    roots: &[Name],
    refused: &HashSet<Name>,
) -> Option<(usize, usize)> {
    let reading = Readers::of(body);
    // A set that was refused is no subroutine, to itself or to what reads it.
    let made = |(group, set): &(usize, usize)| {
        !(groups[*group][*set].iter()).any(|site| refused.contains(&site.name()))
    };
    let sets =
        |(group, sets): (usize, &Vec<Vec<Site>>)| (0..sets.len()).map(move |set| (group, set));
    let places = groups.iter().enumerate().flat_map(sets).filter(made);
    let places: Vec<(usize, usize)> = places.collect();
    let names: Vec<Vec<Name>> = (places.iter())
        .map(|(group, set)| groups[*group][*set].iter().map(Site::name).collect())
        .collect();
    let subroutine_of: HashMap<Name, usize> = (names.iter().enumerate())
        .flat_map(|(at, held)| held.iter().map(move |name| (*name, at)))
        .collect();
    // The subroutines whose values read the value `name` with no value of another between, and `None` for the body
    // itself: a store of it, or the value it is the subroutine of.
    let readers = |name: Name| -> BTreeSet<Option<usize>> {
        let (own, mut found) = (subroutine_of[&name], BTreeSet::new());
        let (mut seen, mut open) = (HashSet::from([name]), vec![name]);
        while let Some(next) = open.pop() {
            let mut read_by = Vec::new();
            reading.of_value(next, &mut read_by);
            for stmt in read_by.iter().map(|at| &reading.stmts[*at]) {
                // A condition reads the value for all it holds: what its branches define, and the body where one
                // of them stores. A loop reads nothing its statements do not.
                let held = match &**stmt {
                    Statement::Cond(_) => stmt.nested(),
                    _ => Vec::new(),
                };
                let stores = matches!(**stmt, Statement::Write(_))
                    || held.iter().any(|branch| !branch.writes().is_empty());
                if stores {
                    found.insert(None);
                }
                let under: Vec<Name> = (held.iter())
                    .flat_map(|branch| branch.defined().iter().copied())
                    .collect();
                let own_values = stmt
                    .defines()
                    .into_iter()
                    .filter(|_| stmt.nested().is_empty());
                for value in own_values.chain(under) {
                    match subroutine_of.get(&value) {
                        _ if roots.contains(&value) => drop(found.insert(None)),
                        Some(other) if *other != own => drop(found.insert(Some(*other))),
                        _ if seen.insert(value) => open.push(value),
                        _ => {}
                    }
                }
            }
        }
        found
    };
    // The computations a subroutine goes into: each a subroutine of its own, or the body. One that goes into one
    // alone is a part of it, and what reads the part reads the whole. A value reads only what stands ahead of it,
    // so no set is asked of itself.
    fn goes_into(
        at: usize,
        names: &[Vec<Name>],
        readers: &dyn Fn(Name) -> BTreeSet<Option<usize>>,
        known: &mut HashMap<usize, BTreeSet<Option<usize>>>,
    ) -> BTreeSet<Option<usize>> {
        if let Some(found) = known.get(&at) {
            return found.clone();
        }
        // Held while it is asked, so a ring of readers ends: it is then a subroutine of its own to the one that asks.
        known.insert(at, BTreeSet::from([Some(at), None]));
        let mut found = BTreeSet::new();
        for reader in names[at].iter().flat_map(|name| readers(*name)) {
            let whole = reader.map(|reader| {
                let into = goes_into(reader, names, readers, known);
                match (into.len(), into.first()) {
                    (1, Some(Some(whole))) => *whole,
                    _ => reader,
                }
            });
            found.insert(whole);
        }
        known.insert(at, found.clone());
        found
    }
    let mut known = HashMap::new();
    let into: Vec<BTreeSet<Option<usize>>> = (0..places.len())
        .map(|at| goes_into(at, &names, &readers, &mut known))
        .collect();
    let found: Vec<usize> = (0..places.len()).filter(|at| into[*at].len() > 1).collect();
    // The one that reads none of the others: none of them goes into it, itself or as a part of what does.
    let reads_none = |at: &&usize| {
        let mut others = found.iter().filter(|other| other != at);
        !others.any(|other| into[*other].contains(&Some(**at)))
    };
    let first = found.iter().find(reads_none)?;
    Some(places[*first])
}

/// Whether the value is a subroutine at its one place: a loop repeats it or a store writes it, and it reads a
/// buffer. A value of the coordinates alone computes nothing a box holds, and written over parameters it may be a
/// copy of one.
fn boxed(site: &Site, stored: &HashSet<Name>) -> bool {
    (site.repeats() || stored.contains(&site.name())) && !site.loads().is_empty()
}

/// The values of `group`, which are one way and stand by the buffers they read, that are repeated work: values that
/// are one computation at two places or more, or one value a loop repeats. Values over other buffers are calls of one
/// subroutine where theirs stands over one box ([`stands_over`]), and those alone go together. They are places of one
/// computation only where the value `folds`: an operation on two other buffers is another operation, and a reduction
/// over two weights is one reduction bound to each. Where one of them is repeated work of its own, the others are
/// calls of its subroutine, each bound to its buffers.
fn repeated_among(
    group: Vec<Vec<Site>>,
    folds: bool,
    stored: &HashSet<Name>,
) -> Option<Vec<Vec<Site>>> {
    let own = |set: &Vec<Site>| {
        let one = |site: &Site| boxed(site, stored);
        set.len() > 1 || set.iter().any(one)
    };
    if group.len() == 1 {
        return group.iter().all(own).then_some(group);
    }
    let over: Vec<_> = (group.iter())
        .map(|set| stands_over(&set.iter().collect::<Vec<_>>()).ok())
        .collect::<Option<_>>()?;
    let kept = |at: usize| {
        let alike = || (0..group.len()).filter(|other| over[*other] == over[at]);
        alike().any(|other| own(&group[other]))
            || folds && alike().map(|other| group[other].len()).sum::<usize>() > 1
    };
    let kept: Vec<bool> = (0..group.len()).map(kept).collect();
    let group: Vec<Vec<Site>> = (group.into_iter().zip(kept))
        .filter_map(|(set, kept)| kept.then_some(set))
        .collect();
    (!group.is_empty()).then_some(group)
}

/// `body`, a kernel written out, with every value that is repeated work a call of a subroutine; `body` itself where
/// it holds none.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    fn within(
        body: &Body,
        around: &[Arc<Axis>],
        roots: &[Name],
        step: bool,
        boxes: bool,
    ) -> Result<Body> {
        let mut out = body.clone();
        let mut refused: HashSet<Name> = HashSet::new();
        loop {
            // The groups are read of the body as it stands, the value that reads the others first: what it takes
            // with it is one computation then, and a group that lost a value so is read again.
            let mut made = false;
            let stored: HashSet<Name> = (out.iter_stmts().iter())
                .filter_map(|stmt| match &**stmt {
                    Statement::Write(write) if boxes => Some(write.values.to_vec()),
                    _ => None,
                })
                .flatten()
                .collect();
            let groups = heads(&out, around, roots, step, boxes)?;
            // A value that is read beside the value that would take it is made ahead of every other, and the body
            // is read again with it a call.
            let ahead = read_beside(&out, &groups, roots, &refused);
            let groups = match ahead {
                Some((group, set)) => vec![vec![groups[group][set].clone()]],
                None => groups,
            };
            for group in groups {
                let defined = out.defined();
                if (group.iter().flatten()).all(|site| defined.contains(&site.name()))
                    && let Some((kept, _)) =
                        outline_matched(&out, &group, roots, &|site| boxed(site, &stored))?
                {
                    (out, made) = (kept, true);
                } else if ahead.is_some() {
                    // It is no subroutine after all: the others are made without it.
                    refused.extend(group.iter().flatten().map(Site::name));
                    made = true;
                }
            }
            if !made {
                return Ok(out);
            }
        }
    }
    // Each subroutine the kernel reaches is a computation of its own and is read the same way: a value that stands
    // at two places in it, or that a loop of it repeats, is a subroutine it calls. The cells of a recurrence's step
    // are loops around it, so a value of the step that they repeat is one too; the parameters of another subroutine
    // are places its calls name, and repeat nothing. The ones a reading makes are read too; `read` holds each
    // subroutine that was, by the object it is, with what it became.
    type Read = HashMap<usize, (Arc<Subroutine>, Arc<Subroutine>)>;
    fn reached(body: &Body, read: &mut Read) -> Result<Body> {
        body.map_reached(&mut |target| {
            let key = object(&target);
            if let Some((_, found)) = read.get(&key) {
                return Ok(found.clone());
            }
            let step = target.is_recurrence();
            let ruled = within(&target.body, &target.axes, &[target.result], step, true)?;
            let ruled = reached(&ruled, read)?;
            let found = match ruled.ptr_eq(&target.body) {
                true => target.clone(),
                false => {
                    let made =
                        target.with_parts(target.axes.clone(), ruled, target.seed.clone())?;
                    canonical_subroutine(&made)?
                }
            };
            read.insert(object(&found), (found.clone(), found.clone()));
            read.insert(key, (target, found.clone()));
            Ok(found)
        })
    }
    // The kernel's own repeated work is named first, read under the loops of the kernel as they stand. What a store
    // writes is made a subroutine behind it: it holds calls of that work, and is no reading of its own.
    let named = within(body, &[], &[], false, false)?;
    reached(&within(&named, &[], &[], false, true)?, &mut HashMap::new())
}

#[cfg(test)]
mod tests {
    use super::{Statement, reductions_outlined};
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    #[test]
    fn the_cut_reads_every_reduction_as_its_reader_takes_it() {
        // One sum is read once, so the kernel holds it written out; the other is rounded by its one reader. The cut
        // reads both as calls, the rounding the second one's last statement, and a scope that folds nothing as it is.
        let body = body(
            "for i in 0..4:
  for k in 0..8:
    x = load a[i, k]
    s <- add(s, x) over k
  o[i] = s
  for k in 0..6:
    y = load b[i, k]
    t <- add(t, y) over k
  bf16 r = t
  q[i] = r",
        );
        let outlined = reductions_outlined(&normalize_body(&body).unwrap()).unwrap();
        let mut results = Vec::new();
        outlined
            .map_reached(&mut |target| {
                let last = target.body.definitions()[&target.result].clone();
                results.push(matches!(*last, Statement::Assign(_)));
                Ok::<_, crate::Error>(target)
            })
            .unwrap();
        results.sort();
        assert_eq!(results, [false, true]);
        assert!(outlined.accums().is_empty());
        assert!(reductions_outlined(&outlined).unwrap().ptr_eq(&outlined));
    }
}
