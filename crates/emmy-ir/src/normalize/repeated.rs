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
//! computation of its own; a value two computations hold, each at a place of its own, goes into two, and is one
//! subroutine both call ([`values_of_two_called`]).
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads. A subroutine that is made is a computation like the kernel's own nest and is read the same
//! way: a value at two places in it is a subroutine it calls.

use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::calls::{object, read_through};
use super::cells::cells_by_their_reads;
use super::outline::{
    Alone, Site, Sites, by_value, called, one_subroutine, outline_matched, outline_value,
    stands_over,
};
use super::roll::roll_walks;
use super::subroutines::canonical_calls;
use super::{canonical_subroutine, folded, reached_from, with_bodies, without_accum};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::dtype::DType;
use crate::expr::{Expression, Num, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::numbering::Told;
use crate::solver::Placed;
use crate::statement::{Assign, Call, Load, Recur, Statement};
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
    asked: &mut Asked,
) -> Result<Vec<Vec<Vec<Site>>>> {
    let (reading, types) = (Readers::of(body), said(body));
    let (values, loops_of, keyed) = kinds(body, roots, &reading, &types);
    let sites_of = match (around.is_empty(), step) {
        (true, _) => Sites::of(body, around),
        (false, true) => Sites::of_step(body, around),
        (false, false) => Sites::of_subroutine(body, around),
    };
    let mut kinds: Vec<Vec<Site>> = Vec::new();
    for names in keyed {
        let mut sites = Vec::with_capacity(names.len());
        for name in names {
            sites.extend(sites_of.at(name)?);
        }
        at_their_integers(body, around, &mut sites, asked)?;
        kinds.push(sites);
    }
    // A value a loop repeats names the repeated work where a reader of it is another at every trip of that loop.
    // Where every reader is a value that is none, the readers are repeated with it and the work is theirs. A reader
    // that is no such value, a store or one that is no subroutine, takes no work: the value names it.
    let moving: HashMap<Name, &Site> = (kinds.iter().flatten())
        .map(|site| (site.name(), site))
        .collect();
    let still = |site: &Site, loops: &[Name]| !loops.iter().any(|by| site.moves_with(*by));
    let repeated_with = |reader: usize, loops: &[Name]| {
        let Some(name) = reading.stmts[reader].defines().first().copied() else {
            return false;
        };
        if let Some(site) = moving.get(&name) {
            return still(site, loops);
        }
        // A reader that is part of another value, as a total its loop reads while it runs is of the total that
        // reads it, reads for that value: the nearest ones that compute it on their way.
        let around = || moving.values().filter(|site| site.holds(name));
        let mut nearest = around()
            .filter(|site| !around().any(|other| site.holds(other.name())))
            .peekable();
        nearest.peek().is_some() && nearest.all(|site| still(site, loops))
    };
    let theirs = |site: &&Site| {
        let mut readers = Vec::new();
        reading.of_value(site.name(), &mut readers);
        let loops = site.repeated_by();
        site.repeats() && !readers.is_empty() && readers.iter().all(|at| repeated_with(*at, loops))
    };
    let theirs: HashSet<Name> = (kinds.iter().flatten())
        .filter(theirs)
        .map(Site::name)
        .collect();
    let mut groups: Vec<Vec<Vec<Site>>> = Vec::new();
    for mut sites in kinds {
        for site in sites
            .iter_mut()
            .filter(|site| theirs.contains(&site.name()))
        {
            site.goes_with_its_readers();
        }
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
                .filter_map(|group| repeated_among(group, folds)),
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

/// What was asked of two values and a coordinate, by their names: the integer of the coordinate at which the second
/// is the first, or that there is none ([`at_their_integers`]).
pub(super) type Asked = HashMap<(Name, Name, Name), Option<i64>>;

/// `sites`, the values of one kind of `body`, with each that is another of them put at one integer of a coordinate
/// read as that other there ([`Site::put_at`]): the two are then one computation at two places. The normal form
/// has simplified a value at an integer, so no reading of the two as they stand tells them one. A value that reads
/// every coordinate another reads but one, and loads no buffer the other does not, is asked for at each integer that
/// coordinate takes: the other put there is it where the normal form tells the two alike ([`Alone::told`]).
pub(super) fn at_their_integers(
    body: &Body,
    around: &[Arc<Axis>],
    sites: &mut [Site],
    asked: &mut Asked,
) -> Result<()> {
    if sites.len() < 2 {
        return Ok(());
    }
    let reads: Vec<BTreeSet<Name>> = sites.iter().map(Site::reads).collect();
    let loads: Vec<BTreeSet<Name>> = (sites.iter())
        .map(|site| site.loads().into_iter().collect())
        .collect();
    let mut alone: HashMap<usize, Option<Alone>> = HashMap::new();
    // What each value tells, alone or with one coordinate at an integer.
    type At = (usize, Option<(Name, i64)>);
    let mut told: HashMap<At, Option<Told>> = HashMap::new();
    for other in 0..sites.len() {
        for general in 0..sites.len() {
            let more: Vec<Name> = reads[general].difference(&reads[other]).copied().collect();
            // A value that loads nothing is told from another as the two stand, and is asked at no integer.
            let ([coordinate], true, true) = (
                &more[..],
                reads[general].len() == reads[other].len() + 1,
                !loads[other].is_empty() && loads[other].is_subset(&loads[general]),
            ) else {
                continue;
            };
            // A value at an integer is simplified there and takes no more statements; and neither is computed on
            // the way to the other.
            let (one, at_any) = (&sites[other], &sites[general]);
            if one.size() > at_any.size() || at_any.holds(one.name()) || one.holds(at_any.name()) {
                continue;
            }
            let Some((first, last)) = sites[general].range_of(coordinate) else {
                continue;
            };
            let key = (sites[other].name(), sites[general].name(), *coordinate);
            let found = match asked.get(&key) {
                Some(found) => *found,
                None => {
                    for at in [other, general] {
                        if let Entry::Vacant(slot) = alone.entry(at) {
                            slot.insert(Alone::of(body, sites[at].name(), around)?);
                        }
                    }
                    // The integers the loads of the two allow are asked alone, and none where they allow none: at
                    // every coordinate the two read at its first value, at its last, and with one alone at its last.
                    let range = |name: &Name| Some((*name, sites[general].range_of(name)?));
                    let ranges: Vec<(Name, (i64, i64))> =
                        reads[other].iter().filter_map(range).collect();
                    let point = |lasts: &dyn Fn(usize) -> bool| {
                        let ranges = ranges.iter().enumerate();
                        let at = ranges.map(|(place, (name, (first, last)))| {
                            (*name, Num::Int(if lasts(place) { *last } else { *first }))
                        });
                        at.collect()
                    };
                    let mut points: Vec<HashMap<Name, Num>> = vec![point(&|_| false)];
                    points.push(point(&|_| true));
                    points.extend((0..ranges.len()).map(|one| point(&|place| place == one)));
                    let allowed = match (&alone[&general], &alone[&other]) {
                        (Some(any), Some(one)) => {
                            any.where_loads_allow(one, *coordinate, (first, last), &points)
                        }
                        _ => None,
                    };
                    let mut tell = |at: usize, held: Option<(Name, i64)>| -> Result<Option<Told>> {
                        if let Some(found) = told.get(&(at, held)) {
                            return Ok(found.clone());
                        }
                        let found = alone[&at].as_ref().and_then(|value| value.told(held).ok());
                        told.insert((at, held), found.clone());
                        Ok(found)
                    };
                    let mut found = None;
                    if !allowed.as_ref().is_some_and(Vec::is_empty) {
                        let Some(theirs) = tell(other, None)? else {
                            break;
                        };
                        // The value is told at the digits of the coordinate it reads, the others at zero: two
                        // integers those digits do not tell apart are one telling.
                        let read = alone[&general].as_ref();
                        let read = read.map(|value| value.digits_read(*coordinate, last));
                        let as_read = |at: i64| -> i64 {
                            let digits = read.iter().flatten();
                            digits.map(|(by, extent)| at / by % extent * by).sum()
                        };
                        let mut there = |at: i64| tell(general, Some((*coordinate, as_read(at))));
                        found = match allowed {
                            // The integers the loads allow, one for each telling, are read in stretches as those
                            // of a range are.
                            Some(mut integers) => {
                                let mut told = HashSet::new();
                                integers.retain(|at| told.insert(as_read(*at)));
                                let (last, mut there) =
                                    (integers.len() as i64 - 1, |place: i64| {
                                        there(integers[place as usize])
                                    });
                                let place = told_at(0, last, &theirs, &mut there)?;
                                place.map(|place| integers[place as usize])
                            }
                            None => told_at(first, last, &theirs, &mut there)?,
                        };
                    }
                    asked.insert(key, found);
                    found
                }
            };
            if let Some(at) = found {
                sites[other] = sites[general].put_at(&sites[other], *coordinate, at);
                break;
            }
        }
    }
    Ok(())
}

/// The integer of `first..=last` at which `tell` gives `theirs`, or `None`.
///
/// The tellings are read in stretches. Three integers in a row that give one skeleton are places of one computation,
/// each a row of its integers, and the solver says what every integer is at any place ([`Placed`]). The telling at an
/// integer is then what the solver says, for as far as that holds, which is found by halving; and `theirs` is in the
/// stretch where it is that telling at the place the solver gives, which is then asked for. So a value over a long
/// loop is asked for at a few integers of each stretch and not at each one. An integer inside a stretch whose telling
/// is another than the stretch says is not met.
fn told_at(
    first: i64,
    last: i64,
    theirs: &Told,
    tell: &mut dyn FnMut(i64) -> Result<Option<Told>>,
) -> Result<Option<i64>> {
    let mut at = first;
    while at <= last {
        let Some(here) = tell(at)? else {
            at += 1;
            continue;
        };
        if here == *theirs {
            return Ok(Some(at));
        }
        let mut walk = None;
        if at + 2 <= last
            && let (Some(next), Some(third)) = (tell(at + 1)?, tell(at + 2)?)
            && next.skeleton == here.skeleton
            && third.skeleton == here.skeleton
        {
            let integers = |told: &Told| -> Vec<Expression> {
                told.integers.iter().copied().map(Expression::int).collect()
            };
            let rows = [integers(&here), integers(&next), integers(&third)];
            let rows: Vec<(&[Expression], i64)> =
                rows.iter().map(|row| &row[..]).zip(at..).collect();
            walk = Placed::of(&rows, &SimplifyCtx::empty());
        }
        let Some(walk) = walk else {
            at += 1;
            continue;
        };
        let stands = |to: i64| {
            let integers = walk.integers_at(to)?;
            let skeleton = here.skeleton.clone();
            Some(Told { skeleton, integers })
        };
        let mut holds = |to: i64| -> Result<bool> {
            let Some(told) = stands(to) else {
                return Ok(false);
            };
            Ok(tell(to)? == Some(told))
        };
        let mut end = at + 2;
        if holds(last)? {
            end = last;
        } else {
            let mut past = last;
            while past - end > 1 {
                let middle = end + (past - end) / 2;
                match holds(middle)? {
                    true => end = middle,
                    false => past = middle,
                }
            }
        }
        if theirs.skeleton == here.skeleton
            && let Some(to) = walk.place_of(&theirs.integers)
            && (at + 1..=end).contains(&to)
            && tell(to)?.as_ref() == Some(theirs)
        {
            return Ok(Some(to));
        }
        at = end + 1;
    }
    Ok(None)
}

/// The values of `group`, which are one way and stand by the buffers they read, that are repeated work: values that
/// are one computation at two places or more, or one value a loop repeats. Values over other buffers are calls of one
/// subroutine where theirs stands over one box ([`stands_over`]), and those alone go together. They are places of one
/// computation only where the value `folds`: an operation on two other buffers is another operation, and a reduction
/// over two weights is one reduction bound to each. Where one of them is repeated work of its own, the others are
/// calls of its subroutine, each bound to its buffers.
fn repeated_among(group: Vec<Vec<Site>>, folds: bool) -> Option<Vec<Vec<Site>>> {
    let own = |set: &Vec<Site>| set.len() > 1 || set.iter().any(Site::repeats);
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

/// The groups of `groups` that are made ahead of the values that compute theirs on the way. A value goes with the
/// value that holds it: a sum and its gate are one subroutine. It is a subroutine of its own where it goes into more
/// than one computation: something outside the outermost value that holds it reads it too, that value computes two of
/// the group, or a loop repeats it and not its readers.
fn ahead_of_their_readers(body: &Body, groups: &[Vec<Vec<Site>>]) -> Vec<usize> {
    let reading = Readers::of(body);
    fn sites(group: &[Vec<Site>]) -> Vec<&Site> {
        group.iter().flatten().collect()
    }
    let all: Vec<&Site> = groups.iter().flat_map(|group| sites(group)).collect();
    // The outermost values: no other value of a group computes them on its way.
    let outermost: Vec<&Site> = (all.iter().copied())
        .filter(|site| !all.iter().any(|other| other.holds(site.name())))
        .collect();
    let read_outside = |name: Name, around: &Site| {
        let mut readers = Vec::new();
        reading.of_value(name, &mut readers);
        let inside = |place: &usize| {
            let defined = reading.stmts[*place].defines();
            (defined.iter()).any(|held| *held == around.name() || around.holds(*held))
        };
        !readers.iter().all(inside)
    };
    // Whether the group goes into more than one computation, `around` one of them.
    let beside = |inner: &Vec<Vec<Site>>, around: &Site| {
        let names = sites(inner).into_iter().map(|site| site.name());
        let held: Vec<Name> = names.filter(|name| around.holds(*name)).collect();
        held.len() > 1 || held.iter().any(|name| read_outside(*name, around))
    };
    let ahead = |inner: &Vec<Vec<Site>>| outermost.iter().any(|around| beside(inner, around));
    // A value a loop repeats, and not its readers, is repeated inside whatever computes it on the way.
    let own = |inner: &Vec<Vec<Site>>| {
        let held = |site: &&Site| all.iter().any(|other| other.holds(site.name()));
        sites(inner).iter().any(|site| site.repeats() && held(site))
    };
    let found: Vec<usize> = (0..groups.len())
        .filter(|at| ahead(&groups[*at]) || own(&groups[*at]))
        .collect();
    // A group that computes such a value on its way waits for it: the body is read again with the call in it.
    let holds = |at: usize, other: usize| {
        let inner = sites(&groups[other]);
        (sites(&groups[at]).iter()).any(|site| inner.iter().any(|held| site.holds(held.name())))
    };
    // So does such a value, for a group that goes into more than one computation with it one of them.
    let inside = |at: usize, other: usize| {
        own(&groups[at])
            && sites(&groups[at])
                .iter()
                .any(|around| beside(&groups[other], around))
    };
    let waits = |at: &usize| {
        let other = |other: &&usize| *other != at && holds(*at, **other);
        (found.iter().filter(other)).any(|other| own(&groups[*other]) || inside(*at, *other))
    };
    found.iter().copied().filter(|at| !waits(at)).collect()
}

/// `body`, a kernel written out, with every value that is repeated work a call of a subroutine; `body` itself where
/// it holds none.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    fn within(body: &Body, around: &[Arc<Axis>], roots: &[Name], step: bool) -> Result<Body> {
        let mut out = body.clone();
        // A value keeps its name from one reading to the next, so two of them are asked once.
        let mut asked = Asked::new();
        loop {
            // The groups are read of the body as it stands, and each is built as that reading gave it. The ones
            // that are subroutines of their own inside another's value are made first, and the body is read
            // again: the value around them then holds their calls.
            let groups = heads(&out, around, roots, step, &mut asked)?;
            let first = ahead_of_their_readers(&out, &groups);
            let (mut made, mut stale) = (false, false);
            // A value goes with the one that holds it, so that one is made ahead of the others of its group. A group
            // that lost a value so may be no repeated work any more, and the body is read again.
            let all: Vec<&Site> = groups.iter().flatten().flatten().collect();
            let held = |at: &usize| {
                let mut names = groups[*at].iter().flatten().map(Site::name);
                names.any(|name| all.iter().any(|site| site.holds(name)))
            };
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(held);
            for at in order {
                let group = &groups[at];
                let defined = out.defined();
                if !(group.iter().flatten()).all(|site| defined.contains(&site.name())) {
                    stale = true;
                } else if (first.is_empty() || first.contains(&at))
                    && let Some((kept, _)) = outline_matched(&out, group, roots)?
                {
                    (out, made) = (kept, true);
                }
            }
            if !made || first.is_empty() && !stale {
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
            let ruled = within(&target.body, &target.axes, &[target.result], step)?;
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
    let ruled = reached(&within(body, &[], &[], false)?, &mut HashMap::new())?;
    values_of_two_called(&ruled)
}

/// `body`, a kernel whose subroutines the rule has read each on its own, with every value two of its computations
/// hold a call of one subroutine in both: the kernel's own nest is a computation, and so is each subroutine it
/// reaches, the value a walk starts from and the step of a recurrence too. A value of one that is a value of another
/// at a place of its own ([`by_value`]) goes into two computations, as a value at two places of one body does. Where
/// one of the two is the whole of a subroutine, that subroutine is what the other calls; where it is that value at
/// another place, it calls the one subroutine both are.
///
/// The step of a recurrence reads the state a step back by `Recur`, and every other computation reads the same state
/// by a call of the recurrence a step back: one read in two spellings. So a step, and a value of a step, is read as
/// the others spell it ([`read_through`]). A value a step shares with another computation is a value of that step
/// ([`of_its_step`]): the step calls it, and the others call it naming the recurrence.
fn values_of_two_called(body: &Body) -> Result<Body> {
    let mut out = body.clone();
    loop {
        // The subroutines the kernel reaches, each once, one that another reads ahead of it.
        let mut subs: Vec<Arc<Subroutine>> = Vec::new();
        out.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
            if !subs.iter().any(|held| Arc::ptr_eq(held, &target)) {
                subs.push(target.clone());
            }
            Ok(target)
        })?;
        if subs.is_empty() {
            return Ok(out);
        }
        // The values of every computation, the kernel's first, each under a name that says whose it is. The value a
        // subroutine gives is one of its own, and stands for the whole of it.
        let computed = |at: usize| match at {
            0 => (&out, &[][..]),
            _ => (&subs[at - 1].body, &subs[at - 1].axes[..]),
        };
        // The recurrence each computation is a step of, or a value of a step of: the one whose step holds its call
        // or whose name its call gives, where that is one recurrence.
        let mut walks: Vec<Vec<usize>> = vec![Vec::new(); subs.len() + 1];
        let place = |sub: &Arc<Subroutine>| subs.iter().position(|held| Arc::ptr_eq(held, sub));
        for at in 0..=subs.len() {
            let own = (at > 0 && subs[at - 1].is_recurrence()).then(|| at - 1);
            computed(at).0.walk(&mut |here| {
                let Statement::Call(call) = &**here.stmt() else {
                    return;
                };
                let named = call.recur.as_ref().and_then(|named| place(&named.0));
                let of = named.or(own).into_iter().chain(walks[at].clone());
                if let Some(value) = place(&call.target.0).filter(|_| call.target.is_open()) {
                    for walk in of {
                        if !walks[value + 1].contains(&walk) {
                            walks[value + 1].push(walk);
                        }
                    }
                }
            });
        }
        let walk = |at: usize| -> Option<&Arc<Subroutine>> {
            match at.checked_sub(1).map(|sub| &subs[sub]) {
                Some(sub) if sub.is_recurrence() => Some(sub),
                Some(sub) if sub.is_open() => match &walks[at][..] {
                    [one] => Some(&subs[*one]),
                    _ => None,
                },
                _ => None,
            }
        };
        let spelled: Vec<Body> = (0..=subs.len())
            .map(|at| match walk(at) {
                Some(walk) => read_through(computed(at).0, &SubroutineRef(walk.clone())),
                None => computed(at).0.clone(),
            })
            .collect();
        // One value at two places is computed from the same buffers at both, so the values read as sites are those
        // whose buffers a value of another computation is computed from too.
        let mut values: Vec<Vec<(Name, BTreeSet<Name>)>> = Vec::with_capacity(subs.len() + 1);
        for (at, stands) in spelled.iter().enumerate() {
            let (reading, types) = (Readers::of(stands), said(stands));
            // What a step gives is the state, and no value of the step.
            let state = at.checked_sub(1).filter(|sub| subs[*sub].is_recurrence());
            let roots: Vec<Name> = state.map(|sub| subs[sub].result).into_iter().collect();
            let (computing, _, _) = kinds(stands, &roots, &reading, &types);
            let mut from: HashMap<Name, BTreeSet<Name>> = HashMap::new();
            for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
                let mut buffers: BTreeSet<Name> = match &**stmt {
                    Statement::Load(load) => [load.input].into(),
                    Statement::Call(call) => call.target.buffers.iter().copied().collect(),
                    _ => BTreeSet::new(),
                };
                for read in stmt.deps().iter().filter_map(|name| from.get(name)) {
                    buffers.extend(read.iter().copied());
                }
                for name in stmt.defines() {
                    from.insert(name, buffers.clone());
                }
            }
            let of = |name: Name| from.get(&name).filter(|read| !read.is_empty()).cloned();
            values.push(
                (computing.into_iter())
                    .filter_map(|name| Some((name, of(name)?)))
                    .collect(),
            );
        }
        let mut whose: HashMap<&BTreeSet<Name>, HashSet<usize>> = HashMap::new();
        for (at, held) in values.iter().enumerate() {
            for (_, buffers) in held {
                whose.entry(buffers).or_default().insert(at);
            }
        }
        let mut pool = Vec::new();
        let mut held: HashMap<Name, (usize, Name)> = HashMap::new();
        for (at, computing) in values.iter().enumerate() {
            let (stands, around) = (&spelled[at], computed(at).1);
            let sites = Sites::of_subroutine(stands, around);
            for (name, _) in computing.iter().filter(|(_, read)| whose[read].len() > 1) {
                if let Some(site) = sites.at(*name)? {
                    let told = Name::new(&format!("_of{at}_{name}"));
                    held.insert(told, (at, *name));
                    pool.push(site.named(told));
                }
            }
        }
        if pool.is_empty() {
            return Ok(out);
        }
        // The values two computations hold, the one of the most statements first: what it takes with it is one
        // computation then.
        let groups = by_value(pool, false)?;
        let mut shared: Vec<&Vec<Site>> = (groups.iter().flatten())
            .filter(|set| {
                let whose: HashSet<usize> = set.iter().map(|site| held[&site.name()].0).collect();
                whose.len() > 1
            })
            .collect();
        shared.sort_by_key(|set| std::cmp::Reverse(set[0].size()));
        // Each such value is made a call in this one reading, but for the ones it has made stale: a value inside one
        // that is a call now, one that computed such a value on its way, and a value of a subroutine the others of
        // a set call as it stands. Those are read again.
        let mut bodies: HashMap<usize, Body> = HashMap::new();
        let mut gone: HashMap<usize, HashSet<Name>> = HashMap::new();
        let mut whole: HashSet<usize> = HashSet::new();
        for set in shared {
            let stale = set.iter().any(|site| {
                let (at, name) = held[&site.name()];
                let gone = gone.get(&at);
                whole.contains(&at)
                    || gone.is_some_and(|gone| {
                        gone.contains(&name) || gone.iter().any(|by| site.holds(*by))
                    })
            });
            let sites: Vec<&Site> = set.iter().collect();
            let Some((mut target, passed)) = one_subroutine(&sites).ok().filter(|_| !stale) else {
                continue;
            };
            // Where one of the values stands in a step, or in a value of a step, the subroutine is a value of that
            // step where it reads the recurrence; values of the steps of two recurrences are no one subroutine.
            let mut steps: Vec<&Arc<Subroutine>> = Vec::new();
            for site in set {
                if let Some(of) = walk(held[&site.name()].0)
                    && !steps.iter().any(|held| Arc::ptr_eq(held, of))
                {
                    steps.push(of);
                }
            }
            let of = match &steps[..] {
                [] => None,
                [one] => of_its_step(&target, one)?.map(|value| (value, *one)),
                _ => continue,
            };
            if let Some((value, _)) = &of {
                target = value.clone();
            }
            // The whole of the subroutine the values are is that subroutine.
            let own = (1..=subs.len()).find(|at| Arc::ptr_eq(&subs[at - 1], &target));
            if own.is_some_and(|at| bodies.contains_key(&at)) {
                continue;
            }
            for (site, args) in set.iter().zip(passed) {
                let (at, name) = held[&site.name()];
                if Some(at) == own {
                    continue;
                }
                // A call from outside the step names the recurrence the value reads.
                let outside =
                    |step: &&Arc<Subroutine>| !walk(at).is_some_and(|own| Arc::ptr_eq(own, step));
                let recur = of.as_ref().map(|(_, step)| *step).filter(outside);
                let call = Arc::new(Statement::Call(Call {
                    name,
                    target: SubroutineRef(target.clone()),
                    args,
                    recur: recur.map(|step| SubroutineRef(step.clone())),
                }));
                let stands = bodies.entry(at).or_insert_with(|| computed(at).0.clone());
                *stands = called(stands, name, call);
                let gone = gone.entry(at).or_default();
                gone.insert(name);
                gone.extend(site.computed().iter().copied());
            }
            whole.extend(own);
        }
        if bodies.is_empty() {
            return Ok(out);
        }
        if let Some(stands) = bodies.remove(&0) {
            out = stands.pruned(&[])?;
        }
        // A subroutine is told by the object it was, which stands while nothing it reaches has changed: the one that
        // reads another is rebuilt ahead of it.
        for at in (1..=subs.len()).rev() {
            let Some(stands) = bodies.remove(&at) else {
                continue;
            };
            let was = &subs[at - 1];
            let stands = stands.pruned(&[was.result])?;
            let made = was.with_parts(was.axes.clone(), stands, was.seed.clone())?;
            let made = canonical_subroutine(&made)?;
            out = out.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
                Ok(match Arc::ptr_eq(&target, was) {
                    true => made.clone(),
                    false => target,
                })
            })?;
        }
        // A subroutine is told by its object, and a value made of a recurrence calls the canonical one: one a rebuilt
        // subroutine left as it was would be another.
        out = canonical_calls(&calls_read_through(&out)?)?;
    }
}

/// `body` with each call of a subroutine that is one call of another a call of that other, at what the first passes
/// on: such a subroutine computes nothing, and names the other at a place. A walk starts from a subroutine by what
/// it is and not by a call of it, so the value one starts from stays the subroutine it is.
fn calls_read_through(body: &Body) -> Result<Body> {
    fn through(body: &Body) -> Body {
        body.map_stmts(&mut |stmt| {
            let passed = match &**stmt {
                Statement::Call(call) => {
                    let target = &call.target.0;
                    match target.body.stmts() {
                        [only] if !target.is_recurrence() => match &**only {
                            // A value of a step is read through like any other, by the recurrence either names.
                            Statement::Call(on)
                                if on.name == target.result
                                    && (call.recur.is_none() || on.recur.is_none()) =>
                            {
                                Some((call, on))
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((call, on)) = passed else {
                return Some(stmt.clone());
            };
            let names = call.target.axes.iter().map(|axis| axis.name);
            let at: HashMap<Name, Expression> = names.zip(call.args.iter().cloned()).collect();
            Some(Arc::new(Statement::Call(Call {
                name: call.name,
                target: on.target.clone(),
                args: on.args.iter().map(|arg| arg.substitute(&at)).collect(),
                recur: call.recur.clone().or(on.recur.clone()),
            })))
        })
    }
    let made = body.map_reached(&mut |target: Arc<Subroutine>| -> Result<Arc<Subroutine>> {
        let read = through(&target.body);
        match read.ptr_eq(&target.body) {
            true => Ok(target),
            false => {
                let made = target.with_parts(target.axes.clone(), read, target.seed.clone())?;
                canonical_subroutine(&made)
            }
        }
    })?;
    Ok(through(&made))
}

/// `sub`, a subroutine that reads the recurrence `step` as a computation outside its step does ([`read_through`]),
/// as a value of that step: each call of the recurrence a read of it a step back, and each value of the step it
/// calls called with no recurrence named. `None` where it reads the recurrence nowhere, and is no value of the step.
fn of_its_step(sub: &Arc<Subroutine>, step: &Arc<Subroutine>) -> Result<Option<Arc<Subroutine>>> {
    let mut found = false;
    let read = sub.body.map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Some(stmt.clone());
        };
        let names = |named: &SubroutineRef| Arc::ptr_eq(&named.0, step);
        let made = match (names(&call.target), call.recur.as_ref().is_some_and(names)) {
            (true, _) if call.recur.is_none() => Statement::Recur(Recur {
                name: call.name,
                args: call.args.clone(),
            }),
            (_, true) => Statement::Call(Call {
                recur: None,
                ..call.clone()
            }),
            _ => return Some(stmt.clone()),
        };
        found = true;
        Some(Arc::new(made))
    });
    if !found {
        return Ok(None);
    }
    let value = Subroutine::new(sub.name, sub.axes.clone(), read, sub.result, None)?;
    canonical_subroutine(&value).map(Some)
}

#[cfg(test)]
mod tests {
    use super::{Statement, reductions_outlined, told_at};
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;
    use crate::numbering::{Skeleton, Told};

    /// The skeletons of two computations.
    fn skeletons() -> [Skeleton; 2] {
        let of = |text: &str| body(text).skeleton();
        [
            of("for i in 0..4:\n  x = load X[i]\n  out[i] = x"),
            of("for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  out[i] = y"),
        ]
    }

    /// The integer of `0..=last` at which `tellings` gives `theirs`, and the integers that were asked for, each once.
    fn asked(last: i64, theirs: &Told, tellings: &dyn Fn(i64) -> Told) -> (Option<i64>, Vec<i64>) {
        let mut asks = Vec::new();
        let mut tell = |at: i64| {
            if !asks.contains(&at) {
                asks.push(at);
            }
            Ok(Some(tellings(at)))
        };
        let found = told_at(0, last, theirs, &mut tell).unwrap();
        (found, asks)
    }

    #[test]
    fn a_telling_in_a_stretch_is_asked_for_at_the_place_the_solver_gives() {
        // One integer stays, one moves back by one and one moves on by eight: the first three tellings say so, the
        // last that it holds to the end, and the place of the telling sought is asked for alone.
        let [skeleton, _] = skeletons();
        let at = |at: i64| Told {
            skeleton: skeleton.clone(),
            integers: vec![4, 40 - at, 8 * at],
        };
        assert_eq!(
            asked(1000, &at(617), &at),
            (Some(617), vec![0, 1, 2, 1000, 617])
        );
        // A telling the stretch holds at no place is at no integer: one off the amounts, and one past the end.
        let off = Told {
            integers: vec![4, 40 - 617, 8 * 617 + 3],
            ..at(0)
        };
        assert_eq!(asked(1000, &off, &at), (None, vec![0, 1, 2, 1000]));
        assert_eq!(asked(1000, &at(1001), &at), (None, vec![0, 1, 2, 1000]));
    }

    #[test]
    fn a_stretch_ends_where_the_tellings_go_another_way() {
        // Up to 99 the value is one computation that moves by two, and past it another that moves by three: the end
        // of the first stretch is found by halving, and the telling sought in the second.
        let [one, other] = skeletons();
        let at = |at: i64| match at < 100 {
            true => Told {
                skeleton: one.clone(),
                integers: vec![2 * at],
            },
            false => Told {
                skeleton: other.clone(),
                integers: vec![3 * at, 7],
            },
        };
        let (found, asks) = asked(1000, &at(730), &at);
        assert_eq!(found, Some(730));
        assert!(asks.len() < 20, "{asks:?}");
        // The telling of the first stretch moved on to 730 is no telling of the value.
        let moved = Told {
            skeleton: one.clone(),
            integers: vec![2 * 730],
        };
        assert_eq!(asked(1000, &moved, &at).0, None);
    }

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
