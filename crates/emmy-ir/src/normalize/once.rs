//! Each value of a Kernel IR body computed once.
//!
//! Two statements are one value when they are the same statement on the same values, with nothing between them that
//! could change what they read: no store to a buffer they load, no new binding and no update of a name they read.
//! They are compared exactly and in the written order. No law is used, nothing is moved and nothing is reordered:
//! in a launched kernel the written order is the meaning. The later of the two goes, and what read its names reads
//! the earlier one's. A loop or a branch that computes a value, as a sum over a row, is a value as a statement is, and
//! two sums a loop starts and takes the same steps of are one.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::with_bodies;
use crate::Name;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression};
use crate::protocol::Rewrite;
use crate::statement::*;

/// `body` with each repeated value computed once.
pub(crate) fn each_value_once(body: &Body) -> Body {
    let mut bound: HashMap<Name, usize> = HashMap::new();
    let mut stored: HashSet<Name> = HashSet::new();
    counted(body, &mut bound, &mut stored);
    let mut once = Once {
        bound,
        stored,
        versions: HashMap::new(),
        seen: Scoped::new(),
        instead: Scoped::new(),
        read: HashSet::new(),
    };
    once.scope(body)
}

/// How often each name of `body` is bound or updated, at any depth, and the buffers a statement of it stores to or
/// declares.
fn counted(body: &Body, bound: &mut HashMap<Name, usize>, stored: &mut HashSet<Name>) {
    for stmt in body.stmts() {
        for name in stmt.defines().into_iter().chain(stmt.updates()) {
            *bound.entry(name).or_default() += 1;
        }
        stored.extend(stmt.external_writes());
        stored.extend(stmt.local_decls());
        for inner in stmt.nested() {
            counted(&inner, bound, stored);
        }
    }
}

/// What a value was computed from: the statement with its own names put aside, and how often each name and each
/// buffer it reads had changed by then.
type Key = (Arc<Statement>, Vec<u64>);

/// A table that a block fills and leaves as it found it: each entry made since [`Scoped::mark`] was asked is taken back
/// by [`Scoped::back_to`]. So a kernel of many blocks copies no table.
struct Scoped<K, V> {
    held: HashMap<K, V>,
    made: Vec<(K, Option<V>)>,
}

impl<K: Clone + Eq + std::hash::Hash, V> Scoped<K, V> {
    fn new() -> Self {
        Scoped {
            held: HashMap::new(),
            made: Vec::new(),
        }
    }

    fn get(&self, key: &K) -> Option<&V> {
        self.held.get(key)
    }

    fn insert(&mut self, key: K, value: V) {
        let before = self.held.insert(key.clone(), value);
        self.made.push((key, before));
    }

    fn extend(&mut self, entries: impl IntoIterator<Item = (K, V)>) {
        for (key, value) in entries {
            self.insert(key, value);
        }
    }

    /// How many entries were made, to go [`Scoped::back_to`].
    fn mark(&self) -> usize {
        self.made.len()
    }

    fn back_to(&mut self, mark: usize) {
        for (key, before) in self.made.drain(mark..).rev() {
            match before {
                Some(value) => self.held.insert(key, value),
                None => self.held.remove(&key),
            };
        }
    }
}

struct Once {
    /// How often each name is bound or updated in the whole kernel.
    bound: HashMap<Name, usize>,
    /// The buffers the kernel stores to: what a barrier, or a statement whose effect is not told here, may change.
    stored: HashSet<Name>,
    /// How often each name and each buffer has changed so far, in the written order.
    versions: HashMap<Name, u64>,
    /// The values computed in the scopes around, each with the names that hold it.
    seen: Scoped<Key, Vec<Name>>,
    /// The names of the statements that went, each with the name that holds its value.
    instead: Scoped<Name, Name>,
    /// The names read so far, in the written order.
    read: HashSet<Name>,
}

impl Once {
    fn changed(&mut self, name: Name) {
        *self.versions.entry(name).or_default() += 1;
    }

    /// Everything `scope` may change, at any depth, has changed.
    fn changed_inside(&mut self, scope: &Body) {
        let mut bound = HashMap::new();
        let mut stored = HashSet::new();
        counted(scope, &mut bound, &mut stored);
        for name in bound.into_keys().chain(stored) {
            self.changed(name);
        }
        // A statement inside whose effect is not told may change any buffer the kernel stores to.
        if has_untold_effect(scope) {
            for name in self.stored.clone() {
                self.changed(name);
            }
        }
    }

    /// `stmt` with each name it reads that stood for a statement that went replaced by the name that holds its value.
    fn reading(&self, stmt: &Arc<Statement>) -> Arc<Statement> {
        reading_values(stmt, &self.instead.held)
    }

    fn scope(&mut self, body: &Body) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if !nested.is_empty() {
                // A block: what it reads itself is read ahead of its bodies, and a body may run more than once, so
                // what it changes has changed where it starts and where it ends. What it computes is not seen
                // behind it.
                let shell = self.reading(stmt);
                // A name of it read ahead of it holds another value there.
                let ahead: HashSet<Name> = (crate::body::ordered_sibling_defs(stmt).into_iter())
                    .filter(|name| self.read.contains(name))
                    .collect();
                let (seen, instead) = (self.seen.mark(), self.instead.mark());
                let mut bodies = Vec::with_capacity(nested.len());
                // An axis the block binds is another value inside it than a name of the same spelling around it.
                let axes = stmt.binds_axes();
                // A branch runs once and in order, so what it changes has not changed where it starts. Any other
                // block may run its body again, and a store late in it stands ahead of a load early in the next trip.
                let once_through = matches!(&**stmt, Statement::Cond(_));
                for inner in &nested {
                    axes.iter().for_each(|axis| self.changed(*axis));
                    if !once_through {
                        self.changed_inside(inner);
                    }
                    bodies.push(self.scope(inner));
                    self.changed_inside(inner);
                    axes.iter().for_each(|axis| self.changed(*axis));
                    self.seen.back_to(seen);
                    self.instead.back_to(instead);
                }
                if matches!(&**stmt, Statement::Loop(l) if l.seed) {
                    let (body, same) = self.each_fold_once(&bodies[0], &ahead);
                    bodies[0] = body;
                    self.instead.extend(same);
                }
                let made = with_bodies(&shell, bodies);
                if let Some((key, given)) = self.block_key(&made).filter(|_| ahead.is_empty()) {
                    if let Some(held) = self.seen.get(&key) {
                        self.instead.extend(given.into_iter().zip(held.clone()));
                        continue;
                    }
                    self.seen.insert(key, given);
                }
                for name in stmt.defines().into_iter().chain(stmt.updates()) {
                    self.changed(name);
                }
                self.read.extend(reads(&made));
                out.push(made);
                continue;
            }
            let stmt = self.reading(stmt);
            self.read.extend(reads(&stmt));
            let names = stmt.defines();
            if let Some(key) = self.key(&stmt, &names) {
                if let Some(held) = self.seen.get(&key) {
                    // The same value: the statement goes, and its names read the ones that hold it.
                    for (gone, held) in names.iter().zip(held.clone()) {
                        self.instead.insert(*gone, held);
                    }
                    continue;
                }
                self.seen.insert(key, names.clone());
            }
            for name in names.into_iter().chain(stmt.updates()) {
                self.changed(name);
            }
            match &*stmt {
                Statement::Write(write) => self.changed(write.output),
                other if untold(other) => {
                    for name in self.stored.clone() {
                        self.changed(name);
                    }
                }
                _ => {}
            }
            out.push(stmt);
        }
        body.rebuilt(out)
    }

    /// What `stmt` computes, where it is a value that can be computed once: a load, an assignment, a constant or
    /// a choice, whose names are bound nowhere else in the kernel.
    fn key(&self, stmt: &Arc<Statement>, names: &[Name]) -> Option<Key> {
        if !plain(stmt) {
            return None;
        }
        let read: Vec<Name> = match &**stmt {
            Statement::Load(_) | Statement::Call(_) => stmt
                .deps()
                .into_iter()
                .chain(stmt.external_reads())
                .collect(),
            _ => stmt.deps(),
        };
        if names.is_empty() || names.iter().any(|name| self.bound.get(name) != Some(&1)) {
            return None;
        }
        // Its own names put aside: the first, the second, and so on.
        let aside: HashMap<Name, Name> = (names.iter().enumerate())
            .map(|(at, name)| (*name, Name::new(&format!("_{at}"))))
            .collect();
        let versions = (read.iter())
            .map(|name| self.versions.get(name).copied().unwrap_or(0))
            .collect();
        Some((Statement::rename(stmt, &aside), versions))
    }

    /// `scope`, the body of a loop that starts its folds, without each fold that takes the steps of one before it,
    /// and the name of each with the one that holds its value. The two hold one value at every trip, so the later
    /// goes where nothing in the loop reads it, nothing `ahead` of the loop does, and nothing else updates either.
    fn each_fold_once(&self, scope: &Body, ahead: &HashSet<Name>) -> (Body, HashMap<Name, Name>) {
        let once = |name: &Name| self.bound.get(name) == Some(&1);
        let mut read = HashSet::new();
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Accum(fold) => {
                    read.extend(reads(stmt).into_iter().filter(|name| *name != fold.name))
                }
                _ => reads_deep(stmt, &mut read),
            }
        }
        let (mut held, mut same) = (HashMap::new(), HashMap::new());
        let mut out = Vec::with_capacity(scope.len());
        for stmt in scope.stmts() {
            if let Statement::Accum(fold) = &**stmt
                && once(&fold.name)
                && stmt
                    .deps()
                    .iter()
                    .all(|name| self.bound.get(name).is_none_or(|count| *count == 1))
            {
                let aside = HashMap::from([(fold.name, Name::new("_0"))]);
                let first = *held
                    .entry(Statement::rename(stmt, &aside))
                    .or_insert(fold.name);
                if first != fold.name && !read.contains(&fold.name) && !ahead.contains(&fold.name) {
                    same.insert(fold.name, first);
                    continue;
                }
            }
            out.push(stmt.clone());
        }
        (
            if same.is_empty() {
                scope.clone()
            } else {
                scope.rebuilt(out)
            },
            same,
        )
    }

    /// What `block` computes, where it can be computed once, and the names it gives the statements beside it. It can
    /// where it only computes, and where it starts every state it folds and nothing else binds one.
    fn block_key(&self, block: &Arc<Statement>) -> Option<(Key, Vec<Name>)> {
        let inside = Body::new(vec![block.clone()]);
        let (mut loads, mut starts, mut by_loops) = (Vec::new(), HashSet::new(), HashSet::new());
        if !computes(&inside, &mut loads, &mut starts, &mut by_loops) {
            return None;
        }
        starts.extend(by_loops);
        let given = crate::body::ordered_sibling_defs(block);
        let (mut own, mut none) = (HashMap::new(), HashSet::new());
        counted(&inside, &mut own, &mut none);
        let here = |name: &Name| starts.contains(name) && self.bound.get(name) == own.get(name);
        if given.is_empty() || !given.iter().all(here) {
            return None;
        }
        // Its own names put aside, in the order it holds them. A load holds what its buffer held then, so a buffer it
        // reads counts as a name does.
        let axes: HashSet<Name> = inside.axis_names().iter().copied().collect();
        let (mut aside, mut versions) = (HashMap::new(), Vec::new());
        let mut met = HashSet::new();
        for name in block.names().into_iter().chain(loads) {
            if !met.insert(name) {
                continue;
            }
            match own.contains_key(&name) || axes.contains(&name) {
                true => _ = aside.insert(name, Name::new(&format!("_{}", aside.len()))),
                false => versions.push(self.versions.get(&name).copied().unwrap_or(0)),
            }
        }
        Some(((Statement::rename(block, &aside), versions), given))
    }
}

/// Whether every statement of `body` computes and none has an effect on memory; the buffers it loads, the names an
/// `init` in it seeds, and the folds a loop in it starts.
fn computes(
    body: &Body,
    loads: &mut Vec<Name>,
    seeded: &mut HashSet<Name>,
    started: &mut HashSet<Name>,
) -> bool {
    body.stmts().iter().all(|stmt| match &**stmt {
        Statement::Load(_) | Statement::Call(_) => {
            loads.extend(stmt.external_reads());
            plain(stmt)
        }
        Statement::Assign(_) | Statement::Let(_) | Statement::Select(_) | Statement::Accum(_) => {
            true
        }
        Statement::Init(init) => {
            seeded.insert(init.name);
            true
        }
        Statement::Loop(_) | Statement::Cond(_) => {
            // A loop that seeds starts every fold that leaves it.
            if let Statement::Loop(l) = &**stmt
                && l.seed
            {
                started.extend(l.body.escaping_states());
            }
            let nested = stmt.nested();
            (nested.iter()).all(|inner| computes(inner, loads, seeded, started))
        }
        _ => false,
    })
}

/// Whether what `stmt` does to memory is not told here. A plain computation does nothing to it, a fold and a read
/// of a recurrence neither, and a plain store says which buffer it changes. Every other statement, a barrier
/// first of all, may leave any buffer the kernel stores to holding another value: across a barrier another thread
/// has stored.
fn untold(stmt: &Statement) -> bool {
    !matches!(
        stmt,
        Statement::Load(_)
            | Statement::Assign(_)
            | Statement::Let(_)
            | Statement::Select(_)
            | Statement::Write(_)
            | Statement::Accum(_)
            | Statement::Init(_)
            | Statement::Recur(_)
            | Statement::Call(_)
    )
}

/// Whether `scope` holds, at any depth, a statement whose effect on memory is not told ([`untold`]).
fn has_untold_effect(scope: &Body) -> bool {
    scope.stmts().iter().any(|stmt| {
        let nested = stmt.nested();
        match nested.is_empty() {
            true => untold(stmt),
            false => nested.iter().any(has_untold_effect),
        }
    })
}

/// The names `stmt` reads: those of its fields and those of its expressions.
fn reads(stmt: &Statement) -> Vec<Name> {
    let mut read = stmt.deps();
    for expression in stmt.own_expressions() {
        read.extend(expression.free_vars());
    }
    // A staged load fills the registers that a load ahead of it declared under its names.
    if let Statement::Load(load) = stmt
        && !load.carried.as_str().is_empty()
    {
        read.extend(load.names.iter().copied());
    }
    read
}

/// Whether `stmt` is a plain computation: a load, an assignment, a constant, a choice, or a call of a subroutine that is
/// no recurrence. It has no effect, so it may go where nothing reads it, and it may stand ahead of a loop that repeats
/// it.
fn plain(stmt: &Statement) -> bool {
    match stmt {
        // A staged load is tied to the load that declared its registers.
        Statement::Load(load) => load.carried.as_str().is_empty(),
        Statement::Assign(_) | Statement::Let(_) | Statement::Select(_) => true,
        Statement::Call(call) => call.target.seed.is_none() && call.recur.is_none(),
        _ => false,
    }
}

/// `body` with each value moved out of the loop that repeats it.
///
/// A plain computation in a loop is one value at every trip where it reads nothing the loop binds or updates and
/// loads no buffer the loop may change. It then stands ahead of the loop, in the order it had, and may leave the
/// loop around that one the same way. Its names are bound nowhere else in the kernel, so they mean the same where
/// they stand now. A load leaves only a loop that takes a trip for sure: where the loop takes none, the load may
/// read where no value is. A loop of loads leaves also where it takes no trip either then ([`loads_only_beside`]).
pub(crate) fn moved_out(body: &Body) -> (Body, HashSet<Name>) {
    out_of_loops(body, &HashSet::new())
}

/// [`moved_out`] for a body a reader goes on with: a value that costs nothing to repeat, made of coordinates, sizes and
/// constants alone, stays where it is read. One that leaves a loop takes a copy of those it reads along.
pub(super) fn work_moved_out(body: &Body) -> Body {
    fn walk(body: &Body, bound: &HashMap<Name, usize>, free: &mut HashSet<Name>) {
        for stmt in body.stmts() {
            let costs = matches!(&**stmt, Statement::Load(_) | Statement::Call(_)) || !plain(stmt);
            let of_none = |name: &Name| !bound.contains_key(name) || free.contains(name);
            if !costs && reads(stmt).iter().all(of_none) {
                free.extend(stmt.defines());
            }
            for inner in stmt.nested() {
                walk(&inner, bound, free);
            }
        }
    }
    let (mut bound, mut stored) = (HashMap::new(), HashSet::new());
    counted(body, &mut bound, &mut stored);
    let mut free = HashSet::new();
    walk(body, &bound, &mut free);
    free.retain(|name| bound.get(name) == Some(&1));
    out_of_loops(body, &free).0
}

/// [`moved_out`], with each value of `free` left where it is read.
fn out_of_loops(body: &Body, free: &HashSet<Name>) -> (Body, HashSet<Name>) {
    let mut bound: HashMap<Name, usize> = HashMap::new();
    let mut stored: HashSet<Name> = HashSet::new();
    counted(body, &mut bound, &mut stored);
    /// The statements of `held`, by their places, that `stmt` reads, each behind those it reads itself.
    fn taken_along(
        stmt: &Arc<Statement>,
        held: &HashMap<Name, Arc<Statement>>,
        out: &mut Vec<Name>,
    ) {
        let mut read = HashSet::new();
        reads_deep(stmt, &mut read);
        let mut read: Vec<Name> = read.into_iter().filter(|n| held.contains_key(n)).collect();
        read.sort();
        for name in read {
            if !out.contains(&name) {
                taken_along(&held[&name], held, out);
                out.push(name);
            }
        }
    }
    fn scope(
        body: &Body,
        bound: &mut HashMap<Name, usize>,
        kernel_stores: &HashSet<Name>,
        moved: &mut HashSet<Name>,
        free: &mut HashSet<Name>,
    ) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if nested.is_empty() {
                out.push(stmt.clone());
                continue;
            }
            let inner: Vec<Body> = (nested.iter())
                .map(|inner| scope(inner, bound, kernel_stores, moved, free))
                .collect();
            let Statement::Loop(l) = &**stmt else {
                out.push(with_bodies(stmt, inner));
                continue;
            };
            let held = &inner[0];
            // What the loop binds or updates, and the buffers it may change.
            let mut binds: HashMap<Name, usize> = HashMap::new();
            let mut stores: HashSet<Name> = HashSet::new();
            counted(held, &mut binds, &mut stores);
            let mut binds: HashSet<Name> = binds.into_keys().collect();
            binds.insert(l.axis.name);
            binds.extend(held.axis_names().iter().copied());
            if has_untold_effect(held) {
                stores.extend(kernel_stores.iter().copied());
            }
            let trips = match &l.range {
                None => l.axis.extent.as_static().is_some_and(|extent| extent >= 1),
                Some((start, end)) => (crate::axis::Range {
                    start: start.clone(),
                    end: end.clone(),
                })
                .trips()
                .is_some(),
            };
            let mut stays = Vec::with_capacity(held.len());
            // What the statements ahead of a candidate in the loop read.
            let mut read_ahead: HashSet<Name> = HashSet::new();
            // The values that cost nothing and could leave, and the copy that stands ahead of the loop for each taken.
            let mut may_go: HashMap<Name, Arc<Statement>> = HashMap::new();
            let mut copies: HashMap<Name, Name> = HashMap::new();
            for candidate in held.stmts() {
                let names = candidate.defines();
                let leaves = plain(candidate)
                    && !names.is_empty()
                    && names.iter().all(|name| bound.get(name) == Some(&1))
                    && reads(candidate).iter().all(|name| !binds.contains(name))
                    && match &**candidate {
                        Statement::Load(_) | Statement::Call(_) => {
                            let loaded = candidate.external_reads();
                            loaded.is_empty()
                                || trips && loaded.iter().all(|buffer| !stores.contains(buffer))
                        }
                        _ => true,
                    };
                // A whole loop or branch that computes a value leaves as a value does.
                let block = (!leaves)
                    .then(|| {
                        let loads_hold = trips || loads_only_beside(candidate, l);
                        value_block(candidate, bound, &binds, &stores, loads_hold, &read_ahead)
                    })
                    .flatten();
                reads_deep(candidate, &mut read_ahead);
                if leaves
                    && let [name] = names[..]
                    && free.contains(&name)
                {
                    binds.remove(&name);
                    may_go.insert(name, candidate.clone());
                    stays.push(candidate.clone());
                    continue;
                }
                let mut along = Vec::new();
                if leaves || block.is_some() {
                    taken_along(candidate, &may_go, &mut along);
                }
                for name in along {
                    if copies.contains_key(&name) {
                        continue;
                    }
                    let copy = (1..)
                        .map(|number| Name::new(&format!("{name}_{number}")))
                        .find(|copy| !bound.contains_key(copy) && !read_ahead.contains(copy))
                        .expect("a fresh name");
                    bound.insert(copy, 1);
                    free.insert(copy);
                    copies.insert(name, copy);
                    out.push(Statement::rename(&may_go[&name], &copies));
                }
                // What leaves reads the copies, and what stays the values it had.
                let given = candidate;
                let candidate = &Statement::rename(candidate, &copies);
                match (leaves, block) {
                    (true, _) => {
                        for name in &names {
                            binds.remove(name);
                            moved.insert(*name);
                        }
                        out.push(candidate.clone());
                    }
                    (false, Some(own)) => {
                        for name in &own {
                            binds.remove(name);
                        }
                        out.push(candidate.clone());
                    }
                    (false, None) => stays.push(given.clone()),
                }
            }
            // One that only what left has read is not left behind.
            let mut read = HashSet::new();
            for stmt in stays.iter().rev() {
                if !stmt
                    .defines()
                    .iter()
                    .any(|n| copies.contains_key(n) && !read.contains(n))
                {
                    reads_deep(stmt, &mut read);
                }
            }
            stays.retain(|stmt| {
                !(stmt.defines().iter()).any(|n| copies.contains_key(n) && !read.contains(n))
            });
            out.push(with_bodies(stmt, vec![held.rebuilt(stays)]));
        }
        body.rebuilt(out)
    }
    let mut moved = HashSet::new();
    let out = scope(body, &mut bound, &stored, &mut moved, &mut free.clone());
    (out, moved)
}

/// The names `stmt` reads, at any depth.
pub(super) fn reads_deep(stmt: &Arc<Statement>, out: &mut HashSet<Name>) {
    out.extend(reads(stmt));
    for inner in stmt.nested() {
        inner.stmts().iter().for_each(|stmt| reads_deep(stmt, out));
    }
}

/// Whether every load of `stmt` stands in a loop of `stmt` that takes no more trips than `around`: where `around` takes
/// none, `stmt` loads nothing.
fn loads_only_beside(stmt: &Statement, around: &Loop) -> bool {
    let trips = |l: &Loop| {
        let range = l.walk();
        Expression::binary(Operation::Subtract, range.end, range.start)
    };
    let no_more = |l: &Loop| {
        Affine::difference(&trips(around), &trips(l), &|_| true)
            .is_some_and(|more| more.terms.is_empty() && more.constant >= 0)
    };
    match stmt {
        Statement::Load(_) => false,
        Statement::Loop(l) if no_more(l) => true,
        _ => (stmt.nested().iter())
            .all(|inner| (inner.stmts().iter()).all(|stmt| loads_only_beside(stmt, around))),
    }
}

/// Whether `block`, a loop or a branch in a loop, is a value that may stand ahead of that loop, and if so the names
/// that only it binds. `binds` and `stores` are what the loop binds and may change, `loads_hold` whether the block
/// loads only where the loop takes a trip, and `read_ahead` what the statements ahead of the block in the loop read.
///
/// It leaves every loop it does not read, as long as it loads nothing the kernel would not load. So it stores nothing
/// and holds only plain computations, folds, seeds, loops and branches; every name it gives the statements beside it is
/// seeded inside it, by an `init` or by a loop at any depth, bound nowhere outside it and read by nothing ahead of it;
/// it reads nothing the loop binds or updates and loads no buffer the loop may change; and where it loads at all, the
/// loop takes a trip for sure, or each load stands in a loop of the block that takes no more trips than the one it
/// leaves ([`loads_only_beside`]): the sum of a row beside each cell of that row.
fn value_block(
    block: &Arc<Statement>,
    bound: &HashMap<Name, usize>,
    binds: &HashSet<Name>,
    stores: &HashSet<Name>,
    loads_hold: bool,
    read_ahead: &HashSet<Name>,
) -> Option<Vec<Name>> {
    let (mut loads, mut seeded) = (Vec::new(), HashSet::new());
    match &**block {
        Statement::Loop(l) => {
            if !l.seed
                || l.step
                    .as_ref()
                    .is_some_and(|step| step.int_literal() != Some(1))
            {
                return None;
            }
            seeded.extend(l.body.escaping_states());
        }
        Statement::Cond(_) => {}
        _ => return None,
    }
    let mut started = HashSet::new();
    if !block
        .nested()
        .iter()
        .all(|inner| computes(inner, &mut loads, &mut seeded, &mut started))
    {
        return None;
    }
    // A fold that a loop inside starts ends with the block, as one an `init` in it seeds does.
    seeded.extend(started);
    // What the block binds, and what of it the statements beside it see.
    let inside = Body::new(vec![block.clone()]);
    let (mut own, mut none) = (HashMap::new(), HashSet::new());
    counted(&inside, &mut own, &mut none);
    let given = crate::body::ordered_sibling_defs(block);
    let seeded_here = given.iter().all(|name| seeded.contains(name));
    let bound_here = given.iter().all(|name| bound.get(name) == own.get(name));
    let unread = given.iter().all(|name| !read_ahead.contains(name));
    // What it reads from around it: nothing the loop binds, the block's own names aside.
    let mut read = HashSet::new();
    reads_deep(block, &mut read);
    let axes: HashSet<Name> = inside.axis_names().iter().copied().collect();
    let from_around =
        (read.iter()).filter(|name| !own.contains_key(*name) && !axes.contains(*name));
    let free = from_around.clone().all(|name| !binds.contains(name));
    let loads_hold =
        loads.is_empty() || loads_hold && loads.iter().all(|buffer| !stores.contains(buffer));
    (seeded_here && bound_here && unread && free && loads_hold).then(|| {
        (own.iter())
            .filter(|(name, count)| bound.get(*name) == Some(*count))
            .map(|(name, _)| *name)
            .collect()
    })
}

/// `body` without the values nothing reads.
///
/// Only a plain computation or a call of one goes, never a statement with an effect, and it goes where no statement of the kernel
/// reads one of its names, at any depth. A loop or a branch left with nothing in it goes too. What goes may leave
/// another value unread, so it is taken again until nothing more goes.
pub(crate) fn unread_dropped(body: &Body) -> Body {
    fn read_in(body: &Body, read: &mut HashSet<Name>) {
        for stmt in body.stmts() {
            read.extend(reads(stmt));
            for inner in stmt.nested() {
                read_in(&inner, read);
            }
        }
    }
    fn scope(body: &Body, read: &HashSet<Name>) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if nested.is_empty() {
                let names = stmt.defines();
                let unread = (plain(stmt) || matches!(&**stmt, Statement::Call(_)))
                    && !names.is_empty()
                    && names.iter().all(|name| !read.contains(name));
                if !unread {
                    out.push(stmt.clone());
                }
                continue;
            }
            let inner: Vec<Body> = nested.iter().map(|inner| scope(inner, read)).collect();
            let empty = inner.iter().all(Body::is_empty);
            if empty && matches!(&**stmt, Statement::Loop(_) | Statement::Cond(_)) {
                continue;
            }
            out.push(with_bodies(stmt, inner));
        }
        body.rebuilt(out)
    }
    let mut body = body.clone();
    loop {
        let mut read = HashSet::new();
        read_in(&body, &mut read);
        let next = scope(&body, &read);
        if next == body {
            return next;
        }
        body = next;
    }
}

/// [`reading_by`] where `by` names computed values alone and no axis. Only the names `stmt` reads are passed on: a
/// kernel written out holds thousands of renamed values, and each statement reads a few.
fn reading_values(stmt: &Arc<Statement>, by: &HashMap<Name, Name>) -> Arc<Statement> {
    let mut read = HashSet::new();
    if !by.is_empty() {
        reads_deep(stmt, &mut read);
    }
    let read = (read.into_iter()).filter_map(|name| Some((name, *by.get(&name)?)));
    reading_by(stmt, &read.collect())
}

/// `stmt` with each name it reads that `by` holds replaced by what `by` gives. A name it binds stays.
pub(super) fn reading_by(stmt: &Arc<Statement>, by: &HashMap<Name, Name>) -> Arc<Statement> {
    if by.is_empty() {
        return stmt.clone();
    }
    let rename = |roles: Roles, name: Name| match roles.contains_any(READING)
        && !roles.contains_any(DEFINING)
    {
        true => by.get(&name).copied(),
        false => None,
    };
    let sigma: HashMap<Name, Expression> = (by.iter())
        .map(|(from, to)| (*from, Expression::var(to)))
        .collect();
    Statement::rewrite(
        stmt,
        &Rewrite {
            rename: &rename,
            sigma: &sigma,
            axis_fn: None,
        },
    )
}

/// Every name `body` holds, at any depth: bound, read, an axis or a buffer.
fn every_name(body: &Body, out: &mut HashSet<Name>) {
    for stmt in body.stmts() {
        out.extend(stmt.defines());
        out.extend(stmt.updates());
        out.extend(reads(stmt));
        out.extend(stmt.binds_axes());
        out.extend(stmt.external_reads());
        out.extend(stmt.external_writes());
        out.extend(stmt.local_decls());
        for inner in stmt.nested() {
            every_name(&inner, out);
        }
    }
}

/// `body` with a fresh name where a name repeats, and each fresh name with the one it stands for.
///
/// A name that plain computations bind more than once is as many values. The first keeps the name and each later
/// one takes a number (`x_1`), with the statements that read it. So every such value has a name of its own, and
/// one that is equal to another, or that a loop repeats, is not held back by its name. [`restored`] gives a value
/// its name back wherever that says the same.
///
/// With `hidden` only a binding that hides another one takes a number: two loops side by side may bind one name each.
pub(crate) fn fresh_names(body: &Body, hidden: bool) -> (Body, HashMap<Name, Name>) {
    // How often plain computations bind each name, and the names anything else binds, updates or walks.
    fn bindings(body: &Body, plain_ones: &mut HashMap<Name, usize>, others: &mut HashSet<Name>) {
        for stmt in body.stmts() {
            match plain(stmt) {
                true => stmt
                    .defines()
                    .into_iter()
                    .for_each(|name| *plain_ones.entry(name).or_default() += 1),
                false => others.extend(stmt.defines()),
            }
            others.extend(stmt.updates());
            others.extend(stmt.binds_axes());
            for inner in stmt.nested() {
                bindings(&inner, plain_ones, others);
            }
        }
    }
    let (mut plain_ones, mut others) = (HashMap::new(), HashSet::new());
    bindings(body, &mut plain_ones, &mut others);
    let repeated: HashSet<Name> = (plain_ones.into_iter())
        .filter(|(name, count)| *count > 1 && !others.contains(name))
        .map(|(name, _)| name)
        .collect();
    if repeated.is_empty() {
        return (body.clone(), HashMap::new());
    }
    struct Fresh {
        repeated: HashSet<Name>,
        taken: HashSet<Name>,
        numbers: HashMap<Name, usize>,
        /// The names bound so far, or with `hidden` those that are bound where the walk stands.
        met: HashSet<Name>,
        hidden: bool,
        /// The name that reads of a repeated name mean where the walk stands.
        now: HashMap<Name, Name>,
        stands_for: HashMap<Name, Name>,
    }
    impl Fresh {
        fn scope(&mut self, body: &Body) -> Body {
            let mut out = Vec::with_capacity(body.len());
            for stmt in body.stmts() {
                let nested = stmt.nested();
                let mut stmt = reading_values(stmt, &self.now);
                if !nested.is_empty() {
                    let around = self.now.clone();
                    let bound = self.hidden.then(|| self.met.clone());
                    let bodies = (nested.iter())
                        .map(|inner| {
                            let inner = self.scope(inner);
                            self.now = around.clone();
                            if let Some(bound) = &bound {
                                self.met = bound.clone();
                            }
                            inner
                        })
                        .collect();
                    out.push(with_bodies(&stmt, bodies));
                    continue;
                }
                for name in stmt.defines() {
                    if !self.repeated.contains(&name) {
                        continue;
                    }
                    if self.met.insert(name) {
                        self.now.remove(&name);
                        continue;
                    }
                    // On from the number the name last took: every one before it is taken.
                    let number = self.numbers.entry(name).or_default();
                    let fresh = loop {
                        *number += 1;
                        let fresh = Name::new(&format!("{name}_{number}"));
                        if self.taken.insert(fresh) {
                            break fresh;
                        }
                    };
                    let binds = |roles: Roles, held: Name| {
                        (roles.contains_any(DEFINING) && held == name).then_some(fresh)
                    };
                    stmt = Statement::rewrite(
                        &stmt,
                        &Rewrite {
                            rename: &binds,
                            sigma: &HashMap::new(),
                            axis_fn: None,
                        },
                    );
                    self.now.insert(name, fresh);
                    self.stands_for.insert(fresh, name);
                }
                out.push(stmt);
            }
            body.rebuilt(out)
        }
    }
    let mut taken = HashSet::new();
    every_name(body, &mut taken);
    let mut fresh = Fresh {
        repeated,
        taken,
        numbers: HashMap::new(),
        met: HashSet::new(),
        hidden,
        now: HashMap::new(),
        stands_for: HashMap::new(),
    };
    let out = fresh.scope(body);
    (out, fresh.stands_for)
}

/// `body` with each fresh name of `stands_for` given back the name it stands for, wherever that says the same: where
/// no statement behind its binding, in the scope the binding stands in, reads or binds that name.
pub(crate) fn restored(body: &Body, stands_for: &HashMap<Name, Name>) -> Body {
    if stands_for.is_empty() {
        return body.clone();
    }
    fn meets(stmt: &Arc<Statement>, name: Name) -> bool {
        reads(stmt).contains(&name)
            || stmt.defines().contains(&name)
            || stmt.updates().contains(&name)
            || stmt.binds_axes().contains(&name)
            || stmt
                .nested()
                .iter()
                .any(|inner| inner.stmts().iter().any(|stmt| meets(stmt, name)))
    }
    let mut stmts: Vec<Arc<Statement>> = (body.stmts().iter())
        .map(|stmt| {
            let nested = stmt.nested();
            match nested.is_empty() {
                true => stmt.clone(),
                false => with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|inner| restored(inner, stands_for))
                        .collect(),
                ),
            }
        })
        .collect();
    for at in 0..stmts.len() {
        for fresh in stmts[at].defines() {
            let Some(name) = stands_for.get(&fresh) else {
                continue;
            };
            if stmts[at + 1..].iter().any(|behind| meets(behind, *name)) {
                continue;
            }
            let back = HashMap::from([(fresh, *name)]);
            for stmt in &mut stmts[at..] {
                *stmt = Statement::rename(stmt, &back);
            }
        }
    }
    body.rebuilt(stmts)
}

/// `body` with each condition its test decides replaced by the side it takes, and with two conditions under one
/// test that stand next to each other made one, in their order.
///
/// A test that is a number has one side left. Two conditions next to each other are one where they have the same
/// test and no other side, and the first changes nothing the test reads. The names of a side stand in the scope
/// around it afterwards, so a side is taken out only where nothing behind it reads one of them.
pub(crate) fn conditions(body: &Body) -> Body {
    fn bound_deep(body: &Body) -> HashSet<Name> {
        let (mut bound, mut stored) = (HashMap::new(), HashSet::new());
        counted(body, &mut bound, &mut stored);
        bound.into_keys().collect()
    }
    let stmts: Vec<Arc<Statement>> = (body.stmts().iter())
        .map(|stmt| {
            let nested = stmt.nested();
            match nested.is_empty() {
                true => stmt.clone(),
                false => with_bodies(stmt, nested.iter().map(conditions).collect()),
            }
        })
        .collect();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(stmts.len());
    for (at, stmt) in stmts.iter().enumerate() {
        let Statement::Cond(cond) = &**stmt else {
            out.push(stmt.clone());
            continue;
        };
        if let Some(decided) = cond.cond.literal_value() {
            let taken = if decided.truthy() {
                &cond.body
            } else {
                &cond.else_body
            };
            let mut behind = HashSet::new();
            stmts[at + 1..]
                .iter()
                .for_each(|stmt| reads_deep(stmt, &mut behind));
            if bound_deep(taken).is_disjoint(&behind) {
                out.extend(taken.stmts().iter().cloned());
                continue;
            }
        }
        if let Some(Statement::Cond(ahead)) = out.last().map(|ahead| &**ahead)
            && ahead.cond == cond.cond
            && ahead.else_body.is_empty()
            && cond.else_body.is_empty()
        {
            let bound = bound_deep(&ahead.body);
            let mut read = HashSet::new();
            cond.body
                .stmts()
                .iter()
                .for_each(|stmt| reads_deep(stmt, &mut read));
            let test: HashSet<Name> = cond.cond.free_vars().into_iter().collect();
            if bound.is_disjoint(&read) && bound.is_disjoint(&test) {
                let joined = ahead.body.concat(cond.body.stmts());
                let ahead = out.pop().expect("a condition ahead");
                out.push(with_bodies(&ahead, vec![joined, Body::empty()]));
                continue;
            }
        }
        out.push(stmt.clone());
    }
    body.rebuilt(out)
}

#[cfg(test)]
mod tests {
    use crate::normalize::optimize_body;
    use crate::normalize::testing::body;
    use crate::text::print::body_text;

    fn optimized(given: &str) -> String {
        body_text(&optimize_body(&body(given)).unwrap()).unwrap()
    }

    /// A value is computed once only where nothing between could change what it reads.
    #[test]
    fn a_value_is_computed_once_where_nothing_between_changes_it() {
        // Two loads of one cell are one, and what read the second reads the first.
        let twice = "a = load X[0]\nb = load X[0]\nc = a + b\nO[0] = c";
        assert_eq!(optimized(twice), "a = load X[0]\nc = a + a\nO[0] = c");
        // A store between them, and a barrier where the kernel stores to the buffer, keep them two.
        let stored = "a = load O[0]\nO[0] = one\nb = load O[0]\nP[0] = a\nQ[0] = b";
        assert_eq!(optimized(stored), stored);
        let barrier = "O[0] = one\na = load O[0]\nSync\nb = load O[0]\nP[0] = a\nQ[0] = b";
        assert_eq!(optimized(barrier), barrier);
        // A barrier says nothing of a buffer nobody stores to.
        let read_only = "a = load X[0]\nSync\nb = load X[0]\nP[0] = a\nQ[0] = b";
        assert_eq!(
            optimized(read_only),
            "a = load X[0]\nSync\nP[0] = a\nQ[0] = a"
        );
        // An axis that a loop binds is another value than a name of the same spelling around the loop.
        let shadowed = "a = exp(k)\nP[0] = a\nfor k in 0..4:\n  b = exp(k)\n  O[k] = b";
        assert_eq!(optimized(shadowed), shadowed);
        // A branch has no trip before it: a load in it is the one ahead of it until the branch stores.
        let branch = "a = load X[0]\nK[0] = a\nif p:\n  b = load X[0]\n  O[0] = b\n  X[0] = r\n  c = load X[0]\n  P[0] = c";
        assert_eq!(
            optimized(branch),
            "a = load X[0]\nK[0] = a\nif p:\n  O[0] = a\n  X[0] = r\n  c = load X[0]\n  P[0] = c"
        );
        // A name bound again is another value.
        let again = "x = load X[0]\ny = exp(x)\nO[0] = y\nx = load Y[0]\nz = exp(x)\nP[0] = z";
        assert_eq!(optimized(again), again);
    }

    /// A value leaves the loop that repeats it, and a value nothing reads goes.
    #[test]
    fn a_value_leaves_its_loop_and_an_unread_one_goes() {
        let given = "for k in 0..16:\n  s = load S[0]\n  t = load T[k]\n  u = s * t\n  dead = exp(t)\n  O[k] = u";
        assert_eq!(
            optimized(given),
            "s = load S[0]\nfor k in 0..16:\n  t = load T[k]\n  u = s * t\n  O[k] = u"
        );
        // A load of a buffer the loop stores to stays, and so does one in a loop that may take no trip.
        let stays = "for k in 0..16:\n  s = load O[0]\n  O[k] = s";
        assert_eq!(optimized(stays), stays);
        let no_trip = "for k in 0..n:\n  s = load S[0]\n  O[k] = s";
        assert_eq!(optimized(no_trip), no_trip);
        // A statement with an effect never goes, and a loop left empty does.
        let unread = "x = load X[0]\nfor k in 0..4:\n  y = exp(x)\nO[0] = x";
        assert_eq!(optimized(unread), "x = load X[0]\nO[0] = x");
    }

    /// A decided test is the side it takes, two conditions under one test are one, and a name that repeats takes a
    /// number where it would hold a value back.
    #[test]
    fn decided_tests_one_condition_per_test_and_a_fresh_name() {
        let decided = "x = load A[0]\nif 1:\n  O[0] = x\nif 0:\n  O[1] = x\nelse:\n  O[2] = x";
        assert_eq!(optimized(decided), "x = load A[0]\nO[0] = x\nO[2] = x");
        let twice = "if i < n:\n  x = load A[i]\n  O[i] = x\nif i < n:\n  y = load A[i + 1]\n  O[i + 1] = y";
        assert_eq!(
            optimized(twice),
            "if i < n:\n  x = load A[i]\n  O[i] = x\n  y = load A[i + 1]\n  O[i + 1] = y"
        );
        // Another side, and another test, keep two conditions apart.
        let sided = "if p:\n  O[0] = a\nelse:\n  O[1] = a\nif p:\n  O[2] = a";
        assert_eq!(optimized(sided), sided);
        // Two loops that bind one name: both values leave, and the later takes a number.
        let siblings = "for k in 0..16:\n  x = load X[0]\n  O[k] = x\nfor k in 0..16:\n  x = load Y[0]\n  P[k] = x";
        assert_eq!(
            optimized(siblings),
            "x = load X[0]\nfor k in 0..16:\n  O[k] = x\nx_1 = load Y[0]\nfor k in 0..16:\n  P[k] = x_1"
        );
        // A name bound again is another value: what read the first keeps the first, and a later copy of the first
        // is the first.
        let again = "v = load X[0]\nA[0] = v\nc = load X[0]\nv = load Y[0]\nB[0] = c\nC[0] = v";
        assert_eq!(
            optimized(again),
            "v = load X[0]\nA[0] = v\nv_1 = load Y[0]\nB[0] = v\nC[0] = v_1"
        );
        // Where nothing reads the first behind it, the later binding keeps the name it was written with.
        let branches = "if p:\n  v = load X[0]\n  O[0] = v\nelse:\n  v = load Y[0]\n  O[0] = v";
        assert_eq!(optimized(branches), branches);
    }

    /// A whole loop that computes a value leaves the loop around it, and one that does more stays.
    #[test]
    fn a_loop_that_computes_a_value_leaves_the_loop_around_it() {
        let sum = "for a in 0..4:\n  for b in 0..8:\n    x = load X[b]\n    acc <- add(acc, x)\n  v = exp(acc)\n  O[a] = v";
        assert_eq!(
            optimized(sum),
            "for b in 0..8:\n  x = load X[b]\n  acc <- add(acc, x)\nv = exp(acc)\nfor a in 0..4:\n  O[a] = v"
        );
        // One that reads the loop around it stays, and so does one that stores.
        let reads = "for a in 0..4:\n  for b in 0..8:\n    x = load X[a, b]\n    acc <- add(acc, x)\n  O[a] = acc";
        assert_eq!(optimized(reads), reads);
        let stores = "for a in 0..4:\n  for b in 0..8:\n    x = load X[b]\n    acc <- add(acc, x)\n    P[b] = acc\n  O[a] = acc";
        assert_eq!(optimized(stores), stores);
        // One that goes on from a sum seeded ahead of it stays: its value is another at every trip.
        let carried = "init f32 acc = 0\nfor a in 0..4:\n  for b in 0..8 seed=false:\n    x = load X[b]\n    acc <- add(acc, x)\n  O[a] = acc";
        assert_eq!(optimized(carried), carried);
        // One that loads what the loop around it stores stays.
        let changed = "for a in 0..4:\n  for b in 0..8:\n    x = load O[b]\n    acc <- add(acc, x)\n  O[a] = acc";
        assert_eq!(optimized(changed), changed);
    }
}
