//! A kernel's loops, each shared by every statement that may share it: the reading a schedule is made on.
//!
//! Fusion stands the nests of a kernel side by side. A schedule reads what the loops hold: the grid is the loops
//! around every output, and two folds over one range are one fold with two states. So here the loops of a kernel are
//! made one tree, in which each statement's loops lie on one path and no two loops are left that may be one. It is no
//! step of the normal form, nothing that names a kernel reads it, and what it gives is not the only tree of its kind.
//!
//! **Which loops are the same loop.** Two loops that take as many trips, from starts a number apart. An index says
//! more ([`Reading::tie`]): two loops that move along one coordinate of one buffer are one axis of the kernel, and are
//! taken together ahead of loops that only are as long. That holds of the loops of a store and of a fold alike: a
//! fold's are read off the cells its operands load.
//!
//! **A value that two nests compute** has no buffer to tie their loops. It is named first, and its calls tie them
//! ([`along`]).
//!
//! **Which loops may be one.** Legality is the only test ([`Scope`]). Run as one, the two loops take a trip each in
//! turn. So the second may read no total of the first, since the total stands only behind the last trip, and no cell
//! may be loaded or stored by a later trip of the first and an earlier trip of the second, where one of them stores it
//! ([`crossed`]). A fold of several values over one range is the list of the folds of each on that one condition. A
//! statement between the two has to stand ahead of both or behind both. What is not told is not joined.
//!
//! **Which loop stands outside.** A loop inside a nest may be brought outside it, with the values ahead of it, where
//! no store or load of the nest changes places with another at one cell ([`Unit::may_lead`]). It is brought out only
//! to be shared: first a loop that no fold ahead of it has to be computed again in, and of those the loop that most
//! nests of the scope have.
//!
//! **Where a value stands.** A value, a fold included, stands outside every loop it does not read ([`work_moved_out`]):
//! a grid is the loops around an output, and every cell of it runs what they hold. A load stays in a loop that may take
//! no trip, since outside it may load where no cell is, and in a loop that stores what it loads. A fold's load stands
//! in the fold's own loop: where that takes no more trips than the loop the fold leaves, it loads nothing either. A
//! value of coordinates and constants alone costs nothing where it is read, and stays there.
//!
//! **The blocks of a loop** may be the loop of another store ([`super::blocks`]).
//!
//! **The parts of a loop** are made that loop first ([`super::parts`]).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use super::behind::{Pair, Site, all, later, names_as_value, reads_a_fold_of, sites};
use super::blocks::blocks_shared;
use super::once::{reading_by, work_moved_out};
use super::parts::one_loop;
use super::with_bodies;
use crate::body::{Body, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, LitType, Num, SimplifyCtx, presburger};
use crate::statement::*;
use crate::{Error, Name, Result};

/// Sets of things that are one, joined two at a time: which one a thing is of is the least of its set.
struct Classes<T: Ord + Clone>(BTreeMap<T, T>);

impl<T: Ord + Clone> Classes<T> {
    fn of(&self, held: &T) -> T {
        let mut at = held.clone();
        while let Some(next) = self.0.get(&at) {
            at = next.clone();
        }
        at
    }

    fn join(&mut self, one: &T, other: &T) {
        let (one, other) = (self.of(one), self.of(other));
        if one != other {
            self.0
                .insert(one.clone().max(other.clone()), one.min(other));
        }
    }
}

/// What the indexes of a kernel tie: a loop, or a coordinate of a buffer.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Tied {
    Coordinate(Name, usize),
    Loop(Name),
}

/// What is read of the kernel once for all its scopes.
pub(super) struct Reading {
    axes: Classes<Tied>,
    taken: HashSet<Name>,
}

impl Reading {
    /// A name nothing of the kernel has, after `name`.
    pub(super) fn fresh(&mut self, name: Name) -> Name {
        let mut tried = (1..).map(|count| Name::new(&format!("{name}_{count}")));
        let fresh = tried.find(|fresh| !self.taken.contains(fresh));
        let fresh = fresh.unwrap_or(name);
        self.taken.insert(fresh);
        fresh
    }

    /// `stmt` with a name of its own for every value and every loop it holds.
    pub(super) fn named_anew(&mut self, stmt: &Arc<Statement>) -> Arc<Statement> {
        let held = Body::new(vec![stmt.clone()]);
        let bound = held.defined().iter().chain(held.axis_names());
        let mut bound: Vec<Name> = bound.copied().collect();
        bound.sort();
        let names = (bound.into_iter())
            .map(|name| (name, self.fresh(name)))
            .collect();
        Statement::rename(stmt, &names)
    }

    /// Ties each loop of `body` to the coordinates of the buffers it moves along, and of the subroutines it is called
    /// along: an index that is the loop and a number.
    pub(super) fn tie(&mut self, body: &Body) {
        for stmt in body.iter_stmts() {
            let (buffer, index) = match &*stmt {
                Statement::Load(load) => (load.input, &load.index),
                Statement::Write(write) => (write.output, &write.index),
                // A call reads the value of its subroutine at its arguments, as a load reads a buffer at its index.
                Statement::Call(call) if call.target.seed.is_none() && call.recur.is_none() => {
                    (call.target.0.name, &call.args)
                }
                _ => continue,
            };
            for (place, entry) in index.iter().enumerate() {
                let Some(sum) = Affine::of(entry, &|_| true) else {
                    continue;
                };
                if let [(name, 1)] = sum.terms.iter().collect::<Vec<_>>()[..] {
                    (self.axes).join(&Tied::Coordinate(buffer, place), &Tied::Loop(*name));
                }
            }
        }
    }
}

/// The names `stmt` gives the statements behind it in its scope.
fn given(stmt: &Statement) -> Vec<Name> {
    match stmt {
        Statement::Loop(l) => l.body.escaping_states().into_iter().collect(),
        Statement::Cond(c) => {
            let sides = [c.body.escaping_states(), c.else_body.escaping_states()];
            sides.into_iter().flatten().collect()
        }
        _ => stmt.defines(),
    }
}

/// The names `body` reads where nothing binds them: the names of its sizes, and every name read out of its scope.
fn unbound(body: &Body) -> HashSet<Name> {
    fn walk(body: &Body, bound: &mut HashMap<Name, usize>, out: &mut HashSet<Name>) {
        fn bind(names: &[Name], bound: &mut HashMap<Name, usize>) {
            for name in names {
                *bound.entry(*name).or_default() += 1;
            }
        }
        fn end(names: &[Name], bound: &mut HashMap<Name, usize>) {
            for name in names {
                if let Some(count) = bound.get_mut(name) {
                    *count -= 1;
                }
            }
        }
        let mut here: Vec<Name> = Vec::new();
        for stmt in body.stmts() {
            let reads = stmt.own_expressions();
            let reads = (reads.iter().flat_map(|e| e.free_vars())).chain(stmt.deps());
            out.extend(reads.filter(|name| bound.get(name).is_none_or(|count| *count == 0)));
            for inner in stmt.nested() {
                // A fold is there from its start: a trip may read what the trip before left.
                let within: Vec<Name> = (stmt.binds_axes().into_iter())
                    .chain(match &**stmt {
                        Statement::Loop(_) => given(stmt),
                        _ => Vec::new(),
                    })
                    .collect();
                bind(&within, bound);
                walk(&inner, bound, out);
                end(&within, bound);
            }
            let gives = given(stmt);
            bind(&gives, bound);
            here.extend(gives);
        }
        end(&here, bound);
    }
    let mut out = HashSet::new();
    walk(body, &mut HashMap::new(), &mut out);
    out
}

/// How often a fold of `body`, a kernel with a name of its own for each loop and each value, stands in a loop it does
/// not read: there it is computed again at every trip.
fn folds_again(body: &Body) -> usize {
    // The loops each name reads, itself or through what it is computed from. A fold may read what the trip before
    // left, so they are read until no name reads more.
    let mut reads: HashMap<Name, HashSet<Name>> = (body.axis_names().iter())
        .map(|axis| (*axis, HashSet::from([*axis])))
        .collect();
    let stmts = body.iter_stmts();
    let mut grew = true;
    while std::mem::take(&mut grew) {
        for stmt in stmts.iter() {
            let own = stmt.own_expressions();
            let own = own.iter().flat_map(|e| e.free_vars()).chain(stmt.deps());
            let read: HashSet<Name> = (own.filter_map(|name| reads.get(&name)))
                .flatten()
                .copied()
                .collect();
            for name in given(stmt) {
                let held = reads.entry(name).or_default();
                let before = held.len();
                held.extend(&read);
                grew |= held.len() > before;
            }
        }
    }
    fn walk(body: &Body, around: &mut Vec<Name>, reads: &HashMap<Name, HashSet<Name>>) -> usize {
        let mut again = 0;
        for stmt in body.stmts() {
            if matches!(&**stmt, Statement::Loop(l) if l.seed) {
                let unread = |fold: Name| {
                    around
                        .iter()
                        .filter(move |axis| !reads[&fold].contains(axis))
                };
                again += given(stmt).into_iter().flat_map(unread).count();
            }
            let axes = stmt.binds_axes();
            around.extend(&axes);
            again += (stmt.nested().iter())
                .map(|inner| walk(inner, around, reads))
                .sum::<usize>();
            around.truncate(around.len() - axes.len());
        }
        again
    }
    walk(body, &mut Vec::new(), &reads)
}

/// Gives each loop, each value and each fold of a kernel a name of its own: two scopes may use one name, and joined
/// they are one scope.
struct Apart<'a> {
    reading: &'a mut Reading,
    seen: HashSet<Name>,
    /// The name each name goes by where the walk stands, for those that go by another.
    now: HashMap<Name, Name>,
    /// The folds of the loops around, which every update of them goes on with.
    folds: HashSet<Name>,
}

impl Apart<'_> {
    /// Binds `name` anew where the walk stands: under its own name, the first time.
    fn bind(&mut self, name: Name) {
        if self.seen.insert(name) {
            self.now.remove(&name);
        } else {
            let fresh = self.reading.fresh(name);
            self.now.insert(name, fresh);
        }
    }

    fn scope(&mut self, body: &Body) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if nested.is_empty() {
                let held = reading_by(stmt, &self.now);
                for name in stmt.defines() {
                    if !(matches!(**stmt, Statement::Accum(_)) && self.folds.contains(&name)) {
                        self.bind(name);
                    }
                }
                let now = &self.now;
                out.push(Statement::rename_roles(&held, &|roles, name| {
                    now.get(&name)
                        .copied()
                        .filter(|_| roles.contains_any(DEFINING))
                }));
                continue;
            }
            // What the statement reads itself is read ahead of what it binds.
            let bare = with_bodies(stmt, vec![Body::empty(); nested.len()]);
            let head = reading_by(&bare, &self.now);
            let folds = self.folds.clone();
            if let Statement::Loop(l) = &**stmt {
                let mut states: Vec<Name> = l.body.escaping_states().into_iter().collect();
                states.sort();
                for name in states {
                    if l.seed && !self.folds.contains(&name) {
                        self.bind(name);
                    }
                    self.folds.insert(name);
                }
            }
            let around = self.now.clone();
            stmt.binds_axes()
                .into_iter()
                .for_each(|name| self.bind(name));
            let axes: HashMap<Name, Name> = (stmt.binds_axes().into_iter())
                .filter_map(|name| Some((name, *self.now.get(&name)?)))
                .collect();
            let within = self.now.clone();
            let bodies: Vec<Body> = (nested.iter())
                .map(|inner| {
                    self.now = within.clone();
                    self.scope(inner)
                })
                .collect();
            (self.now, self.folds) = (around, folds);
            let head = Statement::rename_roles(&head, &|roles, name| {
                axes.get(&name)
                    .copied()
                    .filter(|_| roles.contains_any(AXIS_NAME))
            });
            let same = bodies
                .iter()
                .zip(&nested)
                .all(|(one, other)| one.ptr_eq(other));
            out.push(match same && Arc::ptr_eq(&head, &bare) {
                true => stmt.clone(),
                false => with_bodies(&head, bodies),
            });
        }
        body.rebuilt(out)
    }

    fn of(body: &Body, reading: &mut Reading) -> Body {
        let mut apart = Apart {
            reading,
            seen: unbound(body),
            now: HashMap::new(),
            folds: HashSet::new(),
        };
        apart.scope(body)
    }
}

/// How a loop walks: how many trips it takes, and what its first one is without the number in it, or both its ends as
/// they are written. Two loops of one walk take the same trips, `start` further on for the one that starts later.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Walk {
    trips: String,
    from: String,
    unroll: bool,
    unrolled: bool,
}

/// A loop of a nest and what stands in it ahead of the next loop of the nest: all it holds, for the innermost.
pub(super) struct Link {
    pub l: Loop,
    pub ahead: Vec<Arc<Statement>>,
    walk: Walk,
    start: i64,
}

/// How `l` walks and the number its first trip is moved by. `None` for a loop that is not shared: it steps, or it is
/// a window.
fn walk(l: &Loop) -> Option<(Walk, i64)> {
    if l.step.is_some() || l.axis.window.is_some() {
        return None;
    }
    let held = l.walk();
    // A trip stored or chosen as a value is not reached by a sum put in its place: such a loop starts where it does.
    let as_value = |stmt: &Arc<Statement>| names_as_value(stmt, l.axis.name);
    let moves = !l.body.iter_stmts().iter().any(as_value);
    let trips = Affine::difference(&held.end, &held.start, &|_| true).filter(|_| moves);
    let (trips, from, start) = match (trips, Affine::of(&held.start, &|_| true)) {
        (Some(trips), Some(mut sum)) => {
            let start = std::mem::take(&mut sum.constant);
            (trips.expression().text(), sum.expression().text(), start)
        }
        // No number of trips is told: the two ends say it, as they are.
        _ => (held.end.text(), held.start.text(), 0),
    };
    let walk = Walk {
        trips,
        from,
        unroll: l.unroll,
        unrolled: l.unrolled,
    };
    Some((walk, start))
}

/// A statement of a scope, with what is read of it.
pub(super) struct Unit {
    pub stmt: Arc<Statement>,
    /// The names it gives the statements behind it, and those it reads from around it.
    pub gives: Vec<Name>,
    pub reads: Vec<Name>,
    pub loads: Vec<Name>,
    pub stores: Vec<Name>,
    /// The loops of its nest, from the outside in: each but the last holds values and the next loop alone.
    pub chain: Vec<Link>,
    /// Its loads and stores of the buffers something of its scope stores, and whether they are all it does to them.
    sites: Vec<Site>,
    told: bool,
}

impl Unit {
    fn of(stmt: &Arc<Statement>) -> Unit {
        let body = Body::new(vec![stmt.clone()]);
        let (loads, stores) = body.buffers().clone();
        Unit {
            stmt: stmt.clone(),
            gives: given(stmt),
            reads: free_names(stmt),
            loads,
            stores,
            chain: chain(stmt),
            sites: Vec::new(),
            told: true,
        }
    }

    /// Reads the loads and stores of `stored`, the buffers something of the scope stores.
    fn read_sites(&mut self, stored: &HashSet<Name>) {
        let touched = self.loads.iter().chain(&self.stores);
        if !touched.into_iter().any(|buffer| stored.contains(buffer)) {
            return;
        }
        let body = Body::new(vec![self.stmt.clone()]);
        let (mut loads, mut stores) = (Vec::new(), Vec::new());
        sites(&body, &mut Vec::new(), &mut loads, &mut stores);
        loads.extend(stores);
        loads.retain(|site| stored.contains(&site.buffer()));
        // A place that is a value the statement computes is another number at each trip, and says nothing here. So is
        // an access of several cells, or one inside a subroutine.
        let bound: HashSet<Name> = body.defined().iter().copied().collect();
        let plain = |site: &Site| {
            let one = match &*site.stmt {
                Statement::Load(load) => load.names.len() == 1,
                Statement::Write(write) => write.values.len() == 1,
                _ => false,
            };
            let ends = site.loops().map(|l| l.walk());
            let ends = ends.flat_map(|walk| [walk.start, walk.end]);
            let read = site.index().iter().cloned().chain(ends);
            one && !read
                .into_iter()
                .any(|e| e.free_vars().iter().any(|name| bound.contains(name)))
        };
        self.told = loads.iter().all(plain)
            && body.iter_stmts().iter().all(|stmt| {
                let touched = [stmt.external_reads(), stmt.external_writes()].concat();
                matches!(&**stmt, Statement::Load(_) | Statement::Write(_))
                    || !stmt.nested().is_empty()
                    || !touched.iter().any(|buffer| stored.contains(buffer))
            });
        self.sites = loads;
    }

    /// Whether the loop at `depth` of the nest may stand outside those around it.
    fn may_lead(&self, depth: usize) -> bool {
        if depth == 0 {
            return true;
        }
        let (over, moved) = (&self.chain[..depth], &self.chain[depth].l);
        // Its range is the same wherever it stands: it reads none of them, and no value that stands in them.
        let ends = moved.walk();
        let ends = [ends.start.free_vars(), ends.end.free_vars()].concat();
        let stands_in = |link: &Link| {
            let held = Body::new(link.ahead.clone());
            ends.iter()
                .any(|name| *name == link.l.axis.name || held.defined().contains(name))
        };
        if over.iter().any(stands_in) || !self.told {
            return false;
        }
        // The trips of a fold may be taken in any order, where no trip reads what the ones before it left.
        let folds = &self.chain[0].l.body;
        let any_order = folds.accums().iter().all(|held| match &**held.stmt() {
            Statement::Accum(accum) if self.gives.contains(&accum.name) => {
                let info = accum.op.known().map(Operation::info);
                info.is_some_and(|info| info.associative && info.commutative)
                    && accum.base.is_none()
                    && !accum.value.reads(accum.name)
            }
            _ => true,
        });
        let carries = |link: &Link| reads_a_fold_of(&link.l.body, link.l.axis.name);
        if !any_order || over.iter().any(carries) || carries(&self.chain[depth]) {
            return false;
        }
        // Two trips at one cell, one of them a store, change places where the loops around say one order and the loop
        // that moves the other. A value ahead of the loop is computed again at each of its trips.
        let loops: Vec<Name> = over.iter().map(|link| link.l.axis.name).collect();
        let within = |site: &Site| site.loops().any(|l| l.axis.name == moved.axis.name);
        let stored = |buffer: Name| self.stores.contains(&buffer);
        let own = || self.sites.iter().filter(|site| stored(site.buffer()));
        own().all(within)
            && own().all(|one| {
                own().filter(|other| meet(one, other)).all(|other| {
                    let pair = Pair::of(one, other);
                    let cases = (0..loops.len()).map(|turn| {
                        let same = loops[..turn]
                            .iter()
                            .map(|name| at_once(*name, Operation::Equal));
                        let turns = at_once(loops[turn], Operation::Less);
                        all(same.chain([turns]).collect())
                    });
                    let none = Expression::literal(Num::Bool(false), LitType::Bool);
                    let ahead = cases.fold(none, |held, case| {
                        Expression::binary(Operation::LogicalOr, held, case)
                    });
                    let back = at_once(moved.axis.name, Operation::Greater);
                    never(&pair, vec![ahead, back])
                })
            })
    }

    /// Whether the loop at `depth` of the nest, brought outside those around it, computes a fold of theirs again.
    fn repeats_a_fold(&self, depth: usize) -> bool {
        let mut ahead = self.chain[..depth].iter().flat_map(|link| &link.ahead);
        ahead.any(|stmt| !stmt.nested().is_empty())
    }

    /// The loop at `depth` of the nest, brought outside those around it, which keep the values that stand in them.
    fn led_by(&self, depth: usize) -> Loop {
        let moved = &self.chain[depth].l;
        let inside = (self.chain[..depth].iter().enumerate().rev()).fold(
            moved.body.clone(),
            |body, (at, link)| {
                let held = link.ahead.iter().chain(body.stmts()).cloned().collect();
                // The outermost loop of a fold over several starts it, whichever that is.
                let seed = self.chain[at + 1].l.seed;
                Body::new(vec![Arc::new(Statement::Loop(Loop {
                    body: Body::new(held),
                    seed,
                    ..link.l.clone()
                }))])
            },
        );
        Loop {
            body: inside,
            seed: self.chain[0].l.seed,
            ..moved.clone()
        }
    }
}

/// The test of the trip of one site along the loop `name` against that of the other, which goes by its later name.
fn at_once(name: Name, by: Operation) -> Expression {
    let (here, there) = (Expression::var(&name), Expression::var(&later(name)));
    Expression::binary(by, here, there)
}

/// Whether two sites are of one buffer, and one of them stores it.
fn meet(one: &Site, other: &Site) -> bool {
    let stores = |site: &Site| matches!(&*site.stmt, Statement::Write(_));
    one.buffer() == other.buffer() && (stores(one) || stores(other))
}

/// Whether the two sites of `pair` are told to be at one cell in no two trips where every test of `also` holds.
fn never(pair: &Pair, also: Vec<Expression>) -> bool {
    let tests = pair.met.iter().cloned().chain(also).collect();
    presburger::somewhere(&all(tests), &[], &pair.ctx) == Some(false)
}

/// The loops of the nest `stmt` is, from the outside in; none where it is no loop that may be shared.
///
/// A loop is the next one of the nest where it is the last statement of the one around it, and what stands ahead of it
/// there are values: they may be computed again inside it. A fold of the nest is started by its outermost loop.
fn chain(stmt: &Arc<Statement>) -> Vec<Link> {
    let mut out: Vec<Link> = Vec::new();
    let mut next = Some(stmt.clone());
    while let Some(stmt) = next.take() {
        let Statement::Loop(l) = &*stmt else {
            break;
        };
        let Some((walk, start)) = walk(l) else {
            break;
        };
        let mut ahead = l.body.stmts().to_vec();
        if let Some(last) = ahead.last().cloned()
            && let Statement::Loop(inner) = &*last
            && goes_on(l, inner, &ahead[..ahead.len() - 1])
        {
            ahead.pop();
            next = Some(last);
        }
        out.push(Link {
            l: l.clone(),
            ahead,
            walk,
            start,
        });
    }
    out
}

/// Whether `stmt` computes a value and does nothing else: it stores nothing, and it goes on with no fold of the loops
/// around it. So it may be computed again wherever what it reads is there.
pub(super) fn is_value(stmt: &Statement) -> bool {
    let folds = match stmt {
        Statement::Accum(_) | Statement::Init(_) => true,
        Statement::Loop(l) => !l.seed,
        Statement::Cond(_) => !given(stmt).is_empty(),
        _ => false,
    };
    !folds && !stmt.has_side_effects()
}

/// Whether `inner` is the next loop of a nest in `l`, behind the statements `ahead` of it there.
fn goes_on(l: &Loop, inner: &Loop, ahead: &[Arc<Statement>]) -> bool {
    let states = inner.body.escaping_states();
    let does = !states.is_empty() || !inner.body.writes().is_empty();
    does && (states.is_empty() || !inner.seed)
        && l.body.escaping_states() == states
        && walk(inner).is_some()
        && ahead.iter().all(|stmt| is_value(stmt))
}

/// What a unit waits for another unit on.
enum Wait {
    /// A name: a total, a value. It is there once the other has run whole.
    Name,
    /// Cells of a buffer: the two may still run trip by trip.
    Cells,
}

/// The statements of one scope and what each waits on: every unit ahead of it that gives a name it reads or gives, or
/// reads a name it gives, or that is at one cell with it where one of the two stores it.
pub(super) struct Scope {
    pub units: Vec<Unit>,
    waits: Vec<Vec<(usize, Wait)>>,
}

impl Scope {
    pub(super) fn of(stmts: &[Arc<Statement>]) -> Scope {
        let mut units: Vec<Unit> = stmts.iter().map(Unit::of).collect();
        let stored: HashSet<Name> = units.iter().flat_map(|unit| unit.stores.clone()).collect();
        let (mut gives, mut reads) = (HashMap::new(), HashMap::new());
        let mut touched: HashMap<Name, Vec<usize>> = HashMap::new();
        let mut waits: Vec<Vec<(usize, Wait)>> = Vec::with_capacity(units.len());
        for (at, unit) in units.iter_mut().enumerate() {
            unit.read_sites(&stored);
            let mut on: Vec<usize> = Vec::new();
            for name in unit.reads.iter().chain(&unit.gives) {
                on.extend(gives.get(name).into_iter().flatten());
            }
            for name in &unit.gives {
                on.extend(reads.get(name).into_iter().flatten());
            }
            for (names, by) in [(&unit.gives, &mut gives), (&unit.reads, &mut reads)] {
                for name in names {
                    by.entry(*name).or_insert_with(Vec::new).push(at);
                }
            }
            on.sort();
            on.dedup();
            let on = on.into_iter().filter(|other| *other != at);
            waits.push(on.map(|other| (other, Wait::Name)).collect());
        }
        for (at, unit) in units.iter().enumerate() {
            let own: HashSet<Name> = (unit.loads.iter().chain(&unit.stores))
                .copied()
                .filter(|buffer| stored.contains(buffer))
                .collect();
            let ahead: HashSet<usize> = (own.iter())
                .flat_map(|buffer| touched.get(buffer).into_iter().flatten().copied())
                .collect();
            for other in ahead {
                if at_one_cell(&units[other], unit) {
                    waits[at].push((other, Wait::Cells));
                }
            }
            for buffer in own {
                touched.entry(buffer).or_default().push(at);
            }
        }
        Scope { units, waits }
    }

    /// Whether the loop at depth `m` of the unit `one` and the one at depth `n` of `other`, which waits on it for
    /// `wait`, may be one loop.
    fn may_share(&self, (one, m): (usize, usize), (other, n): (usize, usize), wait: &Wait) -> bool {
        let (one, other) = (&self.units[one], &self.units[other]);
        matches!(wait, Wait::Cells)
            && one.told
            && other.told
            && !crossed((one, &one.chain[m]), (other, &other.chain[n]))
    }

    /// The units `pick` gives a loop of, by its depth, in groups of several that are one loop each. The first group a unit may be of takes it, so of one kind of loop there are as few as there can be (Kennedy and
    /// McKinley's typed fusion): a group is behind every group that something between the two waits on. Of as few groups
    /// each unit stands with its own kind where it may ([`Scope::with_their_kind`]).
    fn groups(&self, pick: &dyn Fn(usize) -> Option<usize>) -> Vec<Vec<(usize, usize)>> {
        let mut groups: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut seeds: Vec<Option<bool>> = Vec::new();
        let mut picked: Vec<Option<(usize, usize)>> = Vec::with_capacity(self.units.len());
        // The first group each unit may be of by what it waits on, and the first a unit that waits on it whole may be.
        let mut first: Vec<usize> = Vec::with_capacity(self.units.len());
        let mut behind: Vec<usize> = Vec::with_capacity(self.units.len());
        for (at, unit) in self.units.iter().enumerate() {
            let depth = pick(at);
            let (mut from, mut least) = (0, 0);
            for (other, wait) in &self.waits[at] {
                match (depth, picked[*other]) {
                    (Some(n), Some((group, m))) if self.may_share((*other, m), (at, n), wait) => {
                        from = from.max(first[*other]);
                        least = least.max(group);
                    }
                    _ => from = from.max(behind[*other]),
                }
            }
            first.push(from);
            let Some(depth) = depth else {
                picked.push(None);
                behind.push(from);
                continue;
            };
            // One loop starts the folds it holds or goes on with them, and not some of each.
            let seed = (!unit.gives.is_empty()).then_some(unit.chain[0].l.seed);
            let fits = |group: &usize| {
                let held: Option<bool> = seeds[*group];
                seed.is_none() || held.is_none() || seed == held
            };
            let group = (from.max(least)..groups.len())
                .find(fits)
                .unwrap_or(groups.len());
            if group == groups.len() {
                groups.push(Vec::new());
                seeds.push(None);
            }
            groups[group].push((at, depth));
            seeds[group] = seeds[group].or(seed);
            picked.push(Some((group, depth)));
            behind.push(group + 1);
        }
        let own = self.with_their_kind(&picked, groups.len());
        let mut groups = own.unwrap_or(groups);
        groups.retain(|group| group.len() > 1);
        groups
    }

    /// The groups of `picked`, `count` of them, with each unit that may stand in several in the first that holds a unit
    /// of its own kind, a store with stores and a fold with folds; `None` where the pick stands as it is. A fold and
    /// the store of what it gives wait on each other, so a store beside the fold parts the outputs of a kernel. It is
    /// a pick between as few groups, and keeps no two loops apart that were one group more.
    fn with_their_kind(
        &self,
        picked: &[Option<(usize, usize)>],
        count: usize,
    ) -> Option<Vec<Vec<(usize, usize)>>> {
        let share = |(one, m): (usize, usize), (other, n): (usize, usize)| {
            let mut waits = self.waits[other].iter().filter(|(on, _)| *on == one);
            waits.all(|(_, wait)| self.may_share((one, m), (other, n), wait))
        };
        // The last group each unit may be of, and for one of no group the first behind it.
        let mut last: Vec<usize> = vec![count; self.units.len()];
        for at in (0..self.units.len()).rev() {
            if let Some((group, _)) = picked[at] {
                last[at] = last[at].min(count - 1).max(group);
            }
            for on in self.waits[at].iter().map(|(on, _)| *on) {
                let bound = match (picked[on], picked[at]) {
                    (Some((_, m)), Some((_, n))) if share((on, m), (at, n)) => last[at],
                    (Some(_), _) => last[at].checked_sub(1)?,
                    (None, _) => last[at],
                };
                last[on] = last[on].min(bound);
            }
        }
        let of_a_fold = |at: usize| !self.units[at].gives.is_empty();
        let mut kinds: Vec<HashSet<bool>> = vec![HashSet::new(); count];
        for (at, held) in picked.iter().enumerate() {
            if let Some((group, _)) = held
                && last[at] == *group
            {
                kinds[*group].insert(of_a_fold(at));
            }
        }
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); count];
        let mut seeds: Vec<Option<bool>> = vec![None; count];
        let mut first: Vec<usize> = vec![0; self.units.len()];
        for at in 0..self.units.len() {
            for on in self.waits[at].iter().map(|(on, _)| *on) {
                let bound = match (picked[on], picked[at]) {
                    (Some((_, m)), Some((_, n))) if share((on, m), (at, n)) => first[on],
                    (Some(_), _) => first[on] + 1,
                    (None, _) => first[on],
                };
                first[at] = first[at].max(bound);
            }
            let Some((group, depth)) = picked[at] else {
                continue;
            };
            let may = first[at]..=last[at];
            let own = may.clone().find(|to| kinds[*to].contains(&of_a_fold(at)));
            let to = own.unwrap_or(group.max(first[at]));
            let seed = of_a_fold(at).then_some(self.units[at].chain[0].l.seed);
            let fits = seed.is_none() || seeds[to].is_none() || seed == seeds[to];
            if !may.contains(&to) || !fits {
                return None;
            }
            seeds[to] = seeds[to].or(seed);
            kinds[to].insert(of_a_fold(at));
            groups[to].push((at, depth));
            first[at] = to;
        }
        Some(groups)
    }

    /// The statements of the scope with each of `made` in place of the units it is made of, each behind what it
    /// waits on; those of `gone` that are of no such statement go. `None` where two wait on each other.
    pub(super) fn placed(
        &self,
        made: Vec<(Vec<usize>, Arc<Statement>)>,
        gone: &HashSet<usize>,
    ) -> Option<Vec<Arc<Statement>>> {
        // What stands in for each unit: itself, the statement made of it, or both where it stays beside a copy.
        let count = self.units.len();
        let mut nodes: Vec<Vec<usize>> = (0..count)
            .map(|at| {
                if gone.contains(&at) {
                    Vec::new()
                } else {
                    vec![at]
                }
            })
            .collect();
        let mut first: Vec<usize> = (0..count).collect();
        for (place, (of, _)) in made.iter().enumerate() {
            of.iter().for_each(|at| nodes[*at].push(count + place));
            first.push(of.iter().copied().min()?);
        }
        let mut waits: Vec<HashSet<usize>> = vec![HashSet::new(); first.len()];
        let on = |at: usize| self.waits[at].iter().flat_map(|(other, _)| &nodes[*other]);
        for at in (0..count).filter(|at| !gone.contains(at)) {
            waits[at].extend(on(at));
        }
        for (place, (of, _)) in made.iter().enumerate() {
            waits[count + place].extend(of.iter().flat_map(|at| on(*at)));
            waits[count + place].remove(&(count + place));
            of.iter().for_each(|at| {
                waits[count + place].remove(at);
            });
        }
        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); first.len()];
        for (at, waits) in waits.iter().enumerate() {
            waits.iter().for_each(|on| readers[*on].push(at));
        }
        let mut left: Vec<usize> = waits.iter().map(HashSet::len).collect();
        let stands = |at: &usize| *at >= count || !gone.contains(at);
        let mut ready: BinaryHeap<Reverse<(usize, usize)>> = (0..first.len())
            .filter(|at| left[*at] == 0 && stands(at))
            .map(|at| Reverse((first[at], at)))
            .collect();
        let mut out = Vec::with_capacity(first.len());
        while let Some(Reverse((_, at))) = ready.pop() {
            out.push(match at.checked_sub(count) {
                Some(place) => made[place].1.clone(),
                None => self.units[at].stmt.clone(),
            });
            for reader in &readers[at] {
                left[*reader] -= 1;
                if left[*reader] == 0 {
                    ready.push(Reverse((first[*reader], *reader)));
                }
            }
        }
        (out.len() == (0..first.len()).filter(stands).count()).then_some(out)
    }

    /// The scope with some loops of it made one, or `None` where no two of them may be.
    fn joined(&self, reading: &mut Reading) -> Option<Vec<Arc<Statement>>> {
        if let Some(out) = one_loop(self, reading) {
            return Some(out);
        }
        let groups = self.to_share(&reading.axes)?;
        self.with_groups(&groups, reading)
    }

    /// The first groups of loops found that are one loop each, `None` where no two loops may be one.
    fn to_share(&self, axes: &Classes<Tied>) -> Option<Vec<Vec<(usize, usize)>>> {
        // The kinds of loop of the scope: those an index ties ahead of those that only walk alike, of each those that
        // stand outside no fold of their nests first, and of these the one that most units have.
        for (by_ties, repeats) in [(true, false), (true, true), (false, false), (false, true)] {
            let tied = |link: &Link| axes.of(&Tied::Loop(link.l.axis.name));
            let kind = |link: &Link| (link.walk.clone(), by_ties.then(|| tied(link)));
            let mut kinds: HashMap<_, (usize, usize)> = HashMap::new();
            for unit in &self.units {
                let mut own = HashSet::new();
                for held in unit
                    .chain
                    .iter()
                    .map(kind)
                    .filter(|held| own.insert(held.clone()))
                {
                    let place = kinds.len();
                    kinds.entry(held).or_insert((0, place)).0 += 1;
                }
            }
            let mut kinds: Vec<_> = kinds.into_iter().filter(|(_, held)| held.0 > 1).collect();
            kinds.sort_by_key(|(_, (count, place))| (Reverse(*count), *place));
            for (wanted, _) in kinds {
                let groups = self.groups(&|at| {
                    let unit = &self.units[at];
                    let mut depths = 0..unit.chain.len();
                    let depth = depths
                        .find(|depth| kind(&unit.chain[*depth]) == wanted && unit.may_lead(*depth));
                    depth.filter(|depth| repeats || !unit.repeats_a_fold(*depth))
                });
                if !groups.is_empty() {
                    return Some(groups);
                }
            }
        }
        // A nest with several loops of one walk was asked for the first of them alone: two nests may share another.
        for (at, unit) in self.units.iter().enumerate() {
            for (n, link) in unit.chain.iter().enumerate() {
                for (other, ahead) in self.units[..at].iter().enumerate() {
                    let alike = |held: &&Link| held.walk == link.walk;
                    let count = |unit: &Unit| unit.chain.iter().filter(alike).count();
                    if count(ahead) == 0 || count(ahead) + count(unit) < 3 {
                        continue;
                    }
                    for m in (0..ahead.chain.len()).filter(|m| alike(&&ahead.chain[*m])) {
                        let groups = self.pair_shared([(other, m), (at, n)]);
                        if groups.is_some() {
                            return groups;
                        }
                    }
                }
            }
        }
        None
    }

    /// The loops of `pair`, each of a unit at a depth, as the one group there is, where the two may be one loop.
    pub(super) fn pair_shared(
        &self,
        pair: [(usize, usize); 2],
    ) -> Option<Vec<Vec<(usize, usize)>>> {
        let [(one, m), (other, n)] = pair;
        let ahead = [(one, m, other, n), (other, n, one, m)];
        let may = ahead.into_iter().all(|(on, m, at, n)| {
            let mut waits = self.waits[at].iter().filter(|(held, _)| *held == on);
            waits.all(|(_, wait)| self.may_share((on, m), (at, n), wait))
        });
        let walk = |(at, depth): (usize, usize)| &self.units[at].chain[depth].walk;
        let leads = |(at, depth): &(usize, usize)| self.units[*at].may_lead(*depth);
        if !may || walk(pair[0]) != walk(pair[1]) || !pair.iter().all(leads) {
            return None;
        }
        let depth = |at: usize| pair.iter().find(|held| held.0 == at).map(|held| held.1);
        Some(self.groups(&depth)).filter(|groups| !groups.is_empty())
    }

    /// The scope with each of `groups` as one loop.
    pub(super) fn with_groups(
        &self,
        groups: &[Vec<(usize, usize)>],
        reading: &mut Reading,
    ) -> Option<Vec<Arc<Statement>>> {
        let gone = groups.iter().flatten().map(|(at, _)| *at).collect();
        let of = |group: &Vec<(usize, usize)>| group.iter().map(|(at, _)| *at).collect();
        let made = groups.iter().map(|group| (of(group), self.as_one(group)));
        let out = self.placed(made.collect(), &gone);
        debug_assert!(out.is_some(), "groups of loops that wait on each other");
        for group in groups {
            let name = |(at, depth): &(usize, usize)| {
                Tied::Loop(self.units[*at].chain[*depth].l.axis.name)
            };
            (group[1..].iter()).for_each(|held| reading.axes.join(&name(&group[0]), &name(held)));
        }
        out
    }

    /// The loops of `group`, each a unit's at a depth, as one loop: the first one's, which holds what each held.
    fn as_one(&self, group: &[(usize, usize)]) -> Arc<Statement> {
        let led = |(at, depth): &(usize, usize)| self.units[*at].led_by(*depth);
        let link = |(at, depth): &(usize, usize)| &self.units[*at].chain[*depth];
        let first = led(&group[0]);
        let mut stmts = first.body.stmts().to_vec();
        for held in &group[1..] {
            let l = led(held);
            let names = HashMap::from([(l.axis.name, first.axis.name)]);
            let further = link(held).start - link(&group[0]).start;
            let moved = HashMap::from([(
                first.axis.name,
                moved_by(&Expression::var(&first.axis.name), further),
            )]);
            stmts.extend(l.body.stmts().iter().map(|stmt| {
                let stmt = Statement::rename(stmt, &names);
                match further {
                    0 => stmt,
                    _ => Statement::substitute(&stmt, &moved),
                }
            }));
        }
        // The loop starts its folds as the loops that fold did, which are of one mind.
        let folds = group
            .iter()
            .find(|(at, _)| !self.units[*at].gives.is_empty());
        let seed = folds.map_or(first.seed, |(at, _)| self.units[*at].chain[0].l.seed);
        Arc::new(Statement::Loop(Loop {
            body: Body::new(stmts),
            seed,
            ..first
        }))
    }
}

/// `e` and a number.
fn moved_by(e: &Expression, by: i64) -> Expression {
    let sum = Expression::binary(Operation::Add, e.clone(), Expression::int(by));
    sum.simplify(&SimplifyCtx::empty()).unwrap_or(sum)
}

/// Whether two units are at one cell of a buffer one of them stores, as far as is told.
fn at_one_cell(one: &Unit, other: &Unit) -> bool {
    !(one.told && other.told)
        || (one.sites.iter()).any(|here| {
            let mut meets = other.sites.iter().filter(|there| meet(here, there));
            meets.any(|there| !never(&Pair::of(here, there), Vec::new()))
        })
}

/// Whether a later trip of the loop `m` of `one` is at a cell with an earlier trip of the loop `n` of `other`, a unit
/// behind it, where one of the two stores the cell: as one loop they would change places.
fn crossed((one, m): (&Unit, &Link), (other, n): (&Unit, &Link)) -> bool {
    let here = Expression::var(&m.l.axis.name);
    let there = Expression::var(&later(n.l.axis.name));
    // The trips are counted from the first of each loop.
    let there = moved_by(&there, m.start - n.start);
    let back = Expression::binary(Operation::Greater, here, there);
    (one.sites.iter()).any(|site| {
        let mut meets = other.sites.iter().filter(|held| meet(site, held));
        meets.any(|held| !never(&Pair::of(site, held), vec![back.clone()]))
    })
}

/// `body` with its loops shared, in this scope and in every one inside it.
fn shared(body: &Body, reading: &mut Reading) -> Body {
    let mut out = body.clone();
    loop {
        while out
            .stmts()
            .iter()
            .filter(|stmt| !stmt.nested().is_empty() || stmt.has_side_effects())
            .count()
            > 1
        {
            let Some(next) = Scope::of(out.stmts()).joined(reading) else {
                break;
            };
            out = Body::new(next);
        }
        // A scope inside that is one loop now may give this one a loop to share.
        let inner = out.map_each(&mut |stmt| {
            let nested = stmt.nested();
            match nested.is_empty() {
                true => stmt.clone(),
                false => with_bodies(
                    stmt,
                    nested.iter().map(|inner| shared(inner, reading)).collect(),
                ),
            }
        });
        if inner.ptr_eq(&out) {
            return out;
        }
        out = inner;
    }
}

/// `body`, a kernel of Loop IR, with every loop shared that may be, no value in a loop it does not read, and no name
/// two loops have; `body` itself where that is what it is. An error where the body it made reads a name out of the
/// scope that binds it, which is a fault here and never the kernel's.
pub(super) fn loops_shared(body: &Body) -> Result<Body> {
    let of_a_kernel = |stmt: &Arc<Statement>| stmt.layer() == Layer::Shared;
    if !body.iter_stmts().iter().all(of_a_kernel) {
        return Ok(body.clone());
    }
    let written = as_written(body)?;
    // Along the values it computes more than once a kernel may share more ([`along`]).
    Ok(along::along_calls(body, &written)?.unwrap_or(written))
}

/// [`loops_shared`] of a kernel as it is written.
fn as_written(body: &Body) -> Result<Body> {
    let mut taken: HashSet<Name> = HashSet::new();
    for stmt in body.iter_stmts() {
        taken.extend(stmt.names());
        taken.extend(stmt.external_reads());
        taken.extend(stmt.external_writes());
    }
    let mut reading = Reading {
        axes: Classes(BTreeMap::new()),
        taken,
    };
    let apart = Apart::of(body, &mut reading);
    reading.tie(&apart);
    // Moved out first, a sum stands beside the loop that repeated it, and may share a loop there. A loop brought
    // outside a nest stands around values that do not read it, so they are moved out behind the sharing too.
    let mut out = apart;
    loop {
        let moved = work_moved_out(&out);
        (reading.taken).extend(moved.iter_stmts().iter().flat_map(|stmt| stmt.defines()));
        let next = shared(&moved, &mut reading);
        if next != out {
            out = next;
            continue;
        }
        // With nothing left to share as it is, a loop may be the blocks of another. What follows the blocks alone then
        // leaves the loop of the places in one, ahead of what that loop may share.
        match blocks_shared(&out, &mut reading) {
            Some(next) => out = next,
            None => break,
        }
    }
    let known = unbound(body);
    if let Some(name) = unbound(&out).iter().find(|name| !known.contains(name)) {
        return Err(Error::Value(format!(
            "a kernel with its loops shared reads {name} out of the scope that binds it"
        )));
    }
    Ok(out)
}

mod along;
#[cfg(test)]
mod tests;
