//! Whether every load of a cell the kernel stores stands behind the store of that cell.
//!
//! A load of a cell the kernel stores reads what the kernel stores there, wherever the store stands. Run as written,
//! that holds where the store of the cell is a step ahead of the load, a step being one trip of one statement. So
//! for each load and each store of one buffer the decision of whole-number tests is asked: is there a trip of the
//! load and a trip of the store, at one cell, with the store in the same step or a later one?
//!
//! Where there is none for every pair, the kernel as written computes what it says. Where a store follows its load
//! in later trips alone, a loop the two share is turned, which keeps what each cell holds, and the question is asked
//! again. Where that does not mend it the kernel is an error by name: compiled as written it would store another
//! value than the one it is known by.
//!
//! A cell that depends on itself is read as it was written, and so is a load of it. That is told here of a store
//! whose value reads a load of its own cell in the same step, an update in place; no pair of such a store is asked.
//! A longer cycle is not told, and is an error. The loads inside a subroutine are not read.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{extend_simplify_ctx, with_bodies};
use crate::axis::Axis;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, LitType, Num, SimplifyCtx, presburger};
use crate::statement::*;
use crate::{Error, Name, Result};

/// A block around a site: its place among the statements of its scope, which of its bodies holds the site, and
/// the block.
type Around = (usize, usize, Arc<Statement>);

/// A load or a store with the blocks around it, from the outside in, and its place in its own scope.
struct Site {
    stmt: Arc<Statement>,
    around: Vec<Around>,
    place: usize,
}

impl Site {
    fn buffer(&self) -> Name {
        match &*self.stmt {
            Statement::Load(load) => load.input,
            Statement::Write(write) => write.output,
            _ => unreachable!("a site is a load or a store"),
        }
    }

    fn index(&self) -> &[Expression] {
        match &*self.stmt {
            Statement::Load(load) => &load.index,
            Statement::Write(write) => &write.index,
            _ => unreachable!("a site is a load or a store"),
        }
    }

    /// The loops around the site, from the outside in.
    fn loops(&self) -> impl Iterator<Item = &Loop> {
        self.around
            .iter()
            .filter_map(|(_, _, block)| match &**block {
                Statement::Loop(l) => Some(l),
                _ => None,
            })
    }

    /// The statement of the kernel itself that holds the site.
    fn top(&self) -> usize {
        self.around
            .first()
            .map_or(self.place, |(place, _, _)| *place)
    }
}

fn sites(body: &Body, around: &mut Vec<Around>, loads: &mut Vec<Site>, stores: &mut Vec<Site>) {
    for (place, stmt) in body.stmts().iter().enumerate() {
        let site = || Site {
            stmt: stmt.clone(),
            around: around.clone(),
            place,
        };
        match &**stmt {
            Statement::Load(_) => loads.push(site()),
            Statement::Write(_) => stores.push(site()),
            _ => {
                for (which, inner) in stmt.nested().iter().enumerate() {
                    around.push((place, which, stmt.clone()));
                    sites(inner, around, loads, stores);
                    around.pop();
                }
            }
        }
    }
}

fn all(tests: Vec<Expression>) -> Expression {
    let holds = Expression::literal(Num::Bool(true), LitType::Bool);
    (tests.into_iter()).fold(holds, |held, test| {
        Expression::binary(Operation::LogicalAnd, held, test)
    })
}

/// The name a coordinate of the store's side goes by, beside the load's.
fn later(name: Name) -> Name {
    Name::new(&format!("{name}__stored"))
}

/// The pair of a load and a store of one buffer, read for the questions asked of it.
struct Pair<'a> {
    load: &'a Site,
    store: &'a Site,
    /// How many blocks the two share.
    shared: usize,
    /// One cell and inside every range, the store's coordinates under their own names.
    met: Vec<Expression>,
    ctx: SimplifyCtx,
}

impl<'a> Pair<'a> {
    fn of(load: &'a Site, store: &'a Site) -> Pair<'a> {
        let shared = (load.around.iter().zip(&store.around))
            .take_while(|(one, other)| {
                one.0 == other.0 && one.1 == other.1 && Arc::ptr_eq(&one.2, &other.2)
            })
            .count();
        let renamed = renamed_of(store);
        let mut ctx = SimplifyCtx::empty();
        let mut met = Vec::new();
        // A loop that states where it walks takes its trips between those ends.
        let mut inside = |at: Expression, l: &Loop, stored: bool| {
            if let Some((start, end)) = &l.range {
                let side = |end: &Expression| match stored {
                    true => end.substitute(&renamed),
                    false => end.clone(),
                };
                met.push(Expression::binary(
                    Operation::LessEqual,
                    side(start),
                    at.clone(),
                ));
                met.push(Expression::binary(Operation::Less, at, side(end)));
            }
        };
        for l in load.loops() {
            ctx = extend_simplify_ctx(&ctx, &l.axis);
            inside(Expression::var(l.axis.name.as_str()), l, false);
        }
        for l in store.loops() {
            let name = later(l.axis.name);
            ctx = extend_simplify_ctx(&ctx, &Axis::new(name.as_str(), l.axis.extent.clone(), None));
            inside(Expression::var(name.as_str()), l, true);
        }
        for (loaded, stored) in load.index().iter().zip(store.index()) {
            met.push(Expression::binary(
                Operation::Equal,
                loaded.clone(),
                stored.substitute(&renamed),
            ));
        }
        // A name neither side binds is one number of the kernel, the same at both.
        let far = crate::expr::Interval::new(-(1 << 40), 1 << 40);
        for name in met.iter().flat_map(Expression::free_vars) {
            if !ctx.ranges.contains_key(&name) {
                ctx = ctx.extend(name.as_str(), far, None);
            }
        }
        Pair {
            load,
            store,
            shared,
            met,
            ctx,
        }
    }

    /// The loops the two share, from the outside in.
    fn shared_loops(&self) -> Vec<&'a Loop> {
        (self.load.around[..self.shared].iter())
            .filter_map(|(_, _, block)| match &**block {
                Statement::Loop(l) => Some(l),
                _ => None,
            })
            .collect()
    }

    /// Whether the store stands behind the load where their blocks part: in a later statement of the scope the two
    /// share. `None` where they stand in two bodies of one block, which never run in one step.
    fn store_follows(&self) -> Option<bool> {
        let place = |site: &Site| match site.around.get(self.shared) {
            Some((place, which, _)) => (*place, Some(*which)),
            None => (site.place, None),
        };
        let (loaded, stored) = (place(self.load), place(self.store));
        match loaded.0 == stored.0 {
            true => None,
            false => Some(stored.0 > loaded.0),
        }
    }

    /// Whether the two meet at one cell with the store's trip of the loops they share in the given order to the
    /// load's: `later` a later trip, else the same one. `None` where it is not told.
    fn meet(&self, later_trip: bool) -> Option<bool> {
        if self.load.index().len() != self.store.index().len() {
            return None;
        }
        let pairs: Vec<(Expression, Expression)> = (self.shared_loops().iter())
            .map(|l| {
                let at = Expression::var(l.axis.name.as_str());
                (at, Expression::var(later(l.axis.name).as_str()))
            })
            .collect();
        let same = |upto: usize| {
            (pairs[..upto].iter()).map(|(at, stored)| {
                Expression::binary(Operation::Equal, at.clone(), stored.clone())
            })
        };
        let order = match later_trip {
            false => all(same(pairs.len()).collect()),
            true => {
                let cases = (0..pairs.len()).map(|turn| {
                    let mut held: Vec<Expression> = same(turn).collect();
                    let (at, stored) = &pairs[turn];
                    held.push(Expression::binary(
                        Operation::Less,
                        at.clone(),
                        stored.clone(),
                    ));
                    all(held)
                });
                let fails = Expression::literal(Num::Bool(false), LitType::Bool);
                cases.fold(fails, |held, case| {
                    Expression::binary(Operation::LogicalOr, held, case)
                })
            }
        };
        let mut tests = self.met.clone();
        tests.push(order);
        presburger::somewhere(&all(tests), &[], &self.ctx)
    }

    /// Whether the store may follow its load at one cell in the same step.
    fn in_one_step(&self) -> bool {
        self.store_follows() == Some(true) && self.meet(false) != Some(false)
    }
}

/// The coordinates of `site`'s loops under the names of the store's side.
fn renamed_of(site: &Site) -> HashMap<Name, Expression> {
    (site.loops())
        .map(|l| (l.axis.name, Expression::var(later(l.axis.name).as_str())))
        .collect()
}

/// Whether a statement of `body`, at any depth, reads a fold over `axis` that is not its own: a value one trip of
/// the loop over `axis` leaves for the next.
pub(crate) fn reads_a_fold_of(body: &Body, axis: Name) -> bool {
    let stmts = body.iter_stmts();
    let folds: HashSet<Name> = (stmts.iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Accum(a) if a.axes.is_empty() || a.axes.contains(&axis) => Some(a.name),
            _ => None,
        })
        .collect();
    !folds.is_empty()
        && stmts.iter().any(|stmt| {
            let own = match &**stmt {
                Statement::Accum(a) => Some(a.name),
                _ => None,
            };
            stmt.nested().is_empty()
                && (stmt.deps().into_iter())
                    .chain(stmt.own_expressions().iter().flat_map(|e| e.free_vars()))
                    .any(|name| folds.contains(&name) && Some(name) != own)
        })
}

/// The loads the value of each store is computed from, by the statements as they stand: a name is the value bound
/// last ahead of its reader, and a name bound inside a block ends with the block, but a fold's. A statement is told
/// by its object.
fn fed(body: &Body) -> HashMap<usize, HashSet<usize>> {
    type Bound = HashMap<Name, HashSet<usize>>;
    fn walk(body: &Body, bound: &mut Bound, out: &mut HashMap<usize, HashSet<usize>>) {
        for stmt in body.stmts() {
            let mut names = stmt.deps();
            for expression in stmt.own_expressions() {
                names.extend(expression.free_vars());
            }
            let mut read: HashSet<usize> = HashSet::new();
            for name in &names {
                read.extend(bound.get(name).into_iter().flatten().copied());
            }
            let at = Arc::as_ptr(stmt) as usize;
            match &**stmt {
                Statement::Load(load) => {
                    read.insert(at);
                    for name in load.names.iter() {
                        bound.insert(*name, read.clone());
                    }
                }
                Statement::Write(_) => out.entry(at).or_default().extend(read),
                Statement::Accum(accum) => bound.entry(accum.name).or_default().extend(read),
                _ => {
                    let nested = stmt.nested();
                    for name in stmt.defines() {
                        bound.insert(name, read.clone());
                    }
                    let axis = match &**stmt {
                        Statement::Loop(l) => Some(l.axis.name),
                        _ => None,
                    };
                    for inner in &nested {
                        let mut within = bound.clone();
                        walk(inner, &mut within, out);
                        // A trip of a loop reads what the trips before it folded. Where a statement reads such a
                        // fold the body is read again until no set grows: a value carried through three folds
                        // arrives on the third reading. Where none does, one reading says everything.
                        if axis.is_some_and(|axis| reads_a_fold_of(inner, axis)) {
                            let held = |within: &Bound, out: &HashMap<usize, HashSet<usize>>| {
                                within
                                    .values()
                                    .chain(out.values())
                                    .map(HashSet::len)
                                    .sum::<usize>()
                            };
                            let mut before = held(&within, out);
                            loop {
                                walk(inner, &mut within, out);
                                let after = held(&within, out);
                                if after == before {
                                    break;
                                }
                                before = after;
                            }
                        }
                        for state in inner.defined_states() {
                            if let Some(held) = within.get(state) {
                                bound
                                    .entry(*state)
                                    .or_default()
                                    .extend(held.iter().copied());
                            }
                        }
                    }
                }
            }
        }
    }
    let mut out = HashMap::new();
    walk(body, &mut HashMap::new(), &mut out);
    out
}

/// What is read of a kernel's loads and stores of the buffers it both loads and stores.
struct Read {
    loads: Vec<Site>,
    stores: Vec<Site>,
    fed: HashMap<usize, HashSet<usize>>,
}

impl Read {
    fn of(body: &Body) -> Read {
        let (mut loads, mut stores) = (Vec::new(), Vec::new());
        sites(body, &mut Vec::new(), &mut loads, &mut stores);
        let stored: HashSet<Name> = stores.iter().map(Site::buffer).collect();
        loads.retain(|load| stored.contains(&load.buffer()));
        let loaded: HashSet<Name> = loads.iter().map(Site::buffer).collect();
        stores.retain(|store| loaded.contains(&store.buffer()));
        let fed = match loads.is_empty() {
            true => HashMap::new(),
            false => fed(body),
        };
        Read { loads, stores, fed }
    }

    fn loads_of<'a>(&'a self, store: &Site) -> Vec<&'a Site> {
        let of_it = |load: &&Site| load.buffer() == store.buffer();
        self.loads.iter().filter(of_it).collect()
    }

    /// Whether `store` is an update in place: the value it stores reads a load of its own cell in the same step.
    /// Such a cell depends on itself, and is read as it was written.
    fn in_place(&self, store: &Site) -> bool {
        let none = HashSet::new();
        let fed = self
            .fed
            .get(&(Arc::as_ptr(&store.stmt) as usize))
            .unwrap_or(&none);
        self.loads_of(store).into_iter().any(|load| {
            fed.contains(&(Arc::as_ptr(&load.stmt) as usize)) && Pair::of(load, store).in_one_step()
        })
    }
}

/// The buffers a statement of the kernel itself updates in place, each with the place of that statement.
pub(super) fn updated_in_place(body: &Body) -> HashSet<(usize, Name)> {
    let read = Read::of(body);
    let updated = read.stores.iter().filter(|store| read.in_place(store));
    updated.map(|store| (store.top(), store.buffer())).collect()
}

/// A load that stands ahead of the store of its cell: the two as text, the statement of the kernel that holds the
/// load, and the loops a turn of which may put the load behind.
struct Ahead {
    load: String,
    store: String,
    top: usize,
    turns: Vec<Arc<Statement>>,
}

/// Whether `stmt` reads `name` as a value and in no expression: a store of it, a choice of it. Putting an
/// expression in the place of the name does not reach such a read.
pub(super) fn names_as_value(stmt: &Statement, name: Name) -> bool {
    match stmt {
        Statement::Write(write) => write.values.contains(&name),
        Statement::Select(choice) => choice.branches.iter().any(|branch| branch.value == name),
        _ => false,
    }
}

/// Whether the loop `block` may be turned: it runs its trips in any order where it folds nothing, holds no update
/// in place, and no statement of it reads its coordinate but in an expression.
fn may_turn(block: &Arc<Statement>, read: &Read) -> bool {
    let Statement::Loop(l) = &**block else {
        return false;
    };
    let named = (l.body.iter_stmts().iter()).any(|stmt| names_as_value(stmt, l.axis.name));
    let updated = read.stores.iter().any(|store| {
        store
            .around
            .iter()
            .any(|(_, _, around)| Arc::ptr_eq(around, block))
            && read.in_place(store)
    });
    l.axis.window.is_none()
        && !l.unroll
        && l.step.is_none()
        && l.body.defined_states().is_empty()
        && !named
        && !updated
}

fn ahead(body: &Body) -> Result<Option<Ahead>> {
    let read = Read::of(body);
    for store in &read.stores {
        if read.in_place(store) {
            continue;
        }
        for load in read.loads_of(store) {
            let pair = Pair::of(load, store);
            let in_one_step = pair.in_one_step();
            let in_a_later = !pair.shared_loops().is_empty() && pair.meet(true) != Some(false);
            if !(in_one_step || in_a_later) {
                continue;
            }
            let turns = match in_one_step {
                true => Vec::new(),
                false => (load.around[..pair.shared].iter())
                    .filter(|(_, _, block)| may_turn(block, &read))
                    .map(|(_, _, block)| block.clone())
                    .collect(),
            };
            return Ok(Some(Ahead {
                load: crate::text::print::statement_text(&load.stmt)?,
                store: crate::text::print::statement_text(&store.stmt)?,
                top: load.top(),
                turns,
            }));
        }
    }
    Ok(None)
}

/// `body` with the loop `turned` run from its last trip to its first: each statement of it at the trip that stands
/// as far from the other end.
fn turn(body: &Body, turned: &Arc<Statement>) -> Body {
    body.map_stmts(&mut |stmt| match &**stmt {
        Statement::Loop(l) if Arc::ptr_eq(stmt, turned) => {
            let at = Expression::var(l.axis.name.as_str());
            let ends = match &l.range {
                Some((start, end)) => {
                    Expression::binary(Operation::Add, start.clone(), end.clone())
                }
                None => l.axis.extent.expression.clone(),
            };
            let last = Expression::binary(Operation::Subtract, ends, Expression::int(1));
            let mirrored = HashMap::from([(
                l.axis.name,
                Expression::binary(Operation::Subtract, last, at),
            )]);
            let inner =
                (l.body.stmts().iter()).map(|inner| Statement::substitute(inner, &mirrored));
            Some(with_bodies(stmt, vec![Body::new(inner.collect())]))
        }
        _ => Some(stmt.clone()),
    })
}

/// `body` where every load of a cell it stores stands behind the store of that cell: as it is, or with loops
/// turned. An error where no turn of one loop puts a load behind its store.
pub(super) fn loads_behind_stores(body: &Body) -> Result<Body> {
    let mut held = body.clone();
    // Each statement of the kernel is mended alone: the loops two sites share stand in one.
    for _ in 0..=body.len() {
        let Some(found) = ahead(&held)? else {
            return match held.ptr_eq(body) {
                true => Ok(held),
                false => super::simplify_body(&held),
            };
        };
        let mut mended = None;
        for turned in &found.turns {
            let other = turn(&held, turned);
            if ahead(&other)?.is_none_or(|next| next.top != found.top) {
                mended = Some(other);
                break;
            }
        }
        let Some(other) = mended else {
            return Err(Error::Value(format!(
                "a load stands ahead of the store of its cell, and no turn of a loop puts it behind: `{}` and \
                 `{}`. Run as written the kernel stores another value than the one it is read as",
                found.load, found.store
            )));
        };
        held = other;
    }
    Err(Error::Value(
        "the loads of a kernel do not come to stand behind their stores".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;
    use crate::text::body_text;

    fn behind(given: &str) -> std::result::Result<String, String> {
        let read = loads_behind_stores(&body(given)).map_err(|refused| refused.to_string())?;
        Ok(body_text(&read).unwrap())
    }

    /// A value carried through three folds of one loop reaches the store that reads the first: a trip reads what
    /// the trips before it folded, however many trips the value takes to arrive.
    #[test]
    fn a_value_carried_through_several_folds_feeds_the_store_that_reads_the_last() {
        let given = body(
            "for t in 0..8:\n  a <- add(a, b) over t\n  b <- add(b, c) over t\n  x = load X[t]\n  \
             c <- add(c, x) over t\nO[0] = a",
        );
        let stmts = given.iter_stmts();
        let at = |wanted: fn(&Statement) -> bool| {
            let found = stmts
                .iter()
                .find(|stmt| wanted(stmt))
                .expect("the statement");
            Arc::as_ptr(found) as usize
        };
        let store = at(|stmt| matches!(stmt, Statement::Write(_)));
        let load = at(|stmt| matches!(stmt, Statement::Load(_)));
        assert!(fed(&given)[&store].contains(&load));
    }

    /// A state read a step back, an update in place and a store ahead of its reader stand as they are.
    #[test]
    fn a_load_behind_its_store_stands_as_written() {
        for given in [
            "for t in 1..8:\n  x = load S[t - 1]\n  y = exp(x)\n  S[t] = y",
            "for i in 0..8:\n  x = load B[i]\n  y = x + 1.0\n  B[i] = y",
            "for i in 0..8:\n  x = load X[i]\n  B[i] = x\nfor j in 0..8:\n  v = load B[7 - j]\n  O[j] = v",
            "for i in 0..4:\n  for j in 1..4:\n    x = load B[i, j - 1]\n    B[i, j] = x",
            // Two halves of a buffer: no cell is loaded that the kernel stores.
            "for i in 0..4:\n  x = load B[i + 4]\n  B[i] = x",
            // A state read a step back at a place a size of the kernel moves.
            "for t in 0..8:\n  x = load S[n + t]\n  y = exp(x)\n  S[n + t + 1] = y",
            // An update in place with no loop around it.
            "x = load B[0]\ny = x + 1.0\nB[0] = y",
        ] {
            assert_eq!(behind(given).as_deref(), Ok(given), "{given}");
        }
    }

    /// A loop that loads the cell its next trip stores is turned, and one that no turn mends is an error.
    #[test]
    fn a_load_ahead_of_its_store_turns_its_loop_or_is_an_error() {
        let shifted = "for i in 0..7:\n  v = load B[i + 1]\n  B[i] = v";
        assert_eq!(
            behind(shifted).as_deref(),
            Ok("for i in 0..7:\n  v = load B[6 - i + 1]\n  B[6 - i] = v")
        );
        // The reader stands ahead of the store in one step, and reads another value than the one stored.
        let read_first = "for i in 0..8:\n  v = load B[i]\n  O[i] = v\n  x = load X[i]\n  B[i] = x";
        assert!(
            behind(read_first)
                .unwrap_err()
                .contains("ahead of the store")
        );
        // Two nests that each need a turn are each turned.
        let two = format!("{shifted}\nfor j in 0..7:\n  w = load C[j + 1]\n  C[j] = w");
        assert!(behind(&two).unwrap().contains("C[6 - j] = w"));
        // A loop that folds is not turned: its fold would run the other way.
        let folds = "for i in 0..7:\n  x = load X[i]\n  acc <- add(acc, x) over i\n  P[i] = acc\n  v = load B[i + 1]\n  B[i] = v";
        assert!(behind(folds).is_err());
        // A value of the same name in another loop is no load of the cell: the store is no update in place.
        let named = "for i in 0..8:\n  for k in 0..2:\n    x = load B[i]\n    P[i, k] = x\n  for k in 0..2:\n    x = load X[k]\n    acc <- add(acc, x) over k\n  B[i] = acc";
        assert!(behind(named).is_err());
        // Each trip loads a cell an earlier trip stored and one a later trip stores.
        let both_ways =
            "for i in 1..7:\n  a = load B[i - 1]\n  b = load B[i + 1]\n  c = a + b\n  B[i] = c";
        assert!(
            behind(both_ways)
                .unwrap_err()
                .contains("ahead of the store")
        );
    }
}
