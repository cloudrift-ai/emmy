//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, and the
//! free loops of a nest take row-major output storage order. A fold names the loop it stands in.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::siblings::each_reduction_made;
use super::{assign, canonicalize_expressions, distinct_names, with_bodies};
use crate::axis::Axis;
use crate::body::{Body, free_ssa};
use crate::elementwise::Operation;
use crate::expr::{Expression, affine_form};
use crate::numbering::{Key, role, roles, spelled_key};
use crate::statement::*;
use crate::{Name, Result};

// --- size-one axes ----------------------------------------------------------------------------------------

/// Inline every free loop of extent one, its axis a literal zero.
pub fn drop_size_one_free_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        if let Statement::Loop(l) = &**stmt
            && !l.is_reduce()
            && let Some(only) = l.one_trip()
            && let Some(held) = without_its_loop(l)
        {
            return Some(
                held.iter()
                    .map(|c| at_trip(c, &l.axis.name, &only))
                    .collect(),
            );
        }
        Some(vec![stmt.clone()])
    })
}

/// The reductions the loop `l` goes on with: the ones it folds, and the ones a loop inside it that starts none folds.
fn goes_on_with(l: &Loop, found: &mut HashSet<Name>) {
    for stmt in l.body.stmts() {
        match &**stmt {
            Statement::Accum(a) => {
                found.insert(a.name);
            }
            Statement::Loop(inner) if !inner.seed => goes_on_with(inner, found),
            _ => {}
        }
    }
}

/// The statements of `l`, a loop of one trip, as they stand with no loop around them. A loop that starts its reductions
/// starts the ones a loop inside it goes on with, so the first loop of them that folds one starts it now, and a loop
/// behind that one goes on as it did. `None` where one loop would start a reduction and go on with another, or goes on
/// with one that an update in `l` itself folds: the loop then stays.
fn without_its_loop(l: &Loop) -> Option<Vec<Arc<Statement>>> {
    if !l.seed {
        return Some(l.body.stmts().to_vec());
    }
    let own: HashSet<Name> = (l.body.stmts().iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Accum(a) => Some(a.name),
            _ => None,
        })
        .collect();
    let mut begun: HashSet<Name> = HashSet::new();
    let mut out = Vec::with_capacity(l.body.len());
    for stmt in l.body.stmts() {
        let Statement::Loop(inner) = &**stmt else {
            out.push(stmt.clone());
            continue;
        };
        if inner.seed {
            out.push(stmt.clone());
            continue;
        }
        let mut folded = HashSet::new();
        goes_on_with(inner, &mut folded);
        if folded.iter().any(|name| own.contains(name)) {
            return None;
        }
        let ahead = folded.iter().filter(|name| begun.contains(*name)).count();
        if ahead == 0 && !folded.is_empty() {
            out.push(Arc::new(Statement::Loop(Loop {
                seed: true,
                ..inner.clone()
            })));
        } else if ahead == folded.len() {
            out.push(stmt.clone());
        } else {
            return None;
        }
        begun.extend(folded);
    }
    Some(out)
}

/// `stmt` of a loop over `axis` that takes one trip, at the trip `only`: what folds under it folds over its own axes
/// alone.
fn at_trip(stmt: &Arc<Statement>, axis: &Name, only: &Expression) -> Arc<Statement> {
    let stmt = match &**stmt {
        Statement::Accum(a) if a.axes.contains(axis) => {
            let axes = a.axes.iter().filter(|held| *held != axis).copied();
            Arc::new(Statement::Accum(Accum {
                axes: axes.collect(),
                ..a.clone()
            }))
        }
        _ => stmt.clone(),
    };
    let nested = stmt.nested().into_iter();
    let nested: Vec<Body> = nested
        .map(|body| body.map_each(&mut |inner| at_trip(inner, axis, only)))
        .collect();
    let stmt = if nested.is_empty() {
        stmt
    } else {
        with_bodies(&stmt, nested)
    };
    Statement::substitute(&stmt, &HashMap::from([(*axis, only.clone())]))
}

/// Whether `stmt` computes or stores values and does nothing else, the reductions inside it among them.
fn computes(stmt: &Statement) -> bool {
    match stmt {
        Statement::Loop(l) => l.body.stmts().iter().all(|inner| computes(inner)),
        Statement::Accum(_) | Statement::Call(_) | Statement::Recur(_) | Statement::Write(_) => {
            true
        }
        _ => stmt.is_pure(),
    }
}

/// Inline a canonical extent-one reduction as its single update, the reductions inside it as they are. The update folds
/// the seed a kernel starts the reduction from into its value, as the loop did (a base names the step's own running
/// value instead), and a read of the accumulator ahead of the update reads the step before, which the one step has none
/// of: the seed, bound by a `Let` the reads ahead are renamed to.
pub fn drop_size_one_reduce_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        if !l.is_reduce() {
            return Some(vec![stmt.clone()]);
        }
        let Some(only) = l.one_trip() else {
            return Some(vec![stmt.clone()]);
        };
        let Some(held) = without_its_loop(l) else {
            return Some(vec![stmt.clone()]);
        };
        let accums: Vec<&Accum> = l
            .body
            .stmts()
            .iter()
            .filter_map(|m| match &**m {
                Statement::Accum(a) => Some(a),
                _ => None,
            })
            .collect();
        // A loop that goes on with a reduction of the loops around it folds its one trip into that.
        if !l.seed {
            let ends = accums
                .iter()
                .any(|a| a.axes.iter().all(|axis| *axis == l.axis.name));
            return Some(match ends {
                true => vec![stmt.clone()],
                false => (held.iter())
                    .map(|stmt| at_trip(stmt, &l.axis.name, &only))
                    .collect(),
            });
        }
        let names: HashSet<&Name> = accums.iter().map(|a| &a.name).collect();
        if names.len() != accums.len() || !l.body.stmts().iter().all(|m| computes(m)) {
            return Some(vec![stmt.clone()]);
        }
        let mut taken = calls::names(&l.body);
        let mut seeds: HashMap<Name, Name> = HashMap::new();
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for a in &accums {
            let read = l.body.stmts().iter().any(|m| {
                !matches!(&**m, Statement::Accum(x) if x.name == a.name)
                    && free_ssa(m).contains(&a.name)
            });
            if !(read || a.base.is_none()) {
                continue;
            }
            let Some(seed) = a.op.seed() else {
                return Some(vec![stmt.clone()]);
            };
            let mut index = 0;
            let bound = loop {
                let candidate = Name::new(&format!("{}__seed{index}", a.name));
                if taken.insert(candidate) {
                    break candidate;
                }
                index += 1;
            };
            seeds.insert(a.name, bound);
            out.push(Arc::new(Statement::Let(Let {
                name: bound,
                value: Expression::float(seed),
                dtype: a.dtype,
            })));
        }
        for member in &held {
            let member = at_trip(member, &l.axis.name, &only);
            let seed = match &*member {
                Statement::Accum(a) => seeds.remove(&a.name),
                _ => None,
            };
            let member = if seeds.is_empty() {
                member
            } else {
                Statement::rename_with(&member, &|name| seeds.get(&name).copied())
            };
            match &*member {
                // The one update folds the value it started from — its base as renamed (the step's own running value,
                // or the seed of a sibling accumulator updated later in the step) or its own bound seed. A seed that IS
                // the op's neutral element (a sum's zero, a product's one) folds away here, whatever the operands'
                // types: the one update is its value, at the accumulator's dtype. A clamped stand-in (a maximum's
                // `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral
                // element.
                Statement::Accum(a) => {
                    let Some(op) = a.op.known() else {
                        return Some(vec![stmt.clone()]);
                    };
                    let combined = match (&a.base, seed) {
                        (Some(base), _) => {
                            Expression::apply(op, vec![Expression::var(base), a.value.clone()])
                        }
                        (None, Some(_))
                            if op.info().neutral.is_some_and(|n| Some(n) == op.seed()) =>
                        {
                            a.value.clone()
                        }
                        (None, Some(seed)) => {
                            Expression::apply(op, vec![Expression::var(&seed), a.value.clone()])
                        }
                        // The first pass bound a seed for every accumulator without a base.
                        (None, None) => return Some(vec![stmt.clone()]),
                    };
                    out.push(assign(&a.name, combined, a.dtype))
                }
                _ => out.push(member),
            }
        }
        Some(out)
    })
}

// --- the direction of a loop ------------------------------------------------------------------------------------

/// Whether the trips of `l` can be taken in any order: it walks its range a trip at a time, no trip reads what another stored,
/// and what it folds over the axis is folded by an operation that takes its operands in any order, read by nothing
/// while it runs.
pub(super) fn trips_in_any_order(l: &Loop) -> bool {
    let axis = l.axis.name;
    let whole = !l.unroll && !l.unrolled && l.step.is_none();
    if !whole || l.body.reads_back(&axis) {
        return false;
    }
    let mut folded: HashSet<Name> = HashSet::new();
    let mut plain = true;
    l.body.walk(&mut |here| match &**here.stmt() {
        Statement::Accum(a) => {
            let commutes =
                (a.op.known()).is_some_and(|op| op.info().commutative && op.info().associative);
            plain &= commutes && a.base.is_none();
            if a.axes.contains(&axis) {
                folded.insert(a.name);
            }
        }
        Statement::Loop(_)
        | Statement::Load(_)
        | Statement::Assign(_)
        | Statement::Let(_)
        | Statement::Write(_) => {}
        _ => plain = false,
    });
    if !plain {
        return false;
    }
    // What the loop folds over its own axis is read behind the loop alone: in it, a read sees the trips so far.
    let mut read = false;
    l.body.walk(&mut |here| {
        let stmt = here.stmt();
        read |= !matches!(&**stmt, Statement::Accum(_) | Statement::Loop(_))
            && stmt.deps().iter().any(|name| folded.contains(name));
    });
    !read
}

/// The sign `index` reads `axis` by, where it is a sum that takes the axis some whole times: `None` where it does not
/// read it so.
fn sign_of(index: &Expression, axis: &Name) -> Option<bool> {
    if !index.reads(*axis) {
        return None;
    }
    let (_, taken) = affine_form(index, &|name| name == *axis)?;
    taken.get(axis).map(|times| *times > 0)
}

/// The way a loop walks, by what reads its coordinate.
#[derive(PartialEq)]
enum Walks {
    Forwards,
    Backwards,
    /// Some loads read the coordinate itself and some read it taken away, and no store reads it.
    BothWays,
}

/// The way the loop `l` walks: backwards where every store that reads its coordinate reads it taken away. With no
/// store that reads it, its loads say: backwards where every one that reads it reads it taken away, and both ways
/// where some do.
fn walks(l: &Loop) -> Walks {
    let axis = &l.axis.name;
    let (mut stores, mut loads): (Vec<bool>, Vec<bool>) = (Vec::new(), Vec::new());
    let mut stored = false;
    l.body.walk(&mut |here| match &**here.stmt() {
        Statement::Write(w) => {
            stored |= w.index.iter().any(|index| index.reads(*axis));
            stores.extend(w.index.iter().filter_map(|index| sign_of(index, axis)));
        }
        Statement::Load(load) => {
            loads.extend(load.index.iter().filter_map(|index| sign_of(index, axis)));
        }
        _ => {}
    });
    let signs = if stored { &stores } else { &loads };
    let back = signs.iter().filter(|forwards| !**forwards).count();
    match (back, signs.len()) {
        (0, _) => Walks::Forwards,
        (back, read) if back == read => Walks::Backwards,
        _ if stored => Walks::Forwards,
        _ => Walks::BothWays,
    }
}

/// `stmt`, the loop `l`, read from its other end: the first trip and the last change places, since the two add up to
/// the same number at every trip. `None` where a fold of it names other loops at another update.
fn from_the_other_end(stmt: &Arc<Statement>, l: &Loop) -> Option<Arc<Statement>> {
    let walk = l.walk();
    let ends = Expression::binary(Operation::Add, walk.start.clone(), walk.end.clone());
    let last = Expression::binary(Operation::Subtract, ends, Expression::int(1));
    let from_the_end = Expression::binary(Operation::Subtract, last, Expression::var(&l.axis.name));
    let sigma = HashMap::from([(l.axis.name, from_the_end)]);
    let turned = l
        .body
        .map_each(&mut |held| Statement::substitute(held, &sigma));
    // A fold names the loops it folds over, and those are the loops they were.
    let mut folds: HashMap<Name, Vec<&Accum>> = HashMap::new();
    let given = l.body.iter_stmts();
    for held in &given {
        if let Statement::Accum(a) = &**held {
            folds.entry(a.name).or_default().push(a);
        }
    }
    if folds
        .values()
        .any(|held| held.iter().any(|a| a.axes != held[0].axes))
    {
        return None;
    }
    let turned = turned.map_stmts(&mut |held| match &**held {
        Statement::Accum(a) => Some(Arc::new(Statement::Accum(Accum {
            axes: folds[&a.name][0].axes.clone(),
            ..a.clone()
        }))),
        _ => Some(held.clone()),
    });
    Some(with_bodies(stmt, vec![turned]))
}

/// Whether the loop `l` of `body`, which some loads read one way and some the other, is read from its other end. The
/// loop has no direction of its own, so its buffers say: the buffer of the least role in the kernel whose loads all
/// read the coordinate one way reads it forwards. A role is read of the kernel with every load of the loop reading
/// forwards, which is the same kernel from either end: read of the kernel as it stands, a role could follow the
/// direction, and each end would keep itself. Buffers the kernel cannot tell apart so stand by their names: they
/// change places with the direction, and the two are one kernel under other names.
fn read_from_its_other_end(body: &Body, l: &Loop) -> bool {
    let axis = l.axis.name;
    let walk = l.walk();
    let ends = Expression::binary(Operation::Add, walk.start.clone(), walk.end.clone());
    let last = Expression::binary(Operation::Subtract, ends, Expression::int(1));
    let sigma = HashMap::from([(
        axis,
        Expression::binary(Operation::Subtract, last, Expression::var(&axis)),
    )]);
    // Each load of the loop that reads the coordinate, with the one way it reads it: a load that reads it both ways
    // says nothing.
    let mut loads: Vec<(Name, bool, Arc<Statement>)> = Vec::new();
    l.body.walk(&mut |here| {
        if let Statement::Load(load) = &**here.stmt() {
            let signs: Vec<bool> = (load.index.iter())
                .filter_map(|index| sign_of(index, &axis))
                .collect();
            if let Some(first) = signs.first()
                && signs.iter().all(|sign| sign == first)
            {
                loads.push((load.input, *first, here.stmt().clone()));
            }
        }
    });
    let mut found = 0;
    let forwards = body.map_stmts(&mut |held| {
        let back = loads
            .iter()
            .any(|(_, forwards, load)| !forwards && held.same(load));
        found += usize::from(back);
        Some(match back {
            true => Statement::substitute(held, &sigma),
            false => held.clone(),
        })
    });
    // A loop that is no statement of the kernel, one made of it for a reduction, is not asked.
    let back = loads.iter().filter(|(_, forwards, _)| !forwards).count();
    if found != back {
        return false;
    }
    let Ok(forwards) = canonicalize_expressions(&forwards, &[], true) else {
        return false;
    };
    let role = roles(&forwards, None);
    let mut buffers: Vec<(usize, String, Name)> = (loads.iter())
        .map(|(buffer, _, _)| {
            let rank = role.get(buffer).copied().unwrap_or(usize::MAX);
            (rank, buffer.to_string(), *buffer)
        })
        .collect();
    buffers.sort();
    buffers.dedup();
    for (_, _, buffer) in buffers {
        let mut ways = (loads.iter())
            .filter(|(held, _, _)| *held == buffer)
            .map(|(_, forwards, _)| *forwards);
        let first = ways.next().expect("a buffer of the loads");
        if ways.all(|way| way == first) {
            return !first;
        }
    }
    false
}

/// `body` with each loop what `turn` makes of it. A loop of several reductions that stays as it is is asked again as a
/// loop for each: which loop held a reduction says nothing, so the order one takes its trips in says nothing of
/// another's, and the loops that walk alike then are one loop again.
pub(super) fn each_reduction_turned(
    body: &Body,
    turn: &dyn Fn(&Arc<Statement>) -> Arc<Statement>,
) -> Result<Body> {
    let mut parted = false;
    let turned = body.try_map(&mut |stmt| {
        let whole = turn(stmt);
        let sums =
            matches!(&**stmt, Statement::Loop(l) if l.is_reduce() && l.body.writes().is_empty());
        if !sums || !whole.same(stmt) {
            return Ok(Some(vec![whole]));
        }
        let made = each_reduction_made(stmt, &mut |part| {
            let turned = turn(part);
            Ok((!turned.same(part)).then_some(turned))
        })?;
        Ok::<_, crate::Error>(Some(match made {
            Some((each, several)) => {
                parted |= several;
                each
            }
            None => vec![stmt.clone()],
        }))
    })?;
    Ok(match parted {
        true => distinct_names(&turned),
        false => turned,
    })
}

/// `body` with every loop whose trips can be taken in any order walked forwards: a loop whose stores read its
/// coordinate taken away, `O[n - 1 - i]`, is read at the trip from the other end, so the store reads the coordinate
/// itself. Which trip comes first says nothing of such a loop, so the form takes one. A loop some loads read one way
/// and some the other is read from the end its buffers say ([`read_from_its_other_end`]).
pub(crate) fn loops_walked_forwards(body: &Body) -> Result<Body> {
    each_reduction_turned(body, &|stmt| {
        let Statement::Loop(l) = &**stmt else {
            return stmt.clone();
        };
        if !trips_in_any_order(l) {
            return stmt.clone();
        }
        let turned = match walks(l) {
            Walks::Forwards => None,
            Walks::Backwards => from_the_other_end(stmt, l),
            Walks::BothWays if read_from_its_other_end(body, l) => from_the_other_end(stmt, l),
            Walks::BothWays => None,
        };
        turned.unwrap_or_else(|| stmt.clone())
    })
}

/// Whether `part` reads `axis`, a coordinate of `extent` values, in another order of the same values:
/// `(axis + 3) % extent` starts at another trip and comes round, `(extent - 1 - axis + 3) % extent` does so backwards.
/// It is the coordinate taken a number of times that shares no factor with the extent, and a number added, round the
/// extent: every value is read once so, whichever comes first.
fn from_another_trip(part: &Expression, axis: Name, extent: i64) -> bool {
    let Some((Operation::Remainder, [inner, by])) = part.operation() else {
        return false;
    };
    fn shared(one: i64, other: i64) -> i64 {
        if other == 0 {
            one.abs()
        } else {
            shared(other, one % other)
        }
    }
    by.int_literal() == Some(extent)
        && affine_form(inner, &|name| name == axis).is_some_and(|(start, taken)| {
            let (Some(times), Some(start)) = (taken.get(&axis), start.int_literal()) else {
                return false;
            };
            let (times, start) = (times.rem_euclid(extent), start.rem_euclid(extent));
            shared(times, extent) == 1 && (times, start) != (1, 0)
        })
}

/// `body` with every loop whose trips can be taken in any order started at its first trip: where everything that
/// reads the coordinate reads it in one other order of its values, `X[(k + 1) % n]`, the loop reads the coordinate
/// itself. The trips are the same ones in another order, and the order says nothing of such a loop.
pub(crate) fn loops_from_their_first_trip(body: &Body) -> Result<Body> {
    each_reduction_turned(body, &|stmt| {
        let Statement::Loop(l) = &**stmt else {
            return stmt.clone();
        };
        let (axis, extent) = (l.axis.name, l.axis.extent.as_static());
        let Some(extent) = extent.filter(|_| l.range.is_none() && trips_in_any_order(l)) else {
            return stmt.clone();
        };
        let mut found: Option<Expression> = None;
        for held in l.body.iter_stmts() {
            Statement::map_expressions(&held, &mut |e| {
                let parts = e.subterms();
                let part = parts
                    .iter()
                    .find(|part| from_another_trip(part, axis, extent));
                found = found.take().or(part.cloned());
                e.clone()
            });
        }
        let Some(found) = found else {
            return stmt.clone();
        };
        // Every read of the coordinate is that one: with it set aside, nothing reads the coordinate.
        let mut taken = calls::names(&l.body);
        let aside = (0..)
            .map(|index| Name::new(&format!("{axis}__trip{index}")))
            .find(|name| taken.insert(*name))
            .expect("a name not taken");
        let mut reads = false;
        let turned = l.body.map(&mut |held| {
            Some(vec![Statement::map_expressions(held, &mut |e| {
                let made = e.replacing(&found, &Expression::var(&aside));
                reads |= made.reads(axis);
                made
            })])
        });
        if reads {
            return stmt.clone();
        }
        let back = HashMap::from([(aside, Expression::var(&axis))]);
        let turned = turned.map_each(&mut |held| Statement::substitute(held, &back));
        with_bodies(stmt, vec![turned])
    })
}

// --- the loop a fold names ------------------------------------------------------------------------------------

/// `body` with each fold that names no loop naming the loop it stands in, which is the one it folds over: `acc <-
/// add(acc, x)` in the loop `k` is the fold `over k`. An update of a state an `init` starts keeps its axes as they are:
/// one in the trip that starts the state is a step on what that trip holds, and folds over nothing.
pub(crate) fn folds_that_name_their_loop(body: &Body) -> Body {
    let mut started: HashSet<Name> = HashSet::new();
    body.walk(&mut |here| {
        if let Statement::Init(init) = &**here.stmt() {
            started.insert(init.name);
        }
    });
    // The loops inside a loop come first, so what names none is the loop's own.
    body.map_stmts(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            return Some(stmt.clone());
        };
        let named = l.body.map_stmts(&mut |inner| match &**inner {
            Statement::Accum(a) if a.axes.is_empty() && !started.contains(&a.name) => {
                Some(Arc::new(Statement::Accum(Accum {
                    axes: [l.axis.name].into(),
                    ..a.clone()
                })))
            }
            _ => Some(inner.clone()),
        });
        Some(with_bodies(stmt, vec![named]))
    })
}

// --- the free-loop order ----------------------------------------------------------------------------------

/// Where an index carries `axis`: how far from the right the last coordinate that reads it is, and the number that
/// takes it by there. The lesser of two such is the one that runs faster in row-major order.
fn storage_place(index: &[Expression], axis: Name) -> Option<(usize, u64)> {
    let last = index.iter().rposition(|part| part.reads(axis))?;
    let taken = affine_form(&index[last], &|name| name == axis)
        .and_then(|(_, taken)| taken.get(&axis).copied());
    Some((index.len() - last - 1, taken.unwrap_or(1).unsigned_abs()))
}

/// The indexes of the stores of `stmts`, or of the loads of a body that stores nothing.
pub(super) fn storage_indexes(stmts: &Body) -> Vec<Vec<Expression>> {
    let index = |stmt: &Arc<Statement>, stored: bool| match &**stmt {
        Statement::Write(write) if stored => Some(write.index.to_vec()),
        Statement::Load(load) if !stored => Some(load.index.to_vec()),
        _ => None,
    };
    let stmts = stmts.iter_stmts();
    let of = |stored| -> Vec<Vec<Expression>> {
        (stmts.iter())
            .filter_map(|stmt| index(stmt, stored))
            .collect()
    };
    match of(true) {
        stores if stores.is_empty() => of(false),
        stores => stores,
    }
}

/// Whether `l` can stand inside or outside another loop: it walks its whole axis, and nothing is folded in it along
/// that axis or from a trip of it to the next.
pub(super) fn free(l: &Loop) -> bool {
    let whole = l.seed && !l.unroll && !l.unrolled && l.range.is_none() && l.step.is_none();
    let carried = |stmt: &Arc<Statement>| matches!(**stmt, Statement::Accum(_));
    // A fold that names no loop is the update of a state started ahead of the loops ([`folds_that_name_their_loop`]
    // names every other): it goes on from trip to trip of every loop around it.
    let folded = l.body.accums().iter().any(|held| {
        matches!(&**held.stmt(), Statement::Accum(accum)
            if accum.axes.is_empty() || accum.axes.contains(&l.axis.name))
    });
    whole && !folded && !l.body.stmts().iter().any(carried)
}

/// The loops of the nest the free loop `outer` heads that can stand in any order, the outermost first, and the nest
/// with every statement in its innermost loop. A loop goes on into the one statement of its body that stores, where
/// that is a free loop: what stands beside that loop computes values alone, and goes in with it.
pub(super) fn free_chain(outer: &Loop) -> (Vec<Loop>, Body) {
    let stores = |stmt: &Arc<Statement>| !Body::new(vec![stmt.clone()]).writes().is_empty();
    let moves = |stmt: &Arc<Statement>| !matches!(&**stmt, Statement::Loop(l) if !l.seed);
    chain_into(outer, &stores, &free, &moves)
}

/// The loops of the nest `outer` heads, the outermost first, and the nest with every statement in its innermost loop.
/// A loop goes on into the one statement of its body that `leads` holds of, where that is a loop `enters` holds of
/// and `moves` holds of each statement beside it: those go in with it.
pub(super) fn chain_into(
    outer: &Loop,
    leads: &dyn Fn(&Arc<Statement>) -> bool,
    enters: &dyn Fn(&Loop) -> bool,
    moves: &dyn Fn(&Arc<Statement>) -> bool,
) -> (Vec<Loop>, Body) {
    let (mut chain, mut sunk) = (vec![outer.clone()], Vec::new());
    loop {
        let here = &chain[chain.len() - 1].body;
        let (leading, beside): (Vec<_>, Vec<_>) = here.stmts().iter().cloned().partition(leads);
        let inner = match leading.as_slice() {
            [only] => match &**only {
                Statement::Loop(inner) if enters(inner) && beside.iter().all(moves) => {
                    Some(inner.clone())
                }
                _ => None,
            },
            _ => None,
        };
        let Some(inner) = inner else {
            sunk.extend(here.stmts().iter().cloned());
            return (chain, Body::new(sunk));
        };
        sunk.extend(beside);
        chain.push(inner);
    }
}

/// The loops over `axes` of one nest in order, the outermost first, by their places in `axes`, and whether storage says
/// where each stands: read off `terminal`, the nest with every statement in its innermost loop. Of two loops one store
/// carries, the one of the last coordinate runs faster, and of two that one coordinate reads, `4 * a + b`, the one it
/// takes by the lesser number ([`storage_place`]). One no store carries stands outside those. A nest that stores nothing
/// folds a reduction, and its loads say it. Two that one store carries one way and another the other way have no order
/// by storage, and storage does not say where they stand.
///
/// Loops it does not tell apart stand by what each is to the nest ([`role`]), every loop that has its place a coordinate
/// of its own: by its number with no buffer named, by its extent, then by its number with the buffers named. Two that
/// tie in all three are the nest's to swap. The order the nest was given in is read nowhere else.
pub(super) fn storage_order(terminal: &Body, axes: &[Arc<Axis>]) -> Result<Vec<(usize, bool)>> {
    let names: Vec<Name> = axes.iter().map(|axis| axis.name).collect();
    let places: Vec<Vec<Option<(usize, u64)>>> = (storage_indexes(terminal).iter())
        .map(|index| {
            names
                .iter()
                .map(|name| storage_place(index, *name))
                .collect()
        })
        .collect();
    let carried = |at: usize| places.iter().any(|place| place[at].is_some());
    let says = |outer: usize, inner: usize| match (carried(outer), carried(inner)) {
        (true, true) => {
            (places.iter()).any(|place| place[inner].is_some() && place[outer] > place[inner])
        }
        (out, held) => !out && held,
    };
    let outside = |outer: usize, inner: usize| says(outer, inner) && !says(inner, outer);
    let all = 0..axes.len();
    let placed =
        |at: usize| carried(at) && !all.clone().any(|other| says(at, other) && says(other, at));
    // What a fold adds is a value like any other to the question what a loop is to the nest.
    let folds: Vec<Name> = match terminal.writes().is_empty() {
        true => (terminal.stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(fold) => Some(fold.name),
                _ => None,
            })
            .collect(),
        false => Vec::new(),
    };
    let asked = match folds.is_empty() {
        true => terminal.clone(),
        false => Body::new(
            (terminal.stmts().iter())
                .map(|stmt| match &**stmt {
                    Statement::Accum(fold) => {
                        super::assign(&fold.name, fold.value.clone(), fold.dtype)
                    }
                    _ => stmt.clone(),
                })
                .collect(),
        ),
    };
    let what = |at: usize, kept: &[Name], input: &dyn Fn(&Name) -> Key| {
        let of = |gives| role(&asked, gives, &names, at, kept, input);
        match folds.is_empty() {
            true => Ok(vec![of(None)?]),
            false => folds
                .iter()
                .map(|fold| of(Some(*fold)))
                .collect::<Result<Vec<_>>>(),
        }
    };
    let ordered = |at: &usize| {
        let mut others = all.clone().filter(|other| other != at);
        others.all(|other| outside(*at, other) || outside(other, *at))
    };
    let mut kept: Vec<Name> = all.clone().filter(ordered).map(|at| names[at]).collect();
    let (mut left, mut out) = (
        all.clone().collect::<Vec<_>>(),
        Vec::with_capacity(axes.len()),
    );
    while !left.is_empty() {
        let mut first: Vec<usize> = (left.iter().copied())
            .filter(|at| !left.iter().any(|other| outside(*other, *at)))
            .collect();
        // Three stores can say three loops stand each outside the next.
        if first.is_empty() {
            first = left.clone();
        }
        let mut next = first[0];
        if first.len() > 1 {
            let mut keys = Vec::with_capacity(first.len());
            for at in &first {
                let extent = &axes[*at].extent;
                keys.push((
                    what(*at, &kept, &|_| Key::None)?,
                    (extent.as_static(), extent.expression.text()),
                    what(*at, &kept, &spelled_key)?,
                ));
            }
            let least = (0..first.len()).min_by_key(|at| &keys[*at]);
            next = first[least.expect("a loop is left")];
        }
        left.retain(|at| *at != next);
        kept.push(names[next]);
        out.push((next, placed(next)));
    }
    Ok(out)
}

/// Whether every load of a buffer the statements `stmts` store is of a cell another trip of `axis` stored: whatever
/// order the other loops stand in inside that one, each trip reads what is stored by then.
fn reads_other_trips_alone(stmts: &Body, axis: &Name) -> bool {
    let index = |held: &Arc<Statement>| match &**held {
        Statement::Write(write) => (write.output, write.index.to_vec()),
        Statement::Load(load) => (load.input, load.index.to_vec()),
        _ => unreachable!("a store or a load"),
    };
    let loads: Vec<_> = stmts
        .loads()
        .iter()
        .map(|held| index(held.stmt()))
        .collect();
    let apart = |stored: &[Expression], loaded: &[Expression]| {
        (stored.iter().zip(loaded)).any(|(to, at)| to.reads(*axis) && at != to)
    };
    !stmts.calls_on_own_stores()
        && stmts.writes().iter().all(|held| {
            let (buffer, stored) = index(held.stmt());
            (loads.iter().filter(|(input, _)| *input == buffer)).all(|(_, at)| apart(&stored, at))
        })
}

/// `body` with the free loops of each nest in storage order ([`storage_order`]), so one kernel has one nest. The steps
/// of a state, the one loop a nest reads its own store back along (`Body::reads_back`), stand outside the others. A
/// nest with two such loops, or one that reads its own store at the step that stores it, keeps its order.
pub fn free_loops_in_storage_order(body: &Body) -> Result<Body> {
    in_storage_order(body, 0)
}

/// [`free_loops_in_storage_order`] of `body`, the loop of it that stores the head of `settled` loops of a nest that
/// stand in order: a part of a nest is no nest to order again.
fn in_storage_order(body: &Body, settled: usize) -> Result<Body> {
    let ordered = |stmt: &Arc<Statement>| -> Result<Arc<Statement>> {
        let Statement::Loop(l) = &**stmt else {
            return Ok(stmt.clone());
        };
        let mut inside = settled.saturating_sub(1);
        if settled == 0 && free(l) {
            let (chain, terminal) = free_chain(l);
            // The steps of a state run in order, outside the loops over its cells: those stand in storage order.
            let steps: Vec<usize> = (0..chain.len())
                .filter(|at| terminal.reads_back(&chain[*at].axis.name))
                .collect();
            let in_any_order = match steps[..] {
                [] => true,
                [step] => reads_other_trips_alone(&terminal, &chain[step].axis.name),
                _ => false,
            };
            if in_any_order {
                let axes: Vec<Arc<Axis>> = chain.iter().map(|held| held.axis.clone()).collect();
                let order = storage_order(&terminal, &axes)?;
                let mut order: Vec<usize> = order.into_iter().map(|(at, _)| at).collect();
                order.sort_by_key(|at| !steps.contains(at));
                if !order.iter().copied().eq(0..chain.len()) {
                    let nest = (order.iter().rev())
                        .fold(in_storage_order(&terminal, 0)?, |body, at| {
                            chain[*at].around(body)
                        });
                    return Ok(nest.stmts()[0].clone());
                }
                inside = chain.len() - 1;
            }
        }
        let inner = in_storage_order(&l.body, inside)?;
        Ok(match inner.ptr_eq(&l.body) {
            true => stmt.clone(),
            false => with_bodies(stmt, vec![inner]),
        })
    };
    let stmts: Result<Vec<Arc<Statement>>> = body.stmts().iter().map(ordered).collect();
    Ok(body.rebuilt(stmts?))
}
