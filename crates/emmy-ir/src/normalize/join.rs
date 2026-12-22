//! The one join of loop nests: kernel fusion joins a region with it, and the normal form joins the nests of a body.
//!
//! Two nests are joined over a map between their loops. A buffer between them gives the map: the reader's load of it
//! is a call of the value the other nest stores, at the load's index, and the expansion of the call puts the value in
//! place ([`super::expand_calls`]). With no buffer between them, a buffer both touch gives the map where one does (a
//! loop pairs with the loop the other's index walks at the same position), and extents give the rest: a loop pairs
//! with the first free loop of its extent, in storage order. The store is read the same way, by one reader of every
//! store at the cells the map gives it. That reader is a nest of the shared loops in which each store stands as a call
//! of its value and the store of the call: the expansion places each statement at the outermost loop that binds what it
//! reads, so a store that needs fewer loops stands outside the others.
//!
//! The join keeps no data between two nests: a buffer between them is read as the value. A body that loads what it
//! stores itself, the storing kernel of a recurrence, keeps its buffers. Along the loops two nests share, a load reads
//! a cell its store fills in the same round or an earlier one, and in the same round the store stands first
//! ([`read_after_stored`]); where a shared loop breaks that, the two loops are apart.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::axes::loop_over;
use super::extend_simplify_ctx;
use super::nests::{Around, Nest, affine, by_quotient, digits_meeting, gather, spelled};
use super::{expand_calls, stored_subroutine};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine, exposed_defines};
use crate::elementwise::Operation;
use crate::expr::{Affine, Constraint, Expr, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::field::Exprs;
use crate::statement::*;
use crate::{Error, Name, Result};

/// A load fusion joins along: the nest `reader` loads `buffer`, which the nest `nest` stores as `output`.
#[derive(Clone, Debug)]
pub struct Along {
    pub reader: usize,
    pub buffer: Name,
    pub nest: usize,
    pub output: Name,
}

/// `nests` as one body. Each load of `along` is a call of the value its nest stores there, at the load's index; the
/// stores of `kept` stay (every store where it is `None`), each read once at the cells the extents of the loops give
/// it ([`shared`]). `None` where a value a load reads is no subroutine: not stored one value a cell.
///
/// Kernel fusion joins a region with the buffers it fuses along; the normal form joins a body's nests with none.
pub fn join(
    nests: &[Body],
    along: &[Along],
    kept: Option<&[(usize, Name)]>,
) -> Result<Option<Body>> {
    // Each nest names its values its own way, and the nests stand in one body: their values are spelled apart.
    let spelled: Vec<Body> = match nests.len() {
        1 => nests.to_vec(),
        _ => nests
            .iter()
            .enumerate()
            .map(|(at, body)| apart(body, at))
            .collect(),
    };
    let Some(members) = read_along(&spelled, along, kept)? else {
        return Ok(None);
    };
    let roots: Vec<Arc<Statement>> = members
        .iter()
        .enumerate()
        .filter_map(|(at, member)| Some((at, member.as_ref()?)))
        .flat_map(|(at, member)| {
            let outputs: Option<Vec<Name>> = kept.map(|kept| {
                kept.iter()
                    .filter(|(nest, _)| *nest == at)
                    .map(|(_, output)| *output)
                    .collect()
            });
            match outputs {
                None => member.stmts().to_vec(),
                Some(outputs) => storing(member, &outputs).stmts().to_vec(),
            }
        })
        .collect();
    Ok(Some(shared(&Body::new(roots))?))
}

/// `body` with every name it defines spelled with `at` after it.
fn apart(body: &Body, at: usize) -> Body {
    let names: HashMap<Name, Name> = body
        .defined()
        .iter()
        .map(|name| (*name, Name::from(format!("{name}__{at}").as_str())))
        .collect();
    body.map_each(&mut |stmt| Statement::rename(stmt, &names))
}

/// `body` storing `outputs` alone, with what only its other stores read gone.
fn storing(body: &Body, outputs: &[Name]) -> Body {
    let kept = body.map_stmts(&mut |stmt| match &**stmt {
        Statement::Write(write) if !outputs.contains(&write.output) => None,
        _ => Some(stmt.clone()),
    });
    kept.pruned(&[]).unwrap_or(kept)
}

/// Each nest the kept stores read, with each load of `along` a call of the value it reads, in a loop's own statements
/// and in every subroutine it reaches; `None` for a nest nothing kept reads. A nest is made after the nests it reads,
/// each in its turn: a chain of a thousand nests is no thousand calls deep.
fn read_along(
    nests: &[Body],
    along: &[Along],
    kept: Option<&[(usize, Name)]>,
) -> Result<Option<Vec<Option<Body>>>> {
    let mut reads: Vec<Vec<usize>> = vec![Vec::new(); nests.len()];
    for edge in along {
        reads[edge.reader].push(edge.nest);
    }
    let mut reached: Vec<bool> = vec![false; nests.len()];
    let mut pending: Vec<usize> = match kept {
        None => (0..nests.len()).collect(),
        Some(kept) => kept.iter().map(|(nest, _)| *nest).collect(),
    };
    while let Some(at) = pending.pop() {
        if !std::mem::replace(&mut reached[at], true) {
            pending.extend(&reads[at]);
        }
    }
    let mut members: Vec<Option<Body>> = vec![None; nests.len()];
    let mut values: HashMap<(usize, Name), (Arc<Subroutine>, Exprs)> = HashMap::new();
    for at in in_order(&reads, &reached) {
        let edges: HashMap<Name, (usize, Name)> = along
            .iter()
            .filter(|edge| edge.reader == at)
            .map(|edge| (edge.buffer, (edge.nest, edge.output)))
            .collect();
        if edges.is_empty() {
            members[at] = Some(nests[at].clone());
            continue;
        }
        for (nest, output) in edges.values() {
            if values.contains_key(&(*nest, *output)) {
                continue;
            }
            let producer = members[*nest]
                .as_ref()
                .expect("a nest is made after the nests it reads");
            let Some(value) = stored_value(producer, *output)? else {
                return Ok(None);
            };
            values.insert((*nest, *output), value);
        }
        let mut read = |stmt: &Arc<Statement>| -> Result<Option<Arc<Statement>>> {
            let Statement::Load(load) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            let Some(key) = edges.get(&load.input) else {
                return Ok(Some(stmt.clone()));
            };
            let (target, last) = &values[key];
            let args: Exprs = load.index.iter().chain(last.iter()).cloned().collect();
            Ok(Some(Call::of(load.names[0], target, args)))
        };
        let member = nests[at]
            .map_reached(&mut |target: Arc<Subroutine>| {
                let body = target.body.try_map_stmts(&mut read)?;
                target.with_parts(target.axes.clone(), body, target.seed.clone())
            })?
            .try_map_stmts(&mut read)?;
        members[at] = Some(member);
    }
    Ok(Some(members))
}

/// The nests `reached` in an order in which each comes after the ones it `reads`.
fn in_order(reads: &[Vec<usize>], reached: &[bool]) -> Vec<usize> {
    let mut out = Vec::with_capacity(reads.len());
    let mut done = vec![false; reads.len()];
    for start in (0..reads.len()).filter(|at| reached[*at]) {
        let mut stack = vec![(start, 0)];
        while let Some((at, next)) = stack.pop() {
            if done[at] {
                continue;
            }
            match reads[at].get(next) {
                Some(&read) => {
                    stack.push((at, next + 1));
                    if !done[read] {
                        stack.push((read, 0));
                    }
                }
                None => {
                    done[at] = true;
                    out.push(at);
                }
            }
        }
    }
    out
}

/// The value `body` stores to `output` as a subroutine over the cells of `output`, and what its parameters after the
/// cell are where the kernel ends: the loops around a store its index does not name store over the cell every trip, so
/// a reader reads the last one. `None` where the value is no subroutine.
fn stored_value(body: &Body, output: Name) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    let Some((target, _)) = stored_subroutine(&storing(body, &[output]), output)? else {
        return Ok(None);
    };
    let cells = body
        .writes()
        .iter()
        .find_map(|found| match &**found.stmt() {
            Statement::Write(write) if write.output == output => Some(write.index.len()),
            _ => None,
        })
        .unwrap_or(0);
    let last: Exprs = target.axes[cells..]
        .iter()
        .map(|axis| {
            Expression::binary(
                Operation::Subtract,
                axis.extent.expression.clone(),
                Expression::int(1),
            )
        })
        .collect();
    Ok(Some((target, last)))
}

/// `body`'s nests joined over the loops their extents map, each store read once at the cells the map gives it. `body`
/// itself where its loops stand so already.
///
/// Each store and what it needs is a nest ([`gather`]); the nests are taken in the order of what they compute, each
/// with its loops in storage order. A loop pairs with the first loop made so far of its extent that the nest has not
/// paired yet, else it is a loop of its own. The loop more nests have stands outside, then the loop made first. Each
/// nest stands in its loops in that order: a nest of fewer loops stands outside the loops it lacks, where the loops
/// it has come first.
pub(crate) fn shared(body: &Body) -> Result<Body> {
    let (mut loops, mut above, mut gathered) = (Vec::new(), Vec::new(), Vec::new());
    gather(body, &mut loops, &mut above, &mut 0, &mut gathered)?;
    if gathered.len() < 2 && gathered.iter().all(|nest| nest.loops.is_empty()) {
        return Ok(body.clone());
    }
    let mut keyed = Vec::with_capacity(gathered.len());
    for (given, nest) in gathered.into_iter().enumerate() {
        let (key, nest) = nest.in_storage_order()?;
        keyed.push((key, nest, given));
    }
    keyed.sort_by(|(a, _, _), (b, _, _)| a.cmp(b));

    let mut taken: HashSet<Name> = body
        .axis_names()
        .iter()
        .chain(body.defined())
        .copied()
        .collect();
    let mut cut = false;
    while cut_into_digits(&mut keyed, &mut taken) {
        cut = true;
    }
    // A body that loads what it stores reads, at each load, what its store there wrote: along the loops two nests share,
    // the cell is stored in the same round or an earlier one, and in the same round the store stands first. Where a
    // shared loop breaks that the two loops are apart, and a nest whose own reads it breaks keeps its loops in the
    // order it was given.
    // A loop whose extent is a multiple of loops of another nest that no loop of the first pairs with is cut into
    // digits that meet them, where the joined form then has no more loops than without the cut. Only after the maps
    // from buffers and equal extents, and only where the check of a store and its reads lets the two share.
    let mut refused: HashSet<Cut> = HashSet::new();
    let mut trial: Option<(Vec<_>, usize, Cut)> = None;
    let (made, maps, sequences, members, ordered) = loop {
        let settled = (|| -> Result<_> {
            let touched = touched_of(&keyed);
            stored_once(&touched)?;
            let edges = stored_and_loaded(&touched);
            let settled = {
                let mut given = vec![false; keyed.len()];
                let mut apart: HashSet<(usize, usize, usize, usize)> = HashSet::new();
                let mut inside: HashSet<(usize, usize, usize)> = HashSet::new();
                loop {
                    let (mut made, maps) = mapped(&keyed, &touched, &apart);
                    let sequences = in_order_of_count(&mut made, &maps, &keyed, &given, &inside);
                    let broken = match read_after_stored(
                        &edges, &keyed, &maps, &sequences, &given, &made, &taken,
                    ) {
                        Ok((alike, back)) => match writers_first(keyed.len(), alike, back) {
                            Ok((members, ordered)) => {
                                match pulled_ahead(&members, &maps, &sequences, &ordered) {
                                    None => break (made, maps, sequences, members, ordered),
                                    Some(broken) => broken,
                                }
                            }
                            Err(waiting) => Broken::Cycle(waiting),
                        },
                        Err(broken) => broken,
                    };
                    match broken {
                        Broken::Itself(buffer) => {
                            return Err(Error::Value(format!(
                                "a store of {buffer} loads a cell of it no earlier: every cell of {buffer} ahead of what reads it \
                             is no order"
                            )));
                        }
                        Broken::Own(at) => given[at] = true,
                        Broken::Inside(pairs) => {
                            let held = inside.len();
                            inside.extend(&pairs);
                            if inside.len() == held {
                                given[pairs[0].0] = true;
                            }
                        }
                        // Nests that read each other in one round stand in the loops they were given, where each reads the other
                        // a step back.
                        Broken::Cycle(waiting) => {
                            if waiting.iter().all(|at| given[*at]) {
                                return Err(Error::Value(
                                "the nests of a kernel each load in one round what another stores in it"
                                    .into(),
                            ));
                            }
                            for at in waiting {
                                given[at] = true;
                            }
                        }
                        Broken::Shared(pair) => {
                            if !apart.insert(pair) {
                                return Err(Error::Value(
                                    "the join of a body that loads what it stores did not settle"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
            };
            Ok(settled)
        })();
        if let Some((saved, before, cut_by)) = trial.take() {
            let more = settled
                .as_ref()
                .map_or(true, |(made, ..)| made.len() > before);
            if more {
                keyed = saved;
                refused.insert(cut_by);
                continue;
            }
            cut = true;
        }
        let (made, maps, sequences, members, ordered) = settled?;
        // A cut the map alone gives no more sharing for is no trial: only one it does is held to the check.
        let next = loop {
            let Some(cut_by) = by_extent(&keyed, &maps, &refused) else {
                break None;
            };
            let mut trial = keyed.clone();
            for (node, var) in &cut_by.0 {
                cut_loop(&mut trial, &mut taken, *node, *var, &cut_by.1);
            }
            let (loops, _) = mapped(&trial, &touched_of(&trial), &HashSet::new());
            if loops.len() <= made.len() {
                break Some((trial, cut_by));
            }
            refused.insert(cut_by);
        };
        if let Some((next, cut_by)) = next {
            trial = Some((std::mem::replace(&mut keyed, next), made.len(), cut_by));
            continue;
        }
        break (made, maps, sequences, members, ordered);
    };
    // A load of a cell no store fills reads what the buffer held: it stands ahead of the stores, as the loads of a state
    // no store of the round fills do.
    let touched = touched_of(&keyed);
    let touches = || touched.iter().flatten();
    let state = touches().any(|store| {
        store.stores && touches().any(|load| !load.stores && load.buffer == store.buffer)
    });
    // A fold is a loop like any other: one a nest folds over where its loops end pairs with the loop of its extent that
    // a nest standing in those loops has next, which then runs inside the fold.
    let mut folds: Vec<Vec<(usize, usize)>> = vec![Vec::new(); keyed.len()];
    // The loops that stand ahead of another for a fold in the later that waits on one in the earlier.
    let mut ahead: HashSet<(usize, usize)> = HashSet::new();
    for (at, (_, nest, _)) in keyed.iter().enumerate().filter(|_| !state) {
        let flat = nest.flat();
        for (index, stmt) in flat.stmts().iter().enumerate() {
            let Statement::Loop(fold) = &**stmt else {
                continue;
            };
            if !super::siblings::folds(fold)
                || fold.body.has_side_effects()
                || fold.range.is_some()
                || fold.step.is_some()
            {
                continue;
            }
            // A fold stands at the outermost loop that binds what it reads: one that reads no coordinate of a loop of
            // its nest stands outside it, where the nest's next loop is not the one another nest has next.
            let (cone, read) = flat.backward_cone(&exposed_defines(stmt));
            if !nest
                .loops
                .iter()
                .all(|around| read.contains(&around.held.axis.name))
            {
                continue;
            }
            let depth = sequences[at].len();
            // Two folds of one nest run in one loop unless one waits on the other, and the loops of two that do run in the
            // one order every nest asks for.
            let waited: Vec<usize> = (folds[at].iter())
                .filter(|(held, _)| cone.iter().any(|read| read.stmt() == &flat.stmts()[*held]))
                .map(|(_, held)| *held)
                .collect();
            let waits = |next: usize| {
                let (mut behind, mut seen) = (vec![next], HashSet::from([next]));
                while let Some(from) = behind.pop() {
                    let after = ahead.iter().filter(|(first, _)| *first == from);
                    behind.extend(
                        after
                            .map(|(_, then)| *then)
                            .filter(|then| seen.insert(*then)),
                    );
                }
                waited.iter().any(|held| seen.contains(held))
            };
            let found = (0..keyed.len())
                .filter(|other| *other != at)
                .find_map(|other| {
                    let next = *sequences[other].get(depth)?;
                    let free = sequences[other].starts_with(&sequences[at]) && !waits(next);
                    (free && made[next].0.extent.expression == fold.axis.extent.expression)
                        .then_some(next)
                });
            if let Some(next) = found {
                ahead.extend(waited.iter().map(|held| (*held, next)));
                folds[at].push((index, next));
            }
        }
    }
    let given_order = (ordered.iter()).all(|(a, b)| stands_after(&keyed[*a].1, &keyed[*b].1));
    // A body that loads what it stores is always written again: its loads of a cell no store of the round touches then
    // meet, wherever the text put them.
    if !state
        && !cut
        && folds.iter().all(Vec::is_empty)
        && given_order
        && stands(&keyed, &maps, &sequences)
    {
        return Ok(body.clone());
    }
    let names = loop_names(made.len(), &taken);
    // A store is read as a call of its value where the body holds no call of its own: the expansion that places the
    // value expands every call, and a body that keeps a subroutine keeps it. A store a nest of the body loads stays
    // where its readers find it.
    let called = !state
        && !body
            .iter_stmts()
            .iter()
            .any(|stmt| matches!(**stmt, Statement::Call(_)));
    let mut leaves = Vec::with_capacity(keyed.len());
    for (at, ((_, nest, _), map)) in keyed.iter().zip(&maps).enumerate() {
        let sigma = renamed(nest, map, &names);
        leaves.push(read_once(nest, at, &sigma, called && folds[at].is_empty())?);
    }
    let tree = Tree {
        sequences: &sequences,
        leaves: &leaves,
        folds: &folds,
        made: &made,
        names: &names,
        late: state.then_some(&ordered[..]),
    };
    let joined = Body::new(tree.written(&members, 0));
    match called {
        true => expand_calls(&joined),
        false => Ok(joined),
    }
}

/// The loop `node` of `var` cut into `digits` (each a multiple and an extent, the highest multiple first) in every nest
/// that stands in it, its coordinate their sum.
fn cut_loop(
    keyed: &mut [(impl Sized, Nest, usize)],
    taken: &mut HashSet<Name>,
    node: usize,
    var: Name,
    digits: &[(i64, i64)],
) {
    let names: Vec<Name> = (0..digits.len())
        .map(|_| {
            let mut name = Name::from(format!("{var}_d").as_str());
            while taken.contains(&name) {
                name = Name::from(format!("{name}_").as_str());
            }
            taken.insert(name);
            name
        })
        .collect();
    let sigma = HashMap::from([(var, spelled(digits, &names))]);
    for (_, nest, _) in keyed.iter_mut() {
        let own = |around: &Around| around.node == node && around.held.axis.name == var;
        let Some(at) = nest.loops.iter().position(own) else {
            continue;
        };
        let around = nest.loops.remove(at);
        let parts = digits.iter().zip(&names).map(|((_, extent), name)| Around {
            held: Loop {
                axis: Axis::new(name, Dim::new(Expression::int(*extent), None), None),
                ..around.held.clone()
            },
            node,
        });
        nest.loops.splice(at..at, parts.collect::<Vec<_>>());
        for (_, stmt) in nest.stmts.iter_mut() {
            *stmt = Statement::substitute(stmt, &sigma);
        }
    }
}

/// A cut of a joined loop, the loops the nests in it have for it by node and name, into digits, each a multiple and an
/// extent, the highest first. All of them are cut, so the nests that share the loop share its digits.
type Cut = (Vec<(usize, Name)>, Vec<(i64, i64)>);

/// Where no loop of one nest pairs with a loop of another, the cut of it into digits that meet loops of the other that
/// pair with none of the first's ([`digits_meeting`]).
fn by_extent(
    keyed: &[(impl Sized, Nest, usize)],
    maps: &[Vec<usize>],
    refused: &HashSet<Cut>,
) -> Option<Cut> {
    let literal = |around: &Around| {
        let axis = &around.held.axis;
        (axis.extent.expression.int_literal()).filter(|_| axis.window.is_none())
    };
    for x in 0..keyed.len() {
        for y in (0..keyed.len()).filter(|y| *y != x) {
            let lone = |of: usize, other: usize| {
                (keyed[of].1.loops.iter().zip(&maps[of]))
                    .filter(move |(_, made)| !maps[other].contains(made))
                    .filter_map(move |(around, made)| Some((*made, literal(around)?)))
            };
            let theirs: Vec<i64> = lone(y, x).map(|(_, extent)| extent).collect();
            for (joined, extent) in lone(x, y) {
                let Some(digits) = digits_meeting(extent, &theirs) else {
                    continue;
                };
                let digits = digits.iter().map(|(by, of, _)| (*by, *of)).collect();
                let mut own = Vec::new();
                let mut held = false;
                for ((_, nest, _), map) in keyed.iter().zip(maps) {
                    for (around, _) in nest.loops.iter().zip(map).filter(|(_, at)| **at == joined) {
                        let var = around.held.axis.name;
                        held |= by_quotient(&nest.flat(), var);
                        own.push((around.node, var));
                    }
                }
                own.sort_unstable();
                own.dedup();
                let cut = (own, digits);
                if !held && !refused.contains(&cut) {
                    return Some(cut);
                }
            }
        }
    }
    None
}

/// Where a nest walks a buffer at one position by a loop alone, and another nest walks it there by a sum of its loops
/// that spells the digits of that loop's extent (`X[h]` beside `X[3 * a + b]`, `h` of 6, `a` of 2, `b` of 3), the loop
/// is the loops of those digits in every nest that stands in it, the highest outermost, and its coordinate their sum,
/// the highest multiple first: then the map pairs each digit with a loop. Whether it cut a loop.
fn cut_into_digits(keyed: &mut [(impl Sized, Nest, usize)], taken: &mut HashSet<Name>) -> bool {
    let touched = touched_of(keyed);
    let found = keyed.iter().enumerate().find_map(|(x, (_, nest, _))| {
        nest.loops.iter().find_map(|around| {
            let axis = &around.held.axis;
            let extent = axis
                .extent
                .expression
                .int_literal()
                .filter(|_| axis.window.is_none())?;
            let mine = touched[x].iter().filter(|touch| !touch.call);
            mine.into_iter().find_map(|mine| {
                let position = mine
                    .index
                    .iter()
                    .position(|entry| alone(entry, axis.name))?;
                (touched.iter().enumerate())
                    .filter(|(y, _)| *y != x)
                    .flat_map(|(y, theirs)| theirs.iter().map(move |other| (y, other)))
                    .filter(|(_, other)| !other.call && other.buffer == mine.buffer)
                    .find_map(|(y, other)| {
                        digits_spelled(other.index.get(position)?, &keyed[y].1, extent)
                    })
                    .map(|digits| (around.node, axis.name, digits))
            })
        })
    });
    let Some((node, var, digits)) = found else {
        return false;
    };
    cut_loop(keyed, taken, node, var, &digits);
    true
}

/// The digits of a coordinate of `extent` that `entry` spells by loops of `nest`, the highest first: the multiple of
/// each and its extent, whatever constant stands beside them. `None` where it is no such sum: a loop of no literal
/// extent, a multiple that is not the product of the extents below it, or a single loop.
fn digits_spelled(entry: &Expression, nest: &Nest, extent: i64) -> Option<Vec<(i64, i64)>> {
    let sum = affine(entry)?;
    if sum.terms.len() < 2 {
        return None;
    }
    let mut digits = (sum.terms.iter())
        .map(|(name, multiple)| {
            let around = nest
                .loops
                .iter()
                .find(|around| around.held.axis.name == *name)?;
            Some((*multiple, around.held.axis.extent.expression.int_literal()?))
        })
        .collect::<Option<Vec<_>>>()?;
    digits.sort_unstable_by(|a, b| b.cmp(a));
    let mut below = 1;
    for (multiple, of) in digits.iter().rev() {
        if *multiple != below || *of < 2 {
            return None;
        }
        below *= of;
    }
    (below == extent).then_some(digits)
}

/// A kernel stores each cell once: an error where two stores of one buffer are not provably of other cells.
fn stored_once(touched: &[Vec<Touch>]) -> Result<()> {
    let stores: Vec<&Touch> = touched
        .iter()
        .flatten()
        .filter(|touch| touch.stores)
        .collect();
    for (at, one) in stores.iter().enumerate() {
        for other in stores[at + 1..]
            .iter()
            .filter(|other| other.buffer == one.buffer)
        {
            if !one.apart(other) {
                return Err(Error::Value(format!(
                    "two statements store {}, and nothing says they store other cells of it",
                    one.buffer
                )));
            }
        }
    }
    Ok(())
}

/// The map: per nest, the loop each of its loops (in storage order) is. A loop pairs with the loop of a nest made
/// before it that a buffer both touch is indexed by at one position, first where one stores it and the other loads
/// it, then where both load or both store it, by the same multiple in both. Every loop a buffer pairs is paired first;
/// then each other loop pairs with the first loop made so far of its extent that the nest has not paired yet, else it
/// is a loop of its own; never with a loop `apart` names.
fn mapped(
    keyed: &[(impl Sized, Nest, usize)],
    touched: &[Vec<Touch>],
    apart: &HashSet<(usize, usize, usize, usize)>,
) -> (Vec<(Arc<Axis>, Loop, usize)>, Vec<Vec<usize>>) {
    let mut made: Vec<(Arc<Axis>, Loop, usize)> = Vec::new();
    let mut maps: Vec<Vec<usize>> = Vec::with_capacity(keyed.len());
    for (x, (_, nest, _)) in keyed.iter().enumerate() {
        let along: Vec<Vec<usize>> = (nest.loops.iter())
            .map(|around| walked_alike(keyed, touched, &maps, x, around.held.axis.name))
            .collect();
        // The loops a buffer pairs come first: a pairing by extent alone takes no loop from one of them.
        let mut map: Vec<usize> = vec![usize::MAX; nest.loops.len()];
        for (by_buffer, (k, around)) in [true, false].into_iter().flat_map(|by_buffer| {
            nest.loops
                .iter()
                .enumerate()
                .map(move |held| (by_buffer, held))
        }) {
            if map[k] != usize::MAX {
                continue;
            }
            let extent = &around.held.axis.extent.expression;
            let kept_apart = |at: &usize| {
                (maps.iter().enumerate()).any(|(y, theirs)| {
                    (theirs.iter().enumerate()).any(|(ky, m)| {
                        m == at
                            && (apart.contains(&(x, k, y, ky)) || apart.contains(&(y, ky, x, k)))
                    })
                })
            };
            let open = |at: &usize| {
                !map.contains(at)
                    && made[*at].0.extent.expression == *extent
                    && !(maps.iter().enumerate()).any(|(y, theirs)| {
                        (theirs.iter().enumerate()).any(|(ky, m)| {
                            m == at
                                && (apart.contains(&(x, k, y, ky))
                                    || apart.contains(&(y, ky, x, k)))
                        })
                    })
            };
            // Extents alone pair a loop only where no buffer gives its map: one whose buffer's pairing is kept apart is
            // a loop of its own.
            let free = match by_buffer {
                true => match along[k].iter().copied().find(&open) {
                    None => continue,
                    found => found,
                },
                false => (!along[k].iter().any(kept_apart))
                    .then(|| (0..made.len()).find(&open))
                    .flatten(),
            };
            let at = free.unwrap_or_else(|| {
                made.push((around.held.axis.clone(), around.held.clone(), 0));
                made.len() - 1
            });
            // How many nests a buffer pairs in the loop.
            made[at].2 += usize::from(by_buffer);
            // A size hint is the loop's whichever nest states it: the largest one stated.
            let (hint, default) = (
                around.held.axis.extent.hint,
                around.held.axis.extent.default_hint(),
            );
            let held = &mut made[at].0;
            if hint != default
                && (held.extent.hint == held.extent.default_hint() || hint > held.extent.hint)
            {
                Arc::make_mut(held).extent.hint = hint;
            }
            // So is a window: the loop is the part of its parent's whichever nest says so.
            if held.window.is_none() && around.held.axis.window.is_some() {
                let (theirs, ours) = (around.held.axis.name, held.name);
                let window = around
                    .held
                    .axis
                    .renamed(&mut |name| (name == theirs).then_some(ours))
                    .window
                    .clone();
                Arc::make_mut(held).window = window;
            }
            map[k] = at;
        }
        maps.push(map);
    }
    (made, maps)
}

/// The joined loops that a buffer pairs the loop `var` of nest `x` with, the best first: a nest ahead of it touches the
/// buffer at the same position by a loop of the same multiple. One nest's store with the other's load come first, then
/// the pairing more touches give, then the loop made first: the text's order of the loads, which the join itself changes,
/// decides nothing.
fn walked_alike(
    keyed: &[(impl Sized, Nest, usize)],
    touched: &[Vec<Touch>],
    maps: &[Vec<usize>],
    x: usize,
    var: Name,
) -> Vec<usize> {
    let mut along: Vec<(bool, usize)> = Vec::new();
    for mine in touched[x].iter().filter(|mine| !mine.called) {
        let found = (mine.index.iter().enumerate())
            .find_map(|(position, entry)| Some((position, walks(entry, var)?)));
        let Some((position, multiple)) = found else {
            continue;
        };
        for (y, theirs) in maps.iter().enumerate() {
            for other in touched[y].iter().filter(|other| {
                other.buffer == mine.buffer && other.call == mine.call && !other.called
            }) {
                let walked = other.index.get(position).and_then(|entry| {
                    (keyed[y].1.loops.iter())
                        .position(|own| walks(entry, own.held.axis.name) == Some(multiple))
                });
                along.extend(walked.map(|ky| (mine.stores == other.stores, theirs[ky])));
            }
        }
    }
    let votes = |at: usize| along.iter().filter(|(_, other)| *other == at).count();
    let mut best: Vec<_> = (along.iter())
        .map(|(alike, at)| (*alike, std::cmp::Reverse(votes(*at)), *at))
        .collect();
    best.sort_unstable();
    best.into_iter().map(|(_, _, at)| at).collect()
}

/// A load or a store of a nest, or a call: a value the nest reads at the call's arguments, as a load reads a cell.
struct Touch {
    /// The buffer, or the subroutine a call names.
    buffer: Name,
    call: bool,
    /// Whether a call makes this load: the cell check reads it, the map reads the call.
    called: bool,
    index: Exprs,
    stores: bool,
    /// The statement of the nest's own that holds it, where that is a loop.
    held: Option<usize>,
    /// The nest's loops its statement stands in, by their place in the nest: a value the nest needs may stand outside
    /// some.
    around: Vec<usize>,
    /// The branches of the conditionals it stands in: the conditional, and whether it is the else branch.
    branch: Vec<(usize, bool)>,
    /// The values each position of the index takes over the nest's loops. This and `fixed` are read for a buffer the
    /// nests store, and empty for any other.
    cells: Vec<Option<crate::expr::Interval>>,
    /// Each position of the index as an affine sum, where it names no loop of the nest: one cell whatever the loops.
    fixed: Vec<Option<crate::expr::Affine>>,
}

impl Touch {
    /// Whether the two touch other cells whatever the loops: one position of the one stays below the other's, or
    /// names no loop and stands a constant apart from the other's; or they stand in the two branches of one
    /// conditional.
    fn apart(&self, other: &Touch) -> bool {
        let exclusive = (self.branch.iter()).any(|(id, side)| {
            other
                .branch
                .iter()
                .any(|(theirs, other)| id == theirs && side != other)
        });
        let below = self.cells.iter().zip(&other.cells).any(|pair| match pair {
            (Some(a), Some(b)) => a.hi < b.lo || b.hi < a.lo,
            _ => false,
        });
        exclusive
            || below
            || self.fixed.iter().zip(&other.fixed).any(|pair| match pair {
                (Some(a), Some(b)) => a.terms == b.terms && a.constant != b.constant,
                _ => false,
            })
    }
}

/// The loops the statements of `nest` hold, each over its whole axis.
fn own_loops(nest: &Nest) -> Vec<Arc<Axis>> {
    let mut out: Vec<Arc<Axis>> = Vec::new();
    for stmt in nest.flat().iter_stmts().iter() {
        if let Statement::Loop(l) = &**stmt {
            out.push(l.axis.clone());
        }
    }
    // Two loops of one name are one here: the longer, where the extents say which.
    let extent = |axis: &Arc<Axis>| axis.extent.expression.int_literal();
    out.sort_by_key(|axis| (axis.name, std::cmp::Reverse(extent(axis))));
    out.dedup_by(|next, held| next.name == held.name);
    out
}

/// Every buffer each nest loads or stores.
fn touched_of(keyed: &[(impl Sized, Nest, usize)]) -> Vec<Vec<Touch>> {
    let stored: HashSet<Name> = (keyed.iter())
        .flat_map(|(_, nest, _)| nest.flat().buffers().1.clone())
        .collect();
    (keyed.iter())
        .map(|(_, nest, _)| {
            let ctx = (nest.loops.iter()).fold(SimplifyCtx::empty(), |ctx, around| {
                extend_simplify_ctx(&ctx, &around.held.axis)
            });
            let own = own_loops(nest);
            let ctx = (own.iter()).fold(ctx, |ctx, axis| extend_simplify_ctx(&ctx, axis));
            let loops: HashSet<Name> = (nest.loops.iter())
                .map(|around| around.held.axis.name)
                .chain(own.iter().map(|axis| axis.name))
                .collect();
            let one = |buffer: Name,
                       index: &Exprs,
                       stores: bool,
                       call: bool,
                       called: bool,
                       held: Option<usize>| {
                let compared = || index.iter().filter(|_| stored.contains(&buffer));
                let cells = compared().map(|at| at.range(&ctx)).collect();
                let fixed = compared()
                    .map(|at| crate::expr::Affine::of(at, &|name| !loops.contains(&name)))
                    .collect();
                Touch {
                    fixed,
                    buffer,
                    call,
                    called,
                    index: index.clone(),
                    stores,
                    held,
                    around: Vec::new(),
                    branch: Vec::new(),
                    cells,
                }
            };
            let touch = |stmt: &Statement, held: Option<usize>| match stmt {
                Statement::Load(load) => {
                    vec![one(load.input, &load.index, false, false, false, held)]
                }
                Statement::Write(write) => {
                    vec![one(write.output, &write.index, true, false, false, held)]
                }
                Statement::Call(call) => {
                    let mut loads = Vec::new();
                    loads_of_call(
                        &call.target.0,
                        &call.args,
                        call.recur.as_ref(),
                        held.is_some(),
                        0,
                        &mut loads,
                    );
                    // A loop of the subroutine holds no statement of the nest's.
                    let made = (loads.iter())
                        .map(|(buffer, index, _)| one(*buffer, index, false, false, true, held));
                    std::iter::once(one(
                        call.target.0.name,
                        &call.args,
                        false,
                        true,
                        false,
                        held,
                    ))
                    .chain(made)
                    .collect()
                }
                _ => Vec::new(),
            };
            // A statement under a guard touches what it touches whenever the guard holds: the check reads it as if
            // it always does, and the two branches of one conditional as never in one round.
            fn walk(
                stmt: &Statement,
                held: Option<usize>,
                branch: &mut Vec<(usize, bool)>,
                touch: &dyn Fn(&Statement, Option<usize>) -> Vec<Touch>,
                out: &mut Vec<Touch>,
            ) {
                match stmt {
                    Statement::Loop(l) => (l.body.stmts().iter())
                        .for_each(|inner| walk(inner, held, branch, touch, out)),
                    Statement::Cond(c) => {
                        let id = c as *const _ as usize;
                        for (side, body) in [(false, &c.body), (true, &c.else_body)] {
                            branch.push((id, side));
                            (body.stmts().iter())
                                .for_each(|inner| walk(inner, held, branch, touch, out));
                            branch.pop();
                        }
                    }
                    other => out.extend(touch(other, held).into_iter().map(|mut made| {
                        made.branch = branch.clone();
                        made
                    })),
                }
            }
            let mut out = Vec::new();
            for (at, (node, stmt)) in nest.stmts.iter().enumerate() {
                let held = matches!(&**stmt, Statement::Loop(_)).then_some(at);
                let from = out.len();
                walk(stmt, held, &mut Vec::new(), &touch, &mut out);
                let around: Vec<usize> = (nest.loops.iter().enumerate())
                    .filter(|(_, loop_)| loop_.node < *node)
                    .map(|(own, _)| own)
                    .collect();
                (out[from..].iter_mut()).for_each(|touch| touch.around = around.clone());
            }
            out
        })
        .collect()
}

/// The loads a call of `target` at `args` makes: its body's, and those of every call and read of a recurrence in it, each
/// with whether a loop holds it. A recurrence also reads its earlier steps, which are stored no later than the step it is
/// called at, so its loads at that step are the ones a cell check needs.
fn loads_of_call(
    target: &Subroutine,
    args: &Exprs,
    recur: Option<&crate::field::SubroutineRef>,
    held: bool,
    depth: usize,
    out: &mut Vec<(Name, Exprs, bool)>,
) {
    if depth > 8 {
        return;
    }
    let sigma: HashMap<Name, Expression> = (target.axes.iter().map(|axis| axis.name))
        .zip(args.iter().cloned())
        .collect();
    let at =
        |index: &Exprs| -> Exprs { index.iter().map(|entry| entry.substitute(&sigma)).collect() };
    let walk = |stmt: &Statement, held: bool, out: &mut Vec<(Name, Exprs, bool)>| match stmt {
        Statement::Load(load) => out.push((load.input, at(&load.index), held)),
        Statement::Call(call) => {
            let inner = call.recur.as_ref().or(recur);
            loads_of_call(&call.target.0, &at(&call.args), inner, held, depth + 1, out);
        }
        // A value of a step reads the recurrence its call names; a recurrence's own earlier steps add no later cell.
        Statement::Recur(read) if target.seed.is_none() => {
            if let Some(recurrence) = recur {
                loads_of_call(&recurrence.0, &at(&read.args), None, held, depth + 1, out);
            }
        }
        _ => {}
    };
    for stmt in target.body.stmts() {
        match &**stmt {
            Statement::Loop(_) => {
                for inner in Body::new(vec![stmt.clone()]).iter_stmts().iter() {
                    walk(inner, true, out);
                }
            }
            other => walk(other, held, out),
        }
    }
}

/// Per store of one nest and load of another (or of the same nest) that may touch one cell: the nests, the buffer,
/// the index of the store and of the load, whether one loop of the nest's own statements holds both, and, where one of
/// a nest's own stands in a loop of the nest the other stands outside, the loops both stand in.
type Edge = (usize, usize, Name, Exprs, Exprs, bool, Option<Vec<usize>>);

fn stored_and_loaded(touched: &[Vec<Touch>]) -> Vec<Edge> {
    let mut edges = Vec::new();
    for (w, stores) in touched.iter().enumerate() {
        for store in stores.iter().filter(|touch| touch.stores) {
            for (r, loads) in touched.iter().enumerate() {
                let loads = loads
                    .iter()
                    .filter(|load| !load.stores && !load.call && load.buffer == store.buffer);
                for load in loads.filter(|load| !store.apart(load)) {
                    let held = store.held.is_some() && store.held == load.held;
                    let both = (w == r && store.around != load.around).then(|| {
                        (store.around.iter().copied())
                            .filter(|own| load.around.contains(own))
                            .collect()
                    });
                    edges.push((
                        w,
                        r,
                        store.buffer,
                        store.index.clone(),
                        load.index.clone(),
                        held,
                        both,
                    ));
                }
            }
        }
    }
    edges
}

/// Each nest's loops, the loop more nests have outside, then a loop a nest reads its own store back along (the steps
/// of a state, outside the cells they mix), then the loop a buffer pairs in more nests, then the loop made first; a nest `given` marks in the order it was given.
/// A loop `inside` names (a nest, then its loop and the loop it stands in) stands inside that loop in every nest.
fn in_order_of_count(
    made: &mut [(Arc<Axis>, Loop, usize)],
    maps: &[Vec<usize>],
    keyed: &[(impl Sized, Nest, usize)],
    given: &[bool],
    inside: &HashSet<(usize, usize, usize)>,
) -> Vec<Vec<usize>> {
    let paired: Vec<usize> = (made.iter_mut())
        .map(|held| std::mem::take(&mut held.2))
        .collect();
    let mut steps = vec![false; made.len()];
    for (map, (_, nest, _)) in maps.iter().zip(keyed) {
        let flat = nest.flat();
        for (at, around) in map.iter().zip(&nest.loops) {
            made[*at].2 += 1;
            steps[*at] |= flat.reads_back(&around.held.axis.name);
        }
    }
    let mut rank: Vec<usize> = (0..made.len()).collect();
    rank.sort_by_key(|at| {
        let (count, paired) = (made[*at].2, paired[*at]);
        (
            std::cmp::Reverse(count),
            !steps[*at],
            std::cmp::Reverse(paired),
            *at,
        )
    });
    // The loops in rank order, each behind the loops it stands inside where they are made.
    let within: Vec<(usize, usize)> = (inside.iter())
        .map(|(nest, own, outer)| (maps[*nest][*own], maps[*nest][*outer]))
        .filter(|(own, outer)| own != outer)
        .collect();
    let mut place = vec![usize::MAX; made.len()];
    for position in 0..made.len() {
        let free = |at: &&usize| {
            place[**at] == usize::MAX
                && (within.iter()).all(|(own, outer)| own != *at || place[*outer] != usize::MAX)
        };
        let next = rank
            .iter()
            .find(free)
            .or_else(|| rank.iter().find(|at| place[**at] == usize::MAX));
        place[*next.unwrap()] = position;
    }
    let mut sequences: Vec<Vec<usize>> = (maps.iter().zip(keyed).zip(given))
        .map(|((map, (_, nest, _)), given)| {
            let mut own: Vec<usize> = (0..map.len()).collect();
            match given {
                true => own.sort_by_key(|own| nest.loops[*own].node),
                false => own.sort_by_key(|own| place[map[*own]]),
            }
            own.iter().map(|own| map[*own]).collect()
        })
        .collect();
    // The loops a nest shares with no other nest stand in the order of its stored index: no count orders them.
    for at in (0..sequences.len()).filter(|at| !given[*at]) {
        let common = |other: &Vec<usize>| {
            sequences[at]
                .iter()
                .zip(other)
                .take_while(|(a, b)| a == b)
                .count()
        };
        let shared = (sequences.iter().enumerate())
            .filter(|(other, _)| *other != at)
            .map(|(_, other)| common(other))
            .max()
            .unwrap_or(0);
        let own = |made: &usize| maps[at].iter().position(|own| own == made).unwrap();
        let mut rest: Vec<usize> = sequences[at][shared..].to_vec();
        rest.sort_by_key(own);
        // A loop the nest's steps mix stays inside its loop of steps.
        let mut ordered: Vec<usize> = Vec::with_capacity(rest.len());
        while ordered.len() < rest.len() {
            let free = |made: &&usize| {
                !ordered.contains(*made)
                    && (inside.iter()).all(|(nest, inner, outer)| {
                        *nest != at
                            || maps[at][*inner] != **made
                            || !rest.contains(&maps[at][*outer])
                            || ordered.contains(&maps[at][*outer])
                    })
            };
            let next = rest
                .iter()
                .find(free)
                .or_else(|| rest.iter().find(|made| !ordered.contains(*made)));
            ordered.push(*next.unwrap());
        }
        sequences[at].truncate(shared);
        sequences[at].extend(ordered);
    }
    sequences
}

/// Where a load reads a cell stored in a later round: the nest whose own loads do so, or the reader and its loop at the
/// shared loop that does.
enum Broken {
    Itself(Name),
    Own(usize),
    /// A nest's own load reads other cells of its store at a loop: the loop stands inside the nest's loops along which
    /// the load reads an earlier round, one or the digits of one (per such loop the nest, then its two loops).
    Inside(Vec<(usize, usize, usize)>),
    Cycle(Vec<usize>),
    Shared((usize, usize, usize, usize)),
}

/// The pairs of rounds in which a store fills the cell a load reads: a polyhedron over the loops of the load's round, by
/// name, and those of the store's, primed. One per way the selects of the two indices fall, and more pairs than there
/// are where an index is not affine. The rounds of loops one inside the other run in the order of their coordinates,
/// the outermost first, so the digits of one coordinate compare as the digits of a number do.
struct Rounds<'a> {
    ways: Vec<IntegerPolyhedron>,
    names: &'a [Name],
}

/// `name` in the round of the store.
fn primed(name: Name) -> Name {
    Name::from(format!("{name}'").as_str())
}

impl<'a> Rounds<'a> {
    fn of(
        store: &[Expression],
        load: &[Expression],
        names: &'a [Name],
        made: &[(Arc<Axis>, Loop, usize)],
        own: &[(Name, Expression)],
    ) -> Rounds<'a> {
        let sigma: HashMap<Name, Expression> = (names.iter())
            .map(|name| (*name, Expression::var(&primed(*name))))
            .collect();
        let mut within = IntegerPolyhedron::universe();
        let joined = made.iter().zip(names).flat_map(|((axis, _, _), name)| {
            [*name, primed(*name)].map(|var| (var, axis.extent.expression.clone()))
        });
        for (var, extent) in joined.chain(own.iter().cloned()) {
            let var = Expression::var(&var);
            let bounds = [
                Expression::binary(Operation::LessEqual, Expression::int(0), var.clone()),
                Expression::binary(Operation::Less, var, extent),
            ];
            for bound in bounds {
                if let Some(bound) = Constraint::of(&bound, &|_| true) {
                    within.constrain(bound);
                }
            }
        }
        let mut ways = Vec::new();
        let cells = (store.iter().map(|at| at.substitute(&sigma)))
            .zip(load.iter().cloned())
            .map(|(store, load)| Expression::binary(Operation::Subtract, store, load))
            .collect();
        one_cell(cells, within, &mut ways);
        Rounds { ways, names }
    }

    /// Whether some round of the store is the load's at the loops `outer`, and is as `inner` says beside the load's at
    /// one more loop.
    fn stored(&self, outer: &[usize], inner: Option<(usize, Ordering)>) -> bool {
        let held: Vec<Constraint> = (outer.iter().map(|at| (*at, Ordering::Equal)))
            .chain(inner)
            .map(|(at, order)| {
                let sign = if order == Ordering::Less { -1 } else { 1 };
                let name = self.names[at];
                Constraint {
                    sum: Affine {
                        terms: [(primed(name), sign), (name, -sign)].into(),
                        constant: -i64::from(order != Ordering::Equal),
                    },
                    equality: order == Ordering::Equal,
                }
            })
            .collect();
        self.ways.iter().any(|way| {
            let mut way = way.clone();
            held.iter().for_each(|held| way.constrain(held.clone()));
            way.has_point() != Some(false)
        })
    }

    /// The loops of `among` one position of `store` walks, the outermost digit first, along which every round of the
    /// store is ahead of the load's; with `beside` after them, where the position walks it too.
    fn steps(
        &self,
        store: &[Expression],
        names: &[Name],
        among: &[usize],
        beside: Option<usize>,
    ) -> Option<Vec<usize>> {
        among.iter().find_map(|step| {
            let entry = store
                .iter()
                .find(|entry| walks(entry, names[*step]).is_some())?;
            let sum = affine(entry)?;
            let mut digits: Vec<usize> = (among.iter().copied())
                .filter(|at| walks(entry, names[*at]).is_some())
                .collect();
            digits.sort_by_key(|at| std::cmp::Reverse(sum.terms[&names[*at]]));
            let mut walked = digits.clone();
            walked.extend(beside.filter(|at| walks(entry, names[*at]).is_some()));
            let ahead = (0..walked.len()).all(|depth| {
                !self.stored(&walked[..depth], Some((walked[depth], Ordering::Greater)))
            }) && !self.stored(&walked, None);
            ahead.then_some(digits)
        })
    }
}

/// The ways in which every sum of `cells` is zero within `held`, one per way their selects fall.
fn one_cell(cells: Vec<Expression>, held: IntegerPolyhedron, ways: &mut Vec<IntegerPolyhedron>) {
    let select = (cells.iter()).find_map(|cell| {
        (cell.subterms().iter())
            .find(|term| matches!(***term, Expr::Ternary(..)))
            .map(|term| (*term).clone())
    });
    if let Some(select) = select
        && let Expr::Ternary(test, first, second) = &*select
    {
        let taken = |branch: &Expression| {
            let mut swap = |term: Expression| if term == select { branch.clone() } else { term };
            cells.iter().map(|cell| cell.rebuild(&mut swap)).collect()
        };
        let (holds, _) = IntegerPolyhedron::of(test, &|_| true);
        let mut within = held.clone();
        (holds.constraints().iter()).for_each(|one| within.constrain(one.clone()));
        if !holds.is_empty() {
            one_cell(taken(first), within, ways);
        }
        match Constraint::of(test, &|_| true) {
            Some(test) => {
                for fails in test.failures() {
                    let mut within = held.clone();
                    within.constrain(fails);
                    one_cell(taken(second), within, ways);
                }
            }
            None => one_cell(taken(second), held, ways),
        }
        return;
    }
    let mut held = held;
    for cell in &cells {
        match Affine::of(cell, &|_| true) {
            Some(sum) if sum.terms.is_empty() && sum.constant != 0 => return,
            Some(sum) if !sum.terms.is_empty() => {
                held.constrain(Constraint {
                    sum,
                    equality: true,
                });
            }
            _ => {}
        }
    }
    if !held.is_empty() {
        ways.push(held);
    }
}

/// The pairs of nests a load of which may read, in one round of every loop they share, what the other stores, the
/// store first: those that meet at every cell, and those whose load reads the step before but at the first step. `Err`
/// where a load reads a cell its store fills in a later round.
fn read_after_stored(
    edges: &[Edge],
    keyed: &[(impl Sized, Nest, usize)],
    maps: &[Vec<usize>],
    sequences: &[Vec<usize>],
    given: &[bool],
    made: &[(Arc<Axis>, Loop, usize)],
    taken: &HashSet<Name>,
) -> std::result::Result<(Vec<(usize, usize)>, Vec<(usize, usize)>), Broken> {
    let names = loop_names(made.len(), taken);
    let (mut alike, mut back) = (Vec::new(), Vec::new());
    for (w, r, buffer, store, load, held, both) in edges {
        let (mut stored, loaded) = (
            renamed(&keyed[*w].1, &maps[*w], &names),
            renamed(&keyed[*r].1, &maps[*r], &names),
        );
        // A loop a statement holds is in one round of the store and another of the load, of two nests or of one. A name
        // that is a loop of the nest too is that loop's.
        let mut own: Vec<(Name, Expression)> = Vec::new();
        for axis in own_loops(&keyed[*w].1) {
            if !stored.contains_key(&axis.name) {
                let round = primed(axis.name);
                stored.insert(axis.name, Expression::var(&round));
                own.push((round, axis.extent.expression.clone()));
            }
        }
        for axis in own_loops(&keyed[*r].1) {
            if !loaded.contains_key(&axis.name) {
                own.push((axis.name, axis.extent.expression.clone()));
            }
        }
        let store: Vec<Expression> = store.iter().map(|at| at.substitute(&stored)).collect();
        let load: Vec<Expression> = load.iter().map(|at| at.substitute(&loaded)).collect();
        let rounds = Rounds::of(&store, &load, &names, made, &own);
        let shared: Vec<usize> = (sequences[*w].iter().zip(&sequences[*r]))
            .take_while(|(a, b)| a == b)
            .map(|(a, _)| *a)
            .collect();
        let (mut met, mut first) = (true, false);
        for (depth, &at) in shared.iter().enumerate() {
            let outer = &shared[..depth];
            if rounds.stored(outer, Some((at, Ordering::Greater))) {
                let own = |nest: usize, made: usize| {
                    maps[nest].iter().position(|own| *own == made).unwrap()
                };
                match (w == r, given[*w]) {
                    (true, true) => {
                        met = false;
                        break;
                    }
                    (true, false) => {
                        // The loops of the nest's, past this one, that make the load read an earlier round.
                        let later = &sequences[*w][depth + 1..];
                        let steps = rounds.steps(&store, &names, later, Some(at));
                        return Err(match steps {
                            Some(steps) => Broken::Inside(
                                (steps.into_iter())
                                    .map(|step| (*w, own(*w, at), own(*w, step)))
                                    .collect(),
                            ),
                            None => Broken::Own(*w),
                        });
                    }
                    (false, _) => return Err(Broken::Shared((*r, own(*r, at), *w, own(*w, at)))),
                }
            }
            if !rounds.stored(outer, Some((at, Ordering::Equal))) {
                met = false;
                break;
            }
            first |= rounds.stored(outer, Some((at, Ordering::Less)));
        }
        // A load that stands outside a loop of the nest its own store stands in, or inside one the store stands
        // outside, reads the cells of a round of the loops both stand in once, apart from the other's rounds: only a
        // cell an earlier round stores.
        if let Some(both) = both {
            let both: Vec<usize> = both.iter().map(|own| maps[*w][*own]).collect();
            if rounds.steps(&store, &names, &both, None).is_none() {
                return Err(Broken::Itself(*buffer));
            }
        }
        // A load of the cell its own store fills in the same round reads a value defined by itself; a loop of the
        // nest's statements that holds them runs its rounds in order.
        if met && !first && w == r && !held {
            return Err(Broken::Itself(*buffer));
        }
        // Only a load that is of the first step by a select may stand ahead of the store of its round.
        let clamped = (load.iter())
            .any(|at| (at.subterms().iter()).any(|term| matches!(**term, Expr::Ternary(..))));
        match (met && w != r, first && clamped) {
            (true, false) => alike.push((*w, *r)),
            (true, true) => back.push((*w, *r)),
            (false, _) => {}
        }
    }
    Ok((alike, back))
}

/// The nest of a pair `ordered` that the joined body writes ahead of the one it must follow, and its loop that brings it
/// there: a loop it shares with a nest ahead of that one.
fn pulled_ahead(
    members: &[usize],
    maps: &[Vec<usize>],
    sequences: &[Vec<usize>],
    ordered: &[(usize, usize)],
) -> Option<Broken> {
    let mut leaves = Vec::with_capacity(members.len());
    in_written_order(members, 0, sequences, &mut leaves);
    let mut position = vec![0; members.len()];
    for (at, member) in leaves.iter().enumerate() {
        position[*member] = at;
    }
    let (a, b) = ordered.iter().find(|(a, b)| position[*a] > position[*b])?;
    let shared = (sequences[*a].iter().zip(&sequences[*b]))
        .take_while(|(x, y)| x == y)
        .count();
    let at = *sequences[*b].get(shared)?;
    let ahead = &sequences[*b][..=shared];
    let leader = *leaves
        .iter()
        .find(|other| sequences[**other].starts_with(ahead))?;
    let own = |nest: usize| maps[nest].iter().position(|own| *own == at).unwrap();
    Some(Broken::Shared((*b, own(*b), leader, own(leader))))
}

/// Whether every statement of `reader` that loads a buffer `nest` stores stands after the store.
fn stands_after(nest: &Nest, reader: &Nest) -> bool {
    let stored: Vec<(usize, Name)> = (nest.stmts.iter())
        .filter_map(|(at, stmt)| match &**stmt {
            Statement::Write(write) => Some((*at, write.output)),
            _ => None,
        })
        .collect();
    reader.stmts.iter().all(|(at, stmt)| {
        let one = Body::new(vec![stmt.clone()]);
        let (loaded, _) = one.buffers();
        stored
            .iter()
            .all(|(own, buffer)| !loaded.contains(buffer) || own < at)
    })
}

/// The nests `members` in the order [`Tree::written`] writes their statements.
fn in_written_order(
    members: &[usize],
    depth: usize,
    sequences: &[Vec<usize>],
    out: &mut Vec<usize>,
) {
    let mut done = HashSet::new();
    for &member in members {
        match sequences[member].get(depth) {
            None => out.push(member),
            Some(&at) if done.insert(at) => {
                let held: Vec<usize> = (members.iter().copied())
                    .filter(|other| sequences[*other].get(depth) == Some(&at))
                    .collect();
                in_written_order(&held, depth + 1, sequences, out);
            }
            Some(_) => {}
        }
    }
}

/// Whether `entry` is the loop `var`, or a constant past it (the step a state is stored at).
fn alone(entry: &Expression, var: Name) -> bool {
    affine(entry).is_some_and(|sum| sum.terms.len() == 1 && sum.terms.get(&var) == Some(&1))
}

/// The multiple by which `entry` walks the loop `var` upwards, alone or beside others.
fn walks(entry: &Expression, var: Name) -> Option<i64> {
    affine(entry)?.terms.get(&var).copied().filter(|by| *by > 0)
}

/// The nests in an order in which every store of a pair `alike` names stands ahead of the load, and of a pair `back`
/// names where that leaves the order whole, else in their own; and the pairs it keeps. `Err` names the nests that
/// wait on each other where `alike` alone has no order.
fn writers_first(
    count: usize,
    alike: Vec<(usize, usize)>,
    back: Vec<(usize, usize)>,
) -> std::result::Result<(Vec<usize>, Vec<(usize, usize)>), Vec<usize>> {
    let both: Vec<(usize, usize)> = alike.iter().chain(&back).copied().collect();
    match in_pair_order(count, &both) {
        Ok(members) => Ok((members, both)),
        Err(_) => in_pair_order(count, &alike).map(|members| (members, alike)),
    }
}

/// The nests in an order in which the first of every pair stands ahead of the second, else in their own; `Err` names
/// those left waiting.
fn in_pair_order(
    count: usize,
    alike: &[(usize, usize)],
) -> std::result::Result<Vec<usize>, Vec<usize>> {
    let mut waits = vec![0usize; count];
    for (_, r) in alike {
        waits[*r] += 1;
    }
    let (mut out, mut done) = (Vec::with_capacity(count), vec![false; count]);
    while out.len() < count {
        let Some(next) = (0..count).find(|at| !done[*at] && waits[*at] == 0) else {
            return Err((0..count).filter(|at| !done[*at]).collect());
        };
        done[next] = true;
        out.push(next);
        for (_, r) in alike.iter().filter(|(w, _)| *w == next) {
            waits[*r] -= 1;
        }
    }
    Ok(out)
}

/// A name for each made loop that the body does not use.
fn loop_names(count: usize, taken: &HashSet<Name>) -> Vec<Name> {
    (0..count)
        .map(|at| {
            let mut name = Name::from(format!("loop{at}").as_str());
            while taken.contains(&name) {
                name = Name::from(format!("{name}_").as_str());
            }
            name
        })
        .collect()
}

/// Each loop of `nest` as the loop `map` makes it.
fn renamed(nest: &Nest, map: &[usize], names: &[Name]) -> HashMap<Name, Expression> {
    (nest.loops.iter().zip(map))
        .map(|(around, made)| (around.held.axis.name, Expression::var(&names[*made])))
        .collect()
}

/// Whether the nests stand in the loops the map gives them already: each in its loops in their order, and every two
/// in as many loops of one statement as they share in the map.
fn stands(
    keyed: &[(impl Sized, Nest, usize)],
    maps: &[Vec<usize>],
    sequences: &[Vec<usize>],
) -> bool {
    // The loops of each nest as they stand, outermost first: a loop stands ahead of the ones in its body.
    let given: Vec<Vec<(usize, usize)>> = keyed
        .iter()
        .zip(maps)
        .map(|((_, nest, _), map)| {
            let mut held: Vec<(usize, usize)> = nest
                .loops
                .iter()
                .map(|around| around.node)
                .zip(map.iter().copied())
                .collect();
            held.sort_unstable();
            held
        })
        .collect();
    let own = given.iter().zip(sequences).all(|(held, sequence)| {
        held.iter()
            .map(|(_, made)| *made)
            .eq(sequence.iter().copied())
    });
    own && (0..given.len()).all(|a| {
        (a + 1..given.len()).all(|b| {
            let nodes = given[a]
                .iter()
                .zip(&given[b])
                .take_while(|(x, y)| x.0 == y.0)
                .count();
            let made = sequences[a]
                .iter()
                .zip(&sequences[b])
                .take_while(|(x, y)| x == y)
                .count();
            nodes == made
        })
    })
}

/// What the nest `at` is in the joined body, its loops spelled as `sigma` says: a call of the value it stores and the
/// store of the call, where it stores one value a cell; else its statements as they are.
fn read_once(
    nest: &Nest,
    at: usize,
    sigma: &HashMap<Name, Expression>,
    called: bool,
) -> Result<Vec<Arc<Statement>>> {
    let flat = nest.flat();
    if let Some(Statement::Write(write)) = flat.stmts().last().map(|stmt| &**stmt)
        && called
        && write.values.len() == 1
    {
        let mut inner = flat.clone();
        for around in nest.loops.iter().rev() {
            inner = loop_over(around.held.axis.clone(), inner, &around.held);
        }
        // A value that reads a recurrence a step back is read where its step is: it stays as it stands.
        if let Some((target, others)) = stored_subroutine(&inner, write.output)?
            && !target.is_open()
        {
            let value = Name::from(format!("{}__{at}", write.values[0]).as_str());
            let index: Exprs = write
                .index
                .iter()
                .map(|entry| entry.substitute(sigma))
                .collect();
            let args: Exprs = index
                .iter()
                .cloned()
                .chain(others.iter().map(|entry| entry.substitute(sigma)))
                .collect();
            let store = Write {
                index,
                values: Arc::from([value]),
                ..write.clone()
            };
            return Ok(vec![
                Call::of(value, &target, args),
                Arc::new(Statement::Write(store)),
            ]);
        }
    }
    let names: HashMap<Name, Name> = flat
        .defined()
        .iter()
        .map(|name| (*name, Name::from(format!("{name}__{at}").as_str())))
        .collect();
    Ok(flat
        .stmts()
        .iter()
        .map(|stmt| Statement::substitute(&Statement::rename(stmt, &names), sigma))
        .collect())
}

/// The joined body of the nests `members` at `depth` of their loops: in the order of the nests, each nest's statements
/// where its loops end, and each loop at the first nest that has it there, or in place of the folds `folds` pairs with
/// it, which hold it. Where `late` is given each store waits to the end of its scope, or to a nest that loads it in the
/// round it is stored in, a pair of `late`: a load of an earlier round stands ahead of the store of this one.
struct Tree<'a> {
    sequences: &'a [Vec<usize>],
    leaves: &'a [Vec<Arc<Statement>>],
    folds: &'a [Vec<(usize, usize)>],
    made: &'a [(Arc<Axis>, Loop, usize)],
    names: &'a [Name],
    late: Option<&'a [(usize, usize)]>,
}

impl Tree<'_> {
    fn written(&self, members: &[usize], depth: usize) -> Vec<Arc<Statement>> {
        let (sequences, leaves, folds, names) =
            (self.sequences, self.leaves, self.folds, self.names);
        let held_by = |at: usize, prefix: &[usize]| -> Vec<usize> {
            (members.iter().copied())
                .filter(|other| {
                    sequences[*other].len() > depth
                        && sequences[*other][..depth] == *prefix
                        && sequences[*other][depth] == at
                })
                .collect()
        };
        // The loops folds hold here, and the folds that hold each.
        let mut held: HashMap<usize, Vec<Arc<Statement>>> = HashMap::new();
        for &member in members
            .iter()
            .filter(|member| sequences[**member].len() == depth)
        {
            for (index, at) in &folds[member] {
                held.entry(*at)
                    .or_default()
                    .push(leaves[member][*index].clone());
            }
        }
        let mut out = Vec::new();
        let mut pending: Vec<(usize, Arc<Statement>)> = Vec::new();
        let flush = |out: &mut Vec<Arc<Statement>>,
                     pending: &mut Vec<(usize, Arc<Statement>)>,
                     readers: &[usize]| {
            let late = self.late.unwrap_or_default();
            pending.retain(|(nest, store)| {
                let wanted = late.iter().any(|(w, r)| w == nest && readers.contains(r));
                if wanted {
                    out.push(store.clone());
                }
                !wanted
            });
        };
        let mut done: HashSet<usize> = HashSet::new();
        for &member in members {
            let prefix = &sequences[member][..depth.min(sequences[member].len())];
            match sequences[member].get(depth) {
                None => {
                    flush(&mut out, &mut pending, &[member]);
                    for (index, stmt) in leaves[member].iter().enumerate() {
                        let Some((_, at)) = folds[member].iter().find(|(own, _)| *own == index)
                        else {
                            let last = index + 1 == leaves[member].len();
                            match (self.late.is_some() && last, &**stmt) {
                                (true, Statement::Write(_)) => pending.push((member, stmt.clone())),
                                _ => out.push(stmt.clone()),
                            }
                            continue;
                        };
                        if !done.insert(*at) {
                            continue;
                        }
                        let mut body = Vec::new();
                        let mut first: Option<Loop> = None;
                        for fold in &held[at] {
                            let Statement::Loop(fold) = &**fold else {
                                unreachable!("a fold is a loop")
                            };
                            let names = HashMap::from([(fold.axis.name, names[*at])]);
                            let renamed =
                                Statement::rename(&Arc::new(Statement::Loop(fold.clone())), &names);
                            let Statement::Loop(renamed) = &*renamed else {
                                unreachable!("a loop renamed is a loop")
                            };
                            body.extend(renamed.body.stmts().iter().cloned());
                            first.get_or_insert_with(|| renamed.clone());
                        }
                        body.extend(self.written(&held_by(*at, prefix), depth + 1));
                        let first = first.expect("a held loop has a fold");
                        out.push(Arc::new(Statement::Loop(Loop {
                            body: Body::new(body),
                            ..first
                        })));
                    }
                }
                Some(&at) if !held.contains_key(&at) && done.insert(at) => {
                    let inside = held_by(at, prefix);
                    flush(&mut out, &mut pending, &inside);
                    let body = Body::new(self.written(&inside, depth + 1));
                    let (axis, loop_, _) = &self.made[at];
                    let axis = axis.renamed(&mut |name| (name == axis.name).then_some(names[at]));
                    out.extend(loop_over(axis, body, loop_).stmts().iter().cloned());
                }
                Some(_) => {}
            }
        }
        out.extend(pending.into_iter().map(|(_, store)| store));
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::testing::{afresh, text};

    /// The normal form of `source`, checked final.
    fn joined(source: &str) -> String {
        let one = text(&afresh(source));
        assert_eq!(text(&afresh(&one)), one, "not final:\n{one}");
        one
    }

    /// A nest of fewer loops stands outside the loop it lacks, where the loop both have stands outermost.
    #[test]
    fn a_loop_pairs_with_the_first_free_loop_of_its_extent() {
        let kernel = "for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    A[i, j] = x
for k in 0..8:
  y = load Y[k]
  B[k] = y";
        let shared = "for a0 in 0..8:
  in0 = load Y[a0]
  for a1 in 0..4:
    in1 = load X[a1, a0]
    A[a1, a0] = in1
  B[a0] = in0";
        assert_eq!(joined(kernel), shared);
        assert_eq!(joined(shared), shared);
    }

    /// Sharing a loop can add work: the value of one row is computed in every cell, and the rule for subroutines
    /// names it.
    #[test]
    fn nests_share_a_loop_where_that_adds_work() {
        let kernel = "for j in 0..4:
  z = load Z[j]
  q = z + 1
  Q[j] = q
for i in 0..8:
  for k in 0..4:
    x = load X[i]
    e = exp(x)
    y = load Y[i, k]
    p = e * y
    P[i, k] = p";
        let shared = "sub s_ebbdf827195f(p0 in 0..8) -> v0:
  in0 = load X[p0]
  v0 = exp(in0)
for a0 in 0..4:
  in0 = load Z[a0]
  v0 = in0 + 1
  for a1 in 0..8:
    v1 = call s_ebbdf827195f[X](a1)
    in1 = load Y[a1, a0]
    v2 = in1 * v1
    P[a1, a0] = v2
  Q[a0] = v0";
        assert_eq!(joined(kernel), shared);
    }

    /// A fold's loop is a loop like any other: the store beside it over a loop of its extent runs in it.
    #[test]
    fn a_fold_shares_its_loop_with_a_store_beside_it() {
        let kernel = "for i in 0..4:
  for k in 0..16:
    s = load S[i, k]
    acc <- add(acc, s) over k
  for k2 in 0..16:
    t = load S[i, k2]
    w = t * 2
    W[i, k2] = w
  Y[i] = acc";
        let shared = "for a0 in 0..4:
  for a1 in 0..16:
    in0 = load S[a0, a1]
    v0 = 2 * in0
    acc0 <- add(acc0, in0) over a1
    W[a0, a1] = v0
  Y[a0] = acc0";
        assert_eq!(joined(kernel), shared);
        assert_eq!(joined(shared), shared);
    }

    /// A fold that reads no coordinate of a loop of its nest stands outside that loop, where it meets no loop of its
    /// extent: the join and placement agree, and the form settles.
    #[test]
    fn a_fold_outside_a_loop_of_its_nest_meets_no_loop_inside_it() {
        joined(
            "for i in 0..2:
  for j in 0..2:
    for k in 0..3:
      for m in 0..k + 1 of 8:
        f32 a = load X[m + 1, k % 2]
        t8 <- maximum(t8, a) over m
      for m in 0..4:
        f32 b = load X[k + 2, i + 2]
        t13 <- maximum(t13, b) over m
        Rt13[i, j, k, m] = t13
      v18 = t8 + t13
      t7 <- add(t7, v18) over k
    P[i, j] = t7",
        );
    }
}
