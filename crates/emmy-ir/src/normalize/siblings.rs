//! Sibling loops. Stores that are one computation at the cells of one box are one nest over it
//! ([`nests_that_go_on`]), and sibling nests share the loops that are one loop of both ([`nests_over_shared_loops`]),
//! a loop of reductions alone a nest like any other. What is one computation at several places, and which loops are
//! one, is the solver's to say. A Kernel IR body joins the loops a thread walks alike ([`join_loops_of_one_walk`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::axes::{free, free_chain, free_loops_in_storage_order};
use super::definitions::fresh;
use super::digits::{divisors, nests_as_one_loop, number_itself, with_expressions_simplified};
use super::outline::{Site, Sites, by_value, over_one_cover};
use super::{
    calls, canonicalize_expressions, extend_simplify_ctx, operations, reached_from,
    rename_ssa_sequential, with_bodies,
};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::{Body, MemoKey, free_names, ordered_sibling_defs};
use crate::expr::{Affine, Expression, Interval, SimplifyCtx};
use crate::field::Exprs;
use crate::memo::Memo;
use crate::numbering::{
    By, Chains, Key, Number, Told, descriptor, digest, expression_key, prove, walked,
};
use crate::order::{ordering_constraints, scope_in_store_order};
use crate::solver::digits::{cut, in_their_digits};
use crate::solver::solve;
use crate::statement::*;
use crate::{Name, Result};

/// A cell a loop loads: the buffer and the index.
type Cell = (Name, Exprs);

/// The loops of a walk at one place that load a cell another of them loads in the same round, with that one: there the
/// join loads it once. The step is the removal of a load two walks of one range repeat, so loops that load nothing in
/// common stay apart: joined, they remove no work, and that is no simplification.
fn loading_a_cell_in_common(stmts: &[Arc<Statement>], members: Vec<usize>) -> Vec<Vec<usize>> {
    let cells = |index: usize, axis: Name| -> Vec<Cell> {
        let Statement::Loop(l) = &*stmts[index] else {
            return Vec::new();
        };
        let names = HashMap::from([(l.axis.name, axis), (axis, l.axis.name)]);
        let renamed = l.body.map_each(&mut |stmt| Statement::rename(stmt, &names));
        let loads = renamed.stmts().iter().filter_map(|stmt| match &**stmt {
            Statement::Load(load) => Some((load.input, load.index.clone())),
            _ => None,
        });
        loads.collect()
    };
    let Statement::Loop(first) = &*stmts[members[0]] else {
        return vec![members];
    };
    let mut groups: Vec<(Vec<usize>, Vec<Cell>)> = Vec::new();
    for member in members {
        let own = cells(member, first.axis.name);
        match groups
            .iter_mut()
            .find(|(_, seen)| own.iter().any(|cell| seen.contains(cell)))
        {
            Some((group, seen)) => {
                group.push(member);
                seen.extend(own);
            }
            None => groups.push((vec![member], own)),
        }
    }
    groups.into_iter().map(|(group, _)| group).collect()
}

/// How any loop of a Kernel IR body that holds the statements of a body alone, at every depth, walks its axis, with
/// how it is marked for unrolling: the schedule has placed the work, and two loops one thread walks alike that
/// neither waits on are one walk of the range.
fn walk_of_kernel_loop(stmt: &Statement, around: &[Name]) -> Option<Key> {
    fn plain(body: &Body) -> bool {
        body.stmts()
            .iter()
            .all(|stmt| stmt.layer() == Layer::Shared && stmt.nested().iter().all(plain))
    }
    let Statement::Loop(l) = stmt else {
        return None;
    };
    let spell = |e: &Expression| {
        expression_key(e, &mut |e| {
            let at = around.iter().rposition(|axis| e.as_var() == Some(axis))?;
            Some(Key::Int(at as i64))
        })
    };
    plain(&l.body).then(|| {
        Key::Tuple(vec![
            walked(l, descriptor(&l.axis, stmt), &spell),
            Key::Bool(l.unroll),
            Key::Bool(l.unrolled),
        ])
    })
}

/// `body`, a Kernel IR body with its names distinct, with the loops of one walk that stand at one place ([`places`])
/// and load a cell in common ([`loading_a_cell_in_common`]) joined, in every scope: a thread that walks a range twice,
/// where neither walk waits on the other, walks it once and loads what both read once. That removes work and adds
/// none.
pub fn join_loops_of_one_walk(body: &Body) -> Result<Body> {
    fn joined(body: &Body, around: &mut Vec<Name>) -> Result<Body> {
        let mut counts: HashMap<Key, usize> = HashMap::new();
        let walks = body.stmts().iter();
        for walk in walks.filter_map(|stmt| walk_of_kernel_loop(stmt, around)) {
            *counts.entry(walk).or_default() += 1;
        }
        let mut walks: Vec<Key> = counts
            .into_iter()
            .filter_map(|(walk, count)| (count > 1).then_some(walk))
            .collect();
        walks.sort();
        let mut merged = body.clone();
        for walk in walks {
            merged = merged_at(&merged, &walk, around)?;
        }
        merged.try_map_each(&mut |stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                return Ok(stmt.clone());
            }
            let depth = around.len();
            around.extend(stmt.binds_axes());
            let bodies: Result<Vec<Body>> =
                nested.iter().map(|child| joined(child, around)).collect();
            around.truncate(depth);
            Ok(with_bodies(stmt, bodies?))
        })
    }
    joined(body, &mut Vec::new())
}

/// `stmt`, a loop with each reduction it folds in a loop of its own, and what it stores last, with what that reads.
pub(super) fn reductions_apart(stmt: &Arc<Statement>) -> Result<Vec<Arc<Statement>>> {
    let parts = match &**stmt {
        Statement::Loop(l) if l.is_reduce() => reductions(&l.body)?,
        _ => Vec::new(),
    };
    Ok(match parts.is_empty() {
        true => vec![stmt.clone()],
        false => (parts.into_iter())
            .map(|body| with_bodies(stmt, vec![body]))
            .collect(),
    })
}

/// What a step makes of one loop, where it makes another of it.
pub(super) type Turn<'a> = dyn FnMut(&Arc<Statement>) -> Result<Option<Arc<Statement>>> + 'a;

/// What `turn` makes of each reduction of the loop `stmt`, taken as a loop of its own ([`reductions_apart`]): the
/// loops, each as made or as it was, and whether they are several. `None` where `turn` makes nothing of any.
///
/// Which loop held a reduction says nothing of it. So a step that reads one loop asks each reduction alone: the order
/// one takes its trips in, the trips a guard leaves it and the value it folds say nothing of another's, and the loops
/// that walk alike after the step are one loop again. Several loops hold copies of one body, which need names of
/// their own ([`super::canonical::distinct_names`]).
pub(super) fn each_reduction_made(
    stmt: &Arc<Statement>,
    turn: &mut Turn,
) -> Result<Option<(Vec<Arc<Statement>>, bool)>> {
    let apart = reductions_apart(stmt)?;
    let made: Result<Vec<Option<Arc<Statement>>>> = apart.iter().map(&mut *turn).collect();
    let made = made?;
    if made.iter().all(Option::is_none) {
        return Ok(None);
    }
    let several = apart.len() > 1;
    let each = made.into_iter().zip(apart);
    Ok(Some((
        each.map(|(made, part)| made.unwrap_or(part)).collect(),
        several,
    )))
}

/// The statements of each reduction a loop over `body` folds, the ones that read one another while they run as one, and
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none
/// where they are one or a loop or a test inside the body folds a state.
fn reductions(body: &Body) -> Result<Vec<Body>> {
    let states = body.escaping_states();
    let folds = |stmt: &Statement| {
        stmt.defines()
            .into_iter()
            .filter(|name| states.contains(name))
    };
    // What a statement folds counts at any depth: a loop or a test that updates a state inside it folds it too, and the
    // loop that holds it stays whole. Where every update is a statement of this body, the updates of one state are
    // one reduction.
    let nested = body.stmts().iter().any(|stmt| {
        let deep = ordered_sibling_defs(stmt).into_iter();
        deep.filter(|name| states.contains(name)).count() != folds(stmt).count()
    });
    if nested {
        return Ok(Vec::new());
    }
    let mut order: Vec<Name> = Vec::new();
    for state in body.stmts().iter().flat_map(|stmt| folds(stmt)) {
        if !order.contains(&state) {
            order.push(state);
        }
    }
    let mut parts: Vec<(HashSet<Name>, BTreeSet<usize>)> = Vec::new();
    for state in order {
        // Every update of a total is its, with what each update reads: a total updated twice is one reduction.
        let own: BTreeSet<usize> = (0..body.len())
            .filter(|index| folds(&body.stmts()[*index]).any(|folded| folded == state))
            .collect();
        let read: Vec<Name> = (own.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        let (cone, _) = body.backward_cone(&read);
        let mut held: (HashSet<Name>, BTreeSet<usize>) = (
            cone.iter()
                .flat_map(|member| folds(member.stmt()))
                .chain([state])
                .collect(),
            cone.iter().map(|member| member.index).chain(own).collect(),
        );
        let (joined, apart): (Vec<_>, Vec<_>) = parts
            .into_iter()
            .partition(|part| !part.0.is_disjoint(&held.0));
        for part in joined {
            held.0.extend(part.0);
            held.1.extend(part.1);
        }
        parts = apart;
        parts.push(held);
    }
    let stores = |index: &usize| body.stmts()[*index].has_side_effects();
    let mut held: BTreeSet<usize> = (0..body.len()).filter(stores).collect();
    if !held.is_empty() {
        let read: Vec<Name> = (held.iter())
            .flat_map(|index| free_names(&body.stmts()[*index]))
            .collect();
        held.extend(
            body.backward_cone(&read)
                .0
                .iter()
                .map(|member| member.index),
        );
        let loads_back = |index: &usize| {
            let loaded = body.stmts()[*index].external_reads();
            loaded.iter().any(|name| body.buffers().1.contains(name))
        };
        let (with, apart): (Vec<_>, Vec<_>) = (parts.into_iter()).partition(|(states, own)| {
            let mut folded = held.iter().flat_map(|index| folds(&body.stmts()[*index]));
            folded.any(|state| states.contains(&state))
                || own.iter().any(|index| stores(index) || loads_back(index))
        });
        parts = apart;
        let states = with
            .iter()
            .flat_map(|part| part.0.iter().copied())
            .collect();
        held.extend(with.iter().flat_map(|part| part.1.iter()));
        parts.push((states, held));
    }
    if parts.len() < 2 {
        return Ok(Vec::new());
    }
    let of = |(states, held): (HashSet<Name>, BTreeSet<usize>)| {
        let held = held.into_iter().map(|index| body.stmts()[index].clone());
        let states: Vec<Name> = states.into_iter().collect();
        body.rebuilt(held.collect()).pruned(&states)
    };
    parts.into_iter().map(of).collect()
}

/// Per statement of `body`, how many loops of `walk` the longest chain of dependences that ends in it has.
fn places(
    body: &Body,
    walk: &Key,
    around: &[Name],
    before: &[HashSet<usize>],
) -> Result<Vec<usize>> {
    let stmts = body.stmts();
    let mut place = vec![0; stmts.len()];
    for index in body.topological_permutation::<()>(before, None)? {
        let waits = before[index].iter().map(|source| place[*source]).max();
        let own = walk_of_kernel_loop(&stmts[index], around).as_ref() == Some(walk);
        place[index] = waits.unwrap_or(0) + usize::from(own);
    }
    Ok(place)
}

/// `body` with its loops of `walk` that stand at one place ([`places`]) merged, each group of them that loads a cell
/// in common ([`loading_a_cell_in_common`]) one loop.
fn merged_at(body: &Body, walk: &Key, around: &[Name]) -> Result<Body> {
    let stmts = body.stmts();
    let before = ordering_constraints(body, true);
    let mut places_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let found = places(body, walk, around, &before)?;
    for (index, place) in found.into_iter().enumerate() {
        if walk_of_kernel_loop(&stmts[index], around).as_ref() == Some(walk) {
            places_of.entry(place).or_default().push(index);
        }
    }
    // The statement each one stands in afterwards: itself, or the first loop of its place.
    let mut held: Vec<usize> = (0..stmts.len()).collect();
    let mut out = stmts.to_vec();
    for members in places_of
        .into_values()
        .flat_map(|members| loading_a_cell_in_common(stmts, members))
    {
        let Statement::Loop(first) = &*stmts[members[0]] else {
            continue;
        };
        let mut parts: Vec<Arc<Statement>> = Vec::new();
        for member in members.iter().copied() {
            held[member] = members[0];
            let Statement::Loop(l) = &*stmts[member] else {
                continue;
            };
            // The two axes change names, so a loop inside that is called as the merged one is stays apart from it.
            let names = HashMap::from([
                (l.axis.name, first.axis.name),
                (first.axis.name, l.axis.name),
            ]);
            let renamed = l.body.map_each(&mut |stmt| Statement::rename(stmt, &names));
            parts.extend(renamed.stmts().iter().cloned());
        }
        out[members[0]] = Arc::new(Statement::Loop(Loop {
            body: first.body.rebuilt(parts),
            ..first.clone()
        }));
    }
    let kept: Vec<usize> = (0..stmts.len())
        .filter(|index| held[*index] == *index)
        .collect();
    if kept.len() == stmts.len() {
        return Ok(body.clone());
    }
    let mut incoming: Vec<HashSet<usize>> = vec![HashSet::new(); stmts.len()];
    for (index, sources) in before.iter().enumerate() {
        incoming[held[index]].extend(sources.iter().map(|source| held[*source]));
    }
    let at: HashMap<usize, usize> = kept
        .iter()
        .enumerate()
        .map(|(at, index)| (*index, at))
        .collect();
    let incoming: Vec<HashSet<usize>> = kept
        .iter()
        .map(|index| incoming[*index].iter().map(|source| at[source]).collect())
        .collect();
    body.rebuilt(kept.iter().map(|index| out[*index].clone()).collect())
        .topological_order(&incoming)
}

// --- nests that go on where another ends ------------------------------------------------------------------

/// `stmts` with `joined` where `stmts[early]` stood and `stmts[late]` gone, each statement behind what defines what it
/// reads and what stores what it loads: where the joined statement can stand at all. `None` where it can stand
/// nowhere: a statement between the two waits on one of them and the other on it.
fn joined_at(
    stmts: &[Arc<Statement>],
    early: usize,
    late: usize,
    joined: Arc<Statement>,
) -> Option<Vec<Arc<Statement>>> {
    let mut held = stmts.to_vec();
    held[early] = joined;
    held.remove(late);
    Some(scope_in_store_order(&Body::new(held))?.stmts().to_vec())
}

/// `stmts` with the loops of each named apart from the loops of the ones ahead of it: two nests a body was given
/// under the same names are still two nests.
fn loops_named_apart(stmts: &[Arc<Statement>]) -> Vec<Arc<Statement>> {
    let mut taken: HashSet<Name> = HashSet::new();
    for stmt in stmts {
        let held = Body::new(vec![stmt.clone()]);
        taken.extend(held.defined().iter().copied());
        taken.extend(held.free().iter().copied());
    }
    let mut seen: HashSet<Name> = HashSet::new();
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let held = Body::new(vec![stmt.clone()]);
        let loops: Vec<Name> = (held.iter_stmts().iter())
            .flat_map(|inner| inner.binds_axes())
            .collect();
        let mut names: HashMap<Name, Name> = HashMap::new();
        for name in loops
            .iter()
            .filter(|name| seen.contains(name) || taken.contains(name))
        {
            let other = (0..)
                .map(|count| Name::new(&format!("{name}_{count}")))
                .find(|other| !seen.contains(other) && !taken.contains(other));
            names.insert(*name, other.expect("a counter has a free name"));
        }
        seen.extend(
            loops
                .iter()
                .map(|name| names.get(name).copied().unwrap_or(*name)),
        );
        out.push(match names.is_empty() {
            true => stmt.clone(),
            false => Statement::rename(stmt, &names),
        });
    }
    out
}

fn names(held: &[Name]) -> BTreeSet<Name> {
    held.iter().copied().collect()
}

/// `body`, which stands in the loops `around`, in the normal form its operations have there: what two parts are
/// compared by. What stands beside a part, and shares its loops or its values, is no part of it, so it says nothing of
/// how the part is spelled. A part holds fewer stores than the body it is of, so a form asks for smaller ones alone.
pub(super) fn formed(body: &Body, around: &[Loop]) -> Result<Body> {
    operations(&(around.iter().rev()).fold(body.clone(), |body, held| held.around(body)))
}

/// `stmt`, which computes values again that stand beside it, with a name of its own for each value and each loop it
/// holds, and those names.
pub(super) fn named_apart(
    stmt: &Arc<Statement>,
    taken: &mut HashSet<Name>,
) -> (Arc<Statement>, HashMap<Name, Name>) {
    let held = Body::new(vec![stmt.clone()]);
    let bound = held.defined().iter().chain(held.axis_names());
    let bound: BTreeSet<Name> = bound.copied().collect();
    let names: HashMap<Name, Name> = (bound.into_iter())
        .map(|name| (name, fresh(&name, taken)))
        .collect();
    (Statement::rename(stmt, &names), names)
}

/// The loop the first of `bodies` are the trips of, one after the other: its axis, its body and how many they are, two
/// at least. `None` where the first two are no walk, by the proof the roll of a recurrence takes ([`prove`]).
pub(super) fn one_walk(bodies: &[Body]) -> Option<(Arc<Axis>, Body, usize)> {
    let proved = prove(bodies).ok()?;
    let steps = proved.steps as i64;
    let taken: HashSet<Name> = (bodies[0].defined().iter())
        .chain(bodies[0].free())
        .chain(bodies[0].axis_names().iter())
        .copied()
        .collect();
    let walk = (0..)
        .map(|count| Name::new(&format!("trip_{count}")))
        .find(|name| !taken.contains(name))?;
    let step = (proved.at(&By::Walk(Expression::var(&walk)), 0..steps)).ok()?;
    let axis = Axis::new(&walk, Dim::static_(steps), None);
    Some((axis, step, proved.steps))
}

/// What `body` computes in the loops `around` ([`Body::told`]), in its normal form there with each nest one loop: how a
/// part walks its trips, in one loop or in the digits of one, is no part of what it computes.
pub(super) fn compared(body: &Body, around: &[Loop]) -> Result<Told> {
    let formed = formed(body, around)?;
    Ok(nests_as_one_loop(&formed, &SimplifyCtx::empty())?.told())
}

/// One store of a kernel that stands under free loops alone: which store of the kernel it is, in the order they
/// stand, how many trips the loops around it take between them, and what it is called as a site.
struct Stored {
    ordinal: usize,
    write: Write,
    trips: i64,
    label: Name,
}

/// The stores of `scope` that write one value each, with the trips of the loops around them: `trips` are those of the
/// loops around the scope, `None` under a statement that is no free loop over its axis or a part of it.
fn stores(scope: &Body, trips: Option<i64>, found: &mut Vec<Stored>, met: &mut usize) {
    for stmt in scope.stmts() {
        if let Statement::Write(write) = &**stmt {
            *met += 1;
            if let (Some(trips), [_]) = (trips, &write.values[..]) {
                found.push(Stored {
                    ordinal: *met - 1,
                    write: write.clone(),
                    trips,
                    label: Name::new(&format!("_store{}", *met - 1)),
                });
            }
            continue;
        }
        // A loop over a part of its axis, between two numbers, is a part of a loop: it takes the trips between them.
        let inside = match &**stmt {
            Statement::Loop(l) if l.axis.window.is_none() => {
                let between = l
                    .range
                    .as_ref()
                    .map(|(from, to)| to.int_literal()?.checked_sub(from.int_literal()?));
                let own = match between {
                    Some(between) => between,
                    None => l.axis.extent.as_static(),
                };
                let whole = Loop {
                    range: None,
                    ..l.clone()
                };
                trips
                    .filter(|_| free(&whole))
                    .and_then(|trips| trips.checked_mul(own?))
            }
            _ => None,
        };
        for held in stmt.nested() {
            stores(&held, inside, found, met);
        }
    }
}

/// The stores `sites` as one nest over their cover, where they fill it: each is the one computation at cells of its
/// own, the cover is read off what they pass with no search ([`over_one_cover`]), and its trips are as many as the
/// trips their loops take between them. A kernel stores each cell once, so no two of them overlap, and every trip of
/// the cover is then stored by one of them. `None` where the cover is not told, or is not filled.
fn one_nest(sites: &[&Site], stored: &HashMap<Name, &Stored>) -> Option<Arc<Statement>> {
    let (cone, result, axes, cell) = over_one_cover(sites)?;
    let cells = (axes.iter()).try_fold(1i64, |cells, axis| {
        cells.checked_mul(axis.extent.as_static()?)
    })?;
    let trips: i64 = sites.iter().map(|site| stored[&site.name()].trips).sum();
    if cells != trips {
        return None;
    }
    let write = &stored[&sites[0].name()].write;
    let mut held = cone.stmts().to_vec();
    held.push(Arc::new(Statement::Write(Write {
        index: cell.into(),
        values: Arc::from([result]),
        ..write.clone()
    })));
    let nest = (axes.into_iter().rev()).fold(Body::new(held), |body, axis| {
        Body::new(vec![Loop::over(axis, body)])
    });
    Some(nest.stmts()[0].clone())
}

/// `body` with some stores of one buffer made the one nest they are, or `None` where it holds none such.
///
/// Every store is read as a site ([`Sites::stored`]): the value it writes, as the rule for what is a subroutine reads
/// a value, and the cell it writes it at. The stores that are one computation once their integers are left out
/// ([`by_value`]) are places of it. Those of a set that fill their cover are one nest over it, all of the set or
/// none: a set that fails as a whole is not looked through for a part of it that would pass, since there is no one
/// such part. A store whose value loads its own buffer is the step of a state, and is none of them.
fn stores_over_one_box(body: &Body) -> Result<Option<Body>> {
    let (mut found, mut met) = (Vec::new(), 0);
    stores(body, Some(1), &mut found, &mut met);
    let stored: HashMap<Name, &Stored> = found.iter().map(|held| (held.label, held)).collect();
    let sites_of = Sites::of(body, &[]);
    let mut by_buffer: BTreeMap<Name, Vec<Site>> = BTreeMap::new();
    for held in &found {
        let write = &held.write;
        if let Some(site) = sites_of.stored(write.values[0], &write.index, held.label)?
            && !site.loads().contains(&write.output)
        {
            by_buffer.entry(write.output).or_default().push(site);
        }
    }
    for sites in by_buffer.into_values().filter(|sites| sites.len() > 1) {
        for set in by_value(sites, false)?.into_iter().flatten() {
            let all: Vec<&Site> = set.iter().collect();
            for some in [all].into_iter().filter(|some| some.len() > 1) {
                let Some(nest) = one_nest(&some, &stored) else {
                    continue;
                };
                let gone: HashSet<usize> = (some.iter())
                    .map(|site| stored[&site.name()].ordinal)
                    .collect();
                let mut met = 0;
                let rest = body.map_stmts(&mut |stmt| {
                    let stores = matches!(**stmt, Statement::Write(_));
                    met += usize::from(stores);
                    (!stores || !gone.contains(&(met - 1))).then(|| stmt.clone())
                });
                let (nest, _) = named_apart(&nest, &mut calls::names(body));
                // The points of a box fix its edges and not their order: the loops stand in the order of the cell
                // they store, whatever order the parameters were found in.
                let nest = free_loops_in_storage_order(&Body::new(vec![nest]))?;
                let mut stmts = rest.pruned(&[])?.stmts().to_vec();
                stmts.extend(nest.stmts().iter().cloned());
                if let Some(joined) = scope_in_store_order(&Body::new(stmts)) {
                    return Ok(Some(joined));
                }
            }
        }
    }
    Ok(None)
}

/// `body` with the stores of a buffer that are one computation at the cells of one box one nest over it, whatever
/// parts they were given in: two loops, a loop and its trips, every trip written out, or blocks each at rows of its
/// own ([`stores_over_one_box`]). It decides nothing but that: a kernel written in pieces has the form of the one
/// written whole.
pub(super) fn nests_that_go_on(body: &Body) -> Result<Body> {
    if body.writes().len() == body.buffers().1.len() {
        return Ok(body.clone());
    }
    // A store is read with copies of the values it computes, so every value and every loop has a name of its own.
    let given = rename_ssa_sequential(body);
    let mut out = given.clone();
    while let Some(joined) = stores_over_one_box(&out)? {
        out = rename_ssa_sequential(&joined);
    }
    Ok(match out.ptr_eq(&given) {
        true => body.clone(),
        false => out,
    })
}

// --- nests over the same loops -----------------------------------------------------------------------------

/// The keys of the nests met in this process ([`Nest::key`]), each by its exact body; an entry weighs its statements.
/// A key is of the nest alone, and the nests of a scope are asked for theirs each time two of them are tried.
pub(super) fn nest_keys() -> &'static Memo<MemoKey, Number> {
    static KEYS: OnceLock<Memo<MemoKey, Number>> = OnceLock::new();
    KEYS.get_or_init(|| Memo::weighted(8_000_000, |key, _| 1 + key.0.len() as u64))
}

/// One sibling nest: its free loops from the outermost, and what they hold with every statement in the innermost.
struct Nest {
    chain: Vec<Loop>,
    terminal: Body,
    /// Whether it is a loop of reductions alone, which stays the one loop it is.
    folds: bool,
}

impl Nest {
    /// The nest `stmt` heads: a free loop that stores, or a loop of reductions alone, a nest of that one loop.
    fn of(stmt: &Arc<Statement>) -> Option<Nest> {
        let Statement::Loop(l) = &**stmt else {
            return None;
        };
        let stored = &l.body.buffers().1;
        if l.is_reduce() && stored.is_empty() {
            let (chain, terminal) = (vec![l.clone()], l.body.clone());
            return Some(Nest {
                chain,
                terminal,
                folds: true,
            });
        }
        if !free(l) || stored.is_empty() || l.body.calls_on_own_stores() {
            return None;
        }
        let (chain, terminal) = free_chain(l);
        Some(Nest {
            chain,
            terminal,
            folds: false,
        })
    }

    /// Whether the loop `at` carries a state of the nest: a load of a buffer the nest stores reads, along that loop,
    /// the cell another trip stores, or one the solver cannot place. The nest's own store and its own load are two
    /// places of one table, as the store of one nest and the load of another are ([`trips_between`]). Such a loop
    /// runs its trips in order.
    fn carries(&self, at: usize) -> bool {
        let trips = trips_between(self, self, &[(at, at)]);
        trips.is_none_or(|all| all.iter().any(|trips| trips[0] != Some(0)))
    }

    /// Whether the nest may share the loops `own` of its chain, given from the outermost of the shared nest: the
    /// others stand inside them, and the loops that carry a state ([`Nest::carries`]) keep their order among
    /// themselves.
    fn shares(&self, own: &[usize]) -> bool {
        let rest = (0..self.chain.len()).filter(|at| !own.contains(at));
        let order = own.iter().copied().chain(rest);
        order.filter(|at| self.carries(*at)).is_sorted()
    }

    /// Whether the two, each a loop of reductions alone, walk alike: one loop cannot start one sum and go on with
    /// another.
    fn folds_with(&self, other: &Nest) -> bool {
        let (l, m) = (&self.chain[0], &other.chain[0]);
        l.axis.extent == m.axis.extent
            && l.axis.window == m.axis.window
            && (l.seed, l.unroll, l.unrolled) == (m.seed, m.unroll, m.unrolled)
            && l.range == m.range
            && l.step == m.step
    }

    /// What the nest computes, alone and with every statement in its innermost loop: which of two nests leads is told
    /// by this, never by where they stand in the body.
    fn key(&self) -> Result<Number> {
        let alone =
            (self.chain.iter().rev()).fold(self.terminal.clone(), |body, held| held.around(body));
        nest_keys().get_or_try_insert(&MemoKey(alone.clone()), || {
            let alone = canonicalize_expressions(&alone, &[], true)?;
            Ok(digest(&alone, None, Chains::Flat).0)
        })
    }

    /// Where the nest touches a buffer itself: the buffer, whether it stores there, and the index.
    fn touches(&self) -> Vec<(Name, bool, Vec<Expression>)> {
        let mut out = Vec::new();
        for stmt in self.terminal.iter_stmts() {
            match &*stmt {
                Statement::Load(load) => out.push((load.input, false, load.index.to_vec())),
                Statement::Write(write) => out.push((write.output, true, write.index.to_vec())),
                _ => {}
            }
        }
        out
    }
}

/// One digit of a loop of a nest: the loop by its place in the chain, the number the digit is taken by, and how many
/// values it takes. A loop whole is its one digit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Piece {
    held: usize,
    by: i64,
    extent: i64,
}

impl Piece {
    /// Whether the two are digits of one loop that hold a value of it in common.
    fn meets(&self, other: &Piece) -> bool {
        self.held == other.held
            && self.by < other.by * other.extent
            && other.by < self.by * self.extent
    }
}

impl Nest {
    /// The ranges of the nest's loops.
    fn ranges(&self) -> SimplifyCtx {
        (self.chain.iter()).fold(SimplifyCtx::empty(), |ctx, held| {
            extend_simplify_ctx(&ctx, &held.axis)
        })
    }

    /// The ranges `read` is read under: those of every loop the nest holds, in its chain and inside its statements.
    /// A name none of them binds is a loop around the nest, and ends at no known number.
    fn reach(&self, read: &[Expression]) -> SimplifyCtx {
        let held = self.terminal.iter_stmts();
        let inside = held.iter().filter_map(|stmt| match &**stmt {
            Statement::Loop(l) => Some(&l.axis),
            _ => None,
        });
        let ctx = inside.fold(self.ranges(), |ctx, axis| extend_simplify_ctx(&ctx, axis));
        let named: BTreeSet<Name> = read.iter().flat_map(|e| e.free_vars()).collect();
        (named.iter())
            .filter(|name| !ctx.ranges.contains_key(*name))
            .fold(ctx.clone(), |ctx, name| {
                ctx.extend(name, Interval::new(0, SYMBOLIC_AXIS_HI), None)
            })
    }

    /// `e` as one number in digits of the nest's loops, the most significant first: a loop, a quotient or a remainder
    /// of one by a number, or several of them side by side. `None` where it is no such number, or reads something
    /// that is no loop of the nest.
    fn number(&self, e: &Expression) -> Option<Vec<Piece>> {
        let read = in_their_digits(std::slice::from_ref(e), &self.ranges(), false);
        let mut pieces: HashMap<Name, Piece> = HashMap::new();
        for name in e.free_vars() {
            let held = self.chain.iter().position(|l| l.axis.name == name)?;
            let extent = self.chain[held].axis.extent.as_static()?;
            match read.cut.get(&name) {
                Some(cut) => pieces.extend(cut.iter().map(|digit| {
                    let (by, extent) = (digit.by, digit.extent);
                    (digit.name, Piece { held, by, extent })
                })),
                None => drop(pieces.insert(
                    name,
                    Piece {
                        held,
                        by: 1,
                        extent,
                    },
                )),
            }
        }
        let sum = Affine::of(&read.held[0], &|_| true)?;
        let digits = number_itself(&sum, &|name| pieces.get(&name).map(|piece| piece.extent))?;
        (digits.iter().rev())
            .map(|digit| pieces.get(&digit.name).copied())
            .collect()
    }

    /// The nest with each loop in the digits `pieces` name of it, and in those its own reads say where the two
    /// agree, and where each digit stands in its chain. `None` where the digits named do not nest in one another, or
    /// name part of a loop that stays whole: one the nest reads its own store back along, or one over a window.
    fn in_pieces(&self, pieces: &[Piece]) -> Option<(Nest, Vec<(Piece, usize)>)> {
        let ranges = self.ranges();
        let (mut chain, mut stands) = (Vec::new(), Vec::new());
        let mut sigma: HashMap<Name, Expression> = HashMap::new();
        for (held, walked) in self.chain.iter().enumerate() {
            let name = walked.axis.name;
            let whole = |chain: &mut Vec<Loop>, stands: &mut Vec<(Piece, usize)>, extent: i64| {
                stands.push((
                    Piece {
                        held,
                        by: 1,
                        extent,
                    },
                    chain.len(),
                ));
                chain.push(walked.clone());
            };
            let named = pieces.iter().filter(|piece| piece.held == held);
            let Some(extent) = walked.axis.extent.as_static() else {
                if named.clone().next().is_some() {
                    return None;
                }
                chain.push(walked.clone());
                continue;
            };
            let ends = |piece: &Piece| [piece.by, piece.by * piece.extent];
            let asked: BTreeSet<i64> = (named.flat_map(ends))
                .filter(|end| 1 < *end && *end < extent)
                .collect();
            let stays =
                self.folds || walked.axis.window.is_some() || self.terminal.reads_back(&name);
            if stays {
                if !asked.is_empty() {
                    return None;
                }
                whole(&mut chain, &mut stands, extent);
                continue;
            }
            // The digits the nest's own reads say are kept where every digit asked for is still one of them.
            let kept = |by: &BTreeSet<i64>| {
                let made = cut(name, extent, by, false);
                let ends = |end: &i64| {
                    let digits = made.iter().flat_map(|made| made.iter());
                    digits.clone().any(|digit| digit.by == *end)
                };
                asked.iter().all(ends).then_some(made)
            };
            // A digit asked for stays whole: the nest's own reads cut the loop only outside it.
            let inside = |end: &i64| {
                let mut named = pieces.iter().filter(|piece| piece.held == held);
                named.any(|piece| piece.by < *end && *end < piece.by * piece.extent)
            };
            let own = divisors(&self.terminal, name, &ranges);
            let own = own.into_iter().filter(|end| !inside(end));
            let with: BTreeSet<i64> = asked.iter().copied().chain(own).collect();
            let Some(made) = kept(&with).or_else(|| kept(&asked))? else {
                whole(&mut chain, &mut stands, extent);
                continue;
            };
            for digit in made.iter().rev() {
                let (by, extent) = (digit.by, digit.extent);
                stands.push((Piece { held, by, extent }, chain.len()));
                chain.push(Loop {
                    axis: Axis::new(&digit.name, Dim::static_(extent), None),
                    ..walked.clone()
                });
            }
            sigma.insert(name, made.sum().expression());
        }
        if sigma.is_empty() {
            let (chain, terminal) = (self.chain.clone(), self.terminal.clone());
            let folds = self.folds;
            return Some((
                Nest {
                    chain,
                    terminal,
                    folds,
                },
                stands,
            ));
        }
        let ctx = (chain.iter()).fold(SimplifyCtx::empty(), |ctx, held| {
            extend_simplify_ctx(&ctx, &held.axis)
        });
        let terminal =
            with_expressions_simplified(&self.terminal, &ctx, &|e| e.substitute(&sigma)).ok()?;
        let folds = self.folds;
        Some((
            Nest {
                chain,
                terminal,
                folds,
            },
            stands,
        ))
    }
}

/// The digits two numbers of the same extent are both cut into, each pair a digit of `a` and the digit of `b` that
/// takes the same values with it: `h` over six values and `3 * a + b` are two pairs, the half of `h` with `a` and
/// what it leaves with `b`. None where the two take other numbers of values, or their digits do not nest.
fn refined(a: &[Piece], b: &[Piece]) -> Vec<(Piece, Piece)> {
    // Each digit with what it is taken by in the number, the least significant first, and how many values the
    // number takes.
    let weighed = |pieces: &[Piece]| -> Option<(Vec<(i64, Piece)>, i64)> {
        let (mut by, mut out) = (1i64, Vec::with_capacity(pieces.len()));
        for piece in pieces.iter().rev() {
            out.push((by, *piece));
            by = by.checked_mul(piece.extent)?;
        }
        Some((out, by))
    };
    let (Some((a, all)), Some((b, total))) = (weighed(a), weighed(b)) else {
        return Vec::new();
    };
    if all != total {
        return Vec::new();
    }
    let mut ends: BTreeSet<i64> = a.iter().chain(&b).map(|(by, _)| *by).collect();
    ends.insert(all);
    let ends: Vec<i64> = ends.into_iter().collect();
    if !ends.windows(2).all(|pair| pair[1] % pair[0] == 0) {
        return Vec::new();
    }
    let part = |held: &[(i64, Piece)], from: i64, to: i64| {
        let (by, piece) = held.iter().rev().find(|(by, _)| *by <= from)?;
        Some(Piece {
            held: piece.held,
            by: piece.by * (from / by),
            extent: to / from,
        })
    };
    (ends.windows(2))
        .filter_map(|pair| Some((part(&a, pair[0], pair[1])?, part(&b, pair[0], pair[1])?)))
        .collect()
}

/// Two nests over the loops that are one loop of both, and each pair of those by its places in the two chains.
type Shared = (Nest, Nest, Vec<(usize, usize)>);

/// `one` and `other` over the loops that are one loop of both, each nest in the digits those loops are of its own,
/// and each pair by its places in the two chains.
///
/// Two loops are one where the nests touch one buffer at one position by them: first where one stores what the other
/// loads, then where both load or both store. What the two hold at
/// the positions of such a buffer is the table of one computation at two places, and the solver ([`solve`]) says
/// its parameters and what each nest passes for each. A parameter both pass as a number in digits of their own loops
/// is a loop of both, digit by digit ([`refined`]): a loop of one read as two of the other, a quotient of one loop
/// read as a loop of the other, and two loops over the same cells in another order are found alike. The loops left
/// pair by their extent, in the order each nest has them: its storage order, which no order the nest was given in
/// decides ([`super::axes::free_loops_in_storage_order`]), each loop in the digits its own reads say.
fn sharing(one: &Nest, other: &Nest) -> Option<Shared> {
    let mut found: Vec<(Piece, Piece)> = Vec::new();
    let (ours, theirs) = (one.touches(), other.touches());
    let given = [one.ranges(), other.ranges()];
    let reads = |nest: &Nest, e: &Expression| {
        let read = e.free_vars();
        nest.chain.iter().any(|held| read.contains(&held.axis.name))
    };
    let known = |nest: &Nest, e: &Expression| {
        let held = |name: &Name| nest.chain.iter().any(|held| held.axis.name == *name);
        e.free_vars().iter().all(held)
    };
    for across in [true, false] {
        for (buffer, stores, index) in &ours {
            let met = theirs.iter().filter(|(its, stored, at)| {
                its == buffer && (stores != stored) == across && at.len() == index.len()
            });
            for (_, _, at) in met {
                // A position neither reads by a loop says nothing of the loops, and one that reads something
                // that is no loop of its nest, a loop inside it or one around both, is read at no known range.
                let read = (index.iter().zip(at)).filter(|(e, f)| {
                    (reads(one, e) || reads(other, f)) && known(one, e) && known(other, f)
                });
                let (held, its): (Vec<Expression>, Vec<Expression>) =
                    read.map(|(e, f)| (e.clone(), f.clone())).unzip();
                if held.is_empty() {
                    continue;
                }
                let Some(solved) = solve(&[held, its], &[&given[0], &given[1]]) else {
                    continue;
                };
                for (e, f) in solved.passed[0].iter().zip(&solved.passed[1]) {
                    let (Some(a), Some(b)) = (one.number(e), other.number(f)) else {
                        continue;
                    };
                    for (u, v) in refined(&a, &b) {
                        if !found.iter().any(|(a, b)| a.meets(&u) || b.meets(&v)) {
                            found.push((u, v));
                        }
                    }
                }
            }
        }
    }
    let (ours, theirs): (Vec<Piece>, Vec<Piece>) = found.iter().copied().unzip();
    let ((one, stands), (other, stood)) = (one.in_pieces(&ours)?, other.in_pieces(&theirs)?);
    let at = |stands: &[(Piece, usize)], piece: &Piece| {
        let held = stands.iter().find(|(held, _)| held == piece);
        held.map(|(_, at)| *at)
    };
    let pairs: Option<Vec<(usize, usize)>> = (found.iter())
        .map(|(u, v)| Some((at(&stands, u)?, at(&stood, v)?)))
        .collect();
    let mut pairs = pairs?;
    for (v, theirs) in other.chain.iter().enumerate() {
        let open = |u: &usize| {
            !pairs.iter().any(|(a, b)| a == u || *b == v)
                && one.chain[*u].axis.extent == theirs.axis.extent
        };
        if let Some(u) = (0..one.chain.len()).find(open) {
            pairs.push((u, v));
        }
    }
    Some((one, other, pairs))
}

/// Whether every cell `loader` loads of a buffer `storer` stores is stored by the time it is loaded, the two nests
/// in the loops `pairs` share: each pair a loop of the storer and the loop of the loader that is one with it, from
/// the outermost. `ahead` says the storer stands ahead of the loader inside those loops.
///
/// A kernel stores each cell once, and a load of a buffer it stores reads what it stores there. A position neither
/// nest reads by a loop is the same at every trip: where the two stand a whole number apart there, they are two
/// cells and one never waits on the other. What the two hold at the other positions is the table of one computation
/// at two places, the store and the load, and the solver ([`solve`]) says its parameters and what each passes for
/// each. Where they pass values that never meet for some parameter, they are two cells again. Otherwise the shared
/// loops say, from the outermost, by the parameters the storer passes that loop for: where the loader passes the same
/// less a whole number of trips, the cell is stored that many trips before, since such a loop runs its trips in order
/// (`Body::reads_back`); where it reads the cell of a later trip, or of no one trip, it is not; and where it reads the
/// cell of the same trip, the next loop says. A cell of the same trip of every shared loop is stored by then only
/// where the storer stands ahead.
fn stored_by_then(storer: &Nest, loader: &Nest, pairs: &[(usize, usize)], ahead: bool) -> bool {
    let Some(all) = trips_between(storer, loader, pairs) else {
        return false;
    };
    let by_then = |trips: &Vec<Option<i64>>| {
        for held in trips {
            match held {
                Some(0) => {}
                Some(before) => return *before > 0,
                None => return false,
            }
        }
        ahead
    };
    all.iter().all(by_then)
}

/// For each load of `loader` that may read a cell `storer` stores: the trips of each loop of `pairs`, from the
/// outermost, between the store of the cell and its load, `None` for a loop along which that is no one whole number.
/// `None` in all where the solver cannot say what the two pass.
fn trips_between(
    storer: &Nest,
    loader: &Nest,
    pairs: &[(usize, usize)],
) -> Option<Vec<Vec<Option<i64>>>> {
    let mut all = Vec::new();
    let sigma: HashMap<Name, Expression> = (pairs.iter())
        .map(|(u, v)| {
            let (theirs, ours) = (&loader.chain[*v].axis, &storer.chain[*u].axis);
            (theirs.name, Expression::var(&ours.name))
        })
        .collect();
    let of = |nest: &Nest, e: &Expression| {
        let read = e.free_vars();
        (nest.chain.iter()).any(|held| read.contains(&held.axis.name))
    };
    // How far `held` stands past `read`, the loader's loops read as the storer's, where that is a whole number.
    let past = |held: &Expression, read: &Expression| {
        Affine::difference(held, &read.substitute(&sigma), &|_| true)
            .filter(|gap| gap.terms.is_empty())
            .map(|gap| gap.constant)
    };
    let stored = storer
        .touches()
        .into_iter()
        .filter(|(_, stores, _)| *stores);
    for (buffer, _, index) in stored {
        let loads = loader.touches().into_iter();
        for (_, _, at) in loads.filter(|(its, stores, _)| *its == buffer && !stores) {
            if at.len() != index.len() {
                return None;
            }
            let fixed =
                |position: &usize| !of(storer, &index[*position]) && !of(loader, &at[*position]);
            let apart = (0..index.len())
                .filter(fixed)
                .any(|position| past(&index[position], &at[position]).is_some_and(|gap| gap != 0));
            if apart {
                continue;
            }
            // The store and the load as two places of one computation, at the positions a loop reads.
            let read: Vec<usize> = (0..index.len()).filter(|at| !fixed(at)).collect();
            let rows = [
                read.iter().map(|at| index[*at].clone()).collect::<Vec<_>>(),
                read.iter().map(|position| at[*position].clone()).collect(),
            ];
            let given = [storer.reach(&rows[0]), loader.reach(&rows[1])];
            let passed: Vec<(Expression, Expression)> = match read.is_empty() {
                true => Vec::new(),
                false => {
                    let [ours, theirs] = rows;
                    let ranges = [&given[0], &given[1]];
                    let solved = solve(&[ours, theirs], &ranges)?;
                    let [ours, theirs] = [&solved.passed[0], &solved.passed[1]];
                    ours.iter().cloned().zip(theirs.iter().cloned()).collect()
                }
            };
            let never_meet = |(held, with): &(Expression, Expression)| match (
                held.range(&given[0]),
                with.range(&given[1]),
            ) {
                (Some(held), Some(with)) => held.hi < with.lo || with.hi < held.lo,
                _ => false,
            };
            if passed.iter().any(never_meet) {
                continue;
            }
            // The trips of each shared loop between the store of the cell and its load, from the outermost.
            let trips = pairs.iter().map(|(u, _)| -> Option<i64> {
                let axis = storer.chain[*u].axis.name;
                let mut before = None;
                for (held, with) in passed.iter().filter(|(held, _)| held.reads(axis)) {
                    let by = Affine::of(held, &|_| true)?.terms.get(&axis).copied()?;
                    let gap = past(held, with)?;
                    let trips = (by != 0 && gap % by == 0).then_some(gap / by)?;
                    if before.is_some_and(|held| held != trips) {
                        return None;
                    }
                    before = Some(trips);
                }
                before
            });
            all.push(trips.collect());
        }
    }
    Some(all)
}

/// Whether `one` and `other` may run in the loops `pairs` share, each pair a loop of `one` and the loop of `other` that
/// is one with it, from the outermost: neither reads inside a subroutine a buffer the other stores, and each loads
/// what the other stores in the same trip or an earlier one ([`stored_by_then`]). What one stores and the other loads
/// in one trip, the order of the shared scope says ([`over_shared`]). The two may store one buffer where each stores
/// cells of its own, the seed of a state and its steps: at some position of every two of their stores the ranges of
/// the two never meet. Two stores that may fill one cell run in the order they were given, and share no loop.
fn in_step(one: &Nest, other: &Nest, pairs: &[(usize, usize)]) -> bool {
    let (stores, stored) = (
        names(&one.terminal.buffers().1),
        names(&other.terminal.buffers().1),
    );
    // A buffer read inside a subroutine is read at cells the nest does not say.
    let called = |nest: &Nest, waited: &BTreeSet<Name>| {
        nest.terminal.iter_stmts().iter().any(|stmt| {
            let read = stmt.external_reads();
            matches!(&**stmt, Statement::Call(_)) && read.iter().any(|name| waited.contains(name))
        })
    };
    let under = |nest: &Nest| {
        let ctx = SimplifyCtx::empty();
        (nest.chain.iter()).fold(ctx, |ctx, held| extend_simplify_ctx(&ctx, &held.axis))
    };
    let (ours, theirs) = (under(one), under(other));
    let never_meet =
        |held: &Expression, with: &Expression| match (held.range(&ours), with.range(&theirs)) {
            (Some(held), Some(with)) => held.hi < with.lo || with.hi < held.lo,
            _ => false,
        };
    let own_cells = |(buffer, _, index): &(Name, bool, Vec<Expression>)| {
        let touched = other.touches();
        let mut beside = touched
            .iter()
            .filter(|(held, stores, _)| held == buffer && *stores);
        beside.all(|(.., at)| {
            index.len() == at.len()
                && index
                    .iter()
                    .zip(at)
                    .any(|(held, with)| never_meet(held, with))
        })
    };
    let back: Vec<(usize, usize)> = pairs.iter().map(|(u, v)| (*v, *u)).collect();
    (one.touches().iter())
        .filter(|(_, stores, _)| *stores)
        .all(own_cells)
        && !called(other, &stores)
        && !called(one, &stored)
        && stored_by_then(one, other, pairs, true)
        && stored_by_then(other, one, &back, true)
}

/// `one` and `other` as one nest over the loops `pairs` share, in the order `one` has them: each keeps its other
/// loops inside, around what it holds, and `one` stands ahead of `other` inside where `first`.
///
/// A statement that loads a cell the other nest stores in the same trip stands behind the one that stores it, whichever
/// nest stands ahead. `None` where two statements would each stand behind the other: the nests stay two.
fn over_shared(
    one: &Nest,
    other: &Nest,
    pairs: &[(usize, usize)],
    first: bool,
) -> Option<Arc<Statement>> {
    let inside = |nest: &Nest, shared: &dyn Fn(usize) -> bool, terminal: Body| {
        let own = (0..nest.chain.len()).rev().filter(|at| !shared(*at));
        own.fold(terminal, |body, at| nest.chain[at].around(body))
    };
    let sigma: HashMap<Name, Expression> = (pairs.iter())
        .map(|(u, v)| {
            (
                other.chain[*v].axis.name,
                Expression::var(&one.chain[*u].axis.name),
            )
        })
        .collect();
    let theirs = match one.folds {
        // What a reduction folds over is a name, and takes the shared loop's.
        true => {
            let names: HashMap<Name, Name> = (pairs.iter())
                .flat_map(|(u, v)| {
                    let (ours, theirs) = (one.chain[*u].axis.name, other.chain[*v].axis.name);
                    [(theirs, ours), (ours, theirs)]
                })
                .collect();
            let renamed = &mut |stmt: &Arc<Statement>| Statement::rename(stmt, &names);
            other.terminal.map_each(renamed)
        }
        false => other.terminal.substitute(&sigma),
    };
    let ours = inside(
        one,
        &|at| pairs.iter().any(|(u, _)| *u == at),
        one.terminal.clone(),
    );
    let theirs = inside(other, &|at| pairs.iter().any(|(_, v)| *v == at), theirs);
    // Both nests read the shared loops by `one`'s names here, so each shared loop is one with itself.
    let own: Vec<(usize, usize)> = pairs.iter().map(|(u, _)| (*u, *u)).collect();
    let alone = |stmt: &Arc<Statement>| Nest {
        chain: one.chain.clone(),
        terminal: Body::new(vec![stmt.clone()]),
        folds: one.folds,
    };
    let (ahead, behind) = match first {
        true => (ours, theirs),
        false => (theirs, ours),
    };
    // The statements of the scope, each by its nest and its place there.
    let nests = [&ahead, &behind];
    let place = |nest: usize| (0..nests[nest].len()).map(move |at| (nest, at));
    let order: Vec<(usize, usize)> = place(0).chain(place(1)).collect();
    let stands: HashMap<(usize, usize), usize> = order
        .iter()
        .enumerate()
        .map(|(at, held)| (*held, at))
        .collect();
    // A statement waits on those of its own nest as it did there, and on one of the other nest that stores, in the
    // same trip, what it loads.
    let within = nests.map(|nest| ordering_constraints(nest, true));
    let parts = nests.map(|nest| nest.stmts().iter().map(alone).collect::<Vec<Nest>>());
    let waits: Vec<HashSet<usize>> = (order.iter())
        .map(|&(nest, at)| {
            let other = 1 - nest;
            let stores =
                |by: &usize| !stored_by_then(&parts[other][*by], &parts[nest][at], &own, false);
            let across = (0..parts[other].len())
                .filter(stores)
                .map(|by| stands[&(other, by)]);
            let within = within[nest][at].iter().map(|by| stands[&(nest, *by)]);
            within.chain(across).collect()
        })
        .collect();
    let both = Body::new(
        order
            .iter()
            .map(|(nest, at)| nests[*nest].stmts()[*at].clone())
            .collect(),
    );
    let both = both.topological_order(&waits).ok()?;
    let shared = (0..one.chain.len())
        .rev()
        .filter_map(|at| pairs.iter().find(|(u, _)| *u == at));
    let nest = shared.fold(both, |body, (u, v)| {
        // A window is the shared loop's whichever of the two nests brings it.
        let mut held = one.chain[*u].clone();
        if held.axis.window.is_none() {
            Arc::make_mut(&mut held.axis).window = other.chain[*v].axis.window.clone();
        }
        held.around(body)
    });
    Some(nest.stmts()[0].clone())
}

/// `body` with its sibling nests over the loops they share, in every scope: a loop of one nest is a loop of another
/// where the two touch one buffer at one position by it, and otherwise by its extent ([`sharing`]). A loop of
/// reductions alone is a nest of its one loop, and shares it with another such that walks alike
/// ([`Nest::folds_with`]). The shared loops stand outermost
/// and each nest keeps its other loops inside. A nest joins the one ahead of it only where it may run in step with it
/// ([`in_step`]), and the nests inside a shared loop share theirs the same way. Of two nests the one that computes
/// the lesser thing leads ([`Nest::key`]): the shared loops stand in its order, and its loops pair first.
pub(super) fn nests_over_shared_loops(body: &Body) -> Result<Body> {
    let mut stmts: Vec<Arc<Statement>> = loops_named_apart(body.stmts());
    let merged = |stmts: &[Arc<Statement>]| -> Result<Option<Vec<Arc<Statement>>>> {
        // The nests in the order of what they compute: which two are tried first is no fact of where they stand.
        let found: Vec<(usize, Nest)> = (stmts.iter().enumerate())
            .filter_map(|(at, stmt)| Some((at, Nest::of(stmt)?)))
            .collect();
        if found.len() < 2 {
            return Ok(None);
        }
        // The loops of reductions stand behind them, as they stood: what one waits on, through any statement of the
        // scope, is no loop with it.
        let mut nests = Vec::with_capacity(found.len());
        for (at, nest) in found {
            let key = match nest.folds {
                true => None,
                false => Some(nest.key()?),
            };
            nests.push(((nest.folds, key), at, nest));
        }
        nests.sort_by(|(a, ..), (b, ..)| a.cmp(b));
        let before = ordering_constraints(&Body::new(stmts.to_vec()), true);
        let folds = nests.iter().filter(|(_, _, nest)| nest.folds);
        let waits: HashMap<usize, HashSet<usize>> = folds
            .map(|(_, at, _)| (*at, reached_from(*at, |on| before[on].iter().copied())))
            .collect();
        for (place, (_, at, lead)) in nests.iter().enumerate() {
            for (_, other, follow) in &nests[place + 1..] {
                let held = |name: &Name| lead.terminal.defined().contains(name);
                if follow.terminal.defined().iter().any(held) || lead.folds != follow.folds {
                    continue;
                }
                // Of two loops of reductions the one that stood first is the loop of both.
                let (at, other, lead, follow) = match lead.folds && other < at {
                    true => (other, at, follow, lead),
                    false => (at, other, lead, follow),
                };
                if lead.folds
                    && (!lead.folds_with(follow)
                        || waits[at].contains(other)
                        || waits[other].contains(at))
                {
                    continue;
                }
                // The loops that are one loop of both, and each nest in the digits those are of its own loops.
                let Some((lead, follow, mut all)) = sharing(lead, follow) else {
                    continue;
                };
                let (lead, follow) = (&lead, &follow);
                // The one that stood first in the body runs first inside the shared loops, where neither waits.
                let leads = at < other;
                let (one, behind) = match leads {
                    true => (lead, follow),
                    false => (follow, lead),
                };
                // The shared loops stand in the order the lead has them.
                all.sort();
                let stood: Vec<(usize, usize)> = match leads {
                    true => all.clone(),
                    false => all.iter().map(|(u, v)| (*v, *u)).collect(),
                };
                let (ours, theirs): (Vec<usize>, Vec<usize>) = all.iter().copied().unzip();
                if all.is_empty()
                    || !lead.shares(&ours)
                    || !follow.shares(&theirs)
                    || !in_step(one, behind, &stood)
                {
                    continue;
                }
                let Some(nest) = over_shared(lead, follow, &all, leads) else {
                    continue;
                };
                if let Some(joined) = joined_at(stmts, *at.min(other), *at.max(other), nest) {
                    return Ok(Some(joined));
                }
            }
        }
        Ok(None)
    };
    while let Some(joined) = merged(&stmts)? {
        stmts = joined;
    }
    let inner = |stmt: &Arc<Statement>| -> Result<Arc<Statement>> {
        let nested = stmt.nested();
        let bodies: Vec<Body> = (nested.iter())
            .map(nests_over_shared_loops)
            .collect::<Result<_>>()?;
        let same = bodies.iter().zip(nested.iter());
        Ok(match same.clone().all(|(made, held)| made.ptr_eq(held)) {
            true => stmt.clone(),
            false => with_bodies(stmt, bodies),
        })
    };
    let stmts: Result<Vec<Arc<Statement>>> = stmts.iter().map(inner).collect();
    Ok(body.rebuilt(stmts?))
}
