//! Sibling loops. The reduce loops of one scope that walk one range are one loop wherever none waits on another: which
//! loop of the source held a reduction says nothing, and one that could stand ahead of the others of its loop does.
//! A nest that goes on where a sibling ends is one nest with it ([`nests_that_go_on`]), and sibling nests share the
//! loops that are one loop of both ([`nests_over_shared_loops`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::{free, free_chain};
use super::digits::{digits_of, divisors, divisors_in, spelled, with_expressions_simplified};
use super::simplify::simplify_body;
use super::solve::solve;
use super::{
    canonicalize_expressions, distinct_names, extend_simplify_ctx, inner_ctx, with_bodies,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, free_names, ordered_sibling_defs};
use crate::elementwise::Operation;
use crate::expr::{Affine, Digits, Expr, Expression, Interval, Num, SimplifyCtx};
use crate::field::Exprs;
use crate::numbering::{Chains, Key, Number, Told, descriptor, digest, expression_key, walked};
use crate::order::{ordering_constraints, ring_of, scope_in_store_order};
use crate::statement::*;
use crate::{Error, Name, Result};

/// `body` with the sibling reduce loops that are one loop merged, in every scope, parents before children.
///
/// A scope is read one walk at a time, a walk being how a loop walks its axis ([`walk_of`]), in the order of that key.
/// The loops of one walk stand at their place on the longest chain of dependences among them, through any statement,
/// and the loops at one place are one loop ([`merged_at`]): none waits on another of its place, and what each waits on
/// stands at an earlier one. A merged loop is one loop to the walks after it.
pub fn merge_sibling_reduce_loops(body: &Body) -> Result<Body> {
    if !repeats_a_walk(body) {
        return Ok(body.clone());
    }
    // Two copies of one computation bind the same names for values of their own: told apart, a name two statements
    // share is a dependence.
    merged_under(&distinct_names(body), &mut Vec::new())
}

/// How the loop of reductions alone `stmt` walks its axis, as the numbering keys a loop ([`walked`]): its extent and
/// what it windows, whether it starts what it folds (one loop cannot start one sum and go on with another), its range
/// and its step, an axis of `around` by how deep it stands. One that stores while it folds is the nest of its store,
/// and the nests say where it stands: a reduction it holds that the store does not read leaves it first.
fn walk_of(stmt: &Statement, around: &[Name]) -> Option<Key> {
    let Statement::Loop(l) = stmt else {
        return None;
    };
    let spell = |e: &Expression| {
        expression_key(e, &mut |e| {
            let at = around.iter().rposition(|axis| e.as_var() == Some(axis))?;
            Some(Key::Int(at as i64))
        })
    };
    (l.is_reduce() && l.body.writes().is_empty())
        .then(|| walked(l, descriptor(&l.axis, stmt), &spell))
}

/// Which loops of a scope count as walks, each by how it walks: [`walk_of`] for the normal form,
/// [`walk_of_kernel_loop`] for a Kernel IR body.
type WalkOf = fn(&Statement, &[Name]) -> Option<Key>;

/// The loops of one walk at one place, by their positions in the scope, in the groups that become one loop each:
/// [`all_together`] for the normal form, [`loading_a_cell_in_common`] for a Kernel IR body.
type Together = fn(&[Arc<Statement>], Vec<usize>) -> Vec<Vec<usize>>;

/// A cell a loop loads: the buffer and the index.
type Cell = (Name, Exprs);

/// Every loop of a walk at one place is one loop.
fn all_together(_: &[Arc<Statement>], members: Vec<usize>) -> Vec<Vec<usize>> {
    vec![members]
}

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
            merged = merged_at(
                &merged,
                &walk,
                around,
                walk_of_kernel_loop,
                loading_a_cell_in_common,
            )?;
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

/// Whether `stmt` is a loop that stores while it folds.
fn folds_and_stores(stmt: &Statement) -> bool {
    matches!(stmt, Statement::Loop(l) if l.is_reduce() && l.body.has_side_effects())
}

/// Whether two reduce loops of one scope of `body` walk alike, or one may hold a reduction beside a store.
fn repeats_a_walk(body: &Body) -> bool {
    let mut seen = HashSet::new();
    body.stmts().iter().any(|stmt| {
        folds_and_stores(stmt)
            || walk_of(stmt, &[]).is_some_and(|walk| !seen.insert(walk))
            || stmt.nested().iter().any(repeats_a_walk)
    })
}

fn merged_under(given: &Body, around: &mut Vec<Name>) -> Result<Body> {
    let mut apart = Vec::with_capacity(given.len());
    for stmt in given.stmts() {
        match folds_and_stores(stmt) {
            true => apart.extend(reductions_apart(stmt)?),
            false => apart.push(stmt.clone()),
        }
    }
    let body = &match apart.len() == given.len() {
        true => given.clone(),
        false => distinct_names(&given.rebuilt(apart)),
    };
    let mut counts: HashMap<Key, usize> = HashMap::new();
    for walk in body.stmts().iter().filter_map(|stmt| walk_of(stmt, around)) {
        *counts.entry(walk).or_default() += 1;
    }
    let mut walks: Vec<Key> = counts
        .into_iter()
        .filter_map(|(walk, count)| (count > 1).then_some(walk))
        .collect();
    walks.sort();
    let mut merged = body.clone();
    for walk in walks {
        let apart = parted(&merged, &walk, around)?;
        merged = merged_at(&apart, &walk, around, walk_of, all_together)?;
    }
    merged.try_map_each(&mut |stmt| {
        let nested = stmt.nested();
        if nested.is_empty() {
            return Ok(stmt.clone());
        }
        let depth = around.len();
        around.extend(stmt.binds_axes());
        let bodies: Result<Vec<Body>> = nested
            .iter()
            .map(|child| merged_under(child, around))
            .collect();
        around.truncate(depth);
        Ok(with_bodies(stmt, bodies?))
    })
}

/// `body` with each loop of `walk` whose reductions stand at places of their own a loop for each. A reduction stands
/// where what it reads lets it, whichever loop holds it: beside one that waits, it would not meet its equal in an
/// earlier loop.
fn parted(body: &Body, walk: &Key, around: &[Name]) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    // Per loop that holds several reductions, where the loops of them stand.
    let mut strands: Vec<std::ops::Range<usize>> = Vec::new();
    for stmt in body.stmts() {
        let from = out.len();
        match walk_of(stmt, around).as_ref() == Some(walk) {
            true => out.extend(reductions_apart(stmt)?),
            false => out.push(stmt.clone()),
        }
        if out.len() - from > 1 {
            strands.push(from..out.len());
        }
    }
    if strands.is_empty() {
        return Ok(body.clone());
    }
    let parts = distinct_names(&body.rebuilt(out));
    let place = places(
        &parts,
        walk,
        around,
        &ordering_constraints(&parts, true),
        walk_of,
    )?;
    let moves = |held: std::ops::Range<usize>| {
        place[held.clone()]
            .iter()
            .any(|at| *at != place[held.start])
    };
    Ok(match strands.into_iter().any(moves) {
        true => parts,
        false => body.clone(),
    })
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
    walk_of: WalkOf,
) -> Result<Vec<usize>> {
    let stmts = body.stmts();
    let mut place = vec![0; stmts.len()];
    for index in body.topological_permutation::<()>(before, None)? {
        let waits = before[index].iter().map(|source| place[*source]).max();
        let own = walk_of(&stmts[index], around).as_ref() == Some(walk);
        place[index] = waits.unwrap_or(0) + usize::from(own);
    }
    Ok(place)
}

/// `body` with its loops of `walk` that stand at one place ([`places`]) merged, each group `together` makes of them
/// one loop.
fn merged_at(
    body: &Body,
    walk: &Key,
    around: &[Name],
    walk_of: WalkOf,
    together: Together,
) -> Result<Body> {
    let stmts = body.stmts();
    let before = ordering_constraints(body, true);
    let mut places_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let found = places(body, walk, around, &before, walk_of)?;
    for (index, place) in found.into_iter().enumerate() {
        if walk_of(&stmts[index], around).as_ref() == Some(walk) {
            places_of.entry(place).or_default().push(index);
        }
    }
    // The statement each one stands in afterwards: itself, or the first loop of its place.
    let mut held: Vec<usize> = (0..stmts.len()).collect();
    let mut out = stmts.to_vec();
    for members in places_of
        .into_values()
        .flat_map(|members| together(stmts, members))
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

/// `l` over `extent` trips.
fn sized(l: &Loop, extent: i64) -> Loop {
    Loop {
        axis: Arc::new(Axis {
            name: l.axis.name,
            extent: Dim::static_(extent),
            window: l.axis.window.clone(),
        }),
        ..l.clone()
    }
}

/// The nest `first` at the `count` trips past its own `extent`: its body with the coordinate that far on.
fn past(first: &Loop, extent: i64, count: i64) -> Arc<Statement> {
    let on = Expression::binary(
        Operation::Add,
        Expression::var(&first.axis.name),
        Expression::int(extent),
    );
    let sigma = HashMap::from([(first.axis.name, on)]);
    Arc::new(Statement::Loop(Loop {
        body: first.body.substitute(&sigma),
        ..sized(first, count)
    }))
}

/// `stmts` with `joined` where `stmts[early]` stood and `stmts[late]` gone, each statement behind what defines what it
/// reads and what stores what it loads: where the joined statement can stand at all. `None` where it can stand
/// nowhere: a statement between the two waits on one of them and the other on it. Two of a `ring`
/// ([`crate::order::ring_of`]) join all the same: its statements stand in no order until all of them are one.
fn joined_at(
    stmts: &[Arc<Statement>],
    early: usize,
    late: usize,
    joined: Arc<Statement>,
    ring: bool,
) -> Option<Vec<Arc<Statement>>> {
    let mut held = stmts.to_vec();
    held[early] = joined;
    held.remove(late);
    match scope_in_store_order(&Body::new(held.clone())) {
        Some(ordered) => Some(ordered.stmts().to_vec()),
        None => ring.then_some(held),
    }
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

/// What a nest computes once its expressions are simplified ([`Told`]).
fn read(nest: &Arc<Statement>) -> Result<Told> {
    let simplified = simplify_body(&Body::new(vec![nest.clone()]))?;
    Ok(canonicalize_expressions(&simplified, &[], true)?.told())
}

/// The one nest `stmts[first]` and `stmts[next]` are where the second goes on where the first ends: the first nest
/// written at the trips past its own is the second, skeleton and integers.
fn gone_on(stmts: &[Arc<Statement>], first: usize, next: usize) -> Result<Option<Arc<Statement>>> {
    let (Statement::Loop(a), Statement::Loop(b)) = (&*stmts[first], &*stmts[next]) else {
        return Ok(None);
    };
    let extent = |l: &Loop| {
        l.axis
            .extent
            .as_static()
            .filter(|_| l.axis.window.is_none())
    };
    let (Some(trips), Some(more)) = (extent(a), extent(b)) else {
        return Ok(None);
    };
    let storing = |l: &Loop| free(l) && !l.body.writes().is_empty();
    let (own, its) = (
        Body::new(vec![stmts[first].clone()]),
        Body::new(vec![stmts[next].clone()]),
    );
    let touches = |body: &Body| (names(&body.buffers().0), names(&body.buffers().1));
    let ((loads, stores), (others, stored)) = (touches(&own), touches(&its));
    if !storing(a) || !storing(b) || loads != others || stores != stored {
        return Ok(None);
    }
    if own.statement_count() != its.statement_count() {
        return Ok(None);
    }
    // The pair runs in the order of its cells once it is one nest: where it stood the other way round, neither
    // reads what the pair stores.
    if next < first && !loads.is_disjoint(&stores) {
        return Ok(None);
    }
    Ok((read(&past(a, trips, more))? == read(&stmts[next])?)
        .then(|| Arc::new(Statement::Loop(sized(a, trips + more)))))
}

/// `body` with each nest that goes on where a sibling of it ends made one nest with it, over both ranges: two nests
/// of one body, the second at the cells past the first's, are one loop taken that much longer. It takes away the
/// second loop and adds nothing, and a kernel written in pieces has the form of the one written whole.
pub(super) fn nests_that_go_on(body: &Body) -> Result<Body> {
    let mut stmts: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        stmts.push(match &**stmt {
            Statement::Loop(l) if !l.body.writes().is_empty() => {
                let inner = nests_that_go_on(&l.body)?;
                match inner.ptr_eq(&l.body) {
                    true => stmt.clone(),
                    false => with_bodies(stmt, vec![inner]),
                }
            }
            _ => stmt.clone(),
        });
    }
    let nest = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Loop(l) if !l.body.writes().is_empty());
    'again: loop {
        let nests: Vec<usize> = (0..stmts.len()).filter(|at| nest(&stmts[*at])).collect();
        for &first in &nests {
            for &next in nests.iter().filter(|next| **next != first) {
                let one = gone_on(&stmts, first, next)?;
                let joined = one.and_then(|one| {
                    joined_at(&stmts, first.min(next), first.max(next), one, false)
                });
                if let Some(joined) = joined {
                    stmts = joined;
                    continue 'again;
                }
            }
        }
        return Ok(body.rebuilt(stmts));
    }
}

// --- nests over the same loops -----------------------------------------------------------------------------

/// One sibling nest: its free loops from the outermost, and what they hold with every statement in the innermost.
struct Nest {
    chain: Vec<Loop>,
    terminal: Body,
}

impl Nest {
    /// The nest `stmt` heads: a free loop that stores.
    fn of(stmt: &Arc<Statement>) -> Option<Nest> {
        let Statement::Loop(l) = &**stmt else {
            return None;
        };
        if !free(l) || l.body.writes().is_empty() {
            return None;
        }
        let (chain, terminal) = free_chain(l);
        Some(Nest { chain, terminal })
    }

    /// Whether each cell the nest reads of a buffer it stores itself is one the same trip of the loop `at` stores: the
    /// loop then runs its trips in any order, and stands at any depth. A loop over the cells of a state whose step
    /// reads the cell it stores is one, and neither the loop over the steps is nor one whose step reads other cells.
    /// Which cells a subroutine reads the nest does not say.
    fn stands_anywhere(&self, at: usize) -> bool {
        if self.terminal.calls_on_own_stores() {
            return false;
        }
        let axis = &self.chain[at].axis.name;
        let touches = self.touches();
        let stored = touches.iter().filter(|(_, stores, _)| *stores);
        stored.clone().all(|(buffer, _, index)| {
            let own: Vec<usize> = (0..index.len())
                .filter(|position| index[*position].reads(*axis))
                .collect();
            let read = touches
                .iter()
                .filter(|(held, stores, _)| held == buffer && !stores);
            read.clone().all(|(.., load)| {
                !own.is_empty() && own.iter().all(|at| load.get(*at) == Some(&index[*at]))
            })
        })
    }

    /// Whether the nest may share the loops `own` of its chain, given from the outermost of the shared nest: the
    /// others stand inside them, and the loops whose trips read what other trips store ([`Nest::stands_anywhere`])
    /// keep their order among themselves.
    fn shares(&self, own: &[usize]) -> bool {
        let rest = (0..self.chain.len()).filter(|at| !own.contains(at));
        let order = own.iter().copied().chain(rest);
        order.filter(|at| !self.stands_anywhere(*at)).is_sorted()
    }

    /// What the nest computes, alone and with every statement in its innermost loop: which of two nests leads is told
    /// by this, never by where they stand in the body.
    fn key(&self) -> Result<Number> {
        let alone =
            (self.chain.iter().rev()).fold(self.terminal.clone(), |body, held| held.around(body));
        let alone = canonicalize_expressions(&alone, &[], true)?;
        Ok(digest(&alone, None, Chains::Flat).0)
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

    /// [`Nest::touches`], and each call of a recurrence as a load of a buffer of its states.
    fn reads_states(&self) -> Vec<(Name, bool, Vec<Expression>)> {
        let mut out = self.touches();
        for stmt in self.terminal.iter_stmts() {
            if let Statement::Call(call) = &*stmt
                && call.target.is_recurrence()
            {
                let states = format!("{} {:?}", call.target.name, call.target.buffers);
                out.push((Name::new(&states), false, call.args.to_vec()));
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

    /// `e` as one number in digits of the nest's loops, the most significant first: a loop, a quotient or a remainder
    /// of one by a number, or several of them side by side. `None` where it is no such number, or reads something
    /// that is no loop of the nest.
    fn number(&self, e: &Expression) -> Option<Vec<Piece>> {
        let mut ctx = self.ranges();
        let mut pieces: HashMap<Name, Piece> = HashMap::new();
        let mut at: HashMap<Name, Expression> = HashMap::new();
        let read: BTreeSet<Name> = e.free_vars().into_iter().collect();
        for name in read {
            let held = self.chain.iter().position(|l| l.axis.name == name)?;
            let extent = self.chain[held].axis.extent.as_static()?;
            let mut by = BTreeSet::new();
            divisors_in(e, name, &ctx, &mut by);
            let extents = digits_of(extent, &by, false);
            if extents.len() == 1 {
                let by = 1;
                pieces.insert(name, Piece { held, by, extent });
                continue;
            }
            let cut = spelled(name, &extents)?;
            for digit in cut.iter() {
                let range = Interval::new(0, i128::from(digit.extent) - 1);
                ctx = ctx.extend(&digit.name, range, None);
                let (by, extent) = (digit.by, digit.extent);
                pieces.insert(digit.name, Piece { held, by, extent });
            }
            at.insert(name, cut.sum().expression());
        }
        let read = e.substitute(&at);
        let read = read.simplify(&ctx).unwrap_or(read);
        let sum = Affine::of(&read, &|_| true)?;
        let digits = Digits::of(&sum, &|name| pieces.get(&name).map(|piece| piece.extent))?;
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
            let asked: BTreeSet<i64> = (named.flat_map(|piece| ends(piece)))
                .filter(|end| 1 < *end && *end < extent)
                .collect();
            let stays = walked.axis.window.is_some() || self.terminal.reads_back(&name);
            if stays {
                if !asked.is_empty() {
                    return None;
                }
                whole(&mut chain, &mut stands, extent);
                continue;
            }
            // The digits the nest's own reads say are kept where every digit asked for is still one of them.
            let kept = |by: &BTreeSet<i64>| -> Option<Vec<i64>> {
                let extents = digits_of(extent, by, false);
                let mut end = 1;
                let ends: Vec<i64> = (extents.iter().rev())
                    .map(|extent| {
                        end *= extent;
                        end
                    })
                    .collect();
                asked
                    .iter()
                    .all(|end| ends.contains(end))
                    .then_some(extents)
            };
            // A digit asked for stays whole: the nest's own reads cut the loop only outside it.
            let inside = |end: &i64| {
                let mut named = pieces.iter().filter(|piece| piece.held == held);
                named.any(|piece| piece.by < *end && *end < piece.by * piece.extent)
            };
            let own = divisors(&self.terminal, name, &ranges);
            let own = own.into_iter().filter(|end| !inside(end));
            let with: BTreeSet<i64> = asked.iter().copied().chain(own).collect();
            let extents = kept(&with).or_else(|| kept(&asked))?;
            if extents.len() == 1 {
                whole(&mut chain, &mut stands, extent);
                continue;
            }
            let cut = spelled(name, &extents)?;
            for digit in cut.iter().rev() {
                let (by, extent) = (digit.by, digit.extent);
                stands.push((Piece { held, by, extent }, chain.len()));
                chain.push(Loop {
                    axis: Axis::new(&digit.name, Dim::static_(extent), None),
                    ..walked.clone()
                });
            }
            sigma.insert(name, cut.sum().expression());
        }
        if sigma.is_empty() {
            let (chain, terminal) = (self.chain.clone(), self.terminal.clone());
            return Some((Nest { chain, terminal }, stands));
        }
        let ctx = (chain.iter()).fold(SimplifyCtx::empty(), |ctx, held| {
            extend_simplify_ctx(&ctx, &held.axis)
        });
        let terminal =
            with_expressions_simplified(&self.terminal, &ctx, &|e| e.substitute(&sigma)).ok()?;
        Some((Nest { chain, terminal }, stands))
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

/// `one` and `other` over the loops that are one loop of both, each nest in the digits those loops are of its own,
/// and each pair by its places in the two chains.
///
/// Two loops are one where the nests touch one buffer at one position by them: first where one stores what the other
/// loads, then where both load or both store. The states of a recurrence are such a buffer: a kernel that runs the
/// steps stores them in one, and a loop over the rows of a state is no loop over its columns. What the two hold at
/// the positions of such a buffer is the table of one computation at two places, and the solver ([`solve`]) says
/// its parameters and what each nest passes for each. A parameter both pass as a number in digits of their own loops
/// is a loop of both, digit by digit ([`refined`]): a loop of one read as two of the other, a quotient of one loop
/// read as a loop of the other, and two loops over the same cells in another order are found alike. The loops left
/// pair by their extent, in the order each nest has them: its storage order, which no order the nest was given in
/// decides ([`super::axes::free_loops_in_storage_order`]), each loop in the digits its own reads say.
fn sharing(one: &Nest, other: &Nest) -> Option<(Nest, Nest, Vec<(usize, usize)>)> {
    let mut found: Vec<(Piece, Piece)> = Vec::new();
    let (ours, theirs) = (one.reads_states(), other.reads_states());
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
                let Some(solved) = solve(&[held, its], &[&given[0], &given[1]], &|_| false) else {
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

/// The index `index` holds at its last value: `i`, of `i < 3 ? i : 2`. Where it is held, `i` is past that value, so
/// what is loaded there is stored no later than what `i` itself names.
fn unheld(index: &Expression) -> Option<&Expression> {
    let Expr::Ternary(test, free, last) = &**index else {
        return None;
    };
    let (Operation::Less, [tested, past]) = test.operation()? else {
        return None;
    };
    free.as_var()?;
    (tested == free && last.int_literal()? == past.int_literal()? - 1).then_some(free)
}

/// Whether every cell `loader` loads of a buffer `storer` stores is stored by the time it is loaded, the two nests
/// in the loops `pairs` share: each pair a loop of the storer and the loop of the loader that is one with it, from
/// the outermost. `ahead` says the storer stands ahead of the loader inside those loops.
///
/// A kernel stores each cell once, and a load of a buffer it stores reads what it stores there. A store and a load
/// of one buffer are read position by position. Where a position holds no loop of either nest and the two stand a
/// whole number apart, they are two cells and one never waits on the other. Otherwise the shared loops say, from the
/// outermost: where the load reads the cell a trip of that loop stored a whole number of trips before, the cell is
/// stored, since such a loop runs its trips in order (`Body::reads_back`); where it reads the cell of a later trip, or
/// of no one trip, it is not; and where it reads the cell of the same trip, the next loop says. A cell of the same
/// trip of every shared loop is stored by then only where the storer stands ahead. A load at a coordinate held at its
/// last value is read as one at the coordinate, which no trip loads later than ([`unheld`]).
fn stored_by_then(storer: &Nest, loader: &Nest, pairs: &[(usize, usize)], ahead: bool) -> bool {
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
    let stored = storer
        .touches()
        .into_iter()
        .filter(|(_, stores, _)| *stores);
    for (buffer, _, index) in stored {
        let loads = loader.touches().into_iter();
        for (_, _, at) in loads.filter(|(its, stores, _)| *its == buffer && !stores) {
            if at.len() != index.len() {
                return false;
            }
            // How far the store's position stands past the load's, where that is a whole number.
            let past = |position: usize| {
                let read = unheld(&at[position])
                    .unwrap_or(&at[position])
                    .substitute(&sigma);
                Affine::difference(&index[position], &read, &|_| true)
                    .filter(|gap| gap.terms.is_empty())
                    .map(|gap| gap.constant)
            };
            let apart = (0..index.len()).any(|position| {
                !of(storer, &index[position])
                    && !of(loader, &at[position])
                    && past(position).is_some_and(|gap| gap != 0)
            });
            if apart {
                continue;
            }
            // The trips of each shared loop between the store of the cell and its load, from the outermost.
            let mut trips = pairs.iter().map(|(u, _)| -> Option<i64> {
                let axis = storer.chain[*u].axis.name;
                let reads = |position: &usize| index[*position].free_vars().contains(&axis);
                let mut before = None;
                for position in (0..index.len()).filter(reads) {
                    let by = Affine::of(&index[position], &|_| true)?
                        .terms
                        .get(&axis)
                        .copied()?;
                    let gap = past(position)?;
                    let trips = (by != 0 && gap % by == 0).then_some(gap / by)?;
                    if before.is_some_and(|held| held != trips) {
                        return None;
                    }
                    before = Some(trips);
                }
                before
            });
            let by_then = loop {
                match trips.next() {
                    Some(Some(0)) => {}
                    Some(Some(before)) => break before > 0,
                    Some(None) => break false,
                    None => break ahead,
                }
            };
            if !by_then {
                return false;
            }
        }
    }
    true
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
/// loops inside, around what it holds, and `one` stands ahead of `other` inside where `first`. Where `early`, the
/// one behind loads no cell the one ahead stores in the same trip: its loads of a buffer the one ahead stores stand
/// ahead of those stores, as a load of a cell an earlier trip stored may, and where every load of a buffer stands
/// before its stores the loads of one cell are one value.
///
/// A statement that loads a cell the other nest stores in the same trip stands behind the one that stores it, whichever
/// nest stands ahead. `None` where two statements would each stand behind the other, whatever loops they share inside:
/// the nests stay two.
fn over_shared(
    one: &Nest,
    other: &Nest,
    pairs: &[(usize, usize)],
    first: bool,
    early: bool,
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
    let theirs = other.terminal.substitute(&sigma);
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
    };
    let (ahead, behind) = match first {
        true => (ours, theirs),
        false => (theirs, ours),
    };
    let stored = &ahead.buffers().1;
    let bound: HashSet<Name> = (ahead.defined().iter())
        .chain(behind.defined())
        .copied()
        .collect();
    let moves = |stmt: &&Arc<Statement>| {
        matches!(&***stmt, Statement::Load(load) if early
            && stored.contains(&load.input)
            && !load.index.iter().any(|at| at.free_vars().iter().any(|name| bound.contains(name))))
    };
    // The statements of the scope, each by its nest and its place there.
    let nests = [&ahead, &behind];
    let place = |nest: usize| (0..nests[nest].len()).map(move |at| (nest, at));
    let (loads, rest): (Vec<_>, Vec<_>) =
        place(1).partition(|(_, at)| moves(&&behind.stmts()[*at]));
    let order: Vec<(usize, usize)> = loads.into_iter().chain(place(0)).chain(rest).collect();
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
    // Two that wait on each other here may stand in one order once they share a loop inside: the steps of a state and a
    // value of a step the kernel stores, under the heads both have.
    let both = match both.topological_order(&waits) {
        Ok(ordered) => ordered,
        Err(_) => scope_in_store_order(&nests_over_shared_loops(&both).ok()?)?,
    };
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

/// `body` with its sibling nests over the loops they share: a loop of one nest is a loop of another where the two
/// touch one buffer at one position by it, and otherwise by its extent ([`paired`]). The shared loops stand outermost
/// and each nest keeps its other loops inside. A nest joins the one ahead of it only where it may run in step with it
/// ([`in_step`]), and the nests inside a shared loop share theirs the same way. Two that cannot share every loop they
/// pair share those that stand anywhere ([`Nest::stands_anywhere`]). Of two nests the one that computes
/// the lesser thing leads ([`Nest::key`]): the shared loops stand in its order, and its loops pair first.
pub(super) fn nests_over_shared_loops(body: &Body) -> Result<Body> {
    let mut stmts: Vec<Arc<Statement>> = loops_named_apart(body.stmts());
    let merged = |stmts: &[Arc<Statement>]| -> Result<Option<Vec<Arc<Statement>>>> {
        // The nests in the order of what they compute: which two are tried first is no fact of where they stand.
        // Where nests wait on one another in a ring, the steps of a state and the values of a step the kernel stores,
        // they are one nest before any other joins them.
        let ring = ring_of(&Body::new(stmts.to_vec()));
        let found =
            (stmts.iter().enumerate()).filter(|(at, _)| ring.is_empty() || ring.contains(at));
        let found: Vec<(usize, Nest)> = found
            .filter_map(|(at, stmt)| Some((at, Nest::of(stmt)?)))
            .collect();
        if found.len() < 2 {
            return Ok(None);
        }
        let mut nests = Vec::with_capacity(found.len());
        for (at, nest) in found {
            nests.push((nest.key()?, at, nest));
        }
        nests.sort_by(|(a, ..), (b, ..)| a.cmp(b));
        for (place, (_, at, lead)) in nests.iter().enumerate() {
            for (_, other, follow) in &nests[place + 1..] {
                let held = |name: &Name| lead.terminal.defined().contains(name);
                if follow.terminal.defined().iter().any(held) {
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
                let as_stood = |pairs: &[(usize, usize)]| -> Vec<(usize, usize)> {
                    match leads {
                        true => pairs.to_vec(),
                        false => pairs.iter().map(|(u, v)| (*v, *u)).collect(),
                    }
                };
                // Where the two cannot share every loop they pair, they share the ones that stand anywhere and that
                // each load waits on alone: the rows of a state whose step reads other columns.
                let some = all.iter().copied().filter(|(u, v)| {
                    lead.stands_anywhere(*u)
                        && follow.stands_anywhere(*v)
                        && in_step(one, behind, &as_stood(&[(*u, *v)]))
                });
                let some: Vec<(usize, usize)> = some.collect();
                for pairs in [all, some] {
                    let stood = as_stood(&pairs);
                    let (ours, theirs): (Vec<usize>, Vec<usize>) = pairs.iter().copied().unzip();
                    if pairs.is_empty()
                        || !lead.shares(&ours)
                        || !follow.shares(&theirs)
                        || !in_step(one, behind, &stood)
                    {
                        continue;
                    }
                    let early = stored_by_then(one, behind, &stood, false);
                    let Some(nest) = over_shared(lead, follow, &pairs, leads, early) else {
                        continue;
                    };
                    if let Some(joined) = joined_at(
                        stmts,
                        *at.min(other),
                        *at.max(other),
                        nest,
                        !ring.is_empty(),
                    ) {
                        return Ok(Some(joined));
                    }
                }
            }
        }
        Ok(None)
    };
    while let Some(joined) = merged(&stmts)? {
        stmts = joined;
    }
    let inner = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Loop(l) if !l.body.writes().is_empty() => {
            let inner = nests_over_shared_loops(&l.body)?;
            Ok(match inner.ptr_eq(&l.body) {
                true => stmt.clone(),
                false => with_bodies(stmt, vec![inner]),
            })
        }
        _ => Ok(stmt.clone()),
    };
    let stmts: Result<Vec<Arc<Statement>>> = stmts.iter().map(inner).collect();
    Ok(body.rebuilt(stmts?))
}

/// One place where a statement touches a buffer itself: the buffer, the index, and the loops of the statement
/// around the place, each with the first and the last value it takes.
struct Touch {
    buffer: Name,
    index: Exprs,
    own: Vec<(Name, i64, i64)>,
}

/// The first and the last value the loop `name` takes, where `ctx` says them: it runs at least once, and no other
/// loop bounds it.
fn ends(ctx: &SimplifyCtx, name: &Name) -> Option<(i64, i64)> {
    let range = ctx.ranges.get(name).filter(|range| range.lo <= range.hi)?;
    let bound = ctx.bounds.get(name);
    let ends = (i64::try_from(range.lo).ok()?, i64::try_from(range.hi).ok()?);
    bound
        .is_none_or(|bound| bound.free_vars().is_empty())
        .then_some(ends)
}

/// The loads and the stores of `stmt`, which stands under the ranges `ctx`, each under the loops of `stmt` around it.
/// Under a loop whose trips the ranges do not say, and inside any other statement that holds statements, nothing
/// is read: whether a place there is reached is not known.
fn touched(
    stmt: &Statement,
    ctx: &SimplifyCtx,
    own: &mut Vec<(Name, i64, i64)>,
    loads: &mut Vec<Touch>,
    stores: &mut Vec<Touch>,
) {
    let touch = |buffer: Name, index: &Exprs, own: &[(Name, i64, i64)]| Touch {
        buffer,
        index: index.clone(),
        own: own.to_vec(),
    };
    match stmt {
        Statement::Load(load) => loads.push(touch(load.input, &load.index, own)),
        Statement::Write(write) => stores.push(touch(write.output, &write.index, own)),
        Statement::Loop(held) => {
            let inner = inner_ctx(ctx, stmt);
            let name = held.axis.name;
            let Some((first, last)) = ends(&inner, &name) else {
                return;
            };
            own.push((name, first, last));
            for inside in held.body.stmts() {
                touched(inside, &inner, own, loads, stores);
            }
            own.pop();
        }
        _ => {}
    }
}

/// Whether `load` and `store` are shown to reach one cell in one trip of the loops around both, whose ranges `ctx`
/// holds. With every loop at its first value, or every loop at its last, one of the two stands at a cell; the other
/// takes that cell where each entry of its index is that number, or one of its own loops a whole number of times
/// that comes to it inside the loop's range, no loop in two entries.
fn reach_one_cell(load: &Touch, store: &Touch, ctx: &SimplifyCtx) -> bool {
    let owned = |touch: &Touch, name: &Name| touch.own.iter().any(|(held, ..)| held == name);
    let mut around: Vec<Name> = Vec::new();
    for (touch, entry) in [load, store]
        .into_iter()
        .flat_map(|touch| touch.index.iter().map(move |entry| (touch, entry)))
    {
        around.extend(
            entry
                .free_vars()
                .into_iter()
                .filter(|name| !owned(touch, name)),
        );
    }
    let stated = |name: &Name| ends(ctx, name).map(|(first, last)| (*name, first, last));
    let Some(around) = around.iter().map(stated).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let at = |loops: &[(Name, i64, i64)], last: bool| -> HashMap<Name, Num> {
        let held = loops
            .iter()
            .map(|(name, first, end)| (*name, Num::Int(if last { *end } else { *first })));
        held.collect()
    };
    // Whether `touch` takes the cell `cell` with the loops around at `outside`.
    let takes = |touch: &Touch, cell: &[i64], outside: &HashMap<Name, Num>| {
        let given: HashMap<Name, Expression> = (outside.iter())
            .filter_map(|(name, held)| match held {
                Num::Int(held) => Some((*name, Expression::int(*held))),
                _ => None,
            })
            .collect();
        let mut used: HashSet<Name> = HashSet::new();
        touch.index.iter().zip(cell).all(|(entry, wanted)| {
            let entry = entry.substitute(&given);
            let Some(sum) = Affine::of(&entry, &|name| owned(touch, &name)) else {
                return false;
            };
            let mut terms = sum.terms.iter();
            match (terms.next(), terms.next()) {
                (None, _) => sum.constant == *wanted,
                (Some((name, by)), None) => {
                    let past = wanted - sum.constant;
                    let inside = |(held, first, last): &(Name, i64, i64)| {
                        held == name && (*first..=*last).contains(&(past / by))
                    };
                    past % by == 0 && touch.own.iter().any(inside) && used.insert(*name)
                }
                _ => false,
            }
        })
    };
    [false, true].into_iter().any(|last| {
        let outside = at(&around, last);
        [(load, store), (store, load)]
            .into_iter()
            .any(|(fixed, other)| {
                [false, true].into_iter().any(|end| {
                    let mut there = outside.clone();
                    there.extend(at(&fixed.own, end));
                    let cell: Option<Vec<i64>> = (fixed.index.iter())
                        .map(|entry| match entry.eval(&there) {
                            Ok(Num::Int(held)) => Some(held),
                            _ => None,
                        })
                        .collect();
                    cell.is_some_and(|cell| {
                        fixed.index.len() == other.index.len() && takes(other, &cell, &outside)
                    })
                })
            })
    })
}

/// An error where a statement of a scope of `body` loads a cell that a statement behind it in the scope stores in the
/// same trip of the loops around the two, and the one behind is not computed from the one ahead: the kernel would
/// read the cell before it holds its value. A load of a cell the kernel stores reads what the kernel stores there, so
/// the form puts a store ahead of the loads of its buffer, and leaves a scope whose statements wait on each other as
/// it was given ([`crate::order::stores_ahead_of_loads`]). Such a scope is right where a statement stores a cell from
/// what a load ahead of it read there, which writes the cell in place; two nests that each load what the other
/// stores, and that no step made one, are in no right order.
pub(super) fn no_cell_loaded_ahead_of_its_store(body: &Body) -> Result<()> {
    fn within(scope: &Body, ctx: &SimplifyCtx) -> Result<()> {
        let mut touches = Vec::with_capacity(scope.len());
        for stmt in scope.stmts() {
            let (mut loads, mut stores) = (Vec::new(), Vec::new());
            touched(stmt, ctx, &mut Vec::new(), &mut loads, &mut stores);
            touches.push((loads, stores));
        }
        let waits = ordering_constraints(scope, false);
        // Whether the statement at `behind` is computed from the one at `ahead`.
        let from = |behind: usize, ahead: usize| {
            let (mut seen, mut next) = (HashSet::from([behind]), vec![behind]);
            while let Some(at) = next.pop() {
                next.extend(waits[at].iter().copied().filter(|on| seen.insert(*on)));
            }
            seen.contains(&ahead)
        };
        for (ahead, (loads, _)) in touches.iter().enumerate() {
            for (behind, (_, stores)) in touches.iter().enumerate().skip(ahead + 1) {
                let read = (loads.iter())
                    .flat_map(|load| stores.iter().map(move |store| (load, store)))
                    .filter(|(load, store)| load.buffer == store.buffer);
                for (load, store) in read {
                    if !from(behind, ahead) && reach_one_cell(load, store, ctx) {
                        return Err(Error::Value(format!(
                            "a cell of {} is loaded ahead of the statement that stores it",
                            load.buffer
                        )));
                    }
                }
            }
        }
        for stmt in scope.stmts() {
            if let Statement::Loop(held) = &**stmt {
                within(&held.body, &inner_ctx(ctx, stmt))?;
            }
        }
        Ok(())
    }
    within(body, &SimplifyCtx::empty())
}

#[cfg(test)]
mod tests {
    use crate::normalize::testing::*;

    /// The normal form of the two nests in the order given.
    fn formed(first: &str, second: &str) -> String {
        text(&afresh(&format!("{first}\n{second}")))
    }

    /// A state's step reads a value the kernel stores in the same trip, and the kernel reads the state both a step back
    /// and at the step: each nest waits on the other inside a trip. They are one nest, whichever is given first, and a
    /// load of a cell stands behind its store.
    #[test]
    fn two_nests_that_wait_on_each_other_inside_a_trip_are_one_in_the_order_they_say() {
        let step = "for t in 0..3:
  for i in 0..4:
    b = load B[t, i]
    k = load K[t, i]
    s = b + k
    S[t + 1, i] = s";
        let kernel = "for u in 0..3:
  for j in 0..4:
    back = load S[u, j]
    a = load A[u, j]
    v = a * back
    K[u, j] = v
  for l in 0..4:
    now = load S[u + 1, l]
    kept = load K[u, l]
    o = now * kept
    O[u, l] = o";
        let form = formed(step, kernel);
        assert_eq!(form, formed(kernel, step));
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        let at = |part: &str| form.find(part).unwrap_or_else(|| panic!("{part}\n{form}"));
        assert!(at("  K[a0, a1] =") < at("= load K[a0, a1]"), "{form}");
        assert!(
            at("  S[a0 + 1, a1] =") < at("= load S[a0 + 1, a1]"),
            "{form}"
        );
    }

    /// The steps and the value of a step under the heads both have, with the last state stored under the heads too. The
    /// two wait on each other in the heads' scope, and stand in one order once they share the steps inside it.
    #[test]
    fn nests_that_wait_on_each_other_under_shared_heads_share_the_steps_inside() {
        let step = "for t in 0..3:
  for h in 0..2:
    for i in 0..4:
      b = load B[t, h, i]
      for m in 0..5:
        k = load K[t, h, m]
        c <- add(c, k) over m
      back = load S[t, h, i]
      p = b * c
      s = p + back
      S[t + 1, h, i] = s";
        let kernel = "for g in 0..2:
  for u in 0..3:
    for j in 0..5:
      for n in 0..4:
        a = load A[u, j, n]
        old = load S[u, g, n]
        q = a * old
        v <- add(v, q) over n
      K[u, g, j] = v
  for l in 0..4:
    last = load S[3, g, l]
    O[g, l] = last";
        let form = formed(step, kernel);
        assert_eq!(form, formed(kernel, step));
        assert_eq!(form.matches("in 0..3:").count(), 1, "{form}");
        let at = |part: &str| form.find(part).unwrap_or_else(|| panic!("{part}\n{form}"));
        assert!(at("  K[") < at("= load K["), "{form}");
    }

    /// Two nests that read the states of one recurrence, one at the row of its loop and one at the column: the loop over
    /// the columns is the one they share.
    #[test]
    fn the_rows_of_a_state_are_no_loop_over_its_columns() {
        let form = formed(
            "sub S(t in 0..3, i in 0..8, j in 0..8) -> v seed 0.0:
  x = load X[t, i, j]
  y = load Y[t, i]
  back = recur(t - 1, i, j)
  p = back * y
  v = p + x
for j in 0..8:
  for t in 0..3:
    for m in 0..8:
      s = call S[X, Y](t, m, j)
      q = load Q[t, m]
      p = s * q
      o <- add(o, p) over m
    out[t, j] = o",
            "for i in 0..8:
  for j in 0..8:
    s = call S[X, Y](2, i, j)
    last[i, j] = s",
        );
        let shared = form.lines().find(|line| line.starts_with("for ")).unwrap();
        let axis = shared.split_whitespace().nth(1).unwrap();
        assert!(form.contains(&format!(", {axis}] =")), "{form}");
        assert_eq!(
            form.lines().filter(|line| line.starts_with("for ")).count(),
            1,
            "{form}"
        );
        let stores = |output: &str| {
            form.lines()
                .find(|line| line.trim().starts_with(output))
                .unwrap()
                .to_string()
        };
        assert!(stores("last[").contains(&format!(", {axis}]")), "{form}");
    }

    #[test]
    fn two_nests_no_order_of_one_trip_serves_are_refused() {
        // Each stores what the other loads in the same trip, so no order of the two statements stores both first.
        let nest = |axis: &str, loads: &str, stores: &str| {
            format!(
                "for {axis} in 0..4:\n  x_{axis} = load {loads}[{axis}]\n  y_{axis} = exp(x_{axis})\n  {stores}[{axis}] = y_{axis}"
            )
        };
        let given = body(&format!("{}\n{}", nest("i", "P", "Q"), nest("j", "Q", "P")));
        let refused = crate::normalize::operations(&given).unwrap_err();
        assert!(refused.to_string().contains("loaded ahead"), "{refused}");
    }

    /// The steps of a state load a value a second nest stores from the state, and that nest stores the last state
    /// too, over a loop as long as the value's: the two nests stay two, each loading what the other stores. The
    /// kernel is refused, whichever nest is given first.
    #[test]
    fn nests_that_stay_two_and_wait_on_each_other_are_refused() {
        let steps = "for t in 0..3:
  for h in 0..2:
    for i in 0..4:
      b = load B[t, h, i]
      for m in 0..4:
        k = load K[t, h, m]
        c <- add(c, k) over m
      back = load S[t, h, i]
      p = b * c
      s = p + back
      S[t + 1, h, i] = s";
        let kept = "for g in 0..2:
  for u in 0..3:
    for j in 0..4:
      for n in 0..4:
        a = load A[u, j, n]
        old = load S[u, g, n]
        q = a * old
        v <- add(v, q) over n
      K[u, g, j] = v
  for l in 0..4:
    last = load S[3, g, l]
    O[g, l] = last";
        for given in [format!("{steps}\n{kept}"), format!("{kept}\n{steps}")] {
            let refused = crate::normalize::operations(&body(&given)).unwrap_err();
            assert!(refused.to_string().contains("loaded ahead"), "{refused}");
        }
    }

    /// A row a thread scans and a row it stores twice, over one range: `second` stands in the second loop.
    fn two_walks(second: &str) -> String {
        format!(
            "for i in 0..64:
  for k in 0..4096:
    x = load S[i, k]
    s <- add(s, x) over k
    C[i, k] = s
  for j in 0..4096:
{second}
  Y[i] = s"
        )
    }

    /// The optimized Kernel IR body of `given`: its loops over `k` or `j`, and its loads of `S`.
    fn walks_and_loads(given: &str) -> (usize, usize) {
        let out = text(&crate::normalize::optimize_body(&body(given)).unwrap());
        (
            out.matches("for ").count() - 1,
            out.matches("load S").count(),
        )
    }

    #[test]
    fn a_thread_walks_a_range_once_where_neither_walk_waits_on_the_other() {
        let given = two_walks("    y = load S[i, j]\n    v = 2 * y\n    W[i, j] = v");
        assert_eq!(walks_and_loads(&given), (1, 1));
    }

    #[test]
    fn a_walk_that_reads_what_the_other_stores_or_totals_stays_apart() {
        for second in [
            "    y = load C[i, j]\n    v = 2 * y\n    W[i, j] = v",
            "    y = load S[i, j]\n    v = s * y\n    W[i, j] = v",
            "    y = load S[i, j]\n    v = 2 * y\n    C[i, j] = v",
        ] {
            assert_eq!(walks_and_loads(&two_walks(second)).0, 2, "{second}");
        }
    }

    /// The nest of a state's steps reads its own store back along the steps. The loops over the cells a step reads
    /// where it stores them run in any order, so the seed, the steps and what reads the last state share them, and
    /// the loop over the cells it reads elsewhere stays inside the steps.
    #[test]
    fn the_steps_of_a_state_stand_in_the_loops_over_the_cells_no_step_reads_another_of() {
        for (read, shared) in [("j", 2), ("7 - j", 1)] {
            let given = body(&format!(
                "for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    s[0, i, j] = x
for t in 0..3:
  for i in 0..4:
    for j in 0..8:
      y = load s[t, i, {read}]
      a = load A[t, i, j]
      z = y * a
      s[t + 1, i, j] = z
for i in 0..4:
  for j in 0..8:
    w = load s[3, i, j]
    e = exp(w)
    out[i, j] = e"
            ));
            let written = text(&crate::normalize::written_out(&given).unwrap());
            let steps = written.lines().find(|line| line.contains("in 0..3:"));
            let steps = steps.unwrap_or_else(|| panic!("no loop of the steps in\n{written}"));
            let within = (steps.len() - steps.trim_start().len()) / 2;
            assert_eq!(within, shared, "{written}");
        }
    }

    /// The steps of a state read a value the kernel stores a step, held at the last step in the round past it, and
    /// each of the kernel's values waits on the state: nests that wait on one another in a ring are one nest, and what
    /// fills the state's first slot joins none of them ahead of that.
    #[test]
    fn nests_that_wait_on_one_another_in_a_ring_are_one_nest() {
        let fill = "for i in 0..2:
  x = load X[i]
  s[0, i] = x
";
        let state = "for t in 0..4:
  for i in 0..2:
    a = load one[t < 3 ? t : 2, i]
    b = load s[t < 3 ? t : 2, i]
    c = a + b
    s[t + 1, i] = c
";
        let one = "for t in 0..4:
  for i in 0..2:
    d = load s[t, i]
    e = exp(d)
    one[t, i] = e
";
        let two = "for t in 0..4:
  for i in 0..2:
    f = load s[t, i]
    g = sin(f)
    two[t, i] = g
";
        let out = "for t in 0..4:
  for i in 0..2:
    h = load two[t, i]
    k = load one[t, i]
    m = h * k
    out[t, i] = m
";
        for given in [
            format!("{fill}{state}{one}"),
            format!("{fill}{state}{two}{one}{out}"),
            format!("{out}{one}{two}{state}{fill}"),
        ] {
            let formed = text(&crate::normalize::operations(&body(&given)).unwrap());
            assert_eq!(formed.matches("in 0..4:").count(), 1, "{formed}");
            let at = |held: &str| formed.find(held).unwrap_or_else(|| panic!("{formed}"));
            assert!(at("    one[") < at("= load one["), "{formed}");
        }
    }

    /// A split's part walks a window of the steps, and the loop it shares with another nest still says so, whichever
    /// of the two brings the window.
    #[test]
    fn a_loop_two_nests_share_keeps_the_window_of_either() {
        let window = " window(parent=p in 0..8, partition=true)";
        for (first, second) in [(window, ""), ("", window)] {
            let given = body(&format!(
                "for i in 0..4{first}:
  x = load X[i]
  y = exp(x)
  one[i] = y
for i in 0..4{second}:
  x = load X[i]
  y = sin(x)
  two[i] = y"
            ));
            let formed = text(&crate::normalize::operations(&given).unwrap());
            assert_eq!(formed.matches("for ").count(), 1, "{formed}");
            assert!(formed.contains("partition=true"), "{formed}");
        }
    }

    /// A step that reads the state through a subroutine reads cells the call does not say, so no loop of its nest
    /// leaves the steps.
    #[test]
    fn a_step_that_calls_on_its_own_store_keeps_its_loops_inside_the_steps() {
        let given = body(
            "sub row(t in 0..3, i in 0..4) -> c:
  for m in 0..8:
    y = load s[t, i, m]
    c <- add(c, y) over m
for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    s[0, i, j] = x
for t in 0..3:
  for i in 0..4:
    for j in 0..8:
      c = call row[s](t, i)
      a = load A[t, i, j]
      z = c * a
      s[t + 1, i, j] = z",
        );
        let formed = text(&crate::normalize::operations(&given).unwrap());
        assert!(
            formed
                .lines()
                .any(|line| line.starts_with("for") && line.contains("in 0..3:")),
            "{formed}"
        );
    }

    #[test]
    fn walks_that_load_nothing_in_common_stay_apart() {
        // Two rows' sums: joined they would load nothing once that they load twice apart.
        let given = "for i in 0..64:
  for k in 0..128:
    x = load S[i, k]
    s <- add(s, x) over k
  for j in 0..128:
    y = load S[i + 64, j]
    t <- add(t, y) over j
  Y[i] = s
  Z[i] = t";
        assert_eq!(walks_and_loads(given), (2, 2));
    }
}
