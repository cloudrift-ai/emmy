//! Sibling loops. The reduce loops of one scope that walk one range are one loop wherever none waits on another: which
//! loop of the source held a reduction says nothing, and one that could stand ahead of the others of its loop does.
//! A nest that goes on where a sibling ends is one nest with it ([`nests_that_go_on`]), and sibling nests share the
//! loops that are one loop of both ([`nests_over_shared_loops`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::{free, free_chain};
use super::simplify::simplify_body;
use super::{canonicalize_expressions, distinct_names, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, free_names, ordered_sibling_defs};
use crate::elementwise::Operation;
use crate::expr::Expression;
use crate::numbering::{Chains, Key, Number, digest, expression_key, told};
use crate::order::{ordering_constraints, scope_in_store_order};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with the sibling reduce loops that are one loop merged, in every scope, parents before children.
///
/// A scope is read one walk at a time, a walk being the extent, the range and the step of a loop and whether it seeds,
/// in the order of [`walk_key`]. The loops of one walk stand at their place on the longest chain of dependences among
/// them, through any statement, and the loops at one place are one loop ([`merged_at`]): none waits on another of its
/// place, and what each waits on stands at an earlier one. A merged loop is one loop to the walks after it.
pub fn merge_sibling_reduce_loops(body: &Body) -> Result<Body> {
    if !repeats_a_walk(body) {
        return Ok(body.clone());
    }
    // Two copies of one computation bind the same names for values of their own: told apart, a name two statements
    // share is a dependence.
    merged_under(&distinct_names(body), &mut Vec::new())
}

/// How a loop walks its axis, and whether it starts what it folds: one loop cannot start one sum and go on with another.
type Walk = (
    Expression,
    Option<(Expression, Expression)>,
    Option<Expression>,
    bool,
);

/// The walk of a loop of reductions alone. One that stores while it folds is the nest of its store, and the nests say
/// where it stands: a reduction it holds that the store does not read leaves it first.
fn walk_of(stmt: &Statement) -> Option<Walk> {
    match stmt {
        Statement::Loop(l) if l.is_reduce() && l.body.writes().is_empty() => Some((
            l.axis.extent.expression.clone(),
            l.range.clone(),
            l.step.clone(),
            l.seed,
        )),
        _ => None,
    }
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
            || walk_of(stmt).is_some_and(|walk| !seen.insert(walk))
            || stmt.nested().iter().any(repeats_a_walk)
    })
}

/// The order of the walks of a scope inside the axes `around`: by what they are, an axis around the scope by how
/// deep it stands.
fn walk_key((extent, range, step, seeds): &Walk, around: &[Name]) -> Key {
    let mut place = |e: &Expression| {
        let at = around.iter().rposition(|axis| e.as_var() == Some(axis))?;
        Some(Key::Int(at as i64))
    };
    let mut parts = vec![expression_key(extent, &mut place)];
    for e in range
        .iter()
        .flat_map(|(start, end)| [start, end])
        .chain(step)
    {
        parts.push(expression_key(e, &mut place));
    }
    parts.push(Key::Bool(*seeds));
    Key::Tuple(parts)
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
    let mut counts: HashMap<Walk, usize> = HashMap::new();
    for walk in body.stmts().iter().filter_map(|stmt| walk_of(stmt)) {
        *counts.entry(walk).or_default() += 1;
    }
    let mut walks: Vec<Walk> = counts
        .into_iter()
        .filter_map(|(walk, count)| (count > 1).then_some(walk))
        .collect();
    walks.sort_by_cached_key(|walk| walk_key(walk, around));
    let mut merged = body.clone();
    for walk in walks {
        merged = merged_at(&parted(&merged, &walk)?, &walk)?;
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
fn parted(body: &Body, walk: &Walk) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    // Per loop that holds several reductions, where the loops of them stand.
    let mut strands: Vec<std::ops::Range<usize>> = Vec::new();
    for stmt in body.stmts() {
        let from = out.len();
        match walk_of(stmt).as_ref() == Some(walk) {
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
    let place = places(&parts, walk, &ordering_constraints(&parts, true))?;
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
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none where they
/// are one or a loop or a test inside the body folds a state.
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
fn places(body: &Body, walk: &Walk, before: &[HashSet<usize>]) -> Result<Vec<usize>> {
    let stmts = body.stmts();
    let mut place = vec![0; stmts.len()];
    for index in body.topological_permutation::<()>(before, None)? {
        let waits = before[index].iter().map(|source| place[*source]).max();
        let own = walk_of(&stmts[index]).as_ref() == Some(walk);
        place[index] = waits.unwrap_or(0) + usize::from(own);
    }
    Ok(place)
}

/// `body` with its loops of `walk` that stand at one place ([`places`]) merged.
fn merged_at(body: &Body, walk: &Walk) -> Result<Body> {
    let stmts = body.stmts();
    let before = ordering_constraints(body, true);
    let mut places_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, place) in places(body, walk, &before)?.into_iter().enumerate() {
        if walk_of(&stmts[index]).as_ref() == Some(walk) {
            places_of.entry(place).or_default().push(index);
        }
    }
    // The statement each one stands in afterwards: itself, or the first loop of its place.
    let mut held: Vec<usize> = (0..stmts.len()).collect();
    let mut out = stmts.to_vec();
    for members in places_of.into_values() {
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
    let on = |stmt: &Arc<Statement>| Statement::substitute(stmt, &sigma);
    let body = Body::new(first.body.stmts().iter().map(on).collect());
    Arc::new(Statement::Loop(Loop {
        body,
        ..sized(first, count)
    }))
}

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

/// What a nest is told by once its expressions are simplified: its skeleton, and its integers ([`told`]).
fn read(nest: &Arc<Statement>) -> Result<(Number, Vec<i64>)> {
    let simplified = simplify_body(&Body::new(vec![nest.clone()]))?;
    Ok(told(&canonicalize_expressions(&simplified, &[], true)?))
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
    let names = |held: &[Name]| held.iter().copied().collect::<BTreeSet<Name>>();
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
                let joined =
                    one.and_then(|one| joined_at(&stmts, first.min(next), first.max(next), one));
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
    /// The nest `stmt` heads: a free loop that stores, whose loops may stand in any order.
    fn of(stmt: &Arc<Statement>) -> Option<Nest> {
        let Statement::Loop(l) = &**stmt else {
            return None;
        };
        if !free(l) || l.body.writes().is_empty() {
            return None;
        }
        let (chain, terminal) = free_chain(l);
        let back = |held: &Loop| terminal.reads_back(&held.axis.name);
        (!chain.iter().any(back)).then_some(Nest { chain, terminal })
    }

    /// What the nest computes, alone and with every statement in its innermost loop, then the buffers it stores:
    /// which of two nests leads is told by this, never by where they stand in the body.
    fn key(&self) -> Result<(Number, Vec<Name>)> {
        let alone = (self.chain.iter().rev()).fold(self.terminal.clone(), |body, held| {
            Body::new(vec![Arc::new(Statement::Loop(Loop {
                body,
                ..held.clone()
            }))])
        });
        let alone = canonicalize_expressions(&alone, &[], true)?;
        let stored = self.terminal.buffers().1.clone();
        Ok((digest(&alone, None, Chains::Flat).0, stored))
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

    /// Which loop of the chain `e` reads, where it reads one alone.
    fn loop_of(&self, e: &Expression) -> Option<usize> {
        let read = e.free_vars();
        let mut held = (0..self.chain.len()).filter(|at| read.contains(&self.chain[*at].axis.name));
        held.next().filter(|_| held.next().is_none())
    }
}

/// `e` of the nest `other` as the nest `one` reads it: each loop of `other` that `pairs` say is one of `one`'s by that
/// one's coordinate.
fn as_read(e: &Expression, one: &Nest, other: &Nest, pairs: &[(usize, usize)]) -> Expression {
    let sigma: HashMap<Name, Expression> = (pairs.iter())
        .map(|(u, v)| {
            (
                other.chain[*v].axis.name,
                Expression::var(&one.chain[*u].axis.name),
            )
        })
        .collect();
    e.substitute(&sigma)
}

/// The loops of `one` and of `other` that are one loop, each pair by its places in the two chains. Two loops are one
/// where the nests touch one buffer at one position by them, by the same expression: first where one stores what the
/// other loads, then where both load or both store. The loops left pair by their extent, in the order each nest has
/// them.
fn paired(one: &Nest, other: &Nest) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let (ours, theirs) = (one.touches(), other.touches());
    for across in [true, false] {
        for (buffer, stores, index) in &ours {
            let met = theirs.iter().filter(|(its, stored, at)| {
                its == buffer && (stores != stored) == across && at.len() == index.len()
            });
            for (_, _, at) in met {
                for (e, f) in index.iter().zip(at) {
                    let (Some(u), Some(v)) = (one.loop_of(e), other.loop_of(f)) else {
                        continue;
                    };
                    let free = !pairs.iter().any(|(a, b)| *a == u || *b == v);
                    let alike = one.chain[u].axis.extent == other.chain[v].axis.extent
                        && as_read(f, one, other, &[(u, v)]) == *e;
                    if free && alike {
                        pairs.push((u, v));
                    }
                }
            }
        }
    }
    for v in 0..other.chain.len() {
        let open = |u: &usize| {
            !pairs.iter().any(|(a, b)| a == u || *b == v)
                && one.chain[*u].axis.extent == other.chain[v].axis.extent
        };
        if let Some(u) = (0..one.chain.len()).find(open) {
            pairs.push((u, v));
        }
    }
    pairs
}

/// Whether `other`, which stood behind `one`, may run in the loops `pairs` share: it stores no buffer `one` touches,
/// and a buffer `one` stores it loads at the cell `one` stores in the same trip of every shared loop.
fn in_step(one: &Nest, other: &Nest, pairs: &[(usize, usize)]) -> bool {
    let names = |held: &[Name]| held.iter().copied().collect::<BTreeSet<Name>>();
    let (loads, stores) = one.terminal.buffers();
    let (loaded, stored) = other.terminal.buffers();
    let (stores, stored) = (names(stores), names(stored));
    if !stored.is_disjoint(&stores) || !stored.is_disjoint(&names(loads)) {
        return false;
    }
    let waited: BTreeSet<Name> = stores.intersection(&names(loaded)).copied().collect();
    // A buffer read inside a subroutine is read at cells the nest does not say.
    let called = other.terminal.iter_stmts().iter().any(|stmt| {
        matches!(&**stmt, Statement::Call(_))
            && stmt
                .external_reads()
                .iter()
                .any(|name| waited.contains(name))
    });
    let shared = |e: &Expression| {
        let read = e.free_vars();
        (pairs.iter()).any(|(u, _)| read.contains(&one.chain[*u].axis.name))
    };
    let (ours, theirs) = (one.touches(), other.touches());
    let same_trip = ours
        .iter()
        .filter(|(_, stores, _)| *stores)
        .all(|(buffer, _, index)| {
            let loads = theirs
                .iter()
                .filter(|(its, stored, _)| its == buffer && !stored);
            loads.into_iter().all(|(_, _, at)| {
                at.len() == index.len()
                    && (index.iter().zip(at))
                        .all(|(e, f)| !shared(e) || as_read(f, one, other, pairs) == *e)
            })
        });
    !called && same_trip
}

/// `one` and `other` as one nest over the loops `pairs` share, in the order `one` has them: each keeps its other
/// loops inside, around what it holds, and `one` stands ahead of `other` inside where `first`.
fn over_shared(one: &Nest, other: &Nest, pairs: &[(usize, usize)], first: bool) -> Arc<Statement> {
    let nested = |body: Body, held: &Loop| {
        Body::new(vec![Arc::new(Statement::Loop(Loop {
            body,
            ..held.clone()
        }))])
    };
    let inside = |nest: &Nest, shared: &dyn Fn(usize) -> bool, terminal: Body| {
        let own = (0..nest.chain.len()).rev().filter(|at| !shared(*at));
        own.fold(terminal, |body, at| nested(body, &nest.chain[at]))
    };
    let sigma: HashMap<Name, Expression> = (pairs.iter())
        .map(|(u, v)| {
            (
                other.chain[*v].axis.name,
                Expression::var(&one.chain[*u].axis.name),
            )
        })
        .collect();
    let read = |stmt: &Arc<Statement>| Statement::substitute(stmt, &sigma);
    let theirs = Body::new(other.terminal.stmts().iter().map(read).collect());
    let ours = inside(
        one,
        &|at| pairs.iter().any(|(u, _)| *u == at),
        one.terminal.clone(),
    );
    let theirs = inside(other, &|at| pairs.iter().any(|(_, v)| *v == at), theirs);
    let (ahead, behind) = match first {
        true => (ours, theirs),
        false => (theirs, ours),
    };
    let both = Body::new(
        ahead
            .stmts()
            .iter()
            .chain(behind.stmts())
            .cloned()
            .collect(),
    );
    let shared = (0..one.chain.len())
        .rev()
        .filter(|at| pairs.iter().any(|(u, _)| u == at));
    let nest = shared.fold(both, |body, at| nested(body, &one.chain[at]));
    nest.stmts()[0].clone()
}

/// `body` with its sibling nests over the loops they share: a loop of one nest is a loop of another where the two
/// touch one buffer at one position by it, and otherwise by its extent ([`paired`]). The shared loops stand outermost
/// and each nest keeps its other loops inside. A nest joins the one ahead of it only where it may run in step with it
/// ([`in_step`]), and the nests inside a shared loop share theirs the same way. Of two nests the one that computes
/// the lesser thing leads ([`Nest::key`]): the shared loops stand in its order, and its loops pair first.
pub(super) fn nests_over_shared_loops(body: &Body) -> Result<Body> {
    let mut stmts: Vec<Arc<Statement>> = loops_named_apart(body.stmts());
    let merged = |stmts: &[Arc<Statement>]| -> Result<Option<Vec<Arc<Statement>>>> {
        // The nests in the order of what they compute: which two are tried first is no fact of where they stand.
        let found = stmts.iter().enumerate();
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
                // The one that stood first in the body runs first inside the shared loops.
                let leads = at < other;
                let (one, behind) = match leads {
                    true => (lead, follow),
                    false => (follow, lead),
                };
                let pairs = paired(lead, follow);
                let stood: Vec<(usize, usize)> = match leads {
                    true => pairs.clone(),
                    false => pairs.iter().map(|(u, v)| (*v, *u)).collect(),
                };
                if pairs.is_empty() || !in_step(one, behind, &stood) {
                    continue;
                }
                let nest = over_shared(lead, follow, &pairs, leads);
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
