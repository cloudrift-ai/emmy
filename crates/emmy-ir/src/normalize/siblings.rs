//! Sibling reduce loops: the loops of one scope that walk one range are one loop wherever none waits on another. Which
//! loop of the source held a reduction says nothing: one that could stand ahead of the others of its loop does.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::{distinct_names, with_bodies};
use crate::body::{Body, free_names, ordered_sibling_defs};
use crate::expr::Expression;
use crate::field::Exprs;
use crate::numbering::{Key, expression_key};
use crate::order::ordering_constraints;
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

/// How a loop walks its axis, whether it starts what it folds (one loop cannot start one sum and go on with another),
/// and how it is marked for unrolling.
type Walk = (
    Expression,
    Option<(Expression, Expression)>,
    Option<Expression>,
    bool,
    (bool, bool),
);

/// The walk of a loop.
fn walk(l: &Loop) -> Walk {
    (
        l.axis.extent.expression.clone(),
        l.range.clone(),
        l.step.clone(),
        l.seed,
        (l.unroll, l.unrolled),
    )
}

/// Which loops of a scope count as walks: [`walk_of`] for the normal form, [`walk_of_kernel_loop`] for a Kernel IR
/// body.
type WalkOf = fn(&Statement) -> Option<Walk>;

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

/// The walk of a loop of reductions alone. One that stores while it folds is the nest of its store, and the nests say
/// where it stands: a reduction it holds that the store does not read leaves it first.
fn walk_of(stmt: &Statement) -> Option<Walk> {
    match stmt {
        Statement::Loop(l) if l.is_reduce() && l.body.writes().is_empty() => Some(walk(l)),
        _ => None,
    }
}

/// The walk of any loop of a Kernel IR body that holds the statements of a body alone, at every depth: the schedule
/// has placed the work, and two loops one thread walks alike that neither waits on are one walk of the range.
fn walk_of_kernel_loop(stmt: &Statement) -> Option<Walk> {
    fn plain(body: &Body) -> bool {
        body.stmts()
            .iter()
            .all(|stmt| stmt.layer() == Layer::Shared && stmt.nested().iter().all(plain))
    }
    match stmt {
        Statement::Loop(l) if plain(&l.body) => Some(walk(l)),
        _ => None,
    }
}

/// `body`, a Kernel IR body with its names distinct, with the loops of one walk that stand at one place ([`places`])
/// and load a cell in common ([`loading_a_cell_in_common`]) joined, in every scope: a thread that walks a range twice,
/// where neither walk waits on the other, walks it once and loads what both read once. That removes work and adds
/// none.
pub fn join_loops_of_one_walk(body: &Body) -> Result<Body> {
    fn joined(body: &Body, around: &mut Vec<Name>) -> Result<Body> {
        let mut counts: HashMap<Walk, usize> = HashMap::new();
        for walk in body
            .stmts()
            .iter()
            .filter_map(|stmt| walk_of_kernel_loop(stmt))
        {
            *counts.entry(walk).or_default() += 1;
        }
        let mut walks: Vec<Walk> = counts
            .into_iter()
            .filter_map(|(walk, count)| (count > 1).then_some(walk))
            .collect();
        walks.sort_by_cached_key(|walk| walk_key(walk, around));
        let mut merged = body.clone();
        for walk in walks {
            merged = merged_at(
                &merged,
                &walk,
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
            || walk_of(stmt).is_some_and(|walk| !seen.insert(walk))
            || stmt.nested().iter().any(repeats_a_walk)
    })
}

/// The order of the walks of a scope inside the axes `around`: by what they are, an axis around the scope by how
/// deep it stands.
fn walk_key((extent, range, step, seeds, marks): &Walk, around: &[Name]) -> Key {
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
    parts.extend([Key::Bool(*seeds), Key::Bool(marks.0), Key::Bool(marks.1)]);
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
        merged = merged_at(&parted(&merged, &walk)?, &walk, walk_of, all_together)?;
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
    let place = places(&parts, walk, &ordering_constraints(&parts, true), walk_of)?;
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

/// `body` with every reduction of the loops `of` says in a loop of its own, at every depth, each value named once:
/// `body` itself where each has one.
pub(super) fn every_reduction_apart(body: &Body, of: &dyn Fn(&Loop) -> bool) -> Result<Body> {
    fn scope(body: &Body, of: &dyn Fn(&Loop) -> bool) -> Result<Body> {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let parts = match &**stmt {
                Statement::Loop(l) if of(l) => reductions_apart(stmt)?,
                _ => vec![stmt.clone()],
            };
            for part in parts {
                let nested = part.nested();
                let nested = nested.iter().map(|child| scope(child, of));
                let nested = nested.collect::<Result<Vec<Body>>>()?;
                out.push(with_bodies(&part, nested));
            }
        }
        Ok(body.rebuilt(out))
    }
    let apart = scope(body, of)?;
    Ok(match apart == *body {
        true => body.clone(),
        false => distinct_names(&apart),
    })
}

/// The statements of each reduction a loop over `body` folds, the ones that read one another while they run as one, and
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none where they
/// are one.
fn reductions(given: &Body) -> Result<Vec<Body>> {
    // A fold over several loops is one fold: a loop inside that folds several states of this body holds each in a loop
    // of its own first.
    let states = given.escaping_states();
    let several = |stmt: &Statement| {
        let deep = ordered_sibling_defs(stmt).into_iter();
        matches!(stmt, Statement::Loop(_))
            && deep.filter(|name| states.contains(name)).nth(1).is_some()
    };
    let mut apart = Vec::with_capacity(given.len());
    for stmt in given.stmts() {
        match several(stmt) {
            true => apart.extend(reductions_apart(stmt)?),
            false => apart.push(stmt.clone()),
        }
    }
    let body = &match apart.len() == given.len() {
        true => given.clone(),
        false => distinct_names(&given.rebuilt(apart)),
    };
    // What a statement folds counts at any depth: a loop or a test that updates a state inside it folds it too, and
    // the states one statement folds are one reduction.
    let folds = |stmt: &Statement| {
        ordered_sibling_defs(stmt)
            .into_iter()
            .filter(|name| states.contains(name))
    };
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
            (cone.iter().map(|member| member.stmt()))
                .chain(own.iter().map(|index| &body.stmts()[*index]))
                .flat_map(|stmt| folds(stmt))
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
    walk: &Walk,
    before: &[HashSet<usize>],
    walk_of: WalkOf,
) -> Result<Vec<usize>> {
    let stmts = body.stmts();
    let mut place = vec![0; stmts.len()];
    for index in body.topological_permutation::<()>(before, None)? {
        let waits = before[index].iter().map(|source| place[*source]).max();
        let own = walk_of(&stmts[index]).as_ref() == Some(walk);
        place[index] = waits.unwrap_or(0) + usize::from(own);
    }
    Ok(place)
}

/// `body` with its loops of `walk` that stand at one place ([`places`]) merged, each group `together` makes of them one
/// loop.
fn merged_at(body: &Body, walk: &Walk, walk_of: WalkOf, together: Together) -> Result<Body> {
    let stmts = body.stmts();
    let before = ordering_constraints(body, true);
    let mut places_of: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, place) in places(body, walk, &before, walk_of)?
        .into_iter()
        .enumerate()
    {
        if walk_of(&stmts[index]).as_ref() == Some(walk) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::*;
    use crate::normalize::written_out;

    fn lines<S: AsRef<str>>(parts: &[S]) -> String {
        parts
            .iter()
            .map(AsRef::as_ref)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The text of a loop `header` over `parts`, each a statement or a nested loop's text.
    fn looped<S: AsRef<str>>(header: &str, parts: &[S]) -> String {
        let mut out = vec![header.to_string()];
        out.extend(parts.iter().map(|part| indented(part.as_ref())));
        out.join("\n")
    }

    /// One reduce loop `acc += W[k, n] * x[k]`, its names suffixed by `out_acc` so two compose with disjoint
    /// definitions.
    fn matmul_reduce(axis: &str, extent: usize, w_buffer: &str, out_acc: &str) -> String {
        looped(
            &format!("for {axis} in 0..{extent}:"),
            &[
                format!("w_{out_acc} = load {w_buffer}[{axis}, n]"),
                format!("x_{out_acc} = load x[{axis}]"),
                format!("m_{out_acc} = multiply(w_{out_acc}, x_{out_acc})"),
                format!("{out_acc} <- add({out_acc}, m_{out_acc})"),
            ],
        )
    }

    fn merged(text: &str) -> Body {
        merge_sibling_reduce_loops(&body(text)).unwrap()
    }

    /// A triangular recurrence of a product of two folds over two loops: the folds a loop around them does not read
    /// leave it in the first pass, though the merge of sibling reduce loops gives them one nest with a fold that does.
    /// Left in, the second pass reads each product apart and makes a subroutine of the one inside: two forms.
    #[test]
    fn a_fold_over_two_loops_leaves_a_loop_it_does_not_read() {
        let given = r"sub s_g(p0 in 0..3) -> acc0:
  for a0 in 0..16:
    for a1 in 0..8 seed=false:
      f32 v0 = load Q[a0, a1, p0]
      acc0 <- add(acc0, v0) over a0, a1
sub s_f(p0 in 0..3, p1 in 0..3) -> v2:
  v0 = call s_g[Q](p0)
  v1 = call s_g[Q](p1)
  v2 = v0 * v1
sub s_u1(p0 in 0..1) -> v2:
  for a0 in 0..1:
    v3 = call s_f[Q](a0, p0)
    v4 = call s_f[Q](1, a0)
    v5 = v3 * v4
    acc0 <- add(acc0, v5) over a0
  v0 = call s_f[Q](1, p0)
  v2 = v0 + acc0
sub s_t1(p0 in 0..3, p1 in 0..3) -> v2:
  v0 = call s_u1[Q](1 == p0 && p1 < 1 ? p1 : 0)
  v1 = call s_f[Q](p0, p1)
  v2 = select:
    v0 when 1 == p0 && p1 < 1
    v1 when true
sub s_u2(p0 in 0..2) -> v2:
  for a0 in 0..2:
    v3 = call s_t1[Q](a0, p0)
    v4 = call s_t1[Q](2, a0)
    v5 = v3 * v4
    acc0 <- add(acc0, v5) over a0
  v0 = call s_t1[Q](2, p0)
  v2 = v0 + acc0
sub s_t2(p0 in 0..3, p1 in 0..3) -> v2:
  v0 = call s_u2[Q](2 == p0 && p1 < 2 ? p1 : 0)
  v1 = call s_t1[Q](p0, p1)
  v2 = select:
    v0 when 2 == p0 && p1 < 2
    v1 when true
for a0 in 0..3:
  for a1 in 0..3:
    v0 = call s_t2[Q](a0, a1)
    O[a0, a1] = v0";
        let normal = text(&afresh(given));
        assert_eq!(text(&afresh(&normal)), normal, "not final");
    }

    #[test]
    fn loops_that_walk_differently_stay_apart() {
        let out = merged(&lines(&[
            matmul_reduce("a2", 16, "Wg", "acc0"),
            matmul_reduce("a3", 32, "Wu", "acc1"),
        ]));
        assert_eq!(loop_axes(&out), ["a2", "a3"]);
    }

    /// A loop over `axis` that folds `reads` times a load of `buffer` into `into`.
    fn fold(axis: &str, extent: usize, buffer: &str, reads: &str, into: &str) -> String {
        looped(
            &format!("for {axis} in 0..{extent}:"),
            &[
                format!("l_{into} = load {buffer}[{axis}]"),
                format!("m_{into} = multiply(l_{into}, {reads})"),
                format!("{into} <- add({into}, m_{into})"),
            ],
        )
    }

    #[test]
    fn loops_at_one_place_of_their_chains_are_one_loop_in_any_order() {
        // Two chains of two loops, which read nothing of each other: the two first loops are one, and the two second.
        let (a, b) = (fold("i", 8, "A", "s", "a"), fold("j", 8, "B", "a", "b"));
        let (c, d) = (fold("k", 8, "C", "s", "c"), fold("l", 8, "D", "c", "d"));
        let forms: HashSet<String> = [[&a, &b, &c, &d], [&c, &a, &d, &b], [&a, &c, &b, &d]]
            .iter()
            .map(|parts| {
                let out = merged(&lines(&parts[..]));
                assert_eq!(loop_axes(&out).len(), 2, "{}", text(&out));
                normal(&format!("{}\nO[0] = b\nP[0] = d", lines(&parts[..])))
            })
            .collect();
        assert_eq!(forms.len(), 1);
    }

    #[test]
    fn a_merged_loop_is_one_loop_to_the_walks_after_it() {
        // Both pairs could be one loop, but not at once. The walk over 4 goes first: its one loop waits on the first
        // loop over 8, and the second waits on it.
        let parts = [
            fold("i", 8, "A", "s", "a"),
            fold("j", 4, "B", "a", "b"),
            fold("k", 4, "C", "s", "c"),
            fold("l", 8, "D", "c", "d"),
        ];
        let turned = [&parts[2], &parts[3], &parts[0], &parts[1]];
        for out in [merged(&lines(&parts)), merged(&lines(&turned))] {
            let extents: Vec<String> = out
                .stmts()
                .iter()
                .filter_map(|stmt| walk_of(stmt).map(|walk| walk.0.text()))
                .collect();
            assert_eq!(extents, ["8", "4", "8"], "{}", text(&out));
        }
    }

    #[test]
    fn a_reduction_stands_where_what_it_reads_lets_it_whichever_loop_holds_it() {
        // `c` waits on `b`. The second `a` waits on nothing, so it is the first, though its loop waits.
        let parts = |again: &str| {
            looped(
                "for i in 0..8:",
                &[
                    looped(
                        "for k in 0..8:",
                        &[
                            "x1 = load A[k]",
                            "a <- add(a, x1)",
                            "x2 = load B[k]",
                            "b <- add(b, x2)",
                        ],
                    ),
                    looped(
                        "for l in 0..8:",
                        &["x3 = load A[l]", again, "c <- add(c, b)"],
                    ),
                    "v = a * c".to_string(),
                    "w = v / d".to_string(),
                    "O[i] = w".to_string(),
                ],
            )
        };
        let seen = normal(&parts("d <- add(d, x3)"));
        assert_eq!(seen.matches("load A[").count(), 1, "{seen}");
        // A fold that reads the one beside it while that runs waits with it.
        let seen = normal(&parts("e <- add(e, x3)\nm = e * c\nd <- add(d, m)"));
        assert_eq!(seen.matches("load A[").count(), 2, "{seen}");
    }

    #[test]
    fn a_loop_inside_called_as_the_merged_axis_stays_apart_from_it() {
        let inside = looped(
            "for j in 0..8:",
            &[
                fold("i", 4, "B", "s", "b"),
                "e = load E[j]".to_string(),
                "n = multiply(b, e)".to_string(),
                "c <- add(c, n)".to_string(),
            ],
        );
        let out = merged(&lines(&[fold("i", 8, "A", "s", "a"), inside]));
        assert_eq!(loop_axes(&out), ["i"]);
        assert_eq!(loop_axes(&inner(&out.stmts()[0])), ["j"], "{}", text(&out));
        assert!(text(&out).contains("load E[i]"), "{}", text(&out));
    }

    #[test]
    fn merge_concatenates_matching_reduce_bodies() {
        let out = merged(&lines(&[
            matmul_reduce("k", 16, "Wg", "acc0"),
            matmul_reduce("k", 16, "Wu", "acc1"),
            "out[n] = acc1".to_string(),
        ]));
        assert_eq!(loop_axes(&out).len(), 1, "{}", text(&out));
        assert_eq!(accum_names(&inner(&out.stmts()[0])), ["acc0", "acc1"]);
    }

    #[test]
    fn merge_skips_when_second_loop_reads_first_loops_accum() {
        // Softmax: the second reduce reads the first's finished accumulator inside its iteration. Merged, the read
        // would see the accumulator in flight.
        let out = merged(
            "
      for k in 0..16:
        x1 = load X[k]
        acc_max <- maximum(acc_max, x1)
      for k in 0..16:
        x2 = load X[k]
        d = subtract(x2, acc_max)
        e = exp(d)
        acc_sum <- add(acc_sum, e)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2, "sequential reduces stay distinct");
    }

    fn normal(text: &str) -> String {
        crate::text::body_text(&written_out(&body(text)).unwrap()).unwrap()
    }

    #[test]
    fn merge_moves_a_chain_the_second_loop_waits_on_above_the_first() {
        // RMSNorm after the one-operation split: `rsqrt(mean + eps)` is two statements between the loops, the second
        // reading the first. Spelled between the loops or above them, one normal form.
        let split = "
      for k in 0..16:
        x1 = load X[0, k]
        acc0 <- add(acc0, x1)
      t = add(accb, 1e-6)
      s1 = rsqrt(t)
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, s1)
        acc1 <- add(acc1, m2)
            ";
        let above = "
      t = add(accb, 1e-6)
      s1 = rsqrt(t)
      for k in 0..16:
        x1 = load X[0, k]
        acc0 <- add(acc0, x1)
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, s1)
        acc1 <- add(acc1, m2)
            ";
        assert_eq!(
            loop_axes(&merged(split)),
            ["k"],
            "one loop holds both contractions"
        );
        assert_eq!(normal(split), normal(above));
    }

    #[test]
    fn merge_moves_an_independent_reduce_the_second_loop_waits_on() {
        // The scale comes from a reduce over another axis, spelled between the loops or above them.
        let between = "
      for k in 0..16:
        x1 = load X[0, k]
        acc0 <- add(acc0, x1)
      for j in 0..8:
        y = load Y[j]
        accb <- add(accb, y)
      s1 = rsqrt(accb)
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, s1)
        acc1 <- add(acc1, m2)
            ";
        let above = "
      for j in 0..8:
        y = load Y[j]
        accb <- add(accb, y)
      s1 = rsqrt(accb)
      for k in 0..16:
        x1 = load X[0, k]
        acc0 <- add(acc0, x1)
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, s1)
        acc1 <- add(acc1, m2)
            ";
        assert_eq!(normal(between), normal(above));
        assert_eq!(
            loop_axes(&written_out(&body(between)).unwrap()).len(),
            2,
            "the other reduce, then one merged loop"
        );
    }

    #[test]
    fn merge_keeps_a_load_below_the_write_of_its_buffer() {
        // The second loop reads `y`, a load of a buffer the statement before it writes from the first loop: the load
        // waits on the write, the write on the first loop, and the loops stay apart.
        let out = merged(
            "
      for k in 0..16:
        x1 = load X[0, k]
        acc0 <- add(acc0, x1)
      O[0] = acc0
      y = load O[0]
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, y)
        acc1 <- add(acc1, m2)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2);
        let text = crate::text::body_text(&out).unwrap();
        assert!(text.find("O[0] = ").unwrap() < text.find("y = load").unwrap());
    }

    #[test]
    fn merge_keeps_loops_apart_when_the_second_reads_a_buffer_the_first_writes() {
        // The second loop loads the buffer the first loop writes, under another index: no name is shared, the edge is
        // the buffer's version, and merging would read `O[15 - k]` before the step that writes it.
        let out = merged(
            "
      for k in 0..16:
        x1 = load X[k]
        acc0 <- add(acc0, x1)
        O[k] = x1
      for k in 0..16:
        y = load O[15 - k]
        acc1 <- add(acc1, y)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2);
    }

    #[test]
    fn merge_moves_an_independent_value_the_second_loop_reads_above_the_first() {
        // The scale the second contraction reads depends on nothing the first loop computes; spelled between the
        // loops it must not keep them apart, or the form would depend on where the lowering put it.
        let out = merged(
            "
      s0 = rsqrt(acc_a)
      for k in 0..16:
        x1 = load X[0, k]
        m1 = multiply(x1, s0)
        acc0 <- add(acc0, m1)
      s1 = rsqrt(acc_b)
      for k in 0..16:
        x2 = load X[1, k]
        m2 = multiply(x2, s1)
        acc1 <- add(acc1, m2)
            ",
        );
        assert_eq!(loop_axes(&out), ["k"], "one loop holds both contractions");
        let text = crate::text::body_text(&out).unwrap();
        let (loop_at, s1_at) = (text.find("for k").unwrap(), text.find("s1 = ").unwrap());
        assert!(
            s1_at < loop_at,
            "the scale moved above the merged loop:\n{text}"
        );
    }

    #[test]
    fn merge_keeps_loops_apart_when_the_value_between_reads_the_first() {
        // A value the second loop reads that the first loop produces is a dependence: the loops stay sequential.
        let out = merged(
            "
      for k in 0..16:
        x1 = load X[k]
        acc0 <- add(acc0, x1)
      s = rsqrt(acc0)
      for k in 0..16:
        x2 = load X[k]
        m2 = multiply(x2, s)
        acc1 <- add(acc1, m2)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2);
    }

    #[test]
    fn merge_renames_a_colliding_local_rather_than_refusing() {
        // Two bodies binding one name for unrelated values is a collision, not a dependence, and it is what
        // alpha-equal copies of a single cone always look like. The incoming body's local is renamed apart.
        let out = merged(
            "
      for k in 0..16:
        v = load A[k]
        acc0 <- add(acc0, v)
      for k in 0..16:
        v = load B[k]
        acc1 <- add(acc1, v)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 1);
        let loop_body = inner(&out.stmts()[0]);
        let loads: HashMap<&str, &str> = loop_body
            .stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Load(l) => Some((&*l.input, &*l.names[0])),
                _ => None,
            })
            .collect();
        let accums: HashMap<&str, &str> = loop_body
            .stmts()
            .iter()
            .filter_map(|stmt| match &**stmt {
                Statement::Accum(a) => Some((&*a.name, a.value.as_var().map_or("", |n| &**n))),
                _ => None,
            })
            .collect();
        assert_ne!(loads["A"], loads["B"], "each half keeps its own binding");
        assert_eq!(accums["acc0"], loads["A"]);
        assert_eq!(accums["acc1"], loads["B"]);
    }

    #[test]
    fn merge_refuses_a_collision_on_a_name_the_loop_still_binds() {
        // A carrier of the incoming loop's own scope is declared ahead of that loop and read after it, so a rename
        // could not reach its readers.
        let out = merged(
            "
      for k in 0..16:
        p = load A[k]
        acc <- add(acc, p)
      for k in 0..16:
        q = load B[k]
        acc <- add(acc, q)
      out[n] = acc
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2);
    }

    /// An outer reduce over `k` folding an inner reduce over `d` of `tag[k, d]` into `out_<tag>`.
    fn half(tag: &str) -> String {
        looped(
            "for k in 0..16:",
            &[
                looped(
                    "for d in 0..8:",
                    &[
                        format!("v = load {tag}[k, d]"),
                        "acc0 <- add(acc0, v)".to_string(),
                    ],
                ),
                format!("out_{tag} <- add(out_{tag}, acc0)"),
            ],
        )
    }

    #[test]
    fn merge_renames_an_accum_that_stays_inside() {
        // An accumulator bound in a nested loop crosses that loop's boundary but is consumed within this body:
        // nothing outside reads it, so it renames apart like any other local.
        let out = merged(&lines(&[half("A"), half("B")]));
        assert_eq!(loop_axes(&out).len(), 1);
    }

    /// A reduce loop `acc += W[k] * bits[index(k)]` reading one byte-packed stream `bits` through `index` of its
    /// axis, the shape a 4-bit activation is read in. `w_buffer` names the weight, so two instances compute
    /// distinct values.
    fn packed_stream_reduce(name: &str, index: &dyn Fn(&str) -> String, w_buffer: &str) -> String {
        looped(
            &format!("for {name} in 0..256:"),
            &[
                format!("w_{name} = load {w_buffer}[{name}]"),
                format!("v_{name} = load bits[{}]", index(name)),
                format!("m_{name} = multiply(w_{name}, v_{name})"),
                format!("acc_{name} <- add(acc_{name}, m_{name})"),
            ],
        )
    }

    /// The byte holding logical element `k` of a stream packed two codes per byte in blocks of 16.
    fn two_codes_per_byte(k: &str) -> String {
        format!("{k} / 16 * 8 + {k} % 16 / 2")
    }

    #[test]
    fn unify_then_merge_collapses_two_readers_of_one_packed_stream() {
        // The two-channel contraction a fused gate/up pair over a 4-bit activation lowers to.
        let out = written_out(&body(&lines(&[
            packed_stream_reduce("i", &two_codes_per_byte, "Wg"),
            packed_stream_reduce("j", &two_codes_per_byte, "Wu"),
        ])))
        .unwrap();
        assert_eq!(out.len(), 1, "one nest of loops");
        let all = out.iter_stmts();
        let accums = all
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Accum(_)));
        assert_eq!(accums.count(), 2);
        let stream_reads = all
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Load(l) if &*l.input == "bits"))
            .count();
        assert_eq!(stream_reads, 1, "the shared stream read is one load");
    }

    #[test]
    fn merge_skips_when_between_stmt_def_used_by_second_loop() {
        // A pure statement between the two loops defines a name the second loop's body reads.
        let out = merged(
            "
      for k in 0..16:
        p = load A[k]
        acc0 <- add(acc0, p)
      bias = exp(acc0)
      for k in 0..16:
        q = load B[k]
        m = multiply(q, bias)
        acc1 <- add(acc1, m)
            ",
        );
        assert_eq!(loop_axes(&out).len(), 2);
    }

    #[test]
    fn merge_keeps_intermediate_pure_stmts_in_place() {
        // A pure statement between the loops that reads only the first accumulator stays valid after the merge.
        let out = merged(&lines(&[
            matmul_reduce("k", 16, "Wg", "acc0"),
            "silu_val = silu(acc0)".to_string(),
            matmul_reduce("k", 16, "Wu", "acc1"),
            "result = multiply(silu_val, acc1)".to_string(),
            "out[n] = result".to_string(),
        ]));
        assert_eq!(loop_axes(&out).len(), 1);
        assert_eq!(accum_names(&inner(&out.stmts()[0])), ["acc0", "acc1"]);
    }

    #[test]
    fn merge_recurses_into_nested_loops() {
        let out = merged(&looped(
            "for n in 0..4:",
            &[
                matmul_reduce("k", 16, "Wg", "acc0"),
                matmul_reduce("k", 16, "Wu", "acc1"),
                "o[n] = acc1".to_string(),
            ],
        ));
        assert_eq!(loop_axes(&out), ["n"]);
        assert_eq!(loop_axes(&inner(&out.stmts()[0])).len(), 1);
    }

    #[test]
    fn unify_then_merge_collapses_gated_mlp_pattern() {
        // `silu(x @ Wg) * (x @ Wu)` enters with distinct axis names indexing the same `x` slot. One loop carries
        // both reductions and the multiply after it still reads both accumulators.
        let out = merged(&lines(&[
            matmul_reduce("a2", 16, "Wg", "acc0"),
            "silu_val = silu(acc0)".to_string(),
            matmul_reduce("a3", 16, "Wu", "acc1"),
            "result = multiply(silu_val, acc1)".to_string(),
            "out[n] = result".to_string(),
        ]));
        assert_eq!(loop_axes(&out).len(), 1);
        let loop_body = inner(&out.stmts()[0]);
        assert_eq!(accum_names(&loop_body), ["acc0", "acc1"]);
        let x_loads = loop_body
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Load(l) if &*l.input == "x"))
            .count();
        assert_eq!(
            x_loads, 2,
            "placement shares the loads; the merge alone leaves both"
        );
    }

    #[test]
    fn normalize_closes_reductions_exposed_by_hoisting() {
        // A reduction hoisted beside an existing sibling merges in the same normalization.
        let normalized = written_out(&body(
            "
      for i in 0..2:
        for k0 in 0..4:
          x0 = load X[k0]
          a <- add(a, x0)
        A[i] = a
      for k1 in 0..4:
        x1 = load X[k1]
        b <- add(b, x1)
      B[] = b
            ",
        ))
        .unwrap();
        let reduce_loops: Vec<&Arc<Statement>> = normalized
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Loop(l) if l.is_reduce()))
            .collect();
        assert_eq!(reduce_loops.len(), 1, "{}", text(&normalized));
        assert_eq!(inner(reduce_loops[0]).loads().len(), 1);
        assert_eq!(
            written_out(&Body::new(normalized.stmts().to_vec())).unwrap(),
            normalized
        );
    }

    /// One inner fold of a blocked twisted carrier: re-derive the score over the block, weigh it against the block
    /// pivot, then accumulate this channel's own contribution. Every channel is an alpha-equal copy of one cone
    /// down to the spellings, and each recomputes the score, which is the recompute the merge exists to remove.
    fn blocked_channel(block: &str, tag: &str, tail: &[&str]) -> String {
        let mut parts = vec![
            looped(
                "for a3 in 0..32:",
                &[
                    "in1 = load x0[a3]".to_string(),
                    format!("in2 = load x1[a2_o * 64 + {block}, a3]"),
                    "v0 = multiply(in1, in2)".to_string(),
                    "acc0 <- add(acc0, v0)".to_string(),
                ],
            ),
            "v1 = multiply(acc0, scale)".to_string(),
            "acc1__o__gn = maximum(acc1__blk, v1)".to_string(),
            "acc1__o__dg_o = subtract(v1, acc1__o__gn)".to_string(),
            "acc1__o__beta = exp(acc1__o__dg_o)".to_string(),
        ];
        parts.extend(tail.iter().map(|line| line.to_string()));
        parts.push(format!("{tag}__blk <- add({tag}__blk, {tag}__blk__e)"));
        looped(&format!("for {block} in 0..64:"), &parts)
    }

    #[test]
    fn merge_collapses_the_channel_loops_of_a_blocked_twisted_carrier() {
        // The shape blocking attention's carrier produces: a block pivot, then one inner loop per channel, all
        // over the same block. The pivot stays apart, since the weight reads its finished accumulator, and the
        // channels collapse, which takes `Q·K` from three passes over the block to two. The enclosing scope
        // re-binds the very temps the channels use, so a merge gate that asks whether a name is read anywhere
        // around the pair, instead of what the loop itself still binds, refuses here.
        let pivot = looped(
            "for a2_p in 0..64:",
            &[
                looped(
                    "for a3 in 0..32:",
                    &[
                        "in1 = load x0[a3]",
                        "in2 = load x1[a2_o * 64 + a2_p, a3]",
                        "v0 = multiply(in1, in2)",
                        "acc0 <- add(acc0, v0)",
                    ],
                ),
                "acc1__blk__e = multiply(acc0, scale)".to_string(),
                "acc1__blk <- add(acc1__blk, acc1__blk__e)".to_string(),
            ],
        );
        let expectation = blocked_channel(
            "a2_c1",
            "acc5__sum",
            &[
                "in7 = load x2[a2_o * 64 + a2_p, a5]",
                "acc5__sum__blk__e = multiply(acc1__o__beta, in7)",
            ],
        );
        let denominator = blocked_channel("a2_c2", "acc3", &["acc3__blk__e = copy(acc1__o__beta)"]);
        let combine = [
            "acc1__o__gn = maximum(acc1, acc1__blk)",
            "acc1__o__dg_o = subtract(acc1__blk, acc1__o__gn)",
            "acc1__o__beta = exp(acc1__o__dg_o)",
            "acc5__sum <- add(acc5__sum, acc5__sum__blk)",
            "acc3 <- add(acc3, acc3__blk)",
            "acc1 <- add(acc1, acc1__o__gn)",
        ];
        let mut parts = vec![pivot, expectation, denominator];
        parts.extend(combine.iter().map(|line| line.to_string()));
        let out = merged(&lines(&parts));
        let loops: Vec<&Arc<Statement>> = out
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Loop(_)))
            .collect();
        assert_eq!(
            loops.len(),
            2,
            "the pivot stays apart; the two channels merge"
        );
        assert_eq!(accum_names(&inner(loops[0])), ["acc1__blk"]);
        assert_eq!(
            accum_names(&inner(loops[1])),
            ["acc5__sum__blk", "acc3__blk"]
        );
        let channel = inner(loops[1]);
        let score_loops: Vec<&Arc<Statement>> = channel
            .stmts()
            .iter()
            .filter(|stmt| matches!(&***stmt, Statement::Loop(_)))
            .collect();
        assert_eq!(score_loops.len(), 1);
        assert_eq!(
            inner(score_loops[0]).accums().len(),
            2,
            "both score states share one inner loop"
        );
    }

    /// A reduction beside a store that does not read it has a loop of its own, and no loop of reductions takes the store.
    #[test]
    fn a_store_shares_its_loop_with_what_it_reads_alone() {
        let one = "for i in 0..4:
  for k in 0..3:
    x = load X[i, k]
    y = load Y[i, k]
    s <- add(s, x) over k
    t <- add(t, y) over k
    O[i, k] = s
  P[i] = t";
        let two = "for i in 0..4:
  for k in 0..3:
    x = load X[i, k]
    s <- add(s, x) over k
    O[i, k] = s
  for l in 0..3:
    y = load Y[i, l]
    t <- add(t, y) over l
  P[i] = t";
        let of = |source: &str| text(&written_out(&body(source)).unwrap());
        assert_eq!(of(one), of(two));
        assert_eq!(of(one).matches("for ").count(), 3);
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

    /// A reduction that loads back what its loop stores stays with the store.
    #[test]
    fn a_reduction_of_what_its_loop_stores_stays() {
        let given = body(
            "for k in 0..3:
  x = load X[k]
  s <- add(s, x) over k
  O[k] = s
  y = load O[k]
  t <- add(t, y) over k
  z = load Z[k]
  u <- add(u, z) over k",
        );
        let parts = reductions_apart(&given.stmts()[0]).unwrap();
        let folds = |part: &Arc<Statement>| Body::new(vec![part.clone()]).accums().len();
        assert_eq!(parts.iter().map(folds).collect::<Vec<_>>(), [1, 2]);
    }
}
