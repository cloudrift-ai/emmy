//! Sibling reduce loops: the loops of one scope that walk one range are one loop wherever none waits on another. Which
//! loop of the source held a reduction says nothing: one that could stand ahead of the others of its loop does.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::nests::{affine, by_quotient, digits_meeting, spelled};
use super::{calls, distinct_names, until_final, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, free_names, ordered_sibling_defs};
use crate::elementwise::Operation;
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

/// How a loop walks its axis, and whether it starts what it folds: one loop cannot start one sum and go on with another.
type Walk = (
    Expression,
    Option<(Expression, Expression)>,
    Option<Expression>,
    bool,
);

/// Whether `l` folds a total over its rounds, its update in it or in a loop or a test inside.
pub(super) fn folds(l: &Loop) -> bool {
    !l.body.escaping_states().is_empty()
}

/// The walk of a loop of reductions alone, whose updates stand in it or in the loops it folds over with it. One that
/// stores while it folds is the nest of its store, and the nests say where it stands: a reduction it holds that the
/// store does not read leaves it first.
fn walk_of(stmt: &Statement) -> Option<Walk> {
    match stmt {
        Statement::Loop(l) if folds(l) && l.body.writes().is_empty() => Some((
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
    }) || may_meet(body)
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

fn merged_under(body: &Body, around: &mut Vec<Name>) -> Result<Body> {
    let merged = match may_meet(body) {
        false => walks_merged(body, around)?,
        true => named_by_place(&until_final(
            walks_merged(&totals_apart(body)?, around)?,
            "the meeting of sibling loops by digits",
            |merged| {
                let next = met_by_digits(merged)?;
                next.map(|next| walks_merged(&next, around)).transpose()
            },
        )?),
    };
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

/// `body` with the loops of each walk of its scope that stand at one place merged.
fn walks_merged(body: &Body, around: &[Name]) -> Result<Body> {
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
    Ok(merged)
}

// --- a loop cut to meet the loops beside it ---------------------------------------------------------------

/// The loop `stmt` is, with its extent, where it folds over its whole axis, a number of trips the body states.
fn whole_fold(stmt: &Statement) -> Option<(&Loop, i64)> {
    let Statement::Loop(l) = stmt else {
        return None;
    };
    let extent = l.axis.extent.expression.int_literal()?;
    (l.range.is_none() && l.step.is_none() && l.axis.window.is_none() && walk_of(stmt).is_some())
        .then_some((l, extent))
}

/// The nests of loops one total of `l` may be folded over, the outermost first: `l` alone, then each loop inside that
/// folds with the ones around it.
fn paths(l: &Loop) -> Vec<Vec<(Name, i64)>> {
    let Some(extent) = l.axis.extent.expression.int_literal() else {
        return Vec::new();
    };
    let mut out = vec![vec![(l.axis.name, extent)]];
    for stmt in l.body.stmts() {
        if let Some((inner, _)) = whole_fold(stmt).filter(|(inner, _)| !inner.seed) {
            out.extend(paths(inner).into_iter().map(|path| {
                let mut whole = vec![(l.axis.name, extent)];
                whole.extend(path);
                whole
            }));
        }
    }
    out
}

/// Whether two loops of `body` may meet by digits, or a total of it is folded over several loops.
fn may_meet(body: &Body) -> bool {
    let folds = |stmt: &Arc<Statement>| whole_fold(stmt).is_some_and(|(l, _)| paths(l).len() > 1);
    body.stmts().iter().any(folds) || divides_a_sibling(body)
}

/// Whether the extent of a fold of `body` divides that of another.
fn divides_a_sibling(body: &Body) -> bool {
    let folds = body.stmts().iter().filter_map(|stmt| whole_fold(stmt));
    let extents: BTreeSet<i64> = folds.map(|(_, extent)| extent).collect();
    let divides = |own: &i64| (extents.range(..own)).any(|other| *other >= 2 && own % other == 0);
    extents.iter().any(divides)
}

/// `body` with every total of its folds in a nest of its own ([`totals_of`]), over loops no two of which are read only
/// together ([`own_loops`]): what the loops are joined from, whichever totals were given one nest.
fn totals_apart(body: &Body) -> Result<Body> {
    let mut out = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        match whole_fold(stmt) {
            Some(_) => {
                for own in totals_of(stmt)? {
                    out.push(own_loops(own)?);
                }
            }
            None => out.push(stmt.clone()),
        }
    }
    Ok(distinct_names(&body.rebuilt(out)))
}

/// `body` with each loop a fold holds inside its outermost one named by its place there: a scope built again from the
/// same totals is the same body.
fn named_by_place(body: &Body) -> Body {
    let named = body.stmts().iter().map(|stmt| {
        // Two nests may be called alike, so each has names of its own.
        let Some((l, _)) = whole_fold(stmt) else {
            return stmt.clone();
        };
        let names = (paths(l).into_iter().skip(1).enumerate())
            .map(|(place, path)| {
                let (name, _) = path[path.len() - 1];
                (name, Name::new(&format!("{}__d{place}", l.axis.name)))
            })
            .collect();
        let nest = Body::new(vec![stmt.clone()]);
        let renamed = nest.map_each(&mut |stmt| Statement::rename(stmt, &names));
        renamed.stmts()[0].clone()
    });
    body.rebuilt(named.collect())
}

/// The totals the loop `stmt` folds, at any depth, in the order of their updates.
fn totals(stmt: &Arc<Statement>) -> Vec<Name> {
    let Statement::Loop(l) = &**stmt else {
        return Vec::new();
    };
    let states = l.body.escaping_states();
    let mut out = Vec::with_capacity(states.len());
    l.body.walk(&mut |here| {
        if let Statement::Accum(accum) = &**here.stmt()
            && states.contains(&accum.name)
            && !out.contains(&accum.name)
        {
            out.push(accum.name);
        }
    });
    out
}

/// The nest `stmt` as one nest per total, the totals that read one another while they run as one.
fn totals_of(stmt: &Arc<Statement>) -> Result<Vec<Arc<Statement>>> {
    let whole = Body::new(vec![stmt.clone()]);
    let mut groups: Vec<Vec<Name>> = Vec::new();
    for state in totals(stmt) {
        let read = totals(&whole.pruned(&[state])?.stmts()[0]);
        let (joined, apart): (Vec<_>, Vec<_>) = (groups.into_iter())
            .partition(|group: &Vec<Name>| group.iter().any(|name| read.contains(name)));
        groups = apart;
        let mut group: Vec<Name> = joined.into_iter().flatten().collect();
        group.extend(
            read.into_iter()
                .filter(|name| !group.contains(name))
                .collect::<Vec<_>>(),
        );
        groups.push(group);
    }
    if groups.len() < 2 {
        return Ok(vec![stmt.clone()]);
    }
    (groups.iter())
        .map(|group| Ok(whole.pruned(group)?.stmts()[0].clone()))
        .collect()
}

/// What a loop is cut into to meet a nest of loops: the digits in the order their loops stand, each a multiple and an
/// extent, and the loops it meets, the outermost first.
type Meeting = (Vec<(i64, i64)>, Vec<Name>);

/// The ways the loop at `index` of `body` may be cut to meet the loops of a sibling neither waits on, the best first:
/// the digits a buffer both read gives, then the ones that meet the most loops, then the largest.
///
/// A fold over several loops takes its trips in their order, so a loop shares a nest from its outermost loop inwards,
/// and the digit that meets none stands inside.
fn meetings(
    body: &Body,
    index: usize,
    before: &[HashSet<usize>],
    place: &[usize],
) -> Vec<(usize, Meeting)> {
    let stmts = body.stmts();
    let Some((l, extent)) = whole_fold(&stmts[index]) else {
        return Vec::new();
    };
    let others: Vec<(usize, Vec<Vec<(Name, i64)>>)> = (0..stmts.len())
        .filter(|other| *other != index)
        .filter_map(|other| {
            let (held, own) = whole_fold(&stmts[other])?;
            let near = own >= 2 && own < extent && extent % own == 0 && held.seed == l.seed;
            near.then(|| (other, paths(held)))
        })
        .collect();
    if others.is_empty() || by_quotient(&l.body, l.axis.name) {
        return Vec::new();
    }
    let apart = independent_of(before, index);
    let mine = indices(&stmts[index]);
    let mut found = Vec::new();
    for (other, paths) in others.into_iter().filter(|(other, _)| apart[*other]) {
        let theirs = indices(&stmts[other]);
        for path in paths {
            let extents: Vec<i64> = path.iter().map(|(_, extent)| *extent).collect();
            let Some(digits) = digits_meeting(extent, &extents) else {
                continue;
            };
            let met = digits.iter().filter(|(.., at)| at.is_some()).count();
            if met < path.len() {
                continue;
            }
            let names: Vec<Name> = path.iter().map(|(name, _)| *name).collect();
            // The digits stand in the order of the loops they meet, the one that meets none inside them.
            let mut order: Vec<(i64, i64)> = (digits.iter())
                .filter(|(.., at)| at.is_some())
                .map(|(multiple, extent, _)| (*multiple, *extent))
                .collect();
            let given = (met == digits.len())
                .then(|| read_beside(&mine, l.axis.name, &theirs, &path))
                .flatten();
            let along = given.is_some();
            if let Some(multiples) = given {
                for (digit, multiple) in order.iter_mut().zip(multiples) {
                    digit.0 = multiple;
                }
            }
            order.extend(
                (digits.iter())
                    .filter(|(.., at)| at.is_none())
                    .map(|(multiple, extent, _)| (*multiple, *extent)),
            );
            let size: i64 = extents.iter().product();
            found.push((
                (
                    !along,
                    usize::MAX - met,
                    -size,
                    extents,
                    place[other],
                    other,
                ),
                (order, names),
            ));
        }
    }
    found.sort_by(|(a, _), (b, _)| a.cmp(b));
    (found.into_iter())
        .map(|((.., other), meeting)| (other, meeting))
        .collect()
}

/// Per statement, whether neither it nor the one at `index` waits on the other, `before` saying what each waits on.
fn independent_of(before: &[HashSet<usize>], index: usize) -> Vec<bool> {
    let reached = |from: usize| {
        let (mut seen, mut next) = (HashSet::from([from]), vec![from]);
        while let Some(at) = next.pop() {
            next.extend(before[at].iter().filter(|source| seen.insert(**source)));
        }
        seen
    };
    let ahead = reached(index);
    (0..before.len())
        .map(|other| !ahead.contains(&other) && !reached(other).contains(&index))
        .collect()
}

/// What `stmt` loads, at any depth: each buffer and its index.
fn indices(stmt: &Arc<Statement>) -> Vec<(Name, Exprs)> {
    let mut out = Vec::new();
    Body::new(vec![stmt.clone()]).walk(&mut |here| {
        if let Statement::Load(load) = &**here.stmt() {
            out.push((load.input, load.index.clone()));
        }
    });
    out
}

/// The multiple of each loop of `path` in the digits a load of `theirs` spells at the place where one of `mine`, of
/// the same buffer, stands at the loop `var` alone.
fn read_beside(
    mine: &[(Name, Exprs)],
    var: Name,
    theirs: &[(Name, Exprs)],
    path: &[(Name, i64)],
) -> Option<Vec<i64>> {
    mine.iter().find_map(|(buffer, index)| {
        let position = (index.iter()).position(|entry| entry.as_var() == Some(&var))?;
        (theirs.iter().filter(|(other, _)| other == buffer))
            .find_map(|(_, index)| multiples_of(index.get(position)?, path))
    })
}

/// The multiple of each loop of `path` in `entry`, where it is a sum of them alone that spells the digits of one
/// coordinate.
fn multiples_of(entry: &Expression, path: &[(Name, i64)]) -> Option<Vec<i64>> {
    let sum = affine(entry).filter(|sum| sum.terms.len() == path.len())?;
    let multiples = (path.iter())
        .map(|(name, _)| sum.terms.get(name).copied())
        .collect::<Option<Vec<i64>>>()?;
    is_radix(&multiples, path).then_some(multiples)
}

/// Whether `multiples` are those of the digits of one coordinate, whichever loop of `path` is the higher.
fn is_radix(multiples: &[i64], path: &[(Name, i64)]) -> bool {
    let mut digits: Vec<(i64, i64)> = (multiples.iter().copied())
        .zip(path.iter().map(|(_, extent)| *extent))
        .collect();
    digits.sort_unstable();
    let mut below = 1;
    digits.iter().all(|(multiple, extent)| {
        let next = *multiple == below;
        below *= extent;
        next
    })
}

/// `body`, a scope whose loops of one walk are merged, with one loop cut into digits that meet the loops of a sibling;
/// `None` where none meets any.
///
/// A loop whose trips a sibling's nest takes too shares it: its loop is cut into the sibling's loops and what is left
/// ([`digits_meeting`]). The join of nests cuts the free loops around the stores by the same rule. The smallest loop
/// goes first, and of two of one extent the one at the earlier place of their walk: two at one place are one loop.
fn met_by_digits(body: &Body) -> Result<Option<Body>> {
    if !divides_a_sibling(body) {
        return Ok(None);
    }
    let stmts = body.stmts();
    let before = ordering_constraints(body, true);
    let mut order: Vec<(i64, bool, usize, usize)> = Vec::new();
    let mut place = vec![0; stmts.len()];
    for (index, stmt) in stmts.iter().enumerate() {
        if let (Some((l, extent)), Some(walk)) = (whole_fold(stmt), walk_of(stmt)) {
            place[index] = places(body, &walk, &before)?[index];
            order.push((extent, l.seed, place[index], index));
        }
    }
    order.sort_unstable();
    for (.., index) in order {
        for (other, meeting) in meetings(body, index, &before, &place) {
            if let Some(next) = met(body, index, other, &meeting)? {
                return Ok(Some(next));
            }
        }
    }
    Ok(None)
}

/// `body` with its loop at `index` cut as `meeting` says and in the loop of the sibling `other`; `None` where the two
/// stand at two places of their walk.
fn met(body: &Body, index: usize, other: usize, meeting: &Meeting) -> Result<Option<Body>> {
    let (Statement::Loop(l), Statement::Loop(held)) =
        (&*body.stmts()[index], &*body.stmts()[other])
    else {
        return Ok(None);
    };
    let digits = &meeting.0;
    let mut taken = calls::names(body);
    let names: Vec<Name> = (0..digits.len())
        .map(|place| match place {
            0 => l.axis.name,
            _ => fresh(&l.axis.name, &mut taken),
        })
        .collect();
    let sigma = HashMap::from([(l.axis.name, spelled(digits, &names))]);
    let mut inner = (l.body).map_each(&mut |stmt| Statement::substitute(stmt, &sigma));
    for (place, ((_, extent), name)) in digits.iter().zip(&names).enumerate().rev() {
        inner = Body::new(vec![Arc::new(Statement::Loop(Loop {
            axis: Axis::new(name, Dim::static_(*extent), None),
            body: inner,
            seed: l.seed && place == 0,
            ..l.clone()
        }))]);
    }
    let mut out = body.stmts().to_vec();
    out[index] = inner.stmts()[0].clone();
    let cut = body.rebuilt(out);
    let walk = walk_of(&Statement::Loop(held.clone())).expect("a sibling a loop meets folds");
    let merged = merged_at(&cut, &walk)?;
    Ok((merged.len() < cut.len()).then_some(merged))
}

/// `stmt`, a nest that folds one total, with its neighbouring loops that every read takes only together, as the digits
/// of one coordinate, as one loop over it; the most loops first.
fn own_loops(stmt: Arc<Statement>) -> Result<Arc<Statement>> {
    until_final(stmt, "the loops of a total", |stmt| {
        let Some((l, _)) = whole_fold(stmt).filter(|_| totals(stmt).len() == 1) else {
            return Ok(None);
        };
        let Some(path) = paths(l).into_iter().max_by_key(Vec::len) else {
            return Ok(None);
        };
        for count in (2..=path.len()).rev() {
            for run in path.windows(count) {
                if let Some(joined) = as_one_loop(stmt, run)? {
                    return Ok(Some(joined));
                }
            }
        }
        Ok(None)
    })
}

/// `stmt` with the loops `run`, each inside the one before, as one loop over the coordinate they spell; `None` where a
/// read tells them apart.
fn as_one_loop(stmt: &Arc<Statement>, run: &[(Name, i64)]) -> Result<Option<Arc<Statement>>> {
    let Statement::Loop(l) = &**stmt else {
        return Ok(None);
    };
    if l.axis.name != run[0].0 {
        let mut found = false;
        let mut out = Vec::with_capacity(l.body.len());
        for inner in l.body.stmts() {
            let joined = as_one_loop(inner, run)?;
            found |= joined.is_some();
            out.push(joined.unwrap_or_else(|| inner.clone()));
        }
        return Ok(found.then(|| with_bodies(stmt, vec![l.body.rebuilt(out)])));
    }
    let mut held = l.body.clone();
    for (name, _) in &run[1..] {
        let inner = (held.stmts().iter())
            .position(|stmt| matches!(&**stmt, Statement::Loop(inner) if inner.axis.name == *name));
        let folds = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Accum(_));
        let Some(at) = inner.filter(|_| !held.stmts().iter().any(folds)) else {
            return Ok(None);
        };
        let mut stmts = held.stmts().to_vec();
        let nested = stmts.remove(at).nested()[0].clone();
        stmts.splice(at..at, nested.stmts().iter().cloned());
        held = held.rebuilt(stmts);
    }
    // The one loop keeps the name of the outermost, so a nest read again is named as it was.
    let at = l.axis.name;
    let (mut spelling, mut together) = (None, true);
    let joined = held.map_stmts(&mut |stmt| {
        Some(Statement::map_expressions(stmt, &mut |e| {
            read_together(e, run, &at, &mut spelling).unwrap_or_else(|| {
                together = false;
                e.clone()
            })
        }))
    });
    if !together || spelling.is_none() {
        return Ok(None);
    }
    let sigma: HashMap<Name, Expression> = (run.iter())
        .map(|(name, _)| (*name, Expression::var(&at)))
        .collect();
    let extent = run.iter().map(|(_, extent)| *extent).product();
    Ok(Some(Arc::new(Statement::Loop(Loop {
        axis: Axis::new(&at, Dim::static_(extent), None),
        body: joined.map_each(&mut |stmt| Statement::substitute(stmt, &sigma)),
        ..l.clone()
    }))))
}

/// `e` with each sum of multiples of the loops of `path` that spells the one coordinate of `spelling` read as the loop
/// `at`; `None` where it reads one of them otherwise. The first such sum says the spelling.
fn read_together(
    e: &Expression,
    path: &[(Name, i64)],
    at: &Name,
    spelling: &mut Option<Vec<i64>>,
) -> Option<Expression> {
    let read = e.free_vars();
    if !path.iter().any(|(name, _)| read.contains(name)) {
        return Some(e.clone());
    }
    let Some(mut sum) = affine(e) else {
        let mut whole = true;
        let out = e.map_children(&mut |child| {
            read_together(child, path, at, spelling).unwrap_or_else(|| {
                whole = false;
                child.clone()
            })
        });
        return whole.then_some(out);
    };
    let multiples = (path.iter())
        .map(|(name, _)| sum.terms.remove(name))
        .collect::<Option<Vec<i64>>>()?;
    let scale = multiples.iter().copied().min_by_key(|by| by.abs())?;
    let own: Vec<i64> = multiples.iter().map(|by| by / scale).collect();
    let exact = multiples.iter().all(|by| by % scale == 0) && is_radix(&own, path);
    if !exact || spelling.as_ref().is_some_and(|held| *held != own) {
        return None;
    }
    spelling.get_or_insert(own);
    sum.terms.insert(*at, scale);
    let terms: Vec<(i64, i64)> = sum.terms.values().map(|by| (*by, 0)).collect();
    let names: Vec<Name> = sum.terms.keys().copied().collect();
    let whole = spelled(&terms, &names);
    Some(match sum.constant {
        0 => whole,
        past => Expression::binary(Operation::Add, whole, Expression::int(past)),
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
        Statement::Loop(l) if folds(l) => reductions(&l.body)?,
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
/// what the body stores as one with the reductions it reads and the ones that store or load it back, the last; none
/// where they are one.
fn reductions(body: &Body) -> Result<Vec<Body>> {
    let states = body.escaping_states();
    // What a statement folds counts at any depth: a loop or a test that updates a total inside it folds it too, and
    // stays whole.
    let folds = |stmt: &Arc<Statement>| {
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
                .flat_map(folds)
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

    #[test]
    fn loops_that_walk_differently_stay_apart() {
        // Neither extent divides the other: no digits of one are the other.
        let out = merged(&lines(&[
            matmul_reduce("a2", 16, "Wg", "acc0"),
            matmul_reduce("a3", 24, "Wu", "acc1"),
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
        assert_eq!(loop_axes(&out).len(), 1);
        let loop_body = inner(&out.stmts()[0]);
        assert_eq!(accum_names(&loop_body).len(), 2);
        let stream_reads = loop_body
            .stmts()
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
