//! The select step: a select says each thing it tests once, in one statement.
//!
//! - A select that picks another select nothing else reads is one select: the inner branches each under the outer
//!   branch's test.
//! - A branch that reads, where it holds, the very cell the branch after it reads is that branch: where the test
//!   says the row is `s + 2`, a read of row `s + 2` is a read of row `i`.
//! - Two branches side by side that bind one value, the second under no test, are one.
//! - A branch no point reaches is gone, and the last branch left is under no test where no point is left past it.
//! - Branches that are one body at a stride of the coordinate their tests bound are one branch: that body at the
//!   coordinate ([`merge_select_branches`]). An edge branch is among them where it is that body at its place, with a
//!   state read before its first step written as its seed.
//!
//! A scatter of a row into a matrix is lowered as a test on the row inside a test on the columns, each with its own
//! copy of what stays. After this step it is one select: the new cells under both tests, else the cell as it was.
//! A Python loop over chunks leaves the tracer unrolled: one copy of the chunk's work per chunk, each a branch of a
//! select that tests the chunk. After this step the work is written once, however many chunks there are.
//! What a test says is read off its integer polyhedron, however the test is spelled; the canonical spelling of the
//! joined test is the canonical order's (`canonical::condition_canonical`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::canonical::{compared_integers, with_stand_ins};
use super::definitions::fresh;
use super::{
    canonicalize_expressions, coordinates, drop_unread_values, expand_calls, inner_ctx,
    read_counts, simplify_body, with_bodies,
};
use crate::body::{Body, free_names};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::identity::canonicalize_identity;
use crate::numbering::{By, Proved, prove};
use crate::statement::*;
use crate::{Error, Name, Result};

// --- a choice of two plain values -----------------------------------------------------------------------------

/// `body` with every select of two branches, the second taken when the first is not, written as `where` where what
/// only one branch reads holds no load, no recurrence read and no call: one spelling for a choice between two plain
/// values, which computes both and keeps one. A value only one branch reads is computed only where that branch's
/// test holds, so a select that guards a load that way stays a select: a load outside its test may fall outside
/// its buffer. A value both branches read, or something else reads too, is computed everywhere already. A test that
/// reads a coordinate stays a select's: a value reads values, not coordinates.
pub fn plain_selects_as_wheres(body: &Body) -> Body {
    plain_selects_in(body, &HashSet::new())
}

/// [`plain_selects_as_wheres`] in a scope whose enclosing scopes define the values `outer`.
fn plain_selects_in(body: &Body, outer: &HashSet<Name>) -> Body {
    let stmts = body.stmts();
    let defined: HashMap<Name, usize> = stmts
        .iter()
        .enumerate()
        .flat_map(|(at, stmt)| stmt.defines().into_iter().map(move |name| (name, at)))
        .collect();
    // Who reads each name of this scope: a statement by its place, a select's branch by its place and branch.
    let mut readers: HashMap<Name, HashSet<(usize, Option<usize>)>> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        match &**stmt {
            Statement::Select(select) => {
                for (branch, held) in select.branches.iter().enumerate() {
                    readers
                        .entry(held.value)
                        .or_default()
                        .insert((at, Some(branch)));
                    for name in held.select.free_vars() {
                        readers.entry(name).or_default().insert((at, None));
                    }
                }
            }
            _ => {
                for name in free_names(stmt) {
                    readers.entry(name).or_default().insert((at, None));
                }
            }
        }
    }
    // What branch `branch` of the select at `at` alone reads, by place: each value all of whose readers are in it.
    let alone = |at: usize, branch: usize, value: Name| -> Vec<usize> {
        let mut held: HashSet<(usize, Option<usize>)> = HashSet::from([(at, Some(branch))]);
        let mut places: Vec<usize> = Vec::new();
        let mut frontier = vec![value];
        while let Some(name) = frontier.pop() {
            let Some(place) = defined.get(&name).copied() else {
                continue;
            };
            if places.contains(&place) || !readers.get(&name).is_some_and(|by| by.is_subset(&held))
            {
                continue;
            }
            places.push(place);
            held.insert((place, None));
            frontier.extend(free_names(&stmts[place]));
        }
        places
    };
    let plain = |place: usize| matches!(&*stmts[place], Statement::Assign(_) | Statement::Let(_));
    let values: HashSet<Name> = outer
        .iter()
        .copied()
        .chain(defined.keys().copied())
        .collect();
    let out: Vec<Arc<Statement>> = stmts
        .iter()
        .enumerate()
        .map(|(at, stmt)| {
            let nested = stmt.nested();
            if !nested.is_empty() {
                return with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|inner| plain_selects_in(inner, &values))
                        .collect(),
                );
            }
            match &**stmt {
                Statement::Select(select)
                    if select.branches.len() == 2
                        && is_true(&select.branches[1].select)
                        && select.branches[0]
                            .select
                            .free_vars()
                            .iter()
                            .all(|name| values.contains(name))
                        && (0..2).all(|branch| {
                            alone(at, branch, select.branches[branch].value)
                                .into_iter()
                                .all(plain)
                        }) =>
                {
                    let [chosen, otherwise] = [&select.branches[0], &select.branches[1]];
                    Arc::new(Statement::Assign(Assign {
                        name: select.name,
                        value: Expression::apply(
                            Operation::Where,
                            vec![
                                chosen.select.clone(),
                                Expression::var(chosen.value.as_ref()),
                                Expression::var(otherwise.value.as_ref()),
                            ],
                        ),
                        dtype: None,
                    }))
                }
                _ => stmt.clone(),
            }
        })
        .collect();
    if out
        .iter()
        .zip(stmts)
        .all(|(new, old)| Arc::ptr_eq(new, old))
    {
        body.clone()
    } else {
        Body::new(out)
    }
}

// --- one select ---------------------------------------------------------------------------------------------

fn is_true(expression: &Expression) -> bool {
    expression.is_truthy()
}

/// `body` with every select of a select written as one select, and every branch that binds what the next one binds
/// folded into it.
pub fn flatten_selects(body: &Body) -> Result<Body> {
    let reads = read_counts(body, &HashSet::new());
    scope(body, &reads, &SimplifyCtx::empty())
}

fn scope(body: &Body, reads: &HashMap<Name, usize>, ctx: &SimplifyCtx) -> Result<Body> {
    let mut selects: HashMap<Name, Select> = HashMap::new();
    let mut loads: HashMap<Name, Cell> = HashMap::new();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| scope(child, reads, &inner))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        match &*stmt {
            Statement::Load(load) if load.names.len() == 1 => {
                loads.insert(load.names[0], Cell::Load(load.clone()));
            }
            Statement::Recur(recur) => {
                loads.insert(recur.name, Cell::Recur(recur.args.to_vec()));
            }
            Statement::Select(select) => {
                let one = one_select(select, &selects, &loads, reads, ctx)?;
                if one != *select {
                    stmt = Arc::new(Statement::Select(one.clone()));
                }
                selects.insert(one.name, one);
            }
            _ => {}
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

fn one_select(
    select: &Select,
    selects: &HashMap<Name, Select>,
    loads: &HashMap<Name, Cell>,
    reads: &HashMap<Name, usize>,
    ctx: &SimplifyCtx,
) -> Result<Select> {
    // A branch that picks a select nothing else reads holds that select's branches, each under the branch's test.
    let mut branches: Vec<SelectBranch> = Vec::new();
    for branch in select.branches.iter() {
        let inner = selects.get(&branch.value).filter(|inner| {
            reads.get(&branch.value) == Some(&1)
                && inner
                    .branches
                    .last()
                    .is_some_and(|last| is_true(&last.select))
        });
        let Some(inner) = inner else {
            branches.push(branch.clone());
            continue;
        };
        for held in inner.branches.iter() {
            let select = if is_true(&held.select) {
                branch.select.clone()
            } else if is_true(&branch.select) {
                held.select.clone()
            } else {
                Expression::binary(
                    Operation::LogicalAnd,
                    branch.select.clone(),
                    held.select.clone(),
                )
            };
            branches.push(SelectBranch {
                value: held.value,
                select,
            });
        }
    }
    // A branch that reads, where it holds, the cell the branch after it reads binds that branch's value.
    for position in (0..branches.len().saturating_sub(1)).rev() {
        let (here, next) = (&branches[position], &branches[position + 1]);
        if here.value != next.value && same_cell(here, next, loads, ctx)? {
            branches[position].value = next.value;
        }
    }
    // Two branches side by side that bind one value, the second under no test, are the second.
    let mut position = 0;
    while position + 1 < branches.len() {
        if branches[position].value == branches[position + 1].value
            && is_true(&branches[position + 1].select)
        {
            branches.remove(position);
            position = position.saturating_sub(1);
        } else {
            position += 1;
        }
    }
    Ok(Select {
        name: select.name,
        branches: reached(&branches, ctx).into(),
    })
}

// --- what a branch takes ------------------------------------------------------------------------------------

/// The values of one coordinate from `lo` to `hi`, both included.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Span {
    coordinate: Name,
    lo: i128,
    hi: i128,
}

impl Span {
    fn width(&self) -> i128 {
        self.hi - self.lo + 1
    }
}

/// The values `test` holds for, where it bounds one coordinate and says nothing else: the coordinate's range cut to
/// the bounds, `lo` past `hi` where no value is left.
fn bounded(test: &Expression, ctx: &SimplifyCtx) -> Option<Span> {
    let (held, rest) = IntegerPolyhedron::of(test, &coordinates(ctx));
    if !rest.is_empty() || held.is_empty() {
        return None;
    }
    // Every constraint bounds one coordinate, the same one, at a coefficient of one: the range is all it says.
    let mut bound = held.constraints().iter().map(|constraint| {
        let mut terms = constraint.sum.terms.iter();
        match (terms.next(), terms.next()) {
            (Some((name, coefficient)), None) if coefficient.abs() == 1 => Some(*name),
            _ => None,
        }
    });
    let coordinate = bound.next()??;
    if !bound.all(|name| name == Some(coordinate)) {
        return None;
    }
    let range = ctx.ranges.get(&coordinate)?;
    let (low, high) = held.range_of(coordinate, &|_| false);
    Some(Span {
        coordinate,
        lo: low.map_or(range.lo, |low| range.lo.max(low.constant.into())),
        hi: high.map_or(range.hi, |high| range.hi.min(i128::from(high.constant) - 1)),
    })
}

/// What a branch takes of the points the branches before it left: whether any point reaches it, and the values of
/// one coordinate it takes, where its test bounds that coordinate alone and those values are one range.
#[derive(Clone, Copy)]
struct Reach {
    reached: bool,
    span: Option<Span>,
}

/// The part of `ranges` from `lo` to `hi`.
fn within(ranges: &[(i128, i128)], lo: i128, hi: i128) -> Vec<(i128, i128)> {
    ranges
        .iter()
        .map(|&(from, to)| (from.max(lo), to.min(hi)))
        .filter(|(from, to)| from <= to)
        .collect()
}

/// What each branch takes, and whether no point is left past the last one.
///
/// A select is read in order: a branch takes the points its test holds for that no branch before it took. The
/// values each coordinate still holds are tracked exactly through the tests that bound that coordinate alone, and
/// any other test takes none away, so a point that is left always holds a value that is left. Within a run of
/// branches side by side that bound one coordinate, a branch takes exactly the points of its span among those that
/// reach the run, and no two spans share a value.
fn reach(branches: &[SelectBranch], ctx: &SimplifyCtx) -> (Vec<Reach>, bool) {
    let mut left: HashMap<Name, Vec<(i128, i128)>> = HashMap::new();
    let mut none_left = false;
    // The coordinate the branch before bounds: a branch under no test takes what is left of it.
    let mut before: Option<Name> = None;
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        // The values of `before` the branch takes, or `None` where its test says something else.
        let taken = if none_left {
            Some(Vec::new())
        } else if is_true(&branch.select) {
            none_left = true;
            before.map(|coordinate| left[&coordinate].clone())
        } else if let Some(test) = bounded(&branch.select, ctx) {
            let held = left.entry(test.coordinate).or_insert_with(|| {
                let range = &ctx.ranges[&test.coordinate];
                vec![(range.lo, range.hi)]
            });
            let taken = within(held, test.lo, test.hi);
            if !taken.is_empty() {
                let (below, above) = (test.lo - 1, test.hi + 1);
                *held = [
                    within(held, i128::MIN, below),
                    within(held, above, i128::MAX),
                ]
                .concat();
            }
            none_left = held.is_empty();
            before = Some(test.coordinate);
            Some(taken)
        } else {
            before = None;
            None
        };
        let span = match (taken.as_deref(), before) {
            (Some(&[(lo, hi)]), Some(coordinate)) => Some(Span { coordinate, lo, hi }),
            _ => None,
        };
        out.push(Reach {
            reached: !taken.is_some_and(|taken| taken.is_empty()),
            span,
        });
    }
    (out, none_left)
}

/// [`reach`] with each integer of coordinates the tests compare that is no sum of them, a chunk's number as a
/// quotient, read as a coordinate over the values it takes: a select is read as it is where a subroutine's
/// parameter stands for that integer. With it, the integer each such coordinate stands for.
fn reach_through(
    branches: &[SelectBranch],
    ctx: &SimplifyCtx,
) -> (Vec<Reach>, bool, HashMap<Name, Expression>) {
    let coordinate = |name: Name| ctx.ranges.contains_key(&name).then_some(0);
    let mut compared = Vec::new();
    for branch in branches {
        compared_integers(&branch.select, &coordinate, &mut compared);
    }
    let mut taken: HashSet<Name> = ctx.ranges.keys().copied().collect();
    taken.extend(branches.iter().flat_map(|branch| branch.select.free_vars()));
    let mut told = ctx.clone();
    let mut stands = Vec::with_capacity(compared.len());
    for (integer, depth) in compared {
        if let Some(range) = integer.range(ctx) {
            let stand = fresh(&Name::new("t"), &mut taken);
            told.ranges.insert(stand, range);
            stands.push((stand, integer, depth));
        }
    }
    let tested: Vec<SelectBranch> = branches
        .iter()
        .map(|branch| SelectBranch {
            value: branch.value,
            select: with_stand_ins(&branch.select, &stands),
        })
        .collect();
    let (reach, none_left) = reach(&tested, &told);
    let stood = stands
        .into_iter()
        .map(|(stand, integer, _)| (stand, integer))
        .collect();
    (reach, none_left, stood)
}

/// `span` as a range of a coordinate of `ctx`: itself where it is one, and where its coordinate stands for the
/// quotient of a coordinate that starts at zero by a number (`stood`), the values of that coordinate whose quotient
/// lies in it. `None` for any other integer: its values are no one range of a coordinate.
fn of_coordinate(span: Span, stood: &HashMap<Name, Expression>, ctx: &SimplifyCtx) -> Option<Span> {
    let Some(integer) = stood.get(&span.coordinate) else {
        return Some(span);
    };
    let (Operation::Divide, [whole, by]) = integer.operation()? else {
        return None;
    };
    let (coordinate, by) = (*whole.as_var()?, i128::from(by.int_literal()?));
    let range = ctx.ranges.get(&coordinate).filter(|range| range.lo == 0)?;
    (by > 0 && span.lo >= 0).then(|| Span {
        coordinate,
        lo: span.lo * by,
        hi: (span.hi * by + by - 1).min(range.hi),
    })
}

/// `branches` without those no point reaches, the last of the rest under no test where no point is left past it,
/// each integer of coordinates the tests compare read as a coordinate ([`reach_through`]).
fn reached(branches: &[SelectBranch], ctx: &SimplifyCtx) -> Vec<SelectBranch> {
    let (reach, none_left, _) = reach_through(branches, ctx);
    let mut kept: Vec<SelectBranch> = branches
        .iter()
        .zip(&reach)
        .filter(|(_, reach)| reach.reached)
        .map(|(branch, _)| branch.clone())
        .collect();
    match kept.last_mut() {
        Some(last) if none_left => {
            last.select = Expression::literal(Num::Bool(true), LitType::Bool)
        }
        Some(_) => {}
        // A select no point reaches binds nothing anywhere: it stays as written.
        None => return branches.to_vec(),
    }
    kept
}

/// A read of one cell: a load of a buffer, or a recurrence's read of itself at its arguments.
enum Cell {
    Load(Load),
    Recur(Vec<Expression>),
}

/// Whether `here` and `next` read one cell of one buffer, or of the recurrence, wherever `here`'s test holds: their
/// indices are the same once every coordinate the test's polyhedron pins is spelled as what it equals. The
/// coordinates are the axes in scope, which `ctx` holds the ranges of.
fn same_cell(
    here: &SelectBranch,
    next: &SelectBranch,
    loads: &HashMap<Name, Cell>,
    ctx: &SimplifyCtx,
) -> Result<bool> {
    let (a, b) = match (loads.get(&here.value), loads.get(&next.value)) {
        (Some(Cell::Load(a)), Some(Cell::Load(b)))
            if a.input == b.input && a.dtype == b.dtype && a.carried == b.carried =>
        {
            (&a.index[..], &b.index[..])
        }
        (Some(Cell::Recur(a)), Some(Cell::Recur(b))) => (&a[..], &b[..]),
        _ => return Ok(false),
    };
    if a.len() != b.len() {
        return Ok(false);
    }
    let (held, _) = IntegerPolyhedron::of(&here.select, &coordinates(ctx));
    let pinned: HashMap<Name, Expression> = held
        .pinned()
        .into_iter()
        .map(|(name, value)| (name, value.expression()))
        .collect();
    if pinned.is_empty() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if x.substitute(&pinned).simplify(ctx)? != y.substitute(&pinned).simplify(ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

// --- branches at a stride ------------------------------------------------------------------------------------

/// The buffer a branch's value is stored to while it is proved: no body holds it.
const BRANCH: &str = "_branch";

/// A select under loops alone, where it stands: the place of each loop around it in the body that holds it and
/// then its own, the axes of those loops from the outermost, and their ranges.
struct Site {
    path: Vec<usize>,
    axes: Vec<Name>,
    ctx: SimplifyCtx,
    select: Select,
}

/// Every select of `body` under loops alone, in the order the body holds them.
fn sites(body: &Body) -> Vec<Site> {
    fn walk(
        body: &Body,
        path: &mut Vec<usize>,
        axes: &mut Vec<Name>,
        ctx: &SimplifyCtx,
        out: &mut Vec<Site>,
    ) {
        for (position, stmt) in body.stmts().iter().enumerate() {
            path.push(position);
            match &**stmt {
                Statement::Select(select) => out.push(Site {
                    path: path.clone(),
                    axes: axes.clone(),
                    ctx: ctx.clone(),
                    select: select.clone(),
                }),
                Statement::Loop(l) => {
                    axes.push(l.axis.name);
                    walk(&l.body, path, axes, &inner_ctx(ctx, stmt), out);
                    axes.pop();
                }
                _ => {}
            }
            path.pop();
        }
    }
    let mut out = Vec::new();
    walk(
        body,
        &mut Vec::new(),
        &mut Vec::new(),
        &SimplifyCtx::empty(),
        &mut out,
    );
    out
}

/// `body` with the branches of a select that are one body at a stride written once, as that body at the
/// coordinate. The branches stand side by side and take successive ranges of one width of one coordinate, each
/// from a multiple of the width: successive values (`1 == c`, `2 == c`), or the chunks of a concatenation
/// (`t < 8`, `t < 16`), where the body is at the quotient. The step proof decides which of them are one body with
/// every integer moving by one amount from each to the next, and a branch that is another body stays a branch.
pub fn merge_select_branches(body: &Body) -> Result<Body> {
    // A body that stores nothing is a fragment whose values are all its reader's: none of them can go.
    if body.writes().is_empty() {
        return Ok(body.clone());
    }
    let mut current = drop_unread_values(body);
    let mut found = sites(&current);
    // How often each name is read, counted where a select first holds a run and again after a merge.
    let mut reads: Option<HashMap<Name, usize>> = None;
    // The selects still to read are the last `left` of those found. A merge writes its copy ahead of its select
    // and leaves unread only what the select read, so the selects past it stand as they did. The select itself is
    // read again: it may hold another run of copies.
    let mut left = found.len();
    while left > 0 {
        match merged_at(&current, &found[found.len() - left], &mut reads)? {
            Some(merged) => {
                current = drop_unread_values(&merged);
                found = sites(&current);
                reads = None;
            }
            None => left -= 1,
        }
    }
    Ok(current)
}

/// The runs of branches that may be copies of one body, each in the order of its ranges: branches side by side
/// that take successive ranges of one width of one coordinate. Each range starts at a multiple of the width, so a
/// coordinate's place in its range is its remainder by the width, which is never the remainder of a negative value:
/// generated code truncates one where the normal form floors it.
fn runs(reach: &[Reach]) -> Vec<Vec<(usize, Span)>> {
    let fit: Vec<(usize, Span)> = reach
        .iter()
        .enumerate()
        .filter_map(|(position, reach)| {
            let span = reach.span.filter(|span| span.lo % span.width() == 0)?;
            Some((position, span))
        })
        .collect();
    let beside = |(at, a): &(usize, Span), (next, b): &(usize, Span)| {
        at + 1 == *next && a.coordinate == b.coordinate && a.width() == b.width()
    };
    let mut runs = Vec::new();
    for group in fit.chunk_by(beside) {
        let mut group = group.to_vec();
        group.sort_by_key(|(_, span)| span.lo);
        runs.extend(
            group
                .chunk_by(|(_, a), (_, b)| a.hi + 1 == b.lo)
                .filter(|run| run.len() > 1)
                .map(<[_]>::to_vec),
        );
    }
    runs
}

/// `root` with one run of copies among the branches of `site`'s select merged, or `None` where it holds none.
/// `reads` holds how often each name of `root` is read, once it was counted.
fn merged_at(
    root: &Body,
    site: &Site,
    reads: &mut Option<HashMap<Name, usize>>,
) -> Result<Option<Body>> {
    // A chunk's number is read where it is a coordinate and where it is a coordinate's quotient: the copies are
    // then ranges of that coordinate, as wide as the divisor.
    let (mut reach, _, stood) = reach_through(&site.select.branches, &site.ctx);
    for reach in &mut reach {
        reach.span = reach
            .span
            .and_then(|span| of_coordinate(span, &stood, &site.ctx));
    }
    for run in runs(&reach) {
        let (coordinate, width) = (run[0].1.coordinate, run[0].1.width() as i64);
        let slices = run
            .iter()
            .map(|(position, span)| slice(root, site, site.select.branches[*position].value, span))
            .collect::<Result<Vec<Body>>>()?;
        // The copies from the first one that are one body at a stride, else those from the next one.
        for start in 0..run.len() - 1 {
            let Ok(proved) = prove(&slices[start..]) else {
                continue;
            };
            // A copy beside them that the proof does not pair with them is that body at its place all the same
            // where the two are one kernel there ([`placed`]): the first chunk of a walk.
            let at = |place: usize| place as i64 - start as i64;
            let (mut first, mut last) = (start, start + proved.steps);
            while first > 0 && placed(&proved, at(first - 1), &slices[first - 1])? {
                first -= 1;
            }
            while last < run.len() && placed(&proved, at(last), &slices[last])? {
                last += 1;
            }
            let copies = &run[first..last];
            // The merge takes out of the body the copies the select alone reads. A copy another statement reads
            // stays, so merging fewer than two of the others would add the one body and take none away.
            let reads = reads.get_or_insert_with(|| read_counts(root, &HashSet::new()));
            let alone = |(position, _): &&(usize, Span)| {
                reads.get(&site.select.branches[*position].value) == Some(&1)
            };
            if copies.iter().filter(alone).count() < 2 {
                continue;
            }
            // The test of every value the copies took.
            let (lo, hi) = (copies[0].1.lo as i64, copies[copies.len() - 1].1.hi as i64);
            let at = |low: Expression, high: Expression| {
                Expression::binary(Operation::LessEqual, low, high)
            };
            let test = Expression::binary(
                Operation::LogicalAnd,
                at(Expression::int(lo), Expression::var(&coordinate)),
                at(Expression::var(&coordinate), Expression::int(hi)),
            )
            .simplify(&site.ctx)?;
            // The step a point stands at: the range its coordinate lies in, counted from the first copy's. A point
            // the copies leave to another branch stands at the first step: the one body is computed there too,
            // and reads inside its buffers where the first copy did.
            let chunk = Expression::binary(
                Operation::Divide,
                Expression::var(&coordinate),
                Expression::int(width),
            );
            let origin = run[start].1.lo as i64 / width;
            let mut step = Expression::binary(Operation::Subtract, chunk, Expression::int(origin));
            if !is_true(&test) {
                step = Expression::new(Expr::Ternary(test.clone(), step, Expression::int(0)));
            }
            let Ok(moved) = proved.at(&By::Walk(step), last - start) else {
                continue;
            };
            return Ok(Some(grafted(root, site, &moved, copies, test)?));
        }
    }
    Ok(None)
}

/// Whether `copy`, a branch's body, is the proved body at the step `step`: the two are one kernel there, with a
/// recurrence read before its first step written as its seed.
///
/// The first chunk of a walk reads what its state starts from. A trace writes a zero start as a number, and what
/// reads it folds away, so the first chunk's body is shorter than the others' and no stride pairs it with them. The
/// others' body, put at the first chunk's place, reads the state before its first step, which is the seed: with the
/// seed written in, the normal form folds it the same way. An edge the source writes another way is another kernel,
/// and stays a branch.
pub(super) fn placed(proved: &Proved, step: i64, copy: &Body) -> Result<bool> {
    let Ok(there) = proved.at(&By::Step(step), 1) else {
        return Ok(false);
    };
    // One kernel over the same buffers, each in the same place: an identity tells a buffer by its use alone.
    let kernel = |body: &Body| -> Result<(String, Vec<Name>)> {
        let identity = canonicalize_identity(&expand_calls(&seeded(body)?)?, false, None)?;
        Ok((identity.key, identity.arguments))
    };
    // A body the step leaves no kernel (an extent below one) is no copy of anything.
    let Ok(there) = kernel(&there) else {
        return Ok(false);
    };
    Ok(there == kernel(copy)?)
}

/// `body` with every call of a recurrence at a step before its first a call of its seed, at the call's cell.
fn seeded(body: &Body) -> Result<Body> {
    body.try_map_stmts(&mut |stmt| {
        if let Statement::Call(call) = &**stmt
            && let Some(seed) = &call.target.seed
            && let Some(step) = call.args.first()
            && step
                .simplify(&SimplifyCtx::empty())?
                .int_literal()
                .is_some_and(|step| step < 0)
        {
            return Ok(Some(Arc::new(Statement::Call(Call {
                name: call.name,
                target: SubroutineRef(seed.clone()),
                args: call.args[1..].to_vec().into(),
                recur: None,
            }))));
        }
        Ok(Some(stmt.clone()))
    })
}

/// What `site`'s select reads through the branch that binds `value`, as a body of its own: the loops around the
/// select, each holding what the value is computed from and nothing else, around a store of the value where the
/// select stands. The coordinate is at the values of `span` (its place in a range of that width, past the start of
/// the span), and the body is simplified.
fn slice(root: &Body, site: &Site, value: Name, span: &Span) -> Result<Body> {
    let place = Expression::binary(
        Operation::Remainder,
        Expression::var(&span.coordinate),
        Expression::int(span.width() as i64),
    );
    let pinned = Expression::binary(Operation::Add, place, Expression::int(span.lo as i64));
    let sigma = HashMap::from([(span.coordinate, pinned)]);
    let store = Arc::new(Statement::Write(Write {
        output: Name::from(BRANCH),
        index: site.axes.iter().map(|axis| Expression::var(axis)).collect(),
        values: Arc::from([value]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    }));
    /// The scope `body` on the way to the select: what the statement that leads on reads, then that statement.
    fn along(
        body: &Body,
        path: &[usize],
        store: &Arc<Statement>,
        sigma: &HashMap<Name, Expression>,
    ) -> Result<Body> {
        let lead = match &*body.stmts()[path[0]] {
            Statement::Loop(l) if path.len() > 1 => {
                let mut inner = along(&l.body, &path[1..], store, sigma)?;
                if sigma.contains_key(&l.axis.name) {
                    inner = inner.map_each(&mut |stmt| Statement::substitute(stmt, sigma));
                }
                with_bodies(&body.stmts()[path[0]], vec![inner])
            }
            _ => store.clone(),
        };
        let mut stmts = body
            .slice(0, path[0])
            .cone(&free_names(&lead))?
            .stmts()
            .to_vec();
        stmts.push(lead);
        Ok(Body::new(stmts))
    }
    // The copies are compared as the normal form spells them: simplified, each sum in its one spelling.
    canonicalize_expressions(
        &simplify_body(&along(root, &site.path, &store, &sigma)?)?,
        &[],
        true,
    )
}

/// `root` with the branches `copies` of `site`'s select one branch, under `test`, that binds `moved`'s value.
/// `moved` is the first copy's body with its integers at the coordinate: its statements are written under names of
/// their own, each scope's ahead of the statement that leads on to the select. A copy is cut out as the loops on the
/// way to the select, each the last statement of its scope, so one that is anything else is an error.
fn grafted(
    root: &Body,
    site: &Site,
    moved: &Body,
    copies: &[(usize, Span)],
    test: Expression,
) -> Result<Body> {
    let coordinate = copies[0].1.coordinate;
    let mut taken: HashSet<Name> = root.defined().iter().copied().collect();
    let rename: HashMap<Name, Name> = moved
        .defined()
        .iter()
        .map(|name| (*name, fresh(name, &mut taken)))
        .collect();
    let moved = moved.map_each(&mut |stmt| Statement::rename(stmt, &rename));

    // The one branch takes the first copy's place.
    let merged: HashSet<usize> = copies.iter().map(|(position, _)| *position).collect();
    let select = |value: Name| {
        let mut branches = Vec::new();
        for (position, branch) in site.select.branches.iter().enumerate() {
            if !merged.contains(&position) {
                branches.push(branch.clone());
            } else if merged.iter().all(|other| position <= *other) {
                branches.push(SelectBranch {
                    value,
                    select: test.clone(),
                });
            }
        }
        Arc::new(Statement::Select(Select {
            name: site.select.name,
            branches: reached(&branches, &site.ctx).into(),
        }))
    };

    /// `given`, a scope of the body on the way to the select, with the copy's statements of that scope ahead of
    /// the statement that leads on. `held` holds the copy's statements from outside the loop over the coordinate:
    /// they read the coordinate now, so they are written inside that loop. The select binds what the copy stores.
    fn graft(
        given: &Body,
        path: &[usize],
        moved: &Body,
        coordinate: Name,
        held: &mut Vec<Arc<Statement>>,
        inside: bool,
        select: &dyn Fn(Name) -> Arc<Statement>,
    ) -> Result<Body> {
        let lost =
            || Error::Value("a merged copy does not follow the loops around its select".into());
        let (lead, own) = moved.stmts().split_last().ok_or_else(lost)?;
        let at = path[0];
        held.extend(own.iter().cloned());
        let mut stmts = given.stmts()[..at].to_vec();
        if inside {
            stmts.append(held);
        }
        stmts.push(match (&*given.stmts()[at], &**lead) {
            (Statement::Loop(l), Statement::Loop(m)) if path.len() > 1 => {
                let inside = inside || l.axis.name == coordinate;
                let inner = graft(
                    &l.body,
                    &path[1..],
                    &m.body,
                    coordinate,
                    held,
                    inside,
                    select,
                )?;
                with_bodies(&given.stmts()[at], vec![inner])
            }
            (Statement::Select(_), Statement::Write(store)) if path.len() == 1 => {
                select(store.values[0])
            }
            _ => return Err(lost()),
        });
        stmts.extend(given.stmts()[at + 1..].iter().cloned());
        Ok(Body::new(stmts))
    }
    graft(
        root,
        &site.path,
        &moved,
        coordinate,
        &mut Vec::new(),
        false,
        &select,
    )
}

#[cfg(test)]
mod tests {
    use super::flatten_selects;
    use crate::normalize::testing::*;

    const NESTED: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      new = load N[s, j]
      row = recur(s - 1, s + 2, j)
      old = recur(s - 1, i, j)
      inner = select:
        new when j < s + 2
        row when true
      v = select:
        inner when s + 2 == i
        old when true
      _return[s, i, j] = v
      out[i, j] = v
";

    #[test]
    fn a_select_of_a_select_is_one_select_and_a_branch_that_reads_the_next_ones_cell_is_gone() {
        let seen = text(&flatten_selects(&body(NESTED)).unwrap());
        // The select it took in is read by nothing now, and leaves with the values nothing reads.
        let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
        assert!(
            chosen
                .trim_start()
                .starts_with("new when s + 2 == i && j < s + 2\n        old when true"),
            "{seen}"
        );
    }

    #[test]
    fn a_branch_reads_the_next_ones_cell_however_its_test_is_spelled() {
        for test in ["i < s + 3 && s + 2 <= i", "i - s == 2", "i == s + 2"] {
            let seen = text(
                &flatten_selects(&body(
                    &NESTED.replace("inner when s + 2 == i", &format!("inner when {test}")),
                ))
                .unwrap(),
            );
            let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
            assert!(chosen.contains("old when true"), "{seen}");
            assert!(!chosen.contains("row when"), "{test}: {seen}");
        }
    }

    #[test]
    fn a_select_another_statement_reads_stays_whole() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace("out[i, j] = v", "out[i, j] = inner"))).unwrap(),
        );
        assert!(seen.contains("inner when s + 2 == i"), "{seen}");
    }

    #[test]
    fn a_branch_that_reads_another_cell_stays() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace(
                "row = recur(s - 1, s + 2, j)",
                "row = recur(s - 1, s + 1, j)",
            )))
            .unwrap(),
        );
        assert!(seen.contains("row when s + 2 == i"), "{seen}");
    }

    #[test]
    fn a_branch_no_point_reaches_is_gone() {
        let chosen = |tests: [&str; 3]| {
            let seen = text(
                &flatten_selects(&body(&format!(
                    "for c in 0..12:
  a = load A[c]
  b = load B[c]
  d = load D[c]
  v = select:
    a when {}
    b when {}
    d when {}
  out[c] = v",
                    tests[0], tests[1], tests[2]
                )))
                .unwrap(),
            );
            let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
            let branches = chosen.lines().filter(|line| line.contains(" when "));
            branches
                .map(|line| line.trim().to_string())
                .collect::<Vec<_>>()
        };
        // The second test takes every point the first left: the third branch is gone, and the second tests nothing.
        assert_eq!(
            chosen(["c < 4", "4 <= c", "true"]),
            ["a when c < 4", "b when true"]
        );
        // A test in the middle of the range leaves two ranges, and what the tests after it take is still exact.
        assert_eq!(
            chosen(["4 <= c && c < 8", "4 <= c && c < 8", "true"]),
            ["a when 4 <= c && c < 8", "d when true"]
        );
        assert_eq!(
            chosen(["4 <= c && c < 8", "c < 4", "8 <= c"]),
            ["a when 4 <= c && c < 8", "b when c < 4", "d when true"]
        );
        // A test that says something else takes no value away.
        assert_eq!(chosen(["c < 4", "c % 2 == 0", "true"]).len(), 3);
        // A chunk's number is read as a coordinate is: the tests of the quotient leave no point.
        assert_eq!(
            chosen(["1 <= c / 4", "c / 4 < 1", "true"]),
            ["a when 1 <= c / 4", "b when true"]
        );
    }

    /// Four chunks of eight: one copy of the work per chunk, each a branch of a select that tests the chunk. Chunk
    /// `n` reads the buffer `buffers[n]` through the function `ops[n]`.
    fn chunks(ops: [&str; 4], buffers: [&str; 4]) -> String {
        format!(
            "for c in 0..4:
  for i in 0..8:
    for m in 0..8:
      k0 = load k[m]
      s0 <- add(s0, k0) over m
      k1 = load k[m + 8]
      s1 <- add(s1, k1) over m
      k2 = load k[m + 16]
      s2 <- add(s2, k2) over m
      k3 = load k[m + 24]
      s3 <- add(s3, k3) over m
    q0 = load {}[c < 1 ? i : 0]
    q1 = load {}[(1 == c ? i : 0) + 8]
    q2 = load {}[(2 == c ? i : 0) + 16]
    q3 = load {}[(3 <= c ? i : 0) + 24]
    p0 = {}(q0) * s0
    p1 = {}(q1) * s1
    p2 = {}(q2) * s2
    p3 = {}(q3) * s3
    let f32 zero = 0.0
    v = select:
      p3 when 3 <= c
      p2 when 2 == c
      p1 when 1 == c
      p0 when c < 1
      zero when true
    out[c, i] = v",
            buffers[0], buffers[1], buffers[2], buffers[3], ops[0], ops[1], ops[2], ops[3]
        )
    }

    #[test]
    fn a_choice_of_two_plain_values_by_a_value_is_a_where_and_one_that_guards_a_load_stays_a_select()
     {
        // Two plain values under a test of a value: computing both and keeping one is the choice, spelled `where`.
        let plain = normal(
            "for i in 0..8:
  x = load X[i]
  t = x > 0.0
  y = x * 2.0
  z = x + 1.0
  v = select:
    y when t
    z when true
  out[i] = v",
        );
        assert!(!plain.contains("select"), "{plain}");
        assert!(plain.contains("where("), "{plain}");
        // A test of a coordinate stays a select's: a value reads values, not coordinates.
        let coordinate = normal(
            "for i in 0..8:
  x = load X[i]
  y = x * 2.0
  z = x + 1.0
  v = select:
    y when i < 4
    z when true
  out[i] = v",
        );
        assert!(coordinate.contains("select"), "{coordinate}");
        // A branch that loads only where its test holds: a load at `i - 1` falls outside its buffer at `i == 0`.
        let guarded = normal(
            "for i in 0..8:
  x = load X[i]
  v = select:
    w when 1 <= i
    x when true
  w = load X[i - 1]
  out[i] = v",
        );
        assert!(guarded.contains("select"), "{guarded}");
    }

    fn normal(given: &str) -> String {
        let normal = crate::normalize::normalize_body(&body(given)).unwrap();
        let again = crate::normalize::normalize_uncached(&normal).unwrap();
        assert!(
            again == normal,
            "the normal form is final:\n{}\nagain:\n{}",
            text(&normal),
            text(&again)
        );
        text(&normal)
    }

    #[test]
    fn branches_that_are_one_body_at_a_stride_are_that_body_at_the_coordinate() {
        let seen = normal(&chunks(["exp"; 4], ["q"; 4]));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches("load q[8 * a0 + a2]").count(), 1, "{seen}");
        assert_eq!(seen.matches("load k[8 * a0 + a1]").count(), 1, "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        // The text is the same at any number of chunks but for the extent.
        let fewer = normal(
            &chunks(["exp"; 4], ["q"; 4])
                .replace("for c in 0..4", "for c in 0..3")
                .replace("p3 when 3 <= c\n      p2 when 2 == c", "p2 when 2 <= c"),
        );
        assert_eq!(fewer.replace("0..3", "0..4"), seen);
        // The order the branches are written in decides nothing: each test says its own range.
        let shuffled = normal(&chunks(["exp"; 4], ["q"; 4]).replace(
            "p3 when 3 <= c\n      p2 when 2 == c\n      p1 when 1 == c\n      p0 when c < 1",
            "p1 when 1 == c\n      p3 when 3 == c\n      p0 when 0 == c\n      p2 when 2 == c",
        ));
        assert_eq!(shuffled, seen);
    }

    #[test]
    fn a_branch_that_is_another_body_stays_a_branch() {
        // The first chunk takes a logarithm where the others take an exponential.
        let seen = normal(&chunks(["log", "exp", "exp", "exp"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(seen.matches("load q[").count(), 2, "{seen}");
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
        // So does the last, and the two in the middle are still one body.
        let seen = normal(&chunks(["log", "exp", "exp", "sin"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 3, "{seen}");
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
        // A chunk that reads another buffer is another body, whatever it computes.
        let seen = normal(&chunks(["exp"; 4], ["r", "q", "q", "q"]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(seen.matches("load r[").count(), 1, "{seen}");
        assert_eq!(seen.matches("load q[").count(), 1, "{seen}");
        // One copy alone is no stride: nothing is merged.
        let apart = normal(&chunks(["log", "exp", "sin", "cos"], ["q"; 4]));
        assert_eq!(apart.matches(" when ").count(), 4, "{apart}");
    }

    #[test]
    fn copies_merge_where_the_select_alone_reads_two_of_them() {
        // A chunk stored on its own too stays in the body whatever the select does. Where that leaves the select one
        // copy of its own, merging would add the one body and take nothing away: the four stay.
        let stored = |chunks_stored: &[usize]| {
            let stores: String = chunks_stored
                .iter()
                .map(|n| format!("\n    other{n}[c, i] = p{n}"))
                .collect();
            // Read written out: the exponent is read at four cells, and the normal form keeps it as one subroutine.
            let given = chunks(["exp"; 4], ["q"; 4])
                .replace("    out[c, i] = v", &format!("    out[c, i] = v{stores}"));
            normal(&given);
            let formed = crate::normalize::normalize_body(&body(&given)).unwrap();
            text(&crate::normalize::written_out(&formed).unwrap())
        };
        let kept = stored(&[0, 1, 2]);
        assert_eq!(kept.matches(" when ").count(), 4, "{kept}");
        assert_eq!(kept.matches("exp(").count(), 4, "{kept}");
        // Two copies of its own are one body, and the two stored chunks stay for their stores.
        let merged = stored(&[0, 1]);
        assert!(!merged.contains("select"), "{merged}");
        assert_eq!(merged.matches("exp(").count(), 3, "{merged}");
    }

    #[test]
    fn two_runs_of_copies_in_one_select_are_two_bodies() {
        let seen = normal(&chunks(["log", "log", "exp", "exp"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(
            (seen.matches("log(").count(), seen.matches("exp(").count()),
            (1, 1),
            "{seen}"
        );
        // Each body is computed at every chunk, and at a chunk its branch does not take it reads where its first
        // copy read: a read no branch takes stays inside its buffer.
        assert!(
            seen.contains("load q[8 * (a0 < 2 ? a0 : 0) + a2]"),
            "{seen}"
        );
        assert!(
            seen.contains("load q[8 * (2 <= a0 ? a0 - 2 : 0) + a2 + 16]"),
            "{seen}"
        );
    }

    #[test]
    fn branches_over_ranges_of_one_width_are_one_body_at_the_quotient() {
        // A concatenation tests ranges of the joined coordinate, each read after the ones before it failed. The
        // sums are written inside the loop over that coordinate, or ahead of it, where no chunk's sum reads it:
        // merged, the one sum reads the chunk, and stands inside.
        let sums = |indent: &str| {
            let sum = |n: usize| {
                format!(
                    "{indent}  k{n} = load k[m + {}]\n{indent}  s{n} <- add(s{n}, k{n}) over m\n",
                    8 * n
                )
            };
            format!(
                "{indent}for m in 0..8:\n{}",
                (0..4).map(sum).collect::<String>()
            )
        };
        let chunks = |ahead: &str, inside: &str| {
            format!(
                "{ahead}for t in 0..32:
{inside}  x = load q[t]
  p0 = x * s0
  p1 = x * s1
  p2 = x * s2
  p3 = x * s3
  v = select:
    p0 when t < 8
    p1 when t < 16
    p2 when t < 24
    p3 when true
  out[t] = v"
            )
        };
        let seen = normal(&chunks("", &sums("  ")));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        // The one sum is read at the quotient of the joined coordinate, which every chunk's rows share: it is
        // repeated work, a subroutine over the four chunks.
        assert!(seen.contains("(p0 in 0..4) -> acc0:"), "{seen}");
        assert!(seen.contains("load k[a0 + 8 * p0]"), "{seen}");
        assert!(seen.contains("](a0 / 8)"), "{seen}");
        assert_eq!(normal(&chunks(&sums(""), "")), seen);
        // A test that compares the chunk's number, the coordinate's quotient, says the same ranges: one form.
        let by_number = chunks("", &sums("  ")).replace(
            "p0 when t < 8\n    p1 when t < 16\n    p2 when t < 24\n    p3 when true",
            "p2 when 2 == t / 8\n    p0 when 0 == t / 8\n    p3 when 3 == t / 8\n    p1 when true",
        );
        assert_eq!(normal(&by_number), seen);
    }

    #[test]
    fn a_merged_branch_takes_no_point_from_a_branch_between_its_copies() {
        // `other` takes rows four to seven ahead of the copy that tests the same rows, which no point reaches: the
        // copies at rows eight on are one body, and rows four to seven keep the other value.
        let seen = normal(
            "for t in 0..16:
  a = load A[t]
  b = load B[t]
  c = exp(a)
  d = log(b)
  let f32 zero = 0.0
  v = select:
    c when 12 <= t
    d when 4 <= t && t < 8
    c when 4 <= t && t < 8
    c when 8 <= t && t < 12
    zero when true
  out[t] = v",
        );
        assert!(seen.contains("when 4 <= a0 && a0 < 8"), "{seen}");
        assert_eq!(seen.matches(" when ").count(), 3, "{seen}");
        assert_eq!(seen.matches("log(").count(), 1, "{seen}");
    }

    /// A walk over four chunks whose output reads the state a chunk back. The first chunk reads the zero the walk
    /// starts from, which a trace writes as a number: `first` is what that chunk multiplies its input by.
    fn walk(first: &str) -> String {
        let chunk = |n: usize| {
            format!(
                "    q{n} = load q[({n} == c ? i : 0) + {}]
    s{n} = call S[a](({n} == c ? c : 1) - 1, {n} == c ? i : 0)
    p{n} = q{n} * s{n}
",
                8 * n
            )
        };
        format!(
            "sub start(i in 0..8) -> z:
  let f32 z = 0.0
sub S(t in 0..3, i in 0..8) -> s seed start[]:
  x = load a[8 * t + i]
  back = recur(t - 1, i)
  s = x + back
for c in 0..4:
  for i in 0..8:
    q0 = load q[c < 1 ? i : 0]
    {first}
    p0 = q0 * z0
{}{}{}    v = select:
      p1 when 1 == c
      p2 when 2 == c
      p3 when 3 <= c
      p0 when true
    out[c, i] = v",
            chunk(1),
            chunk(2),
            chunk(3)
        )
    }

    #[test]
    fn an_edge_branch_joins_the_copies_where_it_is_their_body_at_its_place() {
        // The first chunk multiplies by the zero the state starts from: the others' body there, with the state
        // before its first step written as its seed, is the same kernel, and the select goes.
        let seen = normal(&walk("let f32 z0 = 0.0"));
        assert!(!seen.contains("select"), "{seen}");
        assert!(seen.contains("](a0 - 1, a1)"), "{seen}");
        // A first chunk that starts from anything else is another kernel, and stays a branch.
        let other = normal(&walk("let f32 z0 = 1.0"));
        assert_eq!(other.matches(" when ").count(), 2, "{other}");
    }
}
