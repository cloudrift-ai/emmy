//! The select step: a select says each thing it tests once, in one statement.
//!
//! - A select that picks another select nothing else reads is one select: the inner branches each under the outer
//!   branch's test.
//! - A branch that reads, where it holds, the very cell the branch after it reads is that branch: where the test
//!   says the row is `s + 2`, a read of row `s + 2` is a read of row `i`.
//! - Two branches side by side that bind one value, the second under no test, are one.
//!
//! - A branch no point reaches is gone, and the last branch that one reaches holds wherever it is read.
//!
//! A scatter of a row into a matrix is lowered as a test on the row inside a test on the columns, each with its own
//! copy of what stays. After this step it is one select: the new cells under both tests, else the cell as it was.
//! What a test says is read off its integer polyhedron, however the test is spelled; the canonical spelling of the
//! joined test is the canonical order's (`canonical::condition_canonical`).
//!
//! The merge ([`merge_select_branches`]) is the fourth thing a select says once. A Python loop over chunks leaves
//! the tracer unrolled: one copy of the chunk's work per chunk, each branch of a select that tests the chunk. The
//! branches whose tests pin one coordinate to successive values, and that are one body with every integer moving by
//! one amount from each to the next, are that body at the coordinate: the select keeps one branch for them, and the
//! work is written once however many chunks there are.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{
    canonicalize_expressions, coordinates, drop_unread_values, inner_ctx, read_counts,
    simplify_body, with_bodies,
};
use crate::axis::Axis;
use crate::body::{Body, free_names};
use crate::elementwise::Operation;
use crate::expr::{Expression, IntegerPolyhedron, SimplifyCtx};
use crate::identity::canonicalize_identity;
use crate::numbering::{By, prove};
use crate::statement::*;
use crate::{Name, Result};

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

/// What a branch's test leaves of one coordinate, where the test is a bound on that coordinate alone: the
/// coordinate and the values a point the branch takes holds it at.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Taken {
    coordinate: Name,
    lo: i128,
    hi: i128,
}

/// The values of one coordinate a test holds for, where it is bounds on that coordinate alone and on nothing else.
fn bounds(test: &Expression, ctx: &SimplifyCtx) -> Option<Taken> {
    let (held, rest) = IntegerPolyhedron::of(test, &coordinates(ctx));
    if !rest.is_empty() || held.is_empty() || held.constraints().is_empty() {
        return None;
    }
    let mut taken: Option<Taken> = None;
    for constraint in held.constraints() {
        let mut terms = constraint.sum.terms.iter();
        let (Some((name, coefficient)), None) = (terms.next(), terms.next()) else {
            return None;
        };
        let range = ctx.ranges.get(name)?;
        let here = taken.get_or_insert(Taken {
            coordinate: *name,
            lo: range.lo,
            hi: range.hi,
        });
        if here.coordinate != *name {
            return None;
        }
        // `c * name + k` is zero, or at least zero.
        let k = i128::from(constraint.sum.constant);
        match (*coefficient, constraint.equality) {
            (1, true) => (here.lo, here.hi) = (here.lo.max(-k), here.hi.min(-k)),
            (1, false) => here.lo = here.lo.max(-k),
            (-1, false) => here.hi = here.hi.min(k),
            _ => return None,
        }
    }
    taken
}

/// Per branch, the values of one coordinate its points hold (`None` where its test says something else), and
/// whether any point reaches it. A test that bounds one coordinate takes those values from the branches after it,
/// where what it leaves is still one range.
fn reach(branches: &[SelectBranch], ctx: &SimplifyCtx) -> Vec<(Option<Taken>, bool)> {
    reach_all(branches, ctx).0
}

/// [`reach`], and whether no point is left past the last branch.
fn reach_all(branches: &[SelectBranch], ctx: &SimplifyCtx) -> (Vec<(Option<Taken>, bool)>, bool) {
    let mut left: HashMap<Name, (i128, i128)> = HashMap::new();
    let mut none_left = false;
    // Whether every test so far bounded one coordinate: what is left of it is then what a branch under no test
    // takes.
    let mut bounded = true;
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        if none_left {
            out.push((None, false));
            continue;
        }
        if is_true(&branch.select) {
            let rest = match (bounded, left.iter().next()) {
                (true, Some((coordinate, (lo, hi)))) if left.len() == 1 => Some(Taken {
                    coordinate: *coordinate,
                    lo: *lo,
                    hi: *hi,
                }),
                _ => None,
            };
            out.push((rest, true));
            none_left = true;
            continue;
        }
        let Some(mut taken) = bounds(&branch.select, ctx) else {
            out.push((None, true));
            bounded = false;
            continue;
        };
        let (lo, hi) = *left.entry(taken.coordinate).or_insert_with(|| {
            let range = &ctx.ranges[&taken.coordinate];
            (range.lo, range.hi)
        });
        (taken.lo, taken.hi) = (taken.lo.max(lo), taken.hi.min(hi));
        if taken.lo > taken.hi {
            out.push((Some(taken), false));
            continue;
        }
        // What is left is one range where the branch took its low end or its high end.
        if taken.lo == lo {
            left.insert(taken.coordinate, (taken.hi + 1, hi));
        } else if taken.hi == hi {
            left.insert(taken.coordinate, (lo, taken.lo - 1));
        } else {
            bounded = false;
        }
        none_left = taken.lo == lo && taken.hi == hi;
        out.push((Some(taken), true));
    }
    (out, none_left)
}

/// `branches` without those no point reaches, two side by side that bind one value over ranges of one coordinate
/// that touch as one branch over both, and the last of the rest under no test where it takes every point left.
fn reached(branches: &[SelectBranch], ctx: &SimplifyCtx) -> Vec<SelectBranch> {
    let (reach, _) = reach_all(branches, ctx);
    let mut kept: Vec<SelectBranch> = branches
        .iter()
        .zip(&reach)
        .filter(|(_, (_, reached))| *reached)
        .map(|(branch, _)| branch.clone())
        .collect();
    loop {
        let (reach, none_left) = reach_all(&kept, ctx);
        let touching = (0..kept.len().saturating_sub(1)).find_map(|at| {
            let (Some(first), Some(second)) = (reach[at].0, reach[at + 1].0) else {
                return None;
            };
            let touch = first.hi + 1 == second.lo || second.hi + 1 == first.lo;
            (kept[at].value == kept[at + 1].value && first.coordinate == second.coordinate && touch)
                .then(|| {
                    (
                        at,
                        first.coordinate,
                        first.lo.min(second.lo),
                        first.hi.max(second.hi),
                    )
                })
        });
        let Some((at, coordinate, lo, hi)) = touching else {
            // No point lies past the last branch kept: it takes every point that reaches it.
            if none_left && let Some(last) = kept.last_mut() {
                last.select =
                    Expression::literal(crate::expr::Num::Bool(true), crate::expr::LitType::Bool);
            }
            return kept;
        };
        let bound = |low: i128, high: Expression| {
            Expression::binary(Operation::LessEqual, Expression::int(low as i64), high)
        };
        let coordinate = Expression::var(&coordinate);
        kept[at].select = Expression::binary(
            Operation::LogicalAnd,
            bound(lo, coordinate.clone()),
            Expression::binary(Operation::LessEqual, coordinate, Expression::int(hi as i64)),
        );
        kept.remove(at + 1);
    }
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

// --- branches at a stride --------------------------------------------------------------------------------------

/// The store a branch's work is read through while it is proved: no body holds it.
const BRANCH: &str = "_branch";

/// Every statement that defines a name, blocks apart: a reduction's name has one per place it folds.
type Definers = HashMap<Name, Vec<Arc<Statement>>>;

/// A select with the scope it stands in: the ranges of the axes around it and those axes, outermost first.
struct Site {
    select: Select,
    ctx: SimplifyCtx,
    around: Vec<Arc<Axis>>,
}

/// `body` with the branches of a select that are one body at a stride of the coordinate their tests pin written
/// once, as that body at the coordinate. The tests pin successive values of the coordinate (`1 == c`, `2 == c`), or
/// successive ranges of one width (`c < 8`, `c < 16`), and then the body is at the quotient. A branch that is
/// another body stays a branch.
pub fn merge_select_branches(body: &Body) -> Result<Body> {
    let mut current = body.clone();
    // Each merge takes a select's branches away, so the merges end; the bound is a guard.
    for _ in 0..64 {
        match merged_once(&current)? {
            Some(next) => current = drop_unread_values(&next),
            None => break,
        }
    }
    Ok(current)
}

fn sites(body: &Body, ctx: &SimplifyCtx, around: &mut Vec<Arc<Axis>>, out: &mut Vec<Site>) {
    for stmt in body.stmts() {
        match &**stmt {
            Statement::Select(select) if select.branches.len() > 1 => out.push(Site {
                select: select.clone(),
                ctx: ctx.clone(),
                around: around.clone(),
            }),
            Statement::Loop(l) => {
                around.push(l.axis.clone());
                sites(&l.body, &inner_ctx(ctx, stmt), around, out);
                around.pop();
            }
            _ => {}
        }
    }
}

/// Every name `body` defines, at any depth, or `None` where two statements define one name: the merge reads a
/// statement by the name it defines.
fn defined(body: &Body) -> Option<HashSet<Name>> {
    let mut names = HashSet::new();
    let mut held: HashMap<Name, usize> = HashMap::new();
    for stmt in body.iter_stmts() {
        for name in stmt.defines() {
            // A reduction defines its name once however many statements fold into it.
            let folds = matches!(&*stmt, Statement::Accum(_));
            let count = held.entry(name).or_insert(0);
            if !folds {
                *count += 1;
            }
            if *count > 1 {
                return None;
            }
            names.insert(name);
        }
    }
    Some(names)
}

fn merged_once(root: &Body) -> Result<Option<Body>> {
    let mut found = Vec::new();
    sites(root, &SimplifyCtx::empty(), &mut Vec::new(), &mut found);
    if found.is_empty() {
        return Ok(None);
    }
    let Some(names) = defined(root) else {
        return Ok(None);
    };
    let mut by_name: HashMap<Name, Arc<Statement>> = HashMap::new();
    let mut definers: Definers = HashMap::new();
    for stmt in root.iter_stmts() {
        for name in stmt.defines() {
            by_name.entry(name).or_insert_with(|| stmt.clone());
            if stmt.nested().is_empty() {
                definers.entry(name).or_default().push(stmt.clone());
            }
        }
    }
    for site in &found {
        if let Some(merged) = merged_at(root, site, &names, &by_name, &definers)? {
            return Ok(Some(merged));
        }
    }
    absorbed(root, &found, &by_name, &definers)
}

/// What the value `name` is computed from, apart from names and integers, as one number: the type of the statement
/// that defines it, the operation it applies or the buffer it loads, and the same of everything it reads. Two
/// copies of one body at a stride agree in it, so two branches that do not are no copies, and nothing more is
/// read of them.
fn likeness(
    name: &Name,
    by_name: &HashMap<Name, Arc<Statement>>,
    held: &mut HashMap<Name, u64>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    if let Some(found) = held.get(name) {
        return *found;
    }
    // A copy of a value is that value.
    if let Some(Statement::Assign(assign)) = by_name.get(name).map(|stmt| &**stmt)
        && assign.dtype.is_none()
        && let crate::expr::Expr::Var(copied) = &*assign.value
        && by_name.contains_key(copied)
    {
        let found = likeness(copied, by_name, held);
        held.insert(*name, found);
        return found;
    }
    // A name that reads itself (a reduction's) ends the walk there.
    held.insert(*name, 0);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    if let Some(stmt) = by_name.get(name) {
        match &**stmt {
            Statement::Load(load) => ("load", &*load.input).hash(&mut hasher),
            // A value over coordinates alone folds to another spelling in each copy.
            Statement::Assign(assign) if stmt.deps().is_empty() => "coordinates".hash(&mut hasher),
            Statement::Assign(assign) => match assign.value.operation() {
                Some((op, _)) => ("assign", format!("{op:?}")).hash(&mut hasher),
                None => "assign".hash(&mut hasher),
            },
            Statement::Accum(accum) => ("accum", format!("{:?}", accum.op)).hash(&mut hasher),
            Statement::Call(call) => ("call", call.target.axes.len()).hash(&mut hasher),
            other => format!("{:?}", other.ty()).hash(&mut hasher),
        }
        // A coordinate is no value: a copy whose test folded a guard away reads fewer of them than the next.
        let mut read: Vec<u64> = stmt
            .deps()
            .iter()
            .filter(|dep| by_name.contains_key(*dep))
            .map(|dep| likeness(dep, by_name, held))
            .collect();
        read.sort_unstable();
        read.hash(&mut hasher);
    }
    let found = hasher.finish();
    held.insert(*name, found);
    found
}

/// The branches of `site`'s select that may be copies: a run of branches side by side whose tests each bound one
/// coordinate, the same one, to ranges of one width that start at multiples of it.
fn copies(site: &Site) -> Vec<(usize, Taken)> {
    let reach = reach(&site.select.branches, &site.ctx);
    let mut best: Vec<(usize, Taken)> = Vec::new();
    let mut run: Vec<(usize, Taken)> = Vec::new();
    let around = |name: &Name| site.around.iter().any(|axis| axis.name == *name);
    for (position, (taken, reached)) in reach.iter().enumerate() {
        let fits = |taken: &Taken| {
            let width = taken.hi - taken.lo + 1;
            around(&taken.coordinate)
                && taken.lo % width == 0
                && run.first().is_none_or(|(_, first)| {
                    first.coordinate == taken.coordinate && first.hi - first.lo + 1 == width
                })
        };
        match taken {
            Some(taken) if *reached && fits(taken) => run.push((position, *taken)),
            _ => {
                if run.len() > best.len() {
                    best = std::mem::take(&mut run);
                }
                run.clear();
                if let Some(taken) = taken
                    && *reached
                    && around(&taken.coordinate)
                    && taken.lo % (taken.hi - taken.lo + 1) == 0
                {
                    run.push((position, *taken));
                }
            }
        }
    }
    if run.len() > best.len() {
        best = run;
    }
    best.sort_by_key(|(_, taken)| taken.lo);
    best
}

fn merged_at(
    root: &Body,
    site: &Site,
    names: &HashSet<Name>,
    by_name: &HashMap<Name, Arc<Statement>>,
    definers: &Definers,
) -> Result<Option<Body>> {
    let copies = copies(site);
    if copies.len() < 2 {
        return Ok(None);
    }
    // Two branches side by side in the coordinate have to be alike before either is read whole.
    let mut held = HashMap::new();
    let alike: Vec<u64> = copies
        .iter()
        .map(|(position, _)| likeness(&site.select.branches[*position].value, by_name, &mut held))
        .collect();
    if !alike.windows(2).any(|pair| pair[0] == pair[1]) {
        return Ok(None);
    }
    let coordinate = copies[0].1.coordinate;
    let width = copies[0].1.hi - copies[0].1.lo + 1;
    // The longest run of copies at successive values that are one body at a stride, from the lowest value. Each
    // copy is a body of its own: what its branch reads, at the values its test pins.
    let mut start = 0;
    while start + 1 < copies.len() {
        let mut end = start + 1;
        while end < copies.len()
            && copies[end].1.lo == copies[end - 1].1.hi + 1
            && alike[end] == alike[start]
        {
            end += 1;
        }
        if end - start < 2 {
            start += 1;
            continue;
        }
        let mut slices = Vec::with_capacity(end - start);
        for (position, taken) in &copies[start..end] {
            let value = site.select.branches[*position].value;
            let Some(slice) = slice(root, site, definers, value, coordinate, taken.lo, width)?
            else {
                return Ok(None);
            };
            slices.push(slice);
        }
        if let Ok(proved) = prove(&slices) {
            let count = proved.steps;
            let walked = digit(coordinate, "/", width)?;
            let first = (copies[start].1.lo / width) as i64;
            if let Ok(moved) = proved.at(&By::From(walked, first), count)
                && let Some(merged) =
                    grafted(root, site, &moved, &copies[start..start + count], names)?
            {
                return Ok(Some(merged));
            }
        }
        start += 1;
    }
    Ok(None)
}

/// `root` with each branch of a select bound to the value of the branch beside it, where the two are one body at
/// the place the first holds: `None` where no select has such a pair.
///
/// The first chunk of a walk reads the seed its state starts from, and a zero seed folds what reads it away, so its
/// branch is shorter than the others' body and no stride pairs them. Put at the first chunk's place, the others'
/// body reads the state before its first step, which is the seed: with the seed written in, the two are compared
/// as the normal form leaves them, and where they are one kernel the branch is the others' body there too. The
/// select then binds one value, and goes. An edge the source writes another way is another kernel, and stays.
///
/// Two bodies are read whole only where they may be one: the branch beside reads a state before its first step at
/// this branch's place, or the two are alike as they stand, and the branch is the one beside it a place further.
fn absorbed(
    root: &Body,
    found: &[Site],
    by_name: &HashMap<Name, Arc<Statement>>,
    definers: &Definers,
) -> Result<Option<Body>> {
    let key = |body: &Body| -> Result<_> {
        Ok(canonicalize_identity(&seeded(&simplify_body(body)?), false, None)?.key)
    };
    let mut alike = HashMap::new();
    let mut bound: HashMap<Name, Arc<Statement>> = HashMap::new();
    for site in found {
        let reach = reach(&site.select.branches, &site.ctx);
        let mut branches = site.select.branches.to_vec();
        for (position, (taken, reached)) in reach.iter().enumerate() {
            let Some(taken) = taken else { continue };
            let width = taken.hi - taken.lo + 1;
            if !*reached
                || taken.lo % width != 0
                || !site.around.iter().any(|axis| axis.name == taken.coordinate)
            {
                continue;
            }
            let here = site.select.branches[position].value;
            for other in [position.checked_sub(1), Some(position + 1)]
                .into_iter()
                .flatten()
            {
                let Some(beside) = site.select.branches.get(other) else {
                    continue;
                };
                if beside.value == here || branches[position].value != here {
                    continue;
                }
                let further = likeness(&here, by_name, &mut alike)
                    == likeness(&beside.value, by_name, &mut alike);
                if !further && !reads_seed(&beside.value, by_name, taken, &site.ctx)? {
                    continue;
                }
                let at = |value: Name| {
                    slice(
                        root,
                        site,
                        definers,
                        value,
                        taken.coordinate,
                        taken.lo,
                        width,
                    )
                };
                let (Some(mine), Some(theirs)) = (at(here)?, at(beside.value)?) else {
                    continue;
                };
                if key(&mine)? == key(&theirs)? {
                    branches[position].value = branches[other].value;
                }
            }
        }
        if branches
            .iter()
            .zip(site.select.branches.iter())
            .any(|(now, before)| now.value != before.value)
        {
            bound.insert(
                site.select.name,
                Arc::new(Statement::Select(Select {
                    name: site.select.name,
                    branches: branches.into(),
                })),
            );
        }
    }
    if bound.is_empty() {
        return Ok(None);
    }
    Ok(Some(root.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Select(select) => bound
                .get(&select.name)
                .cloned()
                .unwrap_or_else(|| stmt.clone()),
            _ => stmt.clone(),
        })
    })))
}

/// Whether the value `name` reads a recurrence before its first step where `taken` holds: a call of one whose step
/// is below zero at every such place.
fn reads_seed(
    name: &Name,
    by_name: &HashMap<Name, Arc<Statement>>,
    taken: &Taken,
    ctx: &SimplifyCtx,
) -> Result<bool> {
    let place = ctx.extend(
        &taken.coordinate,
        crate::expr::Interval::new(taken.lo, taken.hi),
        None,
    );
    let mut seen: HashSet<Name> = HashSet::new();
    let mut pending = vec![*name];
    while let Some(next) = pending.pop() {
        if !seen.insert(next) {
            continue;
        }
        let Some(stmt) = by_name.get(&next) else {
            continue;
        };
        if let Statement::Call(call) = &**stmt
            && call.target.is_recurrence()
            && let Some(step) = call.args.first()
            && step
                .simplify(&place)?
                .range(&place)
                .is_some_and(|range| range.hi < 0)
        {
            return Ok(true);
        }
        pending.extend(stmt.deps());
    }
    Ok(false)
}

/// `body` with every call of a recurrence at a step before its first the seed it is: the seed's one statement
/// where it is a number or a load, at the call's cell, and a call of the seed otherwise.
fn seeded(body: &Body) -> Body {
    body.map_stmts(&mut |stmt| {
        if let Statement::Call(call) = &**stmt
            && let Some(seed) = &call.target.seed
            && call
                .args
                .first()
                .and_then(Expression::int_literal)
                .is_some_and(|step| step < 0)
        {
            let cell = &call.args[1..];
            if let [only] = seed.body.stmts()
                && matches!(&**only, Statement::Let(_) | Statement::Load(_))
                && only.defines() == [seed.result]
            {
                let passed: HashMap<Name, Expression> = seed
                    .params()
                    .into_iter()
                    .zip(cell.iter().cloned())
                    .collect();
                let read = Statement::substitute(only, &passed);
                return Some(Statement::rename(
                    &read,
                    &HashMap::from([(seed.result, call.name)]),
                ));
            }
            return Some(Arc::new(Statement::Call(Call {
                name: call.name,
                target: crate::field::SubroutineRef(seed.clone()),
                args: cell.to_vec().into(),
                recur: None,
            })));
        }
        Some(stmt.clone())
    })
}

/// The body that computes `value`, a branch of `site`'s select, and stores it where the select stands: `root` cut
/// to what the value reads, with `coordinate` at the values the branch's test pins (`low` where it pins one value,
/// `low` past the coordinate's place in its range of `width` otherwise), simplified.
fn slice(
    root: &Body,
    site: &Site,
    definers: &Definers,
    value: Name,
    coordinate: Name,
    low: i128,
    width: i128,
) -> Result<Option<Body>> {
    // What the value reads, through every statement that defines a name it reads: nothing else is carried along,
    // so a slice costs what its value does, whatever the body around it holds.
    let mut read: HashSet<Name> = HashSet::new();
    let mut pending = vec![value];
    while let Some(name) = pending.pop() {
        if read.insert(name) {
            for stmt in definers.get(&name).into_iter().flatten() {
                pending.extend(free_names(stmt));
            }
        }
    }
    let at: crate::field::Exprs = site
        .around
        .iter()
        .map(|axis| Expression::var(&axis.name))
        .collect();
    let probe = root.map(&mut |stmt| match &**stmt {
        Statement::Write(_) => None,
        Statement::Select(select) if select.name == site.select.name => {
            Some(vec![Arc::new(Statement::Write(Write {
                output: Name::from(BRANCH),
                index: at.clone(),
                values: Arc::from([value]),
                value_dtype: None,
                atomic: false,
                swizzle: Name::from("NONE"),
            }))])
        }
        _ if stmt.nested().is_empty() => (!stmt.external_writes().is_empty()
            || stmt.defines().iter().any(|name| read.contains(name)))
        .then(|| vec![stmt.clone()]),
        _ => (!stmt.nested().iter().all(Body::is_empty)).then(|| vec![stmt.clone()]),
    });
    let cut = probe.pruned(&[])?;
    let pinned = if width == 1 {
        Expression::int(low as i64)
    } else {
        Expression::binary(
            Operation::Add,
            digit(coordinate, "%", width)?,
            Expression::int(low as i64),
        )
    };
    let sigma = HashMap::from([(coordinate, pinned)]);
    let Some(pinned) = under(&cut, coordinate, &mut |inside| {
        inside.map(&mut |stmt| Some(vec![Statement::substitute(stmt, &sigma)]))
    }) else {
        return Ok(None);
    };
    // The copies are compared as the normal form spells them: simplified, each sum in its one spelling.
    Ok(Some(canonicalize_expressions(
        &simplify_body(&pinned)?,
        &[],
        true,
    )?))
}

/// `coordinate`'s quotient by `width` (`/`) or its place in a range of that width (`%`), as an index spells them;
/// the coordinate itself where the width is one.
fn digit(coordinate: Name, op: &str, width: i128) -> Result<Expression> {
    if width == 1 {
        return Ok(Expression::var(&coordinate));
    }
    crate::expr::parse(&format!("_c {op} {width}")).map(|spelled| {
        spelled.substitute(&HashMap::from([(
            Name::from("_c"),
            Expression::var(&coordinate),
        )]))
    })
}

/// Whether `body` holds the store of a branch, at any depth.
fn stores_branch(body: &Body) -> bool {
    body.iter_stmts().iter().any(
        |stmt| matches!(&**stmt, Statement::Write(write) if write.output == Name::from(BRANCH)),
    )
}

/// `body` with `f` on the body of the loop over `coordinate` that holds the branch's store; `None` where no such
/// loop does.
fn under(body: &Body, coordinate: Name, f: &mut dyn FnMut(&Body) -> Body) -> Option<Body> {
    let mut out = Vec::with_capacity(body.len());
    let mut found = false;
    for stmt in body.stmts() {
        match &**stmt {
            Statement::Loop(l) if stores_branch(&l.body) => {
                let inner = if l.axis.name == coordinate {
                    f(&l.body)
                } else {
                    under(&l.body, coordinate, f)?
                };
                found = true;
                out.push(with_bodies(stmt, vec![inner]));
            }
            _ => out.push(stmt.clone()),
        }
    }
    found.then(|| Body::new(out))
}

/// `root` with the branches `copies` of `site`'s select one branch: `moved`, the first copy's body with its
/// integers at the coordinate, written beside the statements it was cut from under names of its own, and read by
/// the branch that replaces the copies.
fn grafted(
    root: &Body,
    site: &Site,
    moved: &Body,
    copies: &[(usize, Taken)],
    names: &HashSet<Name>,
) -> Result<Option<Body>> {
    let coordinate = copies[0].1.coordinate;
    // Names of its own: a suffix no name of the body ends with.
    let own: Vec<Name> = moved
        .iter_stmts()
        .iter()
        .flat_map(|stmt| stmt.defines())
        .collect();
    let Some(suffix) = (0..).map(|n| format!("__m{n}")).take(1024).find(|suffix| {
        own.iter()
            .all(|name| !names.contains(&Name::from(format!("{name}{suffix}").as_str())))
    }) else {
        return Ok(None);
    };
    let rename: HashMap<Name, Name> = own
        .iter()
        .map(|name| (*name, Name::from(format!("{name}{suffix}").as_str())))
        .collect();
    let renamed = |stmt: &Arc<Statement>| -> Arc<Statement> {
        Body::new(vec![stmt.clone()])
            .map(&mut |each| Some(vec![Statement::rename(each, &rename)]))
            .stmts()[0]
            .clone()
    };
    let (lo, hi) = (copies[0].1.lo, copies[copies.len() - 1].1.hi);
    let taken: HashSet<usize> = copies.iter().map(|(position, _)| *position).collect();
    let first = copies
        .iter()
        .map(|(position, _)| *position)
        .min()
        .unwrap_or(0);
    let test = Expression::binary(
        Operation::LogicalAnd,
        Expression::binary(
            Operation::LessEqual,
            Expression::int(lo as i64),
            Expression::var(&coordinate),
        ),
        Expression::binary(
            Operation::LessEqual,
            Expression::var(&coordinate),
            Expression::int(hi as i64),
        ),
    )
    .simplify(&site.ctx)?;
    let select = |value: Name| -> Arc<Statement> {
        let mut branches = Vec::new();
        for (position, branch) in site.select.branches.iter().enumerate() {
            if position == first {
                branches.push(SelectBranch {
                    value,
                    select: test.clone(),
                });
            }
            if !taken.contains(&position) {
                branches.push(branch.clone());
            }
        }
        Arc::new(Statement::Select(Select {
            name: site.select.name,
            branches: reached(&branches, &site.ctx).into(),
        }))
    };

    /// The names a statement defines at any depth.
    fn deep(stmt: &Arc<Statement>) -> HashSet<Name> {
        let mut out: HashSet<Name> = stmt.defines().into_iter().collect();
        for child in stmt.nested() {
            for inner in child.iter_stmts() {
                out.extend(inner.defines());
            }
        }
        out
    }

    struct Graft<'a> {
        select: Name,
        coordinate: Name,
        build: &'a dyn Fn(Name) -> Arc<Statement>,
        renamed: &'a dyn Fn(&Arc<Statement>) -> Arc<Statement>,
        rename: &'a HashMap<Name, Name>,
        /// The moved statements that stand outside the loop over the coordinate: they read it, so they are
        /// written at the top of that loop's body.
        above: Vec<Arc<Statement>>,
    }

    impl Graft<'_> {
        /// `given`, a scope of the body, beside `moved`, the same scope of the moved copy. `inside` says the scope
        /// lies in the loop over the coordinate.
        fn scope(&mut self, given: &Body, moved: &Body, inside: bool) -> Option<Body> {
            let mut out: Vec<Arc<Statement>> = Vec::with_capacity(given.len() + moved.len());
            let mut cursor = 0;
            for stmt in given.stmts() {
                let Some(copy) = moved.stmts().get(cursor) else {
                    out.push(stmt.clone());
                    continue;
                };
                match (&**stmt, &**copy) {
                    (Statement::Select(select), Statement::Write(write))
                        if select.name == self.select && write.output == Name::from(BRANCH) =>
                    {
                        cursor += 1;
                        out.push((self.build)(*self.rename.get(&write.values[0])?));
                    }
                    (Statement::Loop(l), Statement::Loop(m))
                        if l.axis.name == m.axis.name && stores_branch(&m.body) =>
                    {
                        cursor += 1;
                        let here = l.axis.name == self.coordinate;
                        let mut inner = self.scope(&l.body, &m.body, inside || here)?;
                        if here {
                            let mut stmts = std::mem::take(&mut self.above);
                            stmts.extend(inner.stmts().iter().cloned());
                            inner = Body::new(stmts);
                        }
                        out.push(with_bodies(stmt, vec![inner]));
                    }
                    _ => {
                        let (mine, theirs) = (deep(stmt), deep(copy));
                        let pairs =
                            !theirs.is_empty() && theirs.is_subset(&mine) && stmt.ty() == copy.ty();
                        out.push(stmt.clone());
                        if pairs {
                            cursor += 1;
                            let copy = (self.renamed)(copy);
                            if inside {
                                out.push(copy);
                            } else {
                                self.above.push(copy);
                            }
                        }
                    }
                }
            }
            (cursor == moved.len()).then(|| Body::new(out))
        }
    }

    let mut graft = Graft {
        select: site.select.name,
        coordinate,
        build: &select,
        renamed: &renamed,
        rename: &rename,
        above: Vec::new(),
    };
    Ok(graft.scope(root, moved, false))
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

    /// Four chunks of eight: one copy of the work per chunk, each a branch of a select that tests the chunk.
    fn chunks(ops: [&str; 4]) -> String {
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
    q0 = load q[c < 1 ? i : 0]
    q1 = load q[(1 == c ? i : 0) + 8]
    q2 = load q[(2 == c ? i : 0) + 16]
    q3 = load q[(3 <= c ? i : 0) + 24]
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
            ops[0], ops[1], ops[2], ops[3]
        )
    }

    fn normal(given: &str) -> String {
        let normal = crate::normalize::normalize_body(&body(given)).unwrap();
        assert_eq!(
            crate::normalize::normalize_uncached(&normal).unwrap(),
            normal,
            "the normal form is final"
        );
        text(&normal)
    }

    #[test]
    fn branches_that_are_one_body_at_a_stride_are_that_body_at_the_coordinate() {
        let seen = normal(&chunks(["exp"; 4]));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches("load q[8 * a0 + a2]").count(), 1, "{seen}");
        assert_eq!(seen.matches("load k[8 * a0 + a1]").count(), 1, "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        // The text is the same at any number of chunks but for the extent.
        let wider = normal(
            &chunks(["exp"; 4])
                .replace("for c in 0..4", "for c in 0..3")
                .replace("p3 when 3 <= c\n      p2 when 2 == c", "p2 when 2 <= c"),
        );
        assert_eq!(wider.replace("0..3", "0..4"), seen);
    }

    /// A walk over four chunks whose output reads the state a chunk back. The first chunk reads the zero the walk
    /// starts from, which the trace writes as a number: `first` is its body.
    fn walk(first: &str) -> String {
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
    w0 = load w[c < 1 ? i : 0]
    let f32 z0 = 0.0
    p0 = {first}
    q1 = load q[(1 == c ? i : 0) + 8]
    w1 = load w[(1 == c ? i : 0) + 8]
    s1 = call S[a](0, 1 == c ? i : 0)
    p1 = exp(q1) + w1 * s1
    q2 = load q[(2 == c ? i : 0) + 16]
    w2 = load w[(2 == c ? i : 0) + 16]
    s2 = call S[a](1, 2 == c ? i : 0)
    p2 = exp(q2) + w2 * s2
    q3 = load q[(3 <= c ? i : 0) + 24]
    w3 = load w[(3 <= c ? i : 0) + 24]
    s3 = call S[a](2, 3 <= c ? i : 0)
    p3 = exp(q3) + w3 * s3
    v = select:
      p3 when 3 <= c
      p2 when 2 == c
      p1 when 1 == c
      p0 when true
    out[c, i] = v"
        )
    }

    #[test]
    fn a_first_chunk_that_folded_its_zero_state_is_the_merged_body_at_its_place() {
        // The first chunk is the others' body at chunk zero, where the state it reads is the zero seed: one body
        // for every chunk, which reads the state a step back, and before the first step its seed.
        let seen = normal(&walk("exp(q0) + w0 * z0"));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches("load q[").count(), 1, "{seen}");
        assert_eq!(seen.matches("load w[").count(), 1, "{seen}");
        assert!(seen.contains("](a0 - 1, a1)"), "{seen}");
        // An edge the source writes another way stays a branch of its own.
        let apart = normal(&walk("log(q0) + w0 * z0"));
        assert_eq!(apart.matches(" when ").count(), 2, "{apart}");
        assert_eq!(apart.matches("load q[").count(), 2, "{apart}");
    }

    #[test]
    fn a_branch_that_is_another_body_stays_a_branch() {
        // The first chunk takes a logarithm where the others take an exponential.
        let seen = normal(&chunks(["log", "exp", "exp", "exp"]));
        assert_eq!(seen.matches("select").count(), 1, "{seen}");
        assert_eq!(seen.matches("load q[").count(), 2, "{seen}");
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
        // One copy alone is no stride: nothing is merged.
        let apart = normal(&chunks(["log", "exp", "sin", "cos"]));
        assert_eq!(apart.matches(" when ").count(), 4, "{apart}");
    }

    #[test]
    fn branches_over_ranges_of_one_width_are_one_body_at_the_quotient() {
        // A concatenation tests ranges of the joined coordinate, each read after the ones before it failed.
        let seen = normal(
            "for t in 0..32:
  for m in 0..8:
    k0 = load k[m]
    s0 <- add(s0, k0) over m
    k1 = load k[m + 8]
    s1 <- add(s1, k1) over m
    k2 = load k[m + 16]
    s2 <- add(s2, k2) over m
    k3 = load k[m + 24]
    s3 <- add(s3, k3) over m
  x = load q[t]
  p0 = x * s0
  p1 = x * s1
  p2 = x * s2
  p3 = x * s3
  v = select:
    p0 when t < 8
    p1 when t < 16
    p2 when t < 24
    p3 when true
  out[t] = v",
        );
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        assert!(seen.contains("load k[8 * (a0 / 8) + a1]"), "{seen}");
    }

    #[test]
    fn a_branch_no_point_reaches_is_gone() {
        let seen = text(
            &flatten_selects(&body(
                "for c in 0..2:
  a = load A[c]
  b = load B[c]
  let f32 zero = 0.0
  v = select:
    a when c < 1
    b when 1 <= c
    zero when true
  out[c] = v",
            ))
            .unwrap(),
        );
        assert!(seen.contains("a when c < 1\n    b when true\n"), "{seen}");
        assert!(!seen.contains("zero when"), "{seen}");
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
}
