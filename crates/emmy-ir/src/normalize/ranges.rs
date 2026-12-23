//! The range step: every range a loop states takes its canonical spelling.
//!
//! A reduce loop that folds only part of its axis states the part as its range (`for a4 in 0..a0 + 2 of 62`): the
//! split writes each block so, the roll each step of a loop that grows, and causal attention the keys a row folds.
//! [`canonical_ranges`] simplifies the bounds under the loops around them, drops a range that is the whole axis,
//! and shortens a static extent no trip reaches.
//!
//! The trips of a reduction are taken in no order, so it walks its range either way: [`canonical_directions`] walks it
//! upward. A total read while it runs is read trip by trip, so its loop keeps its way and its range.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::canonical::{
    affine_sum, affine_terms, compared_integers, stand_ins, stood_for, with_stand_ins,
};
use super::copies::{read_at, replaced};
use super::definitions::fresh;
use super::siblings::every_reduction_apart;
use super::{
    canonicalize_expressions, inner_ctx, simplify_body, simplify_stmt, simplify_under_demand,
    substituted, until_final, with_bodies, without_accum,
};
use crate::axis::{Axis, Dim, Range, SYMBOLIC_AXIS_HI};
use crate::body::{Body, free_names};
use crate::elementwise::{AffineRole, Operation};
use crate::expr::{
    Affine, Constraint, Expr, ExprClass, Expression, IntegerPolyhedron, SimplifyCtx, affine_form,
};
use crate::numbering::{Chains, Key, Numbering, role_key, roles, spelled_key, value_numbers};
use crate::statement::*;
use crate::{Name, Result};

/// `l` over the canonical spelling of its range under `ctx`: no range when it is the whole axis, and the extent the
/// least bound the analysis proves of the end, where that is below what the extent states. Where the range leaves its
/// axis one value, the statements read that value.
fn over(l: &Loop, ctx: &SimplifyCtx) -> Result<Loop> {
    let range = l.walk();
    let range = Range {
        start: range.start.simplify(ctx)?,
        end: range.end.simplify(ctx)?,
    };
    let whole = range.start.int_literal() == Some(0) && range.end == l.axis.extent.expression;
    let mut axis = l.axis.clone();
    let at = range.interval(ctx);
    let body = match i64::try_from(at.lo) {
        // What folds over the axis keeps it, and reads its values alone.
        Ok(only) if !whole && at.lo == at.hi => l.body.map(&mut |stmt| {
            let folds = |inner: &Arc<Statement>| matches!(&**inner, Statement::Accum(accum) if accum.axes.contains(&l.axis.name));
            let holds = Body::new(vec![stmt.clone()]).iter_stmts().iter().any(folds);
            Some(vec![match holds {
                true => stmt.clone(),
                false => substituted(stmt, &l.axis.name, Expression::int(only)),
            }])
        }),
        _ => l.body.clone(),
    };
    // An axis's values lie in `0..extent`, and the extent is the least end the analysis proves of the range, below what
    // the extent states or past it (a body moved to other coordinates keeps the extent it had). The plain range and the
    // range of its sums each bound it, and the extent is the smaller of the two in either direction, so the next round
    // reads the same.
    let sum = |e: &Expression| Affine::of(e, &|_| true).map_or(e.clone(), |sum| sum.expression());
    let summed = Range {
        start: sum(&range.start),
        end: sum(&range.end),
    };
    let bounded = |hi: i128| (hi < SYMBOLIC_AXIS_HI - 1).then_some(hi + 1);
    let proved = [at.hi, summed.interval(ctx).hi]
        .into_iter()
        .filter_map(bounded)
        .min();
    let sized = match (l.axis.extent.as_static().map(i128::from), proved) {
        (Some(stated), Some(proved)) if !whole && proved >= 1 && proved != stated => Some(proved),
        _ => None,
    };
    if let Some(extent) = sized.and_then(|extent| i64::try_from(extent).ok()) {
        axis = Arc::new(Axis {
            name: l.axis.name,
            extent: Dim::static_(extent),
            window: l.axis.window.clone(),
        });
    }
    Ok(Loop {
        axis,
        body,
        range: (!whole).then_some((range.start, range.end)),
        ..l.clone()
    })
}

/// `body` with every range in its canonical spelling. A loop that states no range is left as it is: its extent is
/// its spelling.
pub fn canonical_ranges(body: &Body) -> Result<Body> {
    each_loop(body, &SimplifyCtx::empty(), &mut |_, l, ctx| {
        l.range.is_some().then(|| over(l, ctx)).transpose()
    })
}

/// What a rule makes of a loop under the ranges around it, where it makes another of it.
type OfLoop<'a> = &'a mut dyn FnMut(&Arc<Statement>, &Loop, &SimplifyCtx) -> Result<Option<Loop>>;

/// `body` with each loop what `rule` makes of it, an outer one ahead of those inside it.
fn each_loop(body: &Body, ctx: &SimplifyCtx, rule: OfLoop) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        if let Statement::Loop(l) = &*stmt
            && let Some(made) = rule(&stmt, l, ctx)?
            && made != *l
        {
            stmt = Arc::new(Statement::Loop(made));
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| each_loop(child, &inner, rule))
                .collect();
            stmt = super::with_bodies(&stmt, bodies?);
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

// --- the trips a guard leaves ---------------------------------------------------------------------------------

/// `body` with every reduction over the trips at which it folds something: one that folds its neutral value wherever a
/// bound on its axis fails runs over the part the bound leaves. The causal softmax that fills its scores with minus
/// infinity past the row is the one whose loops stop at the row.
pub fn guards_as_ranges(given: &Body) -> Result<Body> {
    let mut literals: HashMap<Name, f64> = HashMap::new();
    for stmt in given.iter_stmts() {
        if let Statement::Let(held) = &*stmt {
            let literal = held.value.as_literal();
            literals.extend(literal.map(|lit| (held.name, lit.value.as_f64())));
        }
    }
    let guarded = |l: &Loop| {
        (l.body.stmts().iter()).any(|stmt| match &**stmt {
            Statement::Select(select) => {
                (select.branches.iter()).any(|branch| literals.contains_key(&branch.value))
            }
            _ => false,
        })
    };
    if literals.is_empty() {
        return Ok(given.clone());
    }
    let apart = every_reduction_apart(given, &guarded)?;
    let values = apart.definitions();
    let coordinate = |name| !values.contains_key(&name);
    let mut names = calls::names(&apart);
    let bounded = each_loop(&apart, &SimplifyCtx::empty(), &mut |stmt, l, ctx| {
        Ok(match walks_freely(stmt) {
            true => trips_left(l, &inner_ctx(ctx, stmt), &literals, &coordinate, &mut names),
            false => None,
        })
    })?;
    Ok(match bounded == apart {
        true => given.clone(),
        false => bounded,
    })
}

/// Whether the loop `stmt` may take its trips in another order, or leave out those that fold nothing: it stores nothing,
/// and what it folds is read after its last trip alone. A total that is read while the loop runs, by a second
/// statement that folds it among others, is every total on the way.
fn walks_freely(stmt: &Arc<Statement>) -> bool {
    let axes = stmt.bound_axes();
    let Statement::Loop(l) = &**stmt else {
        return false;
    };
    if l.step.is_some() || !l.body.writes().is_empty() {
        return false;
    }
    let folds = |accum: &Accum| axes.iter().any(|axis| accum.axes.contains(&axis.name));
    Body::new(vec![stmt.clone()])
        .iter_stmts()
        .iter()
        .all(|inner| match &**inner {
            Statement::Accum(accum) if folds(accum) => without_accum(stmt, accum.name).is_some(),
            _ => true,
        })
}

/// `test`, an equality of two integers of which `ctx` says which is never the larger, as the bound it is:
/// `i + 1 == k` is `i + 1 <= k` for a `k` no further than `i + 1`.
fn as_bound(test: Expression, ctx: &SimplifyCtx) -> Expression {
    let Some((Operation::Equal, [left, right])) = test.operation() else {
        return test;
    };
    let apart = Expression::binary(Operation::Subtract, left.clone(), right.clone()).range(ctx);
    let bound = |low: &Expression, high: &Expression| {
        Expression::binary(Operation::LessEqual, low.clone(), high.clone())
    };
    match apart {
        Some(apart) if apart.lo == 0 => bound(left, right),
        Some(apart) if apart.hi == 0 => bound(right, left),
        _ => test.clone(),
    }
}

/// `l`, a loop of one reduction, over the trips its guard leaves, under the ranges `ctx`; `None` where no guard bounds
/// it. Where the guard leaves none, every trip folds nothing. `names` are those of the body, for a value of its own.
fn trips_left(
    l: &Loop,
    ctx: &SimplifyCtx,
    literals: &HashMap<Name, f64>,
    coordinates: &dyn Fn(Name) -> bool,
    names: &mut HashSet<Name>,
) -> Option<Loop> {
    let axis = l.axis.name;
    let stmts = l.body.stmts();
    let (at, accum) = stmts
        .iter()
        .enumerate()
        .find_map(|(at, stmt)| match &**stmt {
            Statement::Accum(accum) => Some((at, accum)),
            _ => None,
        })?;
    let read = accum.value.as_var()?;
    let select = stmts[..at].iter().find_map(|stmt| match &**stmt {
        Statement::Select(select) if select.name == *read => Some(select),
        _ => None,
    })?;
    let neutral = accum.op.known()?.info().neutral?;
    // The loop over `range` of the statements `out`, the reduction folding `value`.
    let folding = |value: Name, range, mut out: Vec<Arc<Statement>>| {
        for stmt in &mut out {
            if Arc::ptr_eq(stmt, &stmts[at]) {
                *stmt = Arc::new(Statement::Accum(Accum {
                    value: Expression::var(&value),
                    ..accum.clone()
                }));
            }
        }
        Loop {
            range,
            body: l.body.rebuilt(out),
            ..l.clone()
        }
    };
    let nothing = |branch: &SelectBranch| literals.get(&branch.value) == Some(&neutral);
    let [first, last] = &select.branches[..] else {
        return None;
    };
    if !last.select.is_truthy() {
        return None;
    }
    // Any other integer of coordinates a bound compares with the axis is told by name, as a coordinate is.
    let mut compared = Vec::new();
    let tests: Vec<_> = (first.select.chain(Operation::LogicalOr).into_iter())
        .map(|test| as_bound(test, ctx))
        .collect();
    for test in &tests {
        compared_integers(test, &|name| coordinates(name).then_some(0), &mut compared);
    }
    compared.retain(|(integer, _)| !integer.reads(axis));
    let stands = stand_ins(compared, first.select.free_vars());
    let either = |one, other| Expression::binary(Operation::LogicalOr, one, other);
    let guard = with_stand_ins(&tests.into_iter().reduce(either)?, &stands);
    let stood = stood_for(&stands);
    let coordinates = &|name| coordinates(name) || stood.contains_key(&name);
    let (folds, fill, bounds, mut rest) = match (nothing(first), nothing(last)) {
        (false, true) => {
            let (held, rest) = IntegerPolyhedron::of(&guard, coordinates);
            if held.is_empty() {
                return Some(folding(last.value, l.range.clone(), stmts.to_vec()));
            }
            (first.value, last.value, held.constraints().to_vec(), rest)
        }
        // Folding nothing where one of some bounds holds is folding where each fails.
        (true, false) => {
            let fails = |test: Expression| match &Constraint::of(&test, coordinates)?.failures()[..]
            {
                [one] => Some(one.clone()),
                _ => None,
            };
            let tests = guard.chain(Operation::LogicalOr).into_iter();
            let bounds = tests.map(fails).collect::<Option<_>>()?;
            (last.value, first.value, bounds, vec![])
        }
        _ => return None,
    };
    let Range { mut start, mut end } = l.walk();
    let mut bounded = false;
    for bound in bounds {
        let mut other = bound.sum.clone();
        let by = other
            .terms
            .remove(&axis)
            .filter(|by| !bound.equality && by.abs() == 1);
        let side = other.expression();
        let both = |op, one: &Expression, other| Expression::binary(op, one.clone(), other);
        match by {
            // `axis + side >= 0`: the walk starts at `-side`.
            Some(1) => {
                let from = Expression::apply(Operation::Negative, vec![side]);
                start = both(Operation::Maximum, &start, from);
            }
            Some(_) => {
                end = both(
                    Operation::Minimum,
                    &end,
                    Expression::binary(Operation::Add, side, Expression::int(1)),
                )
            }
            None => {
                let op = if bound.equality {
                    Operation::Equal
                } else {
                    Operation::LessEqual
                };
                rest.push(Expression::binary(
                    op,
                    Expression::int(0),
                    bound.sum.expression(),
                ));
                continue;
            }
        }
        bounded = true;
    }
    let range = Range {
        start: start.substitute(&stood),
        end: end.substitute(&stood),
    };
    if !bounded {
        return None;
    }
    if range.is_empty(ctx) {
        return Some(folding(fill, l.range.clone(), stmts.to_vec()));
    }
    let mut out = stmts.to_vec();
    let mut value = folds;
    let all = |all, test| Expression::binary(Operation::LogicalAnd, all, test);
    if let Some(select) = rest.into_iter().reduce(all) {
        value = fresh(read, names);
        let first = SelectBranch {
            value: folds,
            select: select.substitute(&stood),
        };
        let left = Select {
            name: value,
            branches: vec![
                first,
                SelectBranch {
                    value: fill,
                    select: last.select.clone(),
                },
            ]
            .into(),
        };
        out.insert(at, Arc::new(Statement::Select(left)));
    }
    Some(folding(value, Some((range.start, range.end)), out))
}

// --- which way a reduction walks --------------------------------------------------------------------------

/// `body` with the reductions of every loop the direction step may turn or place, each in a loop of its own: what
/// [`canonical_directions`] decides each reduction on.
pub(crate) fn reductions_to_turn(body: &Body) -> Result<Body> {
    every_reduction_apart(body, &|l| !goes_up(l) || l.range.is_some())
}

/// `body` with every reduction over its range in the direction every read by its axis goes up in: `x[7 - k]` over
/// `0..8` is `x[k]`. Where some reads go up and some down whichever way it walks (a convolution as it is defined), it
/// is the one of the two bodies that stands first in the canonical order, read as the round leaves each. It counts its
/// trips from 0, and so does one around it whose way waits on it, so that neither body stands where a round left it.
/// How many reads go which way says nothing: a read spelled twice is one read. Each reduction goes its own way and walks its range at its own place, whichever
/// others its loop folds: each stands in a loop of its own, until the loops that walk alike are merged. So what is
/// repeated work does not wait on which reductions the source wrote in one loop: a minimum read at `k % 2` counts
/// its trips from 0 beside a sum read at `k`, which places its range at `i..5`.
pub fn canonical_directions(given: &Body) -> Result<Body> {
    let mut mixed = Vec::new();
    let apart = reductions_to_turn(given)?;
    let mut body = upward(&apart, &SimplifyCtx::empty(), &mut Vec::new(), &mut mixed)?;
    if !mixed.is_empty() {
        let role = roles(&both_ways(&body, &mixed)?, None);
        body = standing_first(body, &mixed, &role)?;
    }
    Ok(match body == apart {
        true => given.clone(),
        false => body,
    })
}

/// `body` with each reduction of `mixed`, an outer one ahead of those inside it, the way that stands first. Which way
/// one inside stands first may wait on the one around it, so the two ways of that one are compared with those inside
/// read both ways, which is the same however they were given. Where that ties, they are compared with the inside
/// decided under each.
fn standing_first(body: Body, mixed: &[Path], role: &Roles) -> Result<Body> {
    let Some((path, rest)) = mixed.split_first() else {
        return Ok(body);
    };
    let inside = rest.iter().take_while(|held| held.starts_with(path));
    let (inside, beside) = rest.split_at(inside.count());
    let (stmt, ctx) = at(&body, path);
    let other = replaced(&body, path, vec![turned(&stmt, &ctx)?]);
    let either = |body: &Body| standing(&both_ways(body, inside)?, path, role);
    let chosen = match either(&other)?.cmp(&either(&body)?) {
        Ordering::Less => standing_first(other, inside, role)?,
        Ordering::Greater => standing_first(body, inside, role)?,
        Ordering::Equal => {
            let one = standing_first(body, inside, role)?;
            let other = standing_first(other, inside, role)?;
            match standing(&other, path, role)? < standing(&one, path, role)? {
                true => other,
                false => one,
            }
        }
    };
    standing_first(chosen, beside, role)
}

/// Where a statement stands: the place of each block around it and then its own.
type Path = Vec<usize>;

/// The role of each buffer of a body.
type Roles = HashMap<Name, usize>;

/// `body` with each expression that reads the axis of a reduction of `mixed` the larger of what it is each way the
/// reduction walks. What role a buffer has is told by it: no role waits on a direction that is not decided yet, and
/// the roles of a body are read once.
fn both_ways(body: &Body, mixed: &[Path]) -> Result<Body> {
    let mut body = body.clone();
    for path in mixed {
        let Statement::Loop(l) = &*at(&body, path).0 else {
            continue;
        };
        let sigma = mirror(l, l.walk());
        let both = l.body.map_stmts(&mut |stmt| {
            Some(Statement::map_expressions(
                stmt,
                &mut |e| match e.reads(l.axis.name) {
                    true => Expression::binary(Operation::Maximum, e.clone(), e.substitute(&sigma)),
                    false => e.clone(),
                },
            ))
        });
        let both = Statement::Loop(Loop {
            body: both,
            ..l.clone()
        });
        body = replaced(&body, path, vec![Arc::new(both)]);
    }
    canonicalize_expressions(&body, &[], true)
}

/// `ends` less `at`, the bound of a range, spelled as a guard spells one: a bound is a smallest or a largest of
/// sides, and so is the difference: `4 - minimum(4, i + 1)` is `maximum(0, 3 - i)`.
fn from_end(ends: &Expression, at: &Expression) -> Expression {
    let turned = match at.operation() {
        Some((Operation::Minimum, _)) => Operation::Maximum,
        Some((Operation::Maximum, _)) => Operation::Minimum,
        _ => return Expression::binary(Operation::Subtract, ends.clone(), at.clone()),
    };
    let sides = at
        .children()
        .iter()
        .map(|side| from_end(ends, side))
        .collect();
    Expression::apply(turned, sides)
}

/// The axis of `l` as the coordinate a walk of `walk` the other way takes.
fn mirror(l: &Loop, walk: Range) -> HashMap<Name, Expression> {
    // The last value of the range less the place in it.
    let ends = Expression::binary(
        Operation::Subtract,
        Expression::binary(Operation::Add, walk.start, walk.end),
        Expression::int(1),
    );
    let axis = l.axis.name;
    let mirrored = Expression::binary(Operation::Subtract, ends, Expression::var(&axis));
    HashMap::from([(axis, mirrored)])
}

/// `body` with each reduction all of whose reads go down turned. The ones with reads both ways, and the ones whose axis
/// only a test reads, join `mixed`. So does one around one of them whose range reads its axis: turned, that one may
/// read by it the other way.
fn upward(body: &Body, ctx: &SimplifyCtx, path: &mut Path, mixed: &mut Vec<Path>) -> Result<Body> {
    let mut place = 0;
    body.try_map_each(&mut |stmt| {
        path.push(place);
        place += 1;
        let mut stmt = stmt.clone();
        let first = mixed.len();
        let mut walks = false;
        if let Statement::Loop(l) = &*stmt
            && l.is_reduce()
            // One trip goes no way. Its axis is a number, which a turned read would take for a place past it.
            && inner_ctx(ctx, &stmt).ranges.get(&l.axis.name).is_none_or(|at| at.lo < at.hi)
            // It folds one value every trip, whichever way it walks.
            && reads_running(&l.body, l.axis.name, &inner_ctx(ctx, &stmt))
            && walks_freely(&stmt)
        {
            walks = true;
            match ways(&l.body, l.axis.name) {
                (false, true) => stmt = turned(&stmt, ctx)?,
                // Its range stands where the places it reads are, as a turned one does, wherever a round left it.
                (true, false) => stmt = placed(&stmt, ctx)?,
                // No place it reads says where its range stands: it counts its trips from 0.
                _ => {
                    stmt = from_zero(&stmt, ctx)?;
                    mixed.push(path.clone());
                }
            }
        }
        let nested = stmt.nested();
        if let [child] = &nested[..] {
            let child = upward(child, &inner_ctx(ctx, &stmt), path, mixed)?;
            stmt = with_bodies(&stmt, vec![child]);
        }
        // Which way its reads go waits on a loop inside it that is read both ways and whose range reads its axis: it is
        // read both ways too, and counts its trips from 0, however that loop was given.
        if walks
            && (mixed[first..].iter())
                .any(|held| held != path && ranged_by(&stmt, &held[path.len()..]))
        {
            stmt = from_zero(&stmt, ctx)?;
            mixed.insert(first, path.clone());
        }
        path.pop();
        Ok(stmt)
    })
}

/// The loop `stmt` with its trips counted from 0, unless its axis is a window's.
fn from_zero(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        return Ok(stmt.clone());
    };
    let start = l.walk().start;
    if l.axis.window.is_some() || start.int_literal() == Some(0) {
        return Ok(stmt.clone());
    }
    moved(
        stmt,
        &Expression::apply(Operation::Negative, vec![start]),
        ctx,
    )
}

/// Whether the loop at `place` in the body of the loop `stmt` walks a range that reads the axis of `stmt`.
fn ranged_by(stmt: &Arc<Statement>, place: &[usize]) -> bool {
    let (Statement::Loop(l), Statement::Loop(inner)) = (&**stmt, &*at(&stmt.nested()[0], place).0)
    else {
        return false;
    };
    let walk = inner.walk();
    walk.start.reads(l.axis.name) || walk.end.reads(l.axis.name)
}

/// Whether every reduction of `l` goes up already: each expression that reads the axis is a place that goes up with it.
fn goes_up(l: &Loop) -> bool {
    let axis = l.axis.name;
    let tested = |e: &Expression| {
        (e.subterms().iter()).any(|e| matches!(&**e, Expr::Ternary(test, ..) if test.reads(axis)))
    };
    let placed = |stmt: &Statement| match stmt {
        Statement::Load(load) => !load.index.iter().any(tested),
        Statement::Call(call) => !call.args.iter().any(tested),
        Statement::Recur(recur) => !recur.args.iter().any(tested),
        _ => !stmt.expressions().iter().any(|e| e.reads(axis)),
    };
    !ways(&l.body, axis).1 && run(&l.body).iter().all(|stmt| placed(stmt))
}

/// Whether a statement of `body` that runs reads `axis` ([`run`]): a loop that takes no trip reads it by its range
/// alone.
fn reads_running(body: &Body, axis: Name, ctx: &SimplifyCtx) -> bool {
    body.stmts().iter().any(|stmt| {
        let shell = with_bodies(stmt, stmt.nested().iter().map(|_| Body::empty()).collect());
        let dead = matches!(&**stmt, Statement::Loop(l) if l.walk().is_empty(ctx));
        let inner = inner_ctx(ctx, stmt);
        free_names(&shell).contains(&axis)
            || !dead
                && stmt
                    .nested()
                    .iter()
                    .any(|child| reads_running(child, axis, &inner))
    })
}

/// The statements of `body` that run, nested ones included: none inside a loop that takes no trip at any point of the
/// loops of `body`. A read there reads nothing, so it says nothing of the way a loop around it goes.
fn run(body: &Body) -> Vec<Arc<Statement>> {
    fn walk(body: &Body, ctx: &SimplifyCtx, out: &mut Vec<Arc<Statement>>) {
        for stmt in body.stmts() {
            if matches!(&**stmt, Statement::Loop(l) if l.walk().is_empty(ctx)) {
                continue;
            }
            out.push(stmt.clone());
            let inner = inner_ctx(ctx, stmt);
            stmt.nested()
                .iter()
                .for_each(|child| walk(child, &inner, out));
        }
    }
    let mut out = Vec::new();
    walk(body, &SimplifyCtx::empty(), &mut out);
    out
}

/// Whether some read of `body` goes up with `axis`, and whether some read goes down.
fn ways(body: &Body, axis: Name) -> (bool, bool) {
    /// What a test asks says where a read is taken and not which way it goes.
    fn look(e: &Expression, axis: Name, up: bool, out: &mut (bool, bool)) {
        match &**e {
            Expr::Var(name) if *name == axis && up => out.0 = true,
            Expr::Var(name) if *name == axis => out.1 = true,
            Expr::Ternary(_, one, other) => {
                look(one, axis, up, out);
                look(other, axis, up, out);
            }
            _ => {
                let role = e.operation().and_then(|(op, _)| op.info().affine);
                for (place, child) in e.children().iter().enumerate() {
                    let turns = match role {
                        Some(AffineRole::Negation) => true,
                        Some(AffineRole::Difference) => place == 1,
                        Some(AffineRole::Scale) => {
                            let by = &e.children()[1 - place];
                            by.int_literal().is_some_and(|by| by < 0)
                        }
                        _ => false,
                    };
                    look(child, axis, up != turns, out);
                }
            }
        }
    }
    let mut out = (false, false);
    for stmt in run(body) {
        let index = match &*stmt {
            Statement::Load(load) => &load.index,
            Statement::Call(call) => &call.args,
            Statement::Recur(recur) => &recur.args,
            _ => continue,
        };
        for e in index.iter() {
            look(e, axis, true, &mut out);
        }
    }
    out
}

/// `stmt`, a reduction, over its range the other way, the part of the axis it walks being the places it reads:
/// `x[5 - k]` over `6 - i..6` is `x[k]` over `0..i`.
fn turned(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        return Ok(stmt.clone());
    };
    // A range a guard bounds stands at the smallest or largest of sides, which a turn over the range would put in every
    // read. Reads that all go down turn over the axis there, so the range stands mirrored in it and no read carries its
    // bounds: `0..minimum(4, i + 1)` of 4 read at `3 - k` is `maximum(0, 3 - i)..4` read at `k`. One that reads both
    // ways counts its trips from 0 and turns over them.
    let down = ways(&l.body, l.axis.name) == (false, true);
    let guarded = |at: &Expression| {
        matches!(
            at.operation(),
            Some((Operation::Minimum | Operation::Maximum, _))
        )
    };
    let (stmt, sigma) = match (&l.range, &l.axis.window) {
        (Some((start, end)), None) if down && (guarded(start) || guarded(end)) => {
            let whole = Range::whole(&l.axis);
            let ends = Expression::binary(Operation::Add, whole.start, whole.end);
            let flipped = Loop {
                range: Some((from_end(&ends, end), from_end(&ends, start))),
                ..l.clone()
            };
            (
                Arc::new(Statement::Loop(flipped)),
                mirror(l, Range::whole(&l.axis)),
            )
        }
        _ => (stmt.clone(), mirror(l, l.walk())),
    };
    let read = read_at(&Body::new(vec![stmt]), &sigma);
    let read = simplify_stmt(&read.stmts()[0], ctx)?;
    placed(&read, ctx)
}

/// `stmt`, a reduction over a range whose reads all go up, over the range where the places it reads by its axis are
/// the axis: `x[k + i]` over `0..4 - i` is `x[k]` over `i..4`, where that range stays inside the axis; where it
/// leaves the axis the range stays as it was given, so the copies of one loop at several places stay one copy. Where
/// its reads stand apart from the axis by more than one sum, or some read is no sum, it counts its trips from 0, so
/// where the range was given decides nothing. A range a guard bounds is the one left to where it was given: with one
/// read at its place it stays.
fn placed(read: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let Statement::Loop(l) = &**read else {
        return Ok(read.clone());
    };
    if l.range.is_none() || ways(&l.body, l.axis.name) != (true, false) {
        return Ok(read.clone());
    }
    let pasts = pasts(l, ctx);
    let Some(first) = pasts.first() else {
        return Ok(read.clone());
    };
    // What the loops around do not say it stays inside of may be no coordinate, or past the axis.
    let inside = |l: &Loop| {
        let Range { start, end } = l.walk();
        let holds = |low: Expression, high: Expression| {
            let test = Expression::binary(Operation::LessEqual, low, high).simplify(ctx);
            test.map(|test| test.is_truthy())
        };
        Ok(holds(Expression::int(0), start)? && holds(end, l.axis.extent.expression.clone())?)
    };
    if let Some(past) = first
        .as_ref()
        .filter(|_| pasts.iter().all(|past| past == first))
    {
        if past.int_literal() == Some(0) {
            return Ok(read.clone());
        }
        let moved = moved(read, past, ctx)?;
        return Ok(match &*moved {
            Statement::Loop(l) if inside(l)? => moved,
            _ => read.clone(),
        });
    }
    let start = l.walk().start;
    // A range a guard bounds counted from 0 would carry the guard into every read: it stays where one read is at its
    // place, as a turned one does.
    let guarded = (pasts.iter().flatten()).any(|past| past.int_literal() == Some(0))
        && [&start, &l.walk().end].into_iter().any(|at| {
            matches!(
                at.operation(),
                Some((Operation::Minimum | Operation::Maximum, _))
            )
        });
    if l.axis.window.is_some() || start.int_literal() == Some(0) || guarded {
        return Ok(read.clone());
    }
    moved(
        read,
        &Expression::apply(Operation::Negative, vec![start]),
        ctx,
    )
}

/// `stmt`, a reduction over a range, over the range that stands `by` further along its axis.
fn moved(stmt: &Arc<Statement>, by: &Expression, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let of = |op, one| Expression::binary(op, one, by.clone());
    let back = |axis: &Arc<Axis>| of(Operation::Subtract, Expression::var(&axis.name));
    let sigma = (stmt.bound_axes().into_iter()).map(|axis| (axis.name, back(&axis)));
    let read = read_at(&Body::new(vec![stmt.clone()]), &sigma.collect());
    let Statement::Loop(l) = &*read.stmts()[0] else {
        return Ok(stmt.clone());
    };
    let Range { start, end } = l.walk();
    let moved = Loop {
        range: Some((of(Operation::Add, start), of(Operation::Add, end))),
        ..l.clone()
    };
    simplify_stmt(&Arc::new(Statement::Loop(moved)), ctx)
}

/// How far past the axis of `l` each place it reads by the axis stands, `None` for one that is no whole multiple of it.
fn pasts(l: &Loop, ctx: &SimplifyCtx) -> Vec<Option<Expression>> {
    let axis = l.axis.name;
    // A read inside an inner loop may stand past the axis by that loop's own axis, which means nothing where the range
    // stands: moved by it, the inner loop would read its axis in its own range.
    let outside: HashSet<Name> = free_names(&Statement::Loop(l.clone()))
        .into_iter()
        .collect();
    let past = |e: &Expression| {
        let (from, by) = affine_form(e, &|name| name == axis)?;
        let by = *by.get(&axis).filter(|by| **by != 0)? as f64;
        let mut from = affine_terms(&from, ExprClass::Index);
        from.offset /= by;
        from.terms.iter_mut().for_each(|(times, _)| *times /= by);
        let whole = from.offset.fract() == 0.0;
        if !whole || from.terms.iter().any(|(times, _)| times.fract() != 0.0) {
            return None;
        }
        let past = affine_sum(from, &|name| Key::Str(*name))
            .simplify(ctx)
            .ok()?;
        past.free_vars()
            .iter()
            .all(|name| outside.contains(name))
            .then_some(past)
    };
    let mut pasts = Vec::new();
    for stmt in l.body.iter_stmts() {
        let index = match &*stmt {
            Statement::Load(load) => &load.index,
            Statement::Call(call) => &call.args,
            Statement::Recur(recur) => &recur.args,
            _ => continue,
        };
        pasts.extend(index.iter().filter(|e| e.reads(axis)).map(past));
    }
    pasts
}

/// The statement at `path`, and what is known there.
fn at(body: &Body, path: &[usize]) -> (Arc<Statement>, SimplifyCtx) {
    let mut stmt = body.stmts()[path[0]].clone();
    let mut ctx = SimplifyCtx::empty();
    for place in &path[1..] {
        ctx = inner_ctx(&ctx, &stmt);
        stmt = stmt.nested()[0].stmts()[*place].clone();
    }
    (stmt, ctx)
}

/// Where the canonical order would stand the reduction of `body` at `path`: one whose reads all go up ahead of one with
/// reads both ways, and that ahead of one whose reads all go down. Between two of a kind by what it computes with each buffer its
/// role, and then with each buffer its name. The statement is read as the normal form spells it: a choice of two that
/// asks `0 == 1 - k` once its reduction is turned asks `1 == k`, which the simplifier turns to `k == 0` and the sides
/// with it.
fn standing(body: &Body, path: &[usize], role: &Roles) -> Result<(usize, [Key; 2])> {
    // Each way is read as the steps of the round that spell a body leave it: one body, however it was spelled. Each
    // spells a read under what it knows: the range step a one-trip axis by its value, the simplification a test anew,
    // and demand an index under what its readers say. A way read under less stands first one round and not the next.
    let spelled = |body: &Body| -> Result<Body> {
        let body = simplify_body(&canonical_ranges(body)?)?;
        let body = canonicalize_expressions(&body, &[], true)?;
        canonicalize_expressions(&simplify_under_demand(&body)?, &[], true)
    };
    let body = canonicalize_expressions(body, &[], true)?;
    let body = until_final(
        spelled(&body)?,
        "the spelling of a reduction's way",
        |body| {
            let next = spelled(body)?;
            Ok((next != *body).then_some(next))
        },
    )?;
    let kind = match &*at(&body, path).0 {
        Statement::Loop(l) => match ways(&l.body, l.axis.name) {
            (true, false) => 0,
            (false, true) => 2,
            _ => 1,
        },
        _ => 0,
    };
    let by_role = role_key(role);
    let tree = |numbering: &Numbering| {
        let mut here = (body.clone(), body.at(path[0]));
        for place in &path[1..] {
            let inner = here.1.stmt().nested()[0].clone();
            let next = inner.at(*place);
            here = (inner, next);
        }
        Key::Num(numbering.statement(&here.1))
    };
    Ok((
        kind,
        [
            tree(&value_numbers(&body, &by_role, Chains::Flat)),
            tree(&value_numbers(&body, &spelled_key, Chains::Flat)),
        ],
    ))
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    fn normal(source: &str) -> String {
        text(&normalize_body(&body(source)).unwrap())
    }

    #[test]
    fn a_ranged_loop_reads_back_and_settles() {
        let given = "for a0 in 0..8:\n  for a1 in 0..a0 + 1 of 8:\n    in0 = load X[a0, a1]\n    acc0 <- add(acc0, in0) over a1\n  O[a0] = acc0";
        assert_eq!(normal(given), given);
    }

    #[test]
    fn a_range_that_is_the_whole_axis_is_no_range() {
        let given = "
      for i in 0..8:
        for k in 0..8 of 8:
          x = load X[i, k]
          s <- add(s, x) over k
        O[i] = s
            ";
        assert!(
            normal(given).contains("for a1 in 0..8:"),
            "{}",
            normal(given)
        );
    }

    /// A total read or stored while it runs is every total on the way: its loop is not turned, and takes every trip.
    #[test]
    fn a_total_read_while_it_runs_keeps_its_loop() {
        for read in [
            "    O[i, k] = s",
            "    y = load Y[k]\n    p = s * y\n    t <- add(t, p) over k",
        ] {
            let after = if read.contains('t') {
                "\n  P[i] = t"
            } else {
                ""
            };
            let of = |value: &str| {
                let form = normal(&format!(
                    "for i in 0..4:\n  for k in 0..6:\n{value}\n    s <- add(s, x) over k\n{read}{after}"
                ));
                assert!(form.contains("for a1 in 0..6:"), "{form}");
                form
            };
            let down = of("    x = load X[i, 5 - k]");
            assert!(down.contains("load X[a0, -a1 + 5]"), "{down}");
            let guarded = of(
                "    v = load X[i, k]\n    let zero = 0.0\n    x = select:\n      v when k < 3\n      zero when true",
            );
            assert!(guarded.contains("when a1 < 3"), "{guarded}");
        }
    }

    #[test]
    fn a_static_end_narrows_the_extent_too() {
        let given = "
      for i in 0..8:
        for k in 2..6 of 8:
          x = load X[i, k]
          s <- add(s, x) over k
        O[i] = s
            ";
        assert!(
            normal(given).contains("for a1 in 2..6:"),
            "{}",
            normal(given)
        );
    }

    /// The one trip a guard takes off the end of the last row is a bound as any other: the mask of two rows.
    #[test]
    fn a_guard_that_takes_off_one_trip_is_a_range() {
        let masked = |test: &str| {
            normal(&format!(
                "for i in 0..2:\n  for k in 0..2:\n    x = load X[i, k]\n    let f32 w = -inf\n    v = select:\n      w when {test}\n      x when true\n    s <- maximum(s, v) over k\n  O[i] = s"
            ))
        };
        let row = masked("i < k");
        assert!(row.contains("for a1 in 0..a0 + 1 of"), "{row}");
        assert_eq!(masked("i + 1 == k"), row);
    }

    /// An equality the ranges make a bound is one whichever branch of the choice holds the neutral value: the one live
    /// cell of a maximum is its range, whether the cell is the first trip or the last (seed 21171).
    #[test]
    fn an_equality_on_the_axis_is_a_bound_on_either_branch() {
        let one = |test: &str, first: &str, last: &str| {
            normal(&format!(
                "for i in 0..4:\n  for k in 0..2:\n    f32 x = load X[i + k, k]\n    let f32 w = -inf\n    v = select:\n      {first} when {test}\n      {last} when true\n    s <- maximum(s, v) over k\n  O[i] = s"
            ))
        };
        let first = one("0 == k", "x", "w");
        assert!(!first.contains("select"), "{first}");
        assert_eq!(one("0 < k", "w", "x"), first);
        let last = one("1 == k", "x", "w");
        assert!(!last.contains("select"), "{last}");
        assert_eq!(one("k < 1", "w", "x"), last);
    }

    /// Of two values each way turns a test into the other, and the choice by it: whichever way the source walks them, one
    /// is first.
    #[test]
    fn a_reduction_of_two_values_under_a_test_walks_one_way() {
        let of = |index: &str| {
            normal(&format!(
                "for i in 0..4:\n  for k in 0..2:\n    for l in 0..4:\n      x = load X[i, ({index}) / 2]\n      m <- maximum(m, x) over l\n    s <- add(s, m) over k\n  O[i] = s"
            ))
        };
        assert_eq!(of("0 == k ? l : 0"), of("0 == k ? 0 : l"));
    }

    /// One sum under a guard, walked up and down.
    #[test]
    fn a_guarded_sum_is_one_form_up_and_down() {
        let summed = |at: &str, test: &str| {
            normal(&format!(
                "for i in 0..3:\n  for k in 0..6:\n    x = load X[2 * ({at})]\n    let zero = 0.0\n    m = select:\n      x when {test}\n      zero when true\n    s <- add(s, m) over k\n  O[i] = s"
            ))
        };
        let row = summed("k", "k < i");
        assert!(row.contains("in 0..p0 of 2:"), "{row}");
        assert_eq!(row, summed("5 - k", "5 - k < i"));
        let past = summed("k", "i <= k");
        assert!(past.contains("in p0..6:"), "{past}");
        assert_eq!(past, summed("5 - k", "i <= 5 - k"));
        // Where one read goes up and one down, neither says where the range stands.
        let both = |at: &str| {
            normal(&format!(
                "for i in 0..3:\n  for k in 0..4:\n    x = load X[2 * ({at})]\n    y = load Y[3 - ({at}), i]\n    z = x * y\n    let zero = 0.0\n    m = select:\n      z when {at} < 2\n      zero when true\n    s <- add(s, m) over k\n  O[i] = s"
            ))
        };
        assert_eq!(both("k"), both("3 - k"));
    }

    /// A reduction that folds nothing where a bound on its axis fails runs over what the bound leaves, and any other
    /// test stays. One that folds another value there runs over its whole axis.
    #[test]
    fn a_guard_on_the_axis_of_a_reduction_is_its_range() {
        let guarded = |op: &str, other: &str, test: &str, flipped: bool| {
            let (first, last) = if flipped { ("w", "x") } else { ("x", "w") };
            normal(&format!(
                "for i in 0..8:\n  for k in 0..8:\n    f32 x = load X[i, k]\n    let f32 w = {other}\n    v = select:\n      {first} when {test}\n      {last} when true\n    s <- {op}(s, v) over k\n  O[i] = s"
            ))
        };
        let ranged = |op: &str, range: &str| {
            normal(&format!(
                "for i in 0..8:\n  for k in {range} of 8:\n    f32 x = load X[i, k]\n    s <- {op}(s, x) over k\n  O[i] = s"
            ))
        };
        for (op, nothing) in [("add", "0.0"), ("maximum", "-inf"), ("minimum", "inf")] {
            let row = ranged(op, "0..i + 1");
            assert_eq!(guarded(op, nothing, "k <= i", false), row);
            assert_eq!(guarded(op, nothing, "i < k", true), row);
            let past = ranged(op, "i + 1..8");
            assert_eq!(guarded(op, nothing, "i < k", false), past);
            assert_eq!(
                guarded(op, nothing, "k < 4 && 2 <= k", false),
                ranged(op, "2..4")
            );
            let other = guarded(op, nothing, "k <= i && 2 <= i", false);
            assert!(other.contains("a1 in 0..a0 + 1 of 8:"), "{other}");
            assert!(other.contains("when a0 < 2"), "{other}");
            assert_eq!(
                guarded(op, nothing, "k < 2 || i < k", true),
                ranged(op, "2..i + 1")
            );
            // The end may be any integer of coordinates.
            let row = "(1 <= i ? i : 0)";
            for end in ["i / 2", "i % 4", row] {
                let shorter = guarded(op, nothing, &format!("k < {end} + 1"), false);
                assert_eq!(shorter, ranged(op, &format!("0..{end} + 1")));
            }
            let own = guarded(op, nothing, "k < k / 2 + i", false);
            assert!(
                own.contains("a2 in 0..minimum(2, a0 - a1) of 2 seed=false:"),
                "{own}"
            );
            let kept = guarded(op, "0.5", "k <= i", false);
            assert!(kept.contains("a1 in 0..8:"), "{kept}");
        }
    }

    /// Causal attention is one form whether its scores are filled with minus infinity past the row, take a mask of minus
    /// infinity added, or its loops stop at the row.
    #[test]
    fn a_causal_softmax_is_one_form_however_it_is_masked() {
        let attention = |range: &str, masked: &str| {
            let scores = format!(
                "  for k in {range}:\n    f32 x = load X[i, k]\n    let f32 low = -inf\n    let f32 none = 0.0\n{masked}\n"
            );
            normal(&format!(
                "for i in 0..8:\n{scores}    m <- maximum(m, y) over k\n{scores}    e = exp(y - m)\n    s <- add(s, e) over k\n{scores}    e = exp(y - m)\n    q = e / s\n    f32 v = load V[k]\n    p = q * v\n    r <- add(r, p) over k\n  O[i] = r"
            ))
        };
        let filled = attention(
            "0..8",
            "    y = select:\n      low when i < k\n      x when true",
        );
        let mask = "    h = select:\n      none when k <= i\n      low when true\n    y = h + x";
        assert_eq!(attention("0..8", mask), filled);
        assert_eq!(attention("0..i + 1 of 8", "    y = copy(x)"), filled);
        assert!(!filled.contains("inf"), "{filled}");
    }

    #[test]
    fn a_reduction_walks_the_way_its_reads_go_up() {
        let walked = |range: &str, read: &str, weight: &str| {
            normal(&format!(
                "for i in 0..8:\n  for k in {range}:\n    x = load X[{read}]\n    w = load W[{weight}]\n    p = x * w\n    s <- add(s, p) over k\n  O[i] = s"
            ))
        };
        let up = walked("0..4", "i + k", "k");
        assert!(up.contains("load X[a0 + a1]"), "{up}");
        assert_eq!(walked("0..4", "i + 3 - k", "3 - k"), up);
        // Part of an axis is walked from its other end.
        let part = walked("0..i + 1 of 8", "k", "k");
        assert_eq!(walked("0..i + 1 of 8", "i - k", "i - k"), part);
        // A convolution as it is defined reads both ways: one of its two spellings is the form of both.
        let both = walked("0..i + 1 of 8", "i - k", "k");
        assert_eq!(walked("0..i + 1 of 8", "k", "i - k"), both);
        // A test says nothing of the way.
        let tested = walked("0..4", "k < 3 ? k : 0", "k");
        assert!(tested.contains("[a0 < 3 ? a0 : 0]"), "{tested}");
    }

    /// A convolution over the taps a row has, from the newest tap or from the oldest: the range turns over the axis.
    #[test]
    fn a_ranged_convolution_is_one_form_from_either_end() {
        let newest = normal(
            "for t in 0..64:\n  for k in 0..minimum(4, t + 1) of 4:\n    w = load W[3 - k]\n    x = load X[t - k]\n    y = w * x\n    s <- add(s, y) over k\n  O[t] = s",
        );
        let oldest = normal(
            "for t in 0..64:\n  for k in maximum(0, 3 - t)..4:\n    w = load W[k]\n    x = load X[t + k - 3]\n    y = w * x\n    s <- add(s, y) over k\n  O[t] = s",
        );
        assert!(oldest.contains("load W[a1]"), "{oldest}");
        assert_eq!(newest, oldest);
    }

    #[test]
    fn a_choice_of_two_under_a_reduction_that_reads_both_ways_is_one_choice() {
        let walked = |first: &str, test: &str, second: &str, weight: &str| {
            normal(&format!(
                "for i in 0..6:\n  for k in 0..2:\n    x = load X[{first}]\n    n = -(x)\n    y = load Y[{second}]\n    c = select:\n      n when {test}\n      y when true\n    z = load Z[{weight}, i]\n    p = c * z\n    s <- maximum(s, p) over k\n  O[i] = s"
            ))
        };
        let one = walked("k", "1 <= k", "1 - k", "k");
        assert_eq!(walked("1 - k", "k < 1", "k", "1 - k"), one);
    }

    #[test]
    fn each_reduction_of_a_loop_walks_its_own_way() {
        let walked = |read: &str| {
            normal(&format!(
                "for i in 0..6:\n  for k in 0..4:\n    x = load X[{read}]\n    s <- add(s, x) over k\n    y = load Y[k / 2, k]\n    z = load Z[5 - k, 2 * i]\n    p = y * z\n    t <- add(t, p) over k\n  v = s - t\n  O[i] = v"
            ))
        };
        assert_eq!(walked("i + 3 - k"), walked("i + k"));
    }
}
