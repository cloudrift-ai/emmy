//! The range step: every range a loop states takes its canonical spelling.
//!
//! A reduce loop that folds only part of its axis states the part as its range (`for a4 in 0..a0 + 2 of 62`): the
//! split writes each block so, the roll each step of a loop that grows, and causal attention the keys a row folds.
//! [`canonical_ranges`] simplifies the bounds under the loops around them, drops a range that is the whole axis,
//! and shortens a static extent no trip reaches.
//!
//! The trips of a reduction are taken in no order, so it walks its range either way: [`canonical_directions`] walks it
//! upward. A total read while it runs is read trip by trip, so its loop keeps its way and its range.

use std::collections::HashMap;
use std::sync::Arc;

use super::canonical::{
    affine_sum, affine_terms, compared_integers, stand_ins, stood_for, with_stand_ins,
};
use super::copies::{read_at, replaced};
use super::definitions::fresh;
use super::siblings::every_reduction_apart;
use super::{canonicalize_expressions, inner_ctx, simplify_stmt, with_bodies, without_accum};
use crate::axis::{Axis, Dim, Range};
use crate::body::Body;
use crate::elementwise::{AffineRole, Operation};
use crate::expr::{
    Constraint, Expr, ExprClass, Expression, IntegerPolyhedron, SimplifyCtx, affine_form,
};
use crate::numbering::{
    Chains, Key, Numbering, role_key, roles, spelled_key, statement_tree, value_numbers,
};
use crate::statement::*;
use crate::{Name, Result};

/// `l` over the canonical spelling of its range under `ctx`: no range when it is the whole axis, and the extent the
/// least bound the analysis proves of the end, where that is below what the extent states.
fn over(l: &Loop, ctx: &SimplifyCtx) -> Result<Loop> {
    let range = l.walk();
    let range = Range {
        start: range.start.simplify(ctx)?,
        end: range.end.simplify(ctx)?,
    };
    let whole = range.start.int_literal() == Some(0) && range.end == l.axis.extent.expression;
    let mut axis = l.axis.clone();
    let reached = range.interval(ctx).hi + 1;
    if !whole
        && let Some(stated) = l.axis.extent.as_static()
        && reached >= 1
        && reached < i128::from(stated)
    {
        axis = Arc::new(Axis {
            name: l.axis.name,
            extent: Dim::static_(reached as i64),
            window: l.axis.window.clone(),
        });
    }
    Ok(Loop {
        axis,
        range: (!whole).then_some((range.start, range.end)),
        ..l.clone()
    })
}

/// `body` with every range in its canonical spelling. A loop that states no range is left as it is: its extent is
/// its spelling.
pub fn canonical_ranges(body: &Body) -> Result<Body> {
    each_loop(body, &SimplifyCtx::empty(), &|_, l, ctx| {
        l.range.is_some().then(|| over(l, ctx)).transpose()
    })
}

/// What a rule makes of a loop under the ranges around it, where it makes another of it.
type OfLoop<'a> = &'a dyn Fn(&Arc<Statement>, &Loop, &SimplifyCtx) -> Result<Option<Loop>>;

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
    let values = given.definitions();
    let apart = every_reduction_apart(given, &guarded)?;
    let bounded = each_loop(&apart, &SimplifyCtx::empty(), &|stmt, l, ctx| {
        let folds = l.body.writes().is_empty() && read_at_its_end(stmt);
        let coordinate = |name| !values.contains_key(&name);
        let left = || trips_left(l, &inner_ctx(ctx, stmt), &literals, &coordinate);
        Ok(folds.then(left).flatten())
    })?;
    Ok(match bounded == apart {
        true => given.clone(),
        false => bounded,
    })
}

/// Whether what the loop `stmt` folds is read after its last trip alone. A total that is read or stored while the loop
/// runs is every total on the way: the loop keeps its order and its trips.
fn read_at_its_end(stmt: &Arc<Statement>) -> bool {
    let axes = stmt.bound_axes();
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
/// it.
fn trips_left(
    l: &Loop,
    ctx: &SimplifyCtx,
    literals: &HashMap<Name, f64>,
    coordinates: &dyn Fn(Name) -> bool,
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
    let nothing = |branch: &SelectBranch| literals.get(&branch.value) == Some(&neutral);
    let [first, last] = &select.branches[..] else {
        return None;
    };
    if l.step.is_some() || !last.select.is_truthy() {
        return None;
    }
    // Any other integer of coordinates a bound compares with the axis is told by name, as a coordinate is.
    let mut compared = Vec::new();
    let mut tests = first.select.chain(Operation::LogicalOr);
    if nothing(first) {
        tests = tests.into_iter().map(|test| as_bound(test, ctx)).collect();
    }
    for test in &tests {
        compared_integers(test, &|name| coordinates(name).then_some(0), &mut compared);
    }
    compared.retain(|(integer, _)| !integer.reads(axis));
    let stands = stand_ins(compared, first.select.free_vars());
    let either = |one, other| Expression::binary(Operation::LogicalOr, one, other);
    let guard = with_stand_ins(&tests.into_iter().reduce(either)?, &stands);
    let stood = stood_for(&stands);
    let coordinates = &|name| coordinates(name) || stood.contains_key(&name);
    let (folds, bounds, mut rest) = match (nothing(first), nothing(last)) {
        (false, true) => {
            let (held, rest) = IntegerPolyhedron::of(&guard, coordinates);
            (first.value, held.constraints().to_vec(), rest)
        }
        // Folding nothing where one of some bounds holds is folding where each fails.
        (true, false) => {
            let fails = |test: Expression| match &Constraint::of(&test, coordinates)?.failures()[..]
            {
                [one] => Some(one.clone()),
                _ => None,
            };
            let tests = guard.chain(Operation::LogicalOr).into_iter();
            (last.value, tests.map(fails).collect::<Option<_>>()?, vec![])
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
    if !bounded {
        return None;
    }
    let mut out = stmts.to_vec();
    let mut value = folds;
    let all = |all, test| Expression::binary(Operation::LogicalAnd, all, test);
    if let Some(select) = rest.into_iter().reduce(all) {
        value = fresh(read, &mut l.body.defined().iter().copied().collect());
        let first = SelectBranch {
            value: folds,
            select: select.substitute(&stood),
        };
        let left = Select {
            name: value,
            branches: vec![first, last.clone()].into(),
        };
        out.insert(at, Arc::new(Statement::Select(left)));
    }
    let place = out.iter().position(|stmt| Arc::ptr_eq(stmt, &stmts[at]))?;
    out[place] = Arc::new(Statement::Accum(Accum {
        value: Expression::var(&value),
        ..accum.clone()
    }));
    Some(Loop {
        range: Some((start.substitute(&stood), end.substitute(&stood))),
        body: l.body.rebuilt(out),
        ..l.clone()
    })
}

// --- which way a reduction walks --------------------------------------------------------------------------

/// `body` with every reduction over its range in the direction every read by its axis goes up in: `x[7 - k]` over
/// `0..8` is `x[k]`. Where some reads go up and some down whichever way it walks (a convolution as it is defined), it
/// is the one of the two bodies that stands first in the canonical order. How many reads go which way says nothing: a
/// read spelled twice is one read. Each reduction goes its own way, whichever others its loop folds: one that goes
/// another way than the rest stands in a loop of its own, until the loops are merged.
pub fn canonical_directions(given: &Body) -> Result<Body> {
    let mut mixed = Vec::new();
    let apart = every_reduction_apart(given, &|l| !goes_up(l))?;
    let body = upward(&apart, &SimplifyCtx::empty(), &mut Vec::new(), &mut mixed)?;
    let body = match mixed.is_empty() {
        true => body,
        false => {
            let role = roles(&both_ways(&body, &mixed)?, None);
            standing_first(body, &mixed, &role)?
        }
    };
    Ok(match body == apart {
        true => given.clone(),
        false => body,
    })
}

/// `body` with each reduction of `mixed`, an outer one ahead of those inside it, the way that stands first. One inside
/// that an expression reads by both axes ([`read_together`]) goes another way under each way of the outer: the two ways
/// are compared with it decided under each. Any other goes one way whichever the outer goes, and is decided first.
fn standing_first(mut body: Body, mixed: &[Mixed], role: &Roles) -> Result<Body> {
    let Some(((path, ctx), rest)) = mixed.split_first() else {
        return Ok(body);
    };
    let (mut inside, beside) = held(path, rest);
    let outer = at(&body, path);
    let mut together = Vec::new();
    while let Some(((inner, _), more)) = inside.split_first() {
        let (group, others) = inside.split_at(1 + held(inner, more).0.len());
        match read_together(&outer, &at(&body, inner)) {
            true => together.extend_from_slice(group),
            false => body = standing_first(body, group, role)?,
        }
        inside = others;
    }
    let turned = replaced(&body, path, vec![turned(&at(&body, path), ctx)?]);
    let one = standing_first(body, &together, role)?;
    let other = standing_first(turned, &together, role)?;
    let first = match standing(&other, path, ctx, role)? < standing(&one, path, ctx, role)? {
        true => other,
        false => one,
    };
    standing_first(first, beside, role)
}

/// Of `mixed`, the reductions inside the one at `path`, which it starts with, and the others.
fn held<'a>(path: &Path, mixed: &'a [Mixed]) -> (&'a [Mixed], &'a [Mixed]) {
    let inside = mixed.iter().take_while(|(held, _)| held.starts_with(path));
    mixed.split_at(inside.count())
}

/// Whether an expression of `inner`, a loop inside the loop `outer`, reads the axis of `outer` beside one that `inner`
/// or a loop in it binds. The range of a loop is read beside the loop's own axis.
fn read_together(outer: &Arc<Statement>, inner: &Arc<Statement>) -> bool {
    let (outer, inner) = (outer.bound_axes(), Body::new(vec![inner.clone()]));
    let stmts = inner.iter_stmts();
    let bound: Vec<Name> = stmts
        .iter()
        .flat_map(|stmt| stmt.bound_axes())
        .map(|axis| axis.name)
        .collect();
    let reads = |e: &Expression, axes: &[Name]| axes.iter().any(|axis| e.reads(*axis));
    let outer: Vec<Name> = outer.iter().map(|axis| axis.name).collect();
    stmts.iter().any(|stmt| {
        let walks = !stmt.bound_axes().is_empty();
        let mut read = stmt.expressions().into_iter();
        read.any(|e| reads(&e, &outer) && (walks || reads(&e, &bound)))
    })
}

/// Where a statement stands: the place of each block around it and then its own.
type Path = Vec<usize>;

/// A reduction whose reads do not say which way it walks: where it stands, and what is known there.
type Mixed = (Path, SimplifyCtx);

/// The role of each buffer of a body.
type Roles = HashMap<Name, usize>;

/// `body` with each expression that reads the axis of a reduction of `mixed` the larger of what it is each way the
/// reduction walks. What role a buffer has is told by it: no role waits on a direction that is not decided yet, and
/// the roles of a body are read once.
fn both_ways(body: &Body, mixed: &[Mixed]) -> Result<Body> {
    let mut body = body.clone();
    for (path, _) in mixed {
        let Statement::Loop(l) = &*at(&body, path) else {
            continue;
        };
        let sigma = mirrored(l);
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

/// The axis of `l` as the coordinate its walk the other way takes.
fn mirrored(l: &Loop) -> HashMap<Name, Expression> {
    let walk = l.walk();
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
/// only a test reads, join `mixed`.
fn upward(body: &Body, ctx: &SimplifyCtx, path: &mut Path, mixed: &mut Vec<Mixed>) -> Result<Body> {
    let mut place = 0;
    body.try_map_each(&mut |stmt| {
        path.push(place);
        place += 1;
        let mut stmt = stmt.clone();
        if let Statement::Loop(l) = &*stmt
            && l.is_reduce()
            && l.step.is_none()
            && read_at_its_end(&stmt)
        {
            match ways(&l.body, l.axis.name) {
                (false, true) => stmt = turned(&stmt, ctx)?,
                (true, false) => {}
                // It folds one value every trip, whichever way it walks.
                (false, false) if !l.body.free().contains(&l.axis.name) => {}
                // No place it reads says where its range stands: it counts its trips from 0.
                _ => {
                    let start = l.walk().start;
                    if l.axis.window.is_none() && start.int_literal() != Some(0) {
                        let back = Expression::apply(Operation::Negative, vec![start]);
                        stmt = moved(&stmt, &back, ctx)?;
                    }
                    mixed.push((path.clone(), ctx.clone()));
                }
            }
        }
        let nested = stmt.nested();
        if let [child] = &nested[..] {
            let child = upward(child, &inner_ctx(ctx, &stmt), path, mixed)?;
            stmt = with_bodies(&stmt, vec![child]);
        }
        path.pop();
        Ok(stmt)
    })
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
    !ways(&l.body, axis).1 && l.body.iter_stmts().iter().all(|stmt| placed(stmt))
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
    for stmt in body.iter_stmts() {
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
    let read = read_at(&Body::new(vec![stmt.clone()]), &mirrored(l));
    let read = simplify_stmt(&read.stmts()[0], ctx)?;
    let Statement::Loop(l) = &*read else {
        return Ok(read);
    };
    match l.range.is_some() && ways(&l.body, l.axis.name) == (true, false) {
        true => read_past(l, ctx).map_or(Ok(read.clone()), |past| moved(&read, &past, ctx)),
        false => Ok(read),
    }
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

/// How far past the axis of `l` every place it reads by the axis stands; `None` where two stand apart.
fn read_past(l: &Loop, ctx: &SimplifyCtx) -> Option<Expression> {
    let axis = l.axis.name;
    let mut past: Option<Expression> = None;
    for stmt in l.body.iter_stmts() {
        let index = match &*stmt {
            Statement::Load(load) => &load.index,
            Statement::Call(call) => &call.args,
            Statement::Recur(recur) => &recur.args,
            _ => continue,
        };
        for e in index.iter().filter(|e| e.reads(axis)) {
            let (from, by) = affine_form(e, &|name| name == axis)?;
            let by = *by.get(&axis).filter(|by| **by != 0)? as f64;
            let mut from = affine_terms(&from, ExprClass::Index);
            from.offset /= by;
            from.terms.iter_mut().for_each(|(times, _)| *times /= by);
            let whole = from.offset.fract() == 0.0;
            if !whole || from.terms.iter().any(|(times, _)| times.fract() != 0.0) {
                return None;
            }
            let one = affine_sum(from, &|name| Key::Str(*name))
                .simplify(ctx)
                .ok()?;
            if past.as_ref().is_some_and(|past| *past != one) {
                return None;
            }
            past = Some(one);
        }
    }
    past
}

/// The statement at `path`.
fn at(body: &Body, path: &[usize]) -> Arc<Statement> {
    let stmt = body.stmts()[path[0]].clone();
    match &path[1..] {
        [] => stmt,
        inner => at(&stmt.nested()[0], inner),
    }
}

/// Where the canonical order would stand the statement of `body` at `path`: by what it computes with each buffer its
/// role, and then with each buffer its name. The statement is read as the normal form spells it: a choice of two that
/// asks `0 == 1 - k` once its reduction is turned asks `1 == k`, which the simplifier turns to `k == 0` and the sides
/// with it.
fn standing(body: &Body, path: &[usize], ctx: &SimplifyCtx, role: &Roles) -> Result<[Key; 2]> {
    let body = canonicalize_expressions(body, &[], true)?;
    let body = replaced(&body, path, vec![simplify_stmt(&at(&body, path), ctx)?]);
    let body = canonicalize_expressions(&body, &[], true)?;
    let by_role = role_key(role);
    let tree = |numbering: &Numbering| {
        let mut here = (body.clone(), body.at(path[0]));
        for place in &path[1..] {
            let inner = here.1.stmt().nested()[0].clone();
            let next = inner.at(*place);
            here = (inner, next);
        }
        Key::Num(statement_tree(numbering, &here.1, &mut HashMap::new()))
    };
    Ok([
        tree(&value_numbers(&body, &by_role, Chains::Flat)),
        tree(&value_numbers(&body, &spelled_key, Chains::Flat)),
    ])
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
        let masked = |rows: usize| {
            normal(&format!(
                "for i in 0..{rows}:\n  for k in 0..{rows}:\n    x = load X[i, k]\n    let f32 w = -inf\n    v = select:\n      w when i < k\n      x when true\n    s <- maximum(s, v) over k\n  O[i] = s"
            ))
        };
        for rows in [2, 3] {
            let row = masked(rows);
            assert!(row.contains("for a1 in 0..a0 + 1 of"), "{row}");
        }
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
            assert!(own.contains("a1 in 0..8:"), "{own}");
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

    #[test]
    fn two_reductions_one_inside_the_other_take_their_ways_together() {
        // The inner axis is read by a test alone, which reads the outer one too: each way of one has a way of the other.
        let one = normal(
            "for i in 0..4:
  for k in 0..4:
    for l in 0..2:
      a = load X[k / 2, 5 - k]
      b = load Y[0]
      c = select:
        a when l < k + 1
        b when true
      d = load Z[5 - i, 2 * i + 2]
      e = c * d
      s <- add(s, e) over l
    t <- maximum(t, s) over k
  O[i] = t",
        );
        assert_eq!(normal(&one), one);
    }
}
