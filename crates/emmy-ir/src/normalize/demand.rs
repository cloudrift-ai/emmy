//! The demand step: a value is simplified under the conditions it is read under.
//!
//! A select reads its first branch's value only where that branch's predicate holds, and what the value is computed
//! from is read only there too. So a predicate that holds wherever a value is read is true inside the value: an
//! index a scatter's lowering guards by the branch it feeds (`p ? i : 0`, so a read no branch takes stays inside its
//! buffer) is `i`, and a select nested in a branch tests only what the branch does not already say.
//!
//! What holds where a value is read is a set of points, not a spelling: the tests over coordinates are one integer
//! polyhedron, and a comparison inside the value is true where the polyhedron implies it and false where it refutes
//! it, however either is spelled. A test that is no constraint on coordinates is known by the conjunct it is.
//!
//! Who reads a value is asked of the whole body first, so a reader in a scope below counts as one beside it, and the
//! order of two loops does not decide what a value between them is read under.
//!
//! A pure value takes the simpler spelling at once: where nothing reads it, what it holds is nobody's. A load reads
//! memory on every trip, so its index drops a guard only where the unguarded index is proved inside the buffer, and a
//! fold that walks a range makes the trips, so its bounds drop one only where the walk is proved inside the axis and
//! every read of memory it makes inside the cells the given walk reads.
//! A read of a recurrence (a call of it, or the recurrence reading itself) is inside where its arguments are inside its
//! parameters' loops. Of a buffer a body knows no shape but what the index says itself: it reads inside the buffer at
//! every point, so every place between two it takes is one.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::place::takes_a_trip;
use super::siblings::reductions_apart;
use super::subroutines::RETURN;
use super::{coordinates, inner_ctx, until_final, with_bodies};
use crate::axis::Range;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{
    Affine, Constraint, Expr, ExprClass, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx,
};
use crate::field::Exprs;
use crate::statement::*;
use crate::{Name, Result};

/// What holds wherever something is read: the integer polyhedron of the tests over coordinates, and the tests that
/// are no constraint on them, each a conjunct.
#[derive(Clone, Default, PartialEq)]
pub(super) struct Facts {
    held: IntegerPolyhedron,
    rest: Vec<Expression>,
}

impl Facts {
    /// These facts and what `condition` says over the coordinates of `ctx`.
    pub(super) fn with(&self, condition: &Expression, ctx: &SimplifyCtx) -> Facts {
        let (held, rest) = IntegerPolyhedron::of(condition, &coordinates(ctx));
        self.and(&Facts { held, rest })
    }

    /// These facts and that `condition` does not hold, where it is one test: what fails of two says nothing of
    /// either.
    pub(super) fn without(&self, condition: &Expression, ctx: &SimplifyCtx) -> Facts {
        let mut out = self.clone();
        if let Some(test) = Constraint::of(condition, &coordinates(ctx)) {
            // A point that fails an equality lies to one side of it or to the other, where the ranges leave both.
            let mut sides = test.failures();
            sides.retain(|side| {
                let range = side.sum.expression().range(ctx);
                range.is_none_or(|range| range.hi >= 0)
            });
            if let [only] = &sides[..] {
                out.held.constrain(only.clone());
            }
        } else if let Some(failed) = condition.failed(ctx) {
            // A test of more than coordinates fails where the test that holds then does (`i < 7` for `7 == i`).
            out = out.with(&failed, ctx);
        }
        out
    }

    /// Whether they hold at no point.
    pub(super) fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    /// These facts and `other`'s.
    fn and(&self, other: &Facts) -> Facts {
        let mut out = self.clone();
        for constraint in other.held.constraints() {
            out.held.constrain(constraint.clone());
        }
        for fact in &other.rest {
            if !out.rest.contains(fact) {
                out.rest.push(fact.clone());
            }
        }
        out
    }

    /// Of these facts, the ones of the coordinates `known` and of nothing inside them.
    fn over(&self, known: &dyn Fn(Name) -> bool) -> Facts {
        let mut out = Facts::default();
        for constraint in self.held.constraints() {
            if constraint
                .sum
                .expression()
                .free_vars()
                .into_iter()
                .all(known)
            {
                out.held.constrain(constraint.clone());
            }
        }
        let outside = |fact: &&Expression| fact.free_vars().into_iter().all(known);
        out.rest = self.rest.iter().filter(outside).cloned().collect();
        out
    }

    /// What both these facts and `other` say: what two readers of one value share.
    fn shared(&self, other: &Facts) -> Facts {
        Facts {
            held: self.held.join(&other.held),
            rest: self
                .rest
                .iter()
                .filter(|fact| other.rest.contains(fact))
                .cloned()
                .collect(),
        }
    }
}

/// The extent of each index position of a buffer, where it is static.
type Cells = Vec<Option<i64>>;

/// What a body says of the buffers it reads.
#[derive(Default)]
struct Extents {
    /// The shape a subroutine's storing kernel stores, empty for any other body.
    cells: Cells,
    /// The guards in the indices of its loads: the places values are read at.
    places: HashSet<Expression>,
    /// The parameters of a subroutine's storing kernel: its callers need not read every cell of their box.
    parameters: HashSet<Name>,
}

/// `body` with every value simplified under the predicates it is read under.
pub fn simplify_under_demand(body: &Body) -> Result<Body> {
    let mut extents = Extents::default();
    cell_extents(body, &mut Vec::new(), &mut extents);
    fn guards(e: &Expression, out: &mut HashSet<Expression>) {
        if matches!(&**e, Expr::Ternary(..)) {
            out.insert(e.clone());
        }
        e.children().iter().for_each(|child| guards(child, out));
    }
    for stmt in body.iter_stmts() {
        if let Statement::Load(load) = &*stmt {
            (load.index.iter()).for_each(|at| guards(at, &mut extents.places));
        }
    }
    let empty = SimplifyCtx::empty();
    scope(body, &Facts::default(), &Demand::new(), &empty, &extents)
}

/// The shape of every subroutine's storing kernel in `body`: the loops over its parameters, and their names.
fn cell_extents(body: &Body, axes: &mut Vec<(Name, Option<i64>)>, out: &mut Extents) {
    for stmt in body.stmts() {
        match &**stmt {
            Statement::Loop(l) => {
                axes.push((l.axis.name, l.axis.extent.as_static()));
                cell_extents(&l.body, axes, out);
                axes.pop();
            }
            Statement::Write(write) if write.output == Name::from(RETURN) => {
                // A subroutine's storing kernel: the parameters' loops are the shape a read of it stays inside.
                let cells: Cells = write
                    .index
                    .iter()
                    .map(|cell| {
                        cell.as_var().and_then(|name| {
                            axes.iter()
                                .rev()
                                .find(|(axis, _)| axis == name)
                                .and_then(|(_, extent)| *extent)
                        })
                    })
                    .collect();
                out.cells = cells;
                out.parameters = write
                    .index
                    .iter()
                    .filter_map(|cell| cell.as_var().copied())
                    .collect();
            }
            _ => {
                for child in stmt.nested() {
                    cell_extents(&child, axes, out);
                }
            }
        }
    }
}

/// `held` with the range of each coordinate that `constraint` or `held` reads, as `ctx` gives it.
fn ranged(
    held: &IntegerPolyhedron,
    constraint: &Constraint,
    ctx: &SimplifyCtx,
) -> IntegerPolyhedron {
    let mut out = held.clone();
    let read =
        (held.constraints().iter().chain([constraint])).flat_map(|c| c.sum.terms.keys().copied());
    for name in read.collect::<HashSet<Name>>() {
        let Some(range) = ctx.ranges.get(&name) else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (i64::try_from(range.lo), i64::try_from(range.hi)) else {
            continue;
        };
        for (coefficient, constant) in [(1, -lo), (-1, hi)] {
            let sum = Affine {
                terms: [(name, coefficient)].into_iter().collect(),
                constant,
            };
            out.constrain(Constraint {
                sum,
                equality: false,
            });
        }
    }
    out
}

pub(super) fn truth(holds: bool) -> Expression {
    Expression::literal(Num::Bool(holds), LitType::Bool)
}

/// `expression` where every test the facts decide is what they say, simplified until none stands: a comparison of
/// coordinates the polyhedron implies or refutes, with the range of each coordinate it reads beside it, and a test
/// that is one of the other facts.
fn assume(
    expression: &Expression,
    facts: &Facts,
    ctx: &SimplifyCtx,
    class: ExprClass,
) -> Result<Expression> {
    fn held(expression: &Expression, facts: &Facts, ctx: &SimplifyCtx) -> Expression {
        if facts.rest.contains(expression) {
            return truth(true);
        }
        if let Some(constraint) = Constraint::of(expression, &coordinates(ctx)) {
            let held = ranged(&facts.held, &constraint, ctx);
            if held.implies(&constraint) {
                return truth(true);
            }
            if held.refutes(&constraint) {
                return truth(false);
            }
        }
        expression.map_children(&mut |child| held(child, facts, ctx))
    }
    until_final(expression.clone(), "a value under its tests", |current| {
        let seen = held(current, facts, ctx);
        match seen == *current {
            true => Ok(None),
            false => seen.simplify_as(ctx, class).map(Some),
        }
    })
}

/// `expression` as [`assume`] has it, but where a test of one of `places` stays open: it goes on reading the place, as
/// the load beside it does whatever its readers say. A guard of nothing but the axes `walked` is that read's own, and
/// no place.
fn tested(
    expression: &Expression,
    facts: &Facts,
    walked: &[Name],
    ctx: &SimplifyCtx,
    class: ExprClass,
    places: &HashSet<Expression>,
) -> Result<Expression> {
    let seen = assume(expression, facts, ctx, class)?;
    let place = |e: &Expression| {
        places.contains(e) && !e.free_vars().iter().all(|name| walked.contains(name))
    };
    fn reads(e: &Expression, place: &dyn Fn(&Expression) -> bool) -> bool {
        place(e) || e.children().iter().any(|child| reads(child, place))
    }
    if seen.as_literal().is_some() || !reads(expression, &place) {
        return Ok(seen);
    }
    match expression.operation() {
        Some((op @ (Operation::LogicalAnd | Operation::LogicalOr), [left, right])) => {
            let left = tested(left, facts, walked, ctx, class, places)?;
            let right = tested(right, facts, walked, ctx, class, places)?;
            Expression::binary(op, left, right).simplify_as(ctx, class)
        }
        _ => Ok(expression.clone()),
    }
}

/// `body` with every expression read under `test`, and every guard `test` decides gone with it: what `body` computes
/// where `test` holds, and somewhere else only what that body computes there.
pub(super) fn read_under(body: &Body, test: &Expression, ctx: &SimplifyCtx) -> Result<Body> {
    fn scope(body: &Body, facts: &Facts, ctx: &SimplifyCtx) -> Result<Body> {
        body.stmts()
            .iter()
            .map(|stmt| {
                let seen = Statement::try_map_classed_expressions(stmt, &mut |class, e| {
                    assume(e, facts, ctx, class)
                })?;
                let inner = inner_ctx(ctx, &seen);
                let nested = seen.nested();
                let nested: Result<Vec<Body>> = nested
                    .iter()
                    .map(|child| scope(child, facts, &inner))
                    .collect();
                Ok(match nested? {
                    none if none.is_empty() => seen,
                    nested => with_bodies(&seen, nested),
                })
            })
            .collect::<Result<_>>()
            .map(Body::new)
    }
    scope(body, &Facts::default().with(test, ctx), ctx)
}

/// `facts` with each test that is no constraint read under the others, so one a guard hides (`(p ? i : 0) < 4`
/// beside `p`) is the constraint it is once the guard is gone (`i < 4`).
fn closed(facts: &Facts, ctx: &SimplifyCtx) -> Result<Facts> {
    until_final(facts.clone(), "the tests read under one another", |held| {
        let mut next = Facts {
            held: held.held.clone(),
            rest: Vec::new(),
        };
        let mut changed = false;
        for (position, fact) in held.rest.iter().enumerate() {
            let mut others = held.clone();
            others.rest.remove(position);
            let seen = assume(fact, &others, ctx, ExprClass::Value)?;
            changed |= seen != *fact;
            if !seen.is_truthy() {
                next = next.with(&seen, ctx);
            }
        }
        Ok(changed.then_some(next))
    })
}

/// Whether `stmt` is a value read only where its readers read it: a load, a pure definition, or a read of a
/// recurrence. A call of another subroutine keeps its arguments: the cut stores its value for every reader.
fn read_where_demanded(stmt: &Statement) -> bool {
    match stmt {
        Statement::Load(_)
        | Statement::Recur(_)
        | Statement::Assign(_)
        | Statement::Let(_)
        | Statement::Select(_) => true,
        Statement::Call(call) => call.target.is_recurrence(),
        _ => false,
    }
}

/// Whether `l` folds and does nothing else: its statements are read where what it folds is read.
fn folds(l: &Loop) -> bool {
    fn pure(body: &Body) -> bool {
        body.stmts().iter().all(|stmt| match &**stmt {
            Statement::Accum(_) => true,
            Statement::Loop(inner) => pure(&inner.body),
            other => read_where_demanded(other),
        })
    }
    pure(&l.body)
        && l.body
            .stmts()
            .iter()
            .any(|stmt| matches!(&**stmt, Statement::Accum(_)))
}

/// The names a statement gives the scope it stands in: what it defines, or what it folds.
fn gives(stmt: &Statement) -> Vec<Name> {
    match stmt {
        Statement::Loop(l) => l
            .body
            .stmts()
            .iter()
            .filter_map(|inner| match &**inner {
                Statement::Accum(accum) => Some(accum.name),
                _ => None,
            })
            .collect(),
        _ => stmt.defines(),
    }
}

/// What each value is read under, beyond what its scope is: the facts every reader of it shares.
type Demand = HashMap<Name, Facts>;

/// One more reader of `name`, under `facts`.
fn meet(demand: &mut Demand, name: Name, facts: &Facts) {
    match demand.get_mut(&name) {
        Some(held) => *held = held.shared(facts),
        None => drop(demand.insert(name, facts.clone())),
    }
}

/// What the readers of `stmt` share; `None` where nothing reads it.
fn shared(demand: &Demand, stmt: &Statement) -> Option<Facts> {
    let read = gives(stmt).into_iter();
    let read = read.filter_map(|name| demand.get(&name).cloned());
    read.reduce(|held, other| held.shared(&other))
}

/// What each value a loop folds is read under where `demand` is of the scope around the loop. Each is read where its
/// own readers read it, so two reductions one loop holds tell each other nothing, but for the ones that read one another
/// while they run: each of them is read where any of them is. What a loop that stores folds is read everywhere.
fn of_folds(demand: &Demand, stmt: &Arc<Statement>) -> Result<Demand> {
    let states = gives(stmt);
    let running = || {
        let body = Body::new(vec![stmt.clone()]);
        let stmts = body.iter_stmts();
        let mut leaves = stmts.iter().filter(|inner| inner.nested().is_empty());
        leaves.any(|inner| {
            inner
                .deps()
                .iter()
                .any(|name| states.contains(name) && !inner.defines().contains(name))
        })
    };
    let groups: Vec<Vec<Name>> = match &**stmt {
        Statement::Loop(l) if !states.is_empty() && running() => match folds(l) {
            true => (reductions_apart(stmt)?.iter())
                .map(|part| gives(part))
                .collect(),
            false => Vec::new(),
        },
        _ => states.iter().map(|name| vec![*name]).collect(),
    };
    let mut read: Demand = states
        .iter()
        .map(|name| (*name, Facts::default()))
        .collect();
    for group in groups {
        let facts = group.iter().filter_map(|name| demand.get(name).cloned());
        if let Some(facts) = facts.reduce(|held, other| held.shared(&other)) {
            read.extend(group.into_iter().map(|name| (name, facts.clone())));
        }
    }
    Ok(read)
}

/// What every value `body` reads is read under, its own and those of the scopes around it, what the loop `body` is
/// one of folds being read under `folded`.
fn demanded(body: &Body, folded: &Demand, ctx: &SimplifyCtx) -> Result<Demand> {
    let mut demand = Demand::new();
    for stmt in body.stmts().iter().rev() {
        // A read of memory runs whoever reads its value: what its place reads is read wherever it runs.
        let mut at = Vec::new();
        placed(stmt, &mut at);
        for name in at {
            meet(&mut demand, name, &Facts::default());
        }
        let read = match &**stmt {
            here if read_where_demanded(here) => shared(&demand, stmt),
            Statement::Accum(accum) => folded.get(&accum.name).cloned(),
            Statement::Loop(l) if folds(l) => shared(&demand, stmt),
            _ => Some(Facts::default()),
        };
        // A value nothing reads is read under nothing known: what it reads keeps what its other readers say.
        let Some(read) = read else { continue };
        if let Statement::Select(select) = &**stmt {
            // A branch is read where its test holds and the tests ahead of it do not.
            let mut left = read.clone();
            for branch in select.branches.iter() {
                meet(&mut demand, branch.value, &left.with(&branch.select, ctx));
                left = left.without(&branch.select, ctx);
                for name in branch.select.free_vars() {
                    meet(&mut demand, name, &read);
                }
            }
            continue;
        }
        for name in stmt.deps() {
            meet(&mut demand, name, &read);
        }
        // Of what holds where a scope below reads a value, what is said of the coordinates around this one.
        let folded = of_folds(&demand, stmt)?;
        let inner = inner_ctx(ctx, stmt);
        let known = coordinates(ctx);
        for child in stmt.nested() {
            let own = child.local_defs();
            for (name, facts) in demanded(&child, &folded, &inner)? {
                if !own.contains(&name) {
                    meet(&mut demand, name, &read.and(&facts.over(&known)));
                }
            }
        }
    }
    Ok(demand)
}

/// `body`, read under the facts `outer`, with every value simplified under what it is read under: what the loop `body`
/// is one of folds is read under `folded`.
fn scope(
    body: &Body,
    outer: &Facts,
    folded: &Demand,
    ctx: &SimplifyCtx,
    extents: &Extents,
) -> Result<Body> {
    let demand = demanded(body, folded, ctx)?;
    let walked: Vec<Name> = (body.stmts().iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Accum(accum) => Some(accum.axes.iter().copied()),
            _ => None,
        })
        .flatten()
        .collect();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let pure = matches!(&**stmt, Statement::Loop(l) if folds(l)) || read_where_demanded(stmt);
        let own = if pure {
            shared(&demand, stmt).unwrap_or_default()
        } else {
            Facts::default()
        };
        let facts = outer.and(&own);
        let mut stmt = stmt.clone();
        if facts != Facts::default() && pure {
            let runs = match *outer == Facts::default() {
                true => Facts::default(),
                false => closed(outer, ctx)?,
            };
            stmt = under(&stmt, &closed(&facts, ctx)?, &runs, &walked, ctx, extents)?;
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let folded = of_folds(&demand, &stmt)?;
            // A loop that runs as far as a coordinate around it has come says so to its body.
            let below = walking(&stmt, outer, &inner);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| scope(child, &below, &folded, &inner, extents))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

/// The names `stmt` reads at a place of memory, or a statement inside it does: an index, the arguments of a read of a
/// subroutine, the range of a loop that reads memory, and what a value inside `stmt` that one of them reads reads.
fn placed(stmt: &Statement, out: &mut Vec<Name>) {
    match stmt {
        Statement::Loop(l) if reads_memory(&l.body) => {
            let Range { start, end } = l.walk();
            out.extend(start.free_vars().into_iter().chain(end.free_vars()));
        }
        _ => {
            let at = places(stmt, &Extents::default())
                .into_iter()
                .flat_map(|(at, _)| at.iter());
            out.extend(at.flat_map(|place| place.free_vars()));
        }
    }
    // What a whole number a place reads is computed from is read at the place too.
    for child in stmt.nested() {
        for inner in child.stmts().iter().rev() {
            placed(inner, out);
            if matches!(&**inner, Statement::Let(_) | Statement::Assign(_))
                && inner.defines().iter().any(|name| out.contains(name))
            {
                out.extend(inner.deps());
            }
        }
    }
}

/// `outer` inside `stmt`, where a loop that walks a range says so of its axis, and one that steps says where it steps.
fn walking(stmt: &Statement, outer: &Facts, inner: &SimplifyCtx) -> Facts {
    let Statement::Loop(l) = stmt else {
        return outer.clone();
    };
    let at = Expression::var(&l.axis.name);
    let range = l.walk();
    let walks = match &l.step {
        Some(step) => {
            let trips = Expression::binary(Operation::Subtract, at.clone(), range.start.clone());
            let trips = Expression::binary(Operation::Remainder, trips, step.clone());
            outer.with(
                &Expression::binary(Operation::Equal, trips, Expression::int(0)),
                inner,
            )
        }
        None if l.range.is_some() => outer.clone(),
        None => return outer.clone(),
    };
    let from = Expression::binary(Operation::LessEqual, range.start, at.clone());
    let to = Expression::binary(Operation::Less, at, range.end);
    walks.with(&from, inner).with(&to, inner)
}

/// The places `stmt` reads memory at, with the shape of what it reads where that is known: a load's index, the
/// arguments of a read of a recurrence or a subroutine.
fn places<'a>(stmt: &'a Statement, extents: &Extents) -> Option<(&'a Exprs, Cells)> {
    match stmt {
        Statement::Load(load) => Some((&load.index, Cells::new())),
        Statement::Recur(recur) => Some((&recur.args, extents.cells.clone())),
        Statement::Call(call) => {
            let shape = call.target.axes.iter().map(|axis| axis.extent.as_static());
            Some((
                &call.args,
                shape.filter(|_| call.target.is_recurrence()).collect(),
            ))
        }
        _ => None,
    }
}

/// Whether every place `body` reads memory at, at each point of `ctx`, lies between two places it reads at points of
/// `given` where `runs` holds, or inside the shape of what it reads: `ctx` and `given` are the scope the body stands in
/// read two ways. A place is read through the whole numbers the loop computes, `values`, and one that reads none of the
/// coordinates `moved` is read at the same points both ways.
fn read_between(
    body: &Body,
    moved: &[Name],
    (ctx, given): (&SimplifyCtx, &SimplifyCtx),
    runs: &Facts,
    values: &mut HashMap<Name, Expression>,
    extents: &Extents,
) -> bool {
    body.stmts().iter().all(|stmt| {
        let Some((at, cells)) = places(stmt, extents) else {
            if let Statement::Let(Let { name, value, dtype })
            | Statement::Assign(Assign { name, value, dtype }) = &**stmt
                && dtype.is_none_or(|dtype| dtype.is_whole())
            {
                let value = value.substitute(values);
                values.insert(*name, value);
            }
            let (inner, below) = (inner_ctx(ctx, stmt), inner_ctx(given, stmt));
            let (runs, moved) = (
                walking(stmt, runs, &below),
                [moved, &stmt.binds_axes()].concat(),
            );
            let nested = stmt.nested();
            let read = |child: &Body| {
                read_between(child, &moved, (&inner, &below), &runs, values, extents)
            };
            return nested.iter().all(read);
        };
        at.iter().enumerate().all(|(position, place)| {
            let place = &place.substitute(values);
            let Some(reach) = place.range(ctx) else {
                return false;
            };
            let known = cells.get(position).copied().flatten();
            !place.free_vars().iter().any(|name| moved.contains(name))
                || known.is_some_and(|extent| 0 <= reach.lo && reach.hi < i128::from(extent))
                || taken_values(place, given).is_some_and(|place| {
                    taken_at(&place, (reach.lo, false), runs, given, extents)
                        && taken_at(&place, (reach.hi, true), runs, given, extents)
                })
        })
    })
}

/// Whether `body` reads memory: a load, or a read of a subroutine's storing kernel.
fn reads_memory(body: &Body) -> bool {
    body.iter_stmts().iter().any(|stmt| {
        matches!(
            &**stmt,
            Statement::Load(_) | Statement::Recur(_) | Statement::Call(_)
        )
    })
}

/// The first choice inside `e`.
fn choice(e: &Expression) -> Option<Expression> {
    match &**e {
        Expr::Ternary(..) => Some(e.clone()),
        _ => e.children().iter().find_map(choice),
    }
}

/// `e` with `choice` read as the branch `taken`.
fn branch(e: &Expression, choice: &Expression, taken: &Expression) -> Expression {
    match e == choice {
        true => taken.clone(),
        false => e.map_children(&mut |child| branch(child, choice, taken)),
    }
}

/// The values `index` takes at points of `ctx`, each beside the constraints of the case it takes it in: a choice is
/// read branch by branch, each under its own test, as [`cases`] reads a test. `None` where a test of one is no
/// constraint on coordinates. Both ends of an index read its cases, so they are split once.
fn taken_values(
    index: &Expression,
    ctx: &SimplifyCtx,
) -> Option<Vec<(Vec<Constraint>, Expression)>> {
    let index = index.simplify(ctx).ok()?;
    let Some(found) = choice(&index) else {
        return Some(vec![(Vec::new(), index)]);
    };
    let Expr::Ternary(when, taken, other) = &*found else {
        unreachable!("a choice is a ternary")
    };
    let mut out = Vec::new();
    for (holds, value) in [(true, taken), (false, other)] {
        let tests = cases(when, holds, ctx)?;
        if tests.is_empty() {
            continue;
        }
        for (case, value) in taken_values(&branch(&index, &found, value), ctx)? {
            let joined = tests
                .iter()
                .map(|test| ([&test[..], &case[..]].concat(), value.clone()));
            out.extend(joined);
        }
    }
    Some(out)
}

/// The cases `test` holds in (fails in, where not `holds`) at points of `ctx`, each the constraints a point of it
/// holds, or `None` where a part of the test is no constraint on coordinates. A choice inside the test is read branch
/// by branch, each under its own test.
fn cases(test: &Expression, holds: bool, ctx: &SimplifyCtx) -> Option<Vec<Vec<Constraint>>> {
    let product = |left: Vec<Vec<Constraint>>, right: Vec<Vec<Constraint>>| {
        let joined = left
            .iter()
            .flat_map(|one| right.iter().map(move |other| [&one[..], other].concat()));
        joined.collect::<Vec<_>>()
    };
    let test = test.simplify(ctx).ok()?;
    if test.as_literal().is_some() {
        return Some(match test.is_truthy() == holds {
            true => vec![Vec::new()],
            false => Vec::new(),
        });
    }
    if let Some(found) = choice(&test) {
        let Expr::Ternary(when, taken, other) = &*found else {
            unreachable!("a choice is a ternary")
        };
        let mut out = product(
            cases(when, true, ctx)?,
            cases(&branch(&test, &found, taken), holds, ctx)?,
        );
        out.extend(product(
            cases(when, false, ctx)?,
            cases(&branch(&test, &found, other), holds, ctx)?,
        ));
        return Some(out);
    }
    match (test.operation(), holds) {
        (Some((Operation::LogicalAnd, [left, right])), true)
        | (Some((Operation::LogicalOr, [left, right])), false) => {
            Some(product(cases(left, holds, ctx)?, cases(right, holds, ctx)?))
        }
        (Some((Operation::LogicalAnd | Operation::LogicalOr, [left, right])), _) => {
            Some([cases(left, holds, ctx)?, cases(right, holds, ctx)?].concat())
        }
        (Some((Operation::NotEqual, [left, right])), _) => cases(
            &Expression::binary(Operation::Equal, left.clone(), right.clone()),
            !holds,
            ctx,
        ),
        _ => {
            let constraint = Constraint::of(&test, &coordinates(ctx))?;
            Some(match holds {
                true => vec![vec![constraint]],
                false => constraint
                    .failures()
                    .into_iter()
                    .map(|side| vec![side])
                    .collect(),
            })
        }
    }
}

/// Whether an index takes a value at `end` or past it (at most `end` where not `past`) at a point where `runs` holds,
/// `index` its values by case ([`taken_values`]), proved by such a point: a case of every test that holds there, each
/// coordinate in the range `ctx` gives it, holds an integer point. The ranges of the loops alone lose what ties a coordinate to another (`k` from `i` on): where
/// `k == 0` there, `i` is 0 too. A coordinate of a symbolic size proves nothing, since no run is known to reach its end,
/// and neither does a subroutine's parameter, since no caller is known to read every cell of its box.
fn taken_at(
    index: &[(Vec<Constraint>, Expression)],
    (end, past): (i128, bool),
    runs: &Facts,
    ctx: &SimplifyCtx,
    extents: &Extents,
) -> bool {
    let Ok(end) = i64::try_from(end) else {
        return false;
    };
    let mut reaches = Vec::new();
    for (case, value) in index {
        let (low, high) = match past {
            true => (Expression::int(end), value.clone()),
            false => (value.clone(), Expression::int(end)),
        };
        let reach = Expression::binary(Operation::LessEqual, low, high);
        let Some(split) = cases(&reach, true, ctx) else {
            return false;
        };
        reaches.extend(
            split
                .into_iter()
                .map(|reach| [&case[..], &reach[..]].concat()),
        );
    }
    let mut all = vec![runs.held.constraints().to_vec()];
    for split in runs
        .rest
        .iter()
        .map(|fact| cases(fact, true, ctx))
        .chain([Some(reaches)])
    {
        let Some(split) = split else {
            return false;
        };
        let joined = all
            .iter()
            .flat_map(|one| split.iter().map(move |other| [&one[..], other].concat()));
        all = joined.collect();
    }
    all.into_iter().any(|case| {
        let mut held = IntegerPolyhedron::universe();
        let names: HashSet<Name> = case
            .iter()
            .flat_map(|c| c.sum.terms.keys().copied())
            .collect();
        for name in names {
            let called = !extents.parameters.contains(&name);
            let Some(range) = ctx
                .ranges
                .get(&name)
                .filter(|_| called && ctx.takes_its_range(&name))
            else {
                return false;
            };
            let (Ok(lo), Ok(hi)) = (i64::try_from(range.lo), i64::try_from(range.hi)) else {
                return false;
            };
            for (coefficient, constant) in [(1, -lo), (-1, hi)] {
                let sum = Affine {
                    terms: [(name, coefficient)].into_iter().collect(),
                    constant,
                };
                held.constrain(Constraint {
                    sum,
                    equality: false,
                });
            }
        }
        case.into_iter()
            .for_each(|constraint| held.constrain(constraint));
        held.has_point() == Some(true)
    })
}

/// `stmt` with its own expressions read under `facts`, and under `runs`, what holds wherever it runs: a pure value whatever they give; an index — a load's, or the
/// arguments of a read of a subroutine, which its storing kernel reads from memory — only where the new index is
/// proved inside the buffer, or inside the subroutine's parameters. Where nothing says how long the buffer is, the
/// guard leaves the index of a read inside the reduction that walks one of the axes `walked` it tests: it is that
/// read's own. A guard of a coordinate the whole value is read at is the value's place, which the reads beside this
/// one keep: one that left a remainder's index, which is inside wherever it is taken, would part them.
fn under(
    stmt: &Arc<Statement>,
    facts: &Facts,
    runs: &Facts,
    walked: &[Name],
    ctx: &SimplifyCtx,
    extents: &Extents,
) -> Result<Arc<Statement>> {
    let read = places(stmt, extents).filter(|_| read_where_demanded(stmt));
    let (held_index, cells): (&Exprs, Cells) = match read {
        Some(read) => read,
        None => {
            let seen = Statement::try_map_classed_expressions(stmt, &mut |class, expression| {
                tested(expression, facts, walked, ctx, class, &extents.places)
            })?;
            // A walk takes no trip the given one does not where the loop reads memory: a read there may be past every
            // cell the source reads. So its bounds move only where the given walk is proved to take a trip, and where
            // every read of memory the new walk makes lies between two the given walk makes.
            let inside = match (&*seen, &**stmt) {
                (Statement::Loop(l), Statement::Loop(given)) if l.range.is_some() => {
                    let (walk, extent) = (l.walk().interval(ctx), l.axis.extent.as_static());
                    let (inner, below) = (inner_ctx(ctx, &seen), inner_ctx(ctx, stmt));
                    let moved = [l.axis.name];
                    walk.lo >= 0
                        && extent.is_some_and(|extent| walk.hi < i128::from(extent))
                        && (takes_a_trip(given, ctx) || !reads_memory(&given.body))
                        && read_between(
                            &l.body,
                            &moved,
                            (&inner, &below),
                            &walking(stmt, runs, &below),
                            &mut HashMap::new(),
                            extents,
                        )
                }
                _ => true,
            };
            return Ok(if !inside || seen.same(stmt) {
                stmt.clone()
            } else {
                seen
            });
        }
    };
    let mut index = held_index.to_vec();
    let mut changed = false;
    for (position, held) in held_index.iter().enumerate() {
        // Every value the index takes is a place of the buffer, and so is every one between two of them.
        let inside = |seen: &Expression| {
            let Some(reach) = seen.range(ctx) else {
                return false;
            };
            let known = cells.get(position).copied().flatten();
            let clamps = |test: &Expression| test.free_vars().iter().any(|v| walked.contains(v));
            known.is_some_and(|extent| 0 <= reach.lo && reach.hi < i128::from(extent))
                || matches!(&**held, Expr::Ternary(test, ..) if clamps(test))
                    && taken_values(held, ctx).is_some_and(|held| {
                        taken_at(&held, (reach.lo, false), runs, ctx, extents)
                            && taken_at(&held, (reach.hi, true), runs, ctx, extents)
                    })
        };
        // What holds wherever the read runs (the ranges of the loops around it) changes no place it reads.
        let held = &assume(held, runs, ctx, ExprClass::Index)?;
        if *held != held_index[position] {
            index[position] = held.clone();
            changed = true;
        }
        let seen = assume(held, facts, ctx, ExprClass::Index)?;
        if seen != *held && inside(&seen) {
            index[position] = seen;
            changed = true;
        }
    }
    Ok(if !changed {
        stmt.clone()
    } else {
        match &**stmt {
            Statement::Load(load) => Arc::new(Statement::Load(Load {
                index: index.into(),
                ..load.clone()
            })),
            Statement::Recur(recur) => Arc::new(Statement::Recur(Recur {
                args: index.into(),
                ..recur.clone()
            })),
            Statement::Call(call) => Arc::new(Statement::Call(Call {
                args: index.into(),
                ..call.clone()
            })),
            _ => unreachable!("only an index is read under its extents"),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::simplify_under_demand;
    use crate::normalize::testing::*;

    fn seen(source: &str) -> String {
        text(&simplify_under_demand(&body(source)).unwrap())
    }

    /// The storing kernel of a recurrence whose step writes one row of its state where the row's cells hold, as a
    /// scatter's lowering spells it: every argument guarded by the branch it feeds.
    const SCATTER: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      near = recur(s - 1, s + 2, (i < s + 3 && s + 2 <= i ? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j : 0 : 0)
      doubled = near + near
      row = recur(s - 1, s + 2, i < s + 3 && s + 2 <= i ? j : 0)
      old = recur(s - 1, i, j)
      inner = select:
        doubled when (i < s + 3 && s + 2 <= i ? j : 0) < s + 2
        row when true
      v = select:
        inner when i < s + 3 && s + 2 <= i
        old when true
      _return[s, i, j] = v
";

    #[test]
    fn a_guard_the_branch_already_says_leaves_a_state_read_and_a_nested_test() {
        let seen = seen(SCATTER);
        assert!(seen.contains("near = recur(s - 1, s + 2, j)"), "{seen}");
        assert!(seen.contains("row = recur(s - 1, s + 2, j)"), "{seen}");
        assert!(seen.contains("doubled when j < s + 2"), "{seen}");
    }

    /// Past the branch the sum is nobody's, but its trips still read the buffer: the range moves only where the walk
    /// stays inside its axis, and every load it makes is between two the given walk makes.
    #[test]
    fn the_range_of_a_fold_keeps_the_guard_that_keeps_it_inside_its_axis() {
        let kernel = |extent: usize, index: &str| {
            seen(&format!(
                "
for i in 0..8:
  for k in 0..2 * (i < 2 ? i : 0) + 2 of {extent}:
    x = load X[{index}]
    c <- add(c, x) over k
  y = load Y[i]
  v = select:
    c when i < 2
    y when true
  O[i] = v
"
            ))
        };
        let short = kernel(4, "i, k");
        assert!(short.contains("i < 2 ? i : 0"), "{short}");
        // The given walk reads `X[i, 3]` at the last: the new one would read up to `X[7, 15]`.
        let past = kernel(16, "i, k");
        assert!(past.contains("i < 2 ? i : 0"), "{past}");
        let long = kernel(16, "i");
        assert!(!long.contains("i < 2 ? i : 0"), "{long}");
    }

    /// A loop that steps takes only the cells its step reaches: `k == 1` holds at no trip of `0..4 step 2`.
    #[test]
    fn a_loop_that_steps_reads_only_the_cells_its_trips_take() {
        let seen = seen(
            "
for i in 0..2:
  for k in 0..4 of 4 step 2:
    f32 x = load X[1 == k ? 9 : 0]
    f32 w = load W[k]
    v = select:
      x when 1 == k
      w when true
    t <- add(t, v) over k
  O[i] = t
",
        );
        assert!(seen.contains("load X[1 == k ? 9 : 0]"), "{seen}");
    }

    /// The range of a loop is read where every value it folds is.
    #[test]
    fn the_range_of_two_folds_takes_what_the_readers_of_both_say() {
        let kernel = |other: &str| {
            seen(&format!(
                "
for i in 0..8:
  for k in 0..2 * (i < 2 ? i : 0) + 2 of 16:
    x = load X[i]
    c <- add(c, x) over k
    d <- maximum(d, x) over k
  y = load Y[i]
  v = select:
    c when i < 2
    y when true
  w = select:
    d when {other}
    y when true
  O[i] = v
  P[i] = w
"
            ))
        };
        let (both, one) = (kernel("i < 1"), kernel("i < 3"));
        assert!(!both.contains("i < 2 ? i : 0"), "{both}");
        assert!(one.contains("i < 2 ? i : 0"), "{one}");
    }

    #[test]
    fn a_value_is_read_under_the_tests_of_a_scope_below_that_say_where_it_stands() {
        let kernel = |test: &str| {
            seen(&format!(
                "
for i in 0..8:
  x = load X[i]
  y = load Y[i]
  v = select:
    x when i < 2
    y when true
  e = exp(v)
  for j in 0..8:
    z = load Z[j]
    w = select:
      z when {test}
      e when true
    O[i, j] = w
"
            ))
        };
        // Nothing reads the value at a row before the second: it is `y`.
        let seen = kernel("i < 2");
        assert!(seen.contains("x when false"), "{seen}");
        // A test of the column says nothing of the row.
        let seen = kernel("i + j < 2");
        assert!(seen.contains("x when i < 2"), "{seen}");
    }

    #[test]
    fn a_test_of_the_place_a_load_is_read_at_goes_on_reading_it() {
        // A padded read of a padded row: the load keeps its guard, for no one says how long `H` is, and so does the
        // test beside it. The reader that decides the test outright still does.
        let padded = |reader: &str| {
            seen(&format!(
                "
for i in 0..8:
  h = load H[i < 4 ? i : 0]
  z = load Z[0]
  v = select:
    h when (i < 4 ? i : 0) < 3
    z when true
  w = select:
    v when {reader}
    z when true
  out[i] = w
"
            ))
        };
        let open = padded("i < 4");
        assert!(open.contains("h when (i < 4 ? i : 0) < 3"), "{open}");
        let decided = padded("i < 2");
        assert!(!decided.contains("< 3"), "{decided}");
        // What a sum walks is where its own reads are, not where the value is read: the test takes what its reader
        // says.
        let walked = seen(
            "
for i in 0..8:
  for k in 0..4:
    h = load H[i, k < 3 ? k : 0]
    z = load Z[i]
    v = select:
      h when (k < 3 ? k : 0) < 2
      z when true
    w = select:
      v when k < 3
      z when true
    s <- add(s, w) over k
  out[i] = s
",
        );
        assert!(walked.contains("h when k < 2"), "{walked}");
    }

    #[test]
    fn a_guard_goes_wherever_the_branch_says_it_however_either_is_spelled() {
        // The branch says the row is `s + 2` as an equality; the guards on its reads say it as two bounds.
        for test in ["i - s == 2", "s + 2 == i", "s + 1 < i && i <= s + 2"] {
            let seen = seen(&SCATTER.replace(
                "inner when i < s + 3 && s + 2 <= i",
                &format!("inner when {test}"),
            ));
            assert!(
                seen.contains("near = recur(s - 1, s + 2, j)"),
                "{test}: {seen}"
            );
            assert!(
                seen.contains("row = recur(s - 1, s + 2, j)"),
                "{test}: {seen}"
            );
        }
    }

    #[test]
    fn a_test_the_branch_refutes_is_false_inside_it() {
        let seen = seen(
            "
for s in 0..5:
  for j in 0..8:
    a = load A[s, j]
    b = load B[s, j]
    t = s + 2 <= j ? a : b
    v = select:
      t when j < s + 2
      b when true
    out[s, j] = v
",
        );
        assert!(seen.contains("t = b"), "{seen}");
    }

    /// A test the branch implies by a coordinate's range holds inside it, however the test is spelled: under
    /// `0 == j + k`, with `j` and `k` from 0, `0 == j` holds and `1 == j` fails (I6 B18).
    #[test]
    fn a_test_the_branch_implies_with_the_ranges_holds_inside_it() {
        for (test, then, otherwise) in [("0 == j", 0, 3), ("1 == j", 3, 0)] {
            let seen = seen(&format!(
                "
for j in 0..2:
  for k in 0..2 - j of 2:
    x = load X[0 == j + k ? ({test} ? {then} : {otherwise}) : 1]
    w = load W[j + k]
    v = select:
      x when 0 == j + k
      w when true
    t <- add(t, v) over k
  O[j] = t
"
            ));
            assert!(seen.contains("x = load X[0]"), "{test}: {seen}");
        }
    }

    #[test]
    fn a_value_two_selects_read_keeps_what_both_say() {
        // One reader holds the column below `s`, the other below `s + 2`: both hold it below `s + 4`.
        let seen = seen(
            "
for s in 0..5:
  for j in 0..8:
    a = load A[s, j]
    b = load B[s, j]
    t = j < s + 4 ? a : b
    v = select:
      t when j < s
      b when true
    w = select:
      t when j < s + 2
      a when true
    out[s, j] = v
    other[s, j] = w
",
        );
        assert!(seen.contains("t = a"), "{seen}");
    }

    /// Nothing says how many cells `row` holds, but the guarded index takes the first and the last of those the bare
    /// one takes.
    #[test]
    fn a_guard_goes_where_the_index_reaches_as_far_with_it() {
        let kernel = |guarded: &str| {
            seen(&format!(
                "
for s in 0..5:
  for j in 0..8:
    x = load row[{guarded}]
    z = load col[s]
    v = select:
      x when j < s + 4
      z when true
    acc <- add(acc, v) over j
  out[s] = acc
"
            ))
        };
        let kept = kernel("j < s + 4 ? j : 0");
        assert!(kept.contains("load row[j]"), "{kept}");
        // The last cell the guarded one takes is the sixth: the bare one would read past it.
        let past = kernel("j < s + 4 && j < 6 ? j : 0");
        assert!(past.contains("load row[j < 6 ? j : 0]"), "{past}");
    }

    /// Both reads are at the place `i` guarded: the remainder is inside its buffer without the guard, and the other
    /// read is not.
    #[test]
    fn a_loop_that_runs_as_far_as_a_coordinate_says_so_to_its_body() {
        // The first test is the loop's own bound and always holds; the second stops one short of it and stays.
        let seen = seen(
            "for i in 0..8:
  for j in 0..i + 1 of 8:
    x = load X[i, j]
    y = load Y[i, j]
    v = select:
      x when j < i + 1
      y when true
    w = select:
      x when j < i
      y when true
    u = v * w
    s <- add(s, u) over j
  out[i] = s",
        );
        assert!(!seen.contains("j < i + 1\n"), "{seen}");
        assert!(seen.contains("x when j < i\n"), "{seen}");
    }

    #[test]
    fn a_guard_of_the_place_a_value_is_read_at_stays() {
        let source = "
for i in 0..8:
  x = load row[(i < 4 ? i : 0) % 2]
  y = load col[i < 4 ? i : 0]
  z = load other[i]
  w = x * y
  v = select:
    w when i < 4
    z when true
  out[i] = v
";
        let seen = seen(source);
        assert!(seen.contains("load row[(i < 4 ? i : 0) % 2]"), "{seen}");
        assert!(seen.contains("load col[i < 4 ? i : 0]"), "{seen}");
    }

    /// A branch is read where the tests ahead of it fail.
    #[test]
    fn a_branch_is_read_where_the_tests_ahead_of_it_do_not_hold() {
        let seen = seen(
            "
for i in 0..8:
  a = load A[i]
  b = load B[i]
  c = load C[i]
  t = i < 2 ? c : b
  u = b + t
  v = select:
    a when i < 2
    u when true
  out[i] = v
",
        );
        assert!(seen.contains("t = b"), "{seen}");
    }

    /// Two reductions one loop holds are read in two branches: what one is read under says nothing of the other.
    #[test]
    fn two_reductions_of_one_loop_are_read_each_where_its_own_reader_is() {
        let seen = seen(
            "
for i in 0..8:
  for k in 0..4:
    x = load X[k]
    y = load Y[k]
    p = i < 2 ? x : y
    q = i < 2 ? y : x
    a <- add(a, p) over k
    b <- add(b, q) over k
  v = select:
    a when i < 2
    b when true
  out[i] = v
",
        );
        assert!(seen.contains("p = x") && seen.contains("q = x"), "{seen}");
    }

    /// A call of a subroutine that is no recurrence keeps the guards of its arguments wherever its value is read: the
    /// subroutine reads a buffer at them, and a cut stores its value for every reader.
    #[test]
    fn a_guard_stays_on_the_arguments_of_a_call() {
        let seen = seen(
            "
sub row(p0 in 0..9) -> x:
  x = load a[p0]
for i in 0..16:
  z = 0.0
  v = call row[a](i < 9 ? i : 0)
  w = select:
    v when i < 9
    z when true
  out[i] = w
",
        );
        assert!(seen.contains("call row[a](i < 9 ? i : 0)"), "{seen}");
    }

    #[test]
    fn a_guard_stays_where_the_unguarded_index_may_leave_the_state() {
        // The guard keeps a column of nine inside a state of eight.
        let seen = seen(&SCATTER.replace(
            "? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j : 0 : 0)",
            "? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j + 1 : 0 : 0)",
        ));
        assert!(seen.contains("? j + 1 : 0"), "{seen}");
    }

    #[test]
    fn a_value_read_under_nothing_is_left_alone() {
        let given = "
for i in 0..8:
  x = load X[i < 4 ? i : 0]
  out[i] = x
";
        assert_eq!(seen(given).trim(), given.trim());
    }

    /// What is read of a total while it runs is read whatever its readers behind the loop ask of it.
    #[test]
    fn a_total_read_while_it_runs_is_read_where_its_reader_is() {
        let folded = |reads: &str, after: &str| {
            seen(&format!(
                "for i in 0..4:
  for k in 0..3:
    x = load X[i, k]
    y = load Y[i, k]
    v = select:
      x when i < 2
      y when true
    s <- add(s, v) over k
{reads}  z = load Z[i]
  w = select:
    s when i < 2
    z when true
{after}"
            ))
        };
        let kept = |form: String| form.contains("x when i < 2");
        assert!(!kept(folded("", "  O[i] = w")));
        assert!(kept(folded(
            "    t <- add(t, s) over k\n",
            "  p = t * w\n  O[i] = p"
        )));
        assert!(kept(folded("    P[i, k] = s\n", "  O[i] = w")));
    }
}
