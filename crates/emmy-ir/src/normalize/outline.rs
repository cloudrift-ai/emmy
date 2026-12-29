//! The kernel a cut reads: every value a piece could compute ahead of its readers, a call of a subroutine.
//!
//! The values are the reductions, at any depth, and what a loop repeats ([`repeated`]). It is a reading of a kernel
//! and no part of its normal form: no body is written so, and no identity is taken of it.
//!
//! A value is made a subroutine with everything it is computed from, the values it reads first, so a subroutine calls
//! the ones its value reads. Its parameters are what its body reads of the loops around it, as it reads them: a
//! column read at `2 * a + b` is a value over the columns, and a key head read at `h / 2` a value over the key heads
//! ([`Outline::over_what_it_reads`]). Two values whose bodies are one text over their parameters are calls of one
//! subroutine, over the box of what the calls read between them ([`Outline::boxed`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::{affine_sum, affine_terms, canonical_subroutine, unranked, with_bodies};
use super::{extend_simplify_ctx, inner_ctx};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::{Body, Seed, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, Interval, Num, SimplifyCtx};
use crate::field::{Exprs, Names, SubroutineRef};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with each reduction and each value a loop repeats a call of a subroutine, named by its content: what the cut
/// reads. A value of a step stays where it stands, since no kernel ahead of the steps can compute it.
pub(super) fn reductions_outlined(body: &Body) -> Result<Body> {
    let mut outline = Outline::default();
    // What a recurrence's step computes, or its start, is outlined in the subroutine that holds it.
    let held = body.map_reached(&mut |sub| {
        let own = outline.body(&sub.body, &sub.axes, Some(sub.result))?;
        let sub =
            canonical_subroutine(&sub.with_parts(sub.axes.clone(), own, sub.seed.clone())?)?;
        outline.held.push(sub.clone());
        Ok::<_, crate::Error>(sub)
    })?;
    let outlined = outline.body(&held, &[], None)?;
    if outline.made.is_empty() {
        return Ok(body.clone());
    }
    outline.boxed(&super::once::unread_dropped(&outlined))
}

/// A subroutine by its content and the buffers it reads.
type Key = (Name, Names);

fn key(sub: &Subroutine) -> Key {
    (sub.name, sub.buffers.clone())
}

/// The names the parameters of `cone` take: `p` and the place, with `_` between where the cone has a name so.
fn parameters(cone: &Body) -> String {
    let held: HashSet<&str> = (cone.defined().iter().chain(cone.free()))
        .chain(cone.axis_names())
        .map(|name| name.as_str())
        .collect();
    let mut stem = String::from("p");
    let taken = |stem: &str| {
        let numbered = |name: &&str| {
            (name.strip_prefix(stem)).is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit()))
        };
        held.iter().any(numbered)
    };
    while taken(&stem) {
        stem.push('_');
    }
    stem
}

/// A loop around a statement: its axis, and whether it folds.
type Around = (Arc<Axis>, bool);

/// The subroutines of one kernel while it is outlined.
#[derive(Default)]
struct Outline {
    /// Every subroutine the kernel reaches, each after the ones it calls. One that was made here has a parameter for
    /// each expression its body reads, of no extent yet.
    held: Vec<Arc<Subroutine>>,
    made: HashSet<Key>,
}

impl Outline {
    /// `body`, over the coordinates `axes` and with its value `result` read outside it, with its values calls.
    fn body(&mut self, body: &Body, axes: &[Arc<Axis>], result: Option<Name>) -> Result<Body> {
        let mut around: Vec<Around> = axes.iter().map(|axis| (axis.clone(), false)).collect();
        let ctx = axes.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
            extend_simplify_ctx(&ctx, axis)
        });
        let named = repeated(body, axes, result);
        let mut scope = Scope {
            named,
            defined: body.defined().iter().copied().collect(),
            result,
            ahead: Vec::new(),
        };
        self.scope(body, &ctx, &mut around, &mut scope)
    }

    fn scope(
        &mut self,
        body: &Body,
        ctx: &SimplifyCtx,
        around: &mut Vec<Around>,
        held: &mut Scope,
    ) -> Result<Body> {
        let mark = held.ahead.len();
        let stmts = body.stmts();
        let mut out = Vec::with_capacity(stmts.len());
        // The statements that went into a subroutine: the one reader of a total, where it only converts it.
        let mut taken: HashSet<usize> = HashSet::new();
        for (at, stmt) in stmts.iter().enumerate() {
            if taken.contains(&at) {
                continue;
            }
            if let Statement::Loop(l) = &**stmt {
                around.push((l.axis.clone(), l.is_reduce()));
                let inner = self.scope(&l.body, &inner_ctx(ctx, stmt), around, held)?;
                around.pop();
                let stmt = with_bodies(stmt, vec![inner]);
                let Some(totals) = totals(l) else {
                    out.push(stmt);
                    continue;
                };
                let mut left = false;
                for total in totals {
                    // A total its one reader only converts is the value that reader holds: the subroutine gives it
                    // converted, as the reader takes it.
                    let (root, reader) = match converted(total, stmts, at) {
                        Some((one, name)) => (name, Some(one)),
                        None => (total, None),
                    };
                    let with = std::iter::once(stmt.clone())
                        .chain(reader.map(|one| stmts[one].clone()))
                        .collect();
                    match self.call(root, with, ctx, around, held)? {
                        Some(call) => {
                            taken.extend(reader);
                            held.ahead.push(call.clone());
                            out.push(call);
                        }
                        None => left = true,
                    }
                }
                if left {
                    held.ahead.push(stmt.clone());
                    out.push(stmt);
                }
                continue;
            }
            let nested = stmt.nested();
            if !nested.is_empty() {
                // A value under a condition is named in no other place.
                let named = std::mem::take(&mut held.named);
                let bodies: Result<Vec<Body>> = (nested.iter())
                    .map(|inner| self.scope(inner, ctx, around, held))
                    .collect();
                held.named = named;
                out.push(with_bodies(stmt, bodies?));
                continue;
            }
            let call = match stmt.name().filter(|name| held.named.contains(*name)) {
                Some(name) => self.call(*name, vec![stmt.clone()], ctx, around, held)?,
                None => None,
            };
            let stmt = call.unwrap_or_else(|| stmt.clone());
            held.ahead.push(stmt.clone());
            out.push(stmt);
        }
        held.ahead.truncate(mark);
        Ok(body.rebuilt(out))
    }

    /// The value `root`, which the statements `with` compute behind the ones ahead of them, as a call of its
    /// subroutine. `None` where no kernel of its own can compute it: it is the value of the body itself, a value of a
    /// step, or computed from what a loop still folds.
    fn call(
        &mut self,
        root: Name,
        with: Vec<Arc<Statement>>,
        ctx: &SimplifyCtx,
        around: &[Around],
        held: &Scope,
    ) -> Result<Option<Arc<Statement>>> {
        if held.result == Some(root) {
            return Ok(None);
        }
        let whole = held.ahead.iter().cloned().chain(with).collect();
        let cone = Body::new(whole).cone(&[root])?;
        let of_a_step = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Recur(_) => true,
            Statement::Call(call) => call.recur.is_some() || call.target.open.is_some(),
            _ => false,
        };
        if cone.iter_stmts().iter().any(of_a_step)
            || cone.free().iter().any(|name| held.defined.contains(name))
        {
            return Ok(None);
        }
        let (cone, args, axes) = over_what_it_reads(&cone, ctx, around);
        let made = Subroutine::new(Name::new("_value"), axes.into(), cone, root, None)?;
        let made = canonical_subroutine(&made)?;
        if self.made.insert(key(&made)) {
            self.held.push(made.clone());
        }
        Ok(Some(Call::of(root, &made, args.into())))
    }

    /// `body`, whose calls pass each parameter what its reader reads, with each subroutine that was made over the box
    /// of what its calls pass it.
    fn boxed(self, body: &Body) -> Result<Body> {
        let mut spans: HashMap<Key, Vec<Option<Span>>> = HashMap::new();
        let mut held = self.held;
        self::spans(body, &SimplifyCtx::empty(), &self.made, &mut spans);
        // The callers first: what a subroutine passes on is told over its own box.
        let mut own: Vec<Body> = Vec::with_capacity(held.len());
        for sub in held.iter_mut().rev() {
            let mut at = HashMap::new();
            let mut axes = Vec::with_capacity(sub.axes.len());
            for (place, axis) in sub.axes.iter().enumerate() {
                let span = spans.get(&key(sub)).and_then(|spans| spans[place]);
                axes.push(match span {
                    Some(span) => {
                        at.insert(axis.name, span.passed(&axis.name));
                        Axis::new(&axis.name, Dim::static_(span.extent()), None)
                    }
                    None => axis.clone(),
                });
            }
            let ctx = axes.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
                extend_simplify_ctx(&ctx, axis)
            });
            let stated = match at.is_empty() {
                true => sub.body.clone(),
                false => super::simplify_in(&sub.body.substitute(&at), &ctx)?,
            };
            self::spans(&stated, &ctx, &self.made, &mut spans);
            own.push(stated);
        }
        // Then the callees first: a subroutine is named by what it calls.
        let mut given: HashMap<Key, Arc<Subroutine>> = HashMap::new();
        for (sub, stated) in held.iter().zip(own.into_iter().rev()) {
            let axes: Vec<Arc<Axis>> = (sub.axes.iter().enumerate())
                .map(|(place, axis)| {
                    let span = spans.get(&key(sub)).and_then(|spans| spans[place]);
                    span.map_or_else(
                        || axis.clone(),
                        |span| Axis::new(&axis.name, Dim::static_(span.extent()), None),
                    )
                })
                .collect();
            let seed = sub.seed.as_ref().map(|seed| match seed {
                Seed::Value(seed) => Seed::Value(given[&key(seed)].clone()),
                number => number.clone(),
            });
            let stated = passing(&stated, &spans, &given);
            let sub_given = Subroutine::new(sub.name, axes.into(), stated, sub.result, seed)?;
            given.insert(key(sub), canonical_subroutine(&sub_given)?);
        }
        Ok(passing(body, &spans, &given))
    }
}

/// Where a walk of one body stands.
struct Scope {
    /// The values a loop repeats.
    named: HashSet<Name>,
    /// Every name the body defines.
    defined: HashSet<Name>,
    /// The value of the body, where it is a subroutine's.
    result: Option<Name>,
    /// The statements ahead of this one, in its scope and the ones around it.
    ahead: Vec<Arc<Statement>>,
}

/// The totals of `l` in the order it folds them, where it is a reduction that can stand as a value: a loop that seeds
/// what it folds, stores nothing and holds only plain computations, folds, seeds, loops, branches and calls.
fn totals(l: &Loop) -> Option<Vec<Name>> {
    fn computes(body: &Body) -> bool {
        body.stmts().iter().all(|stmt| match &**stmt {
            Statement::Load(_)
            | Statement::Assign(_)
            | Statement::Let(_)
            | Statement::Select(_)
            | Statement::Accum(_)
            | Statement::Init(_)
            | Statement::Call(_) => true,
            Statement::Loop(_) | Statement::Cond(_) => stmt.nested().iter().all(computes),
            _ => false,
        })
    }
    let leaving = l.body.escaping_states();
    if !l.seed || l.step.is_some() || leaving.is_empty() || !computes(&l.body) {
        return None;
    }
    let folded = l.body.defined_states().iter().copied();
    Some(folded.filter(|name| leaving.contains(name)).collect())
}

/// The one statement of `stmts` behind the loop at `at` that reads its total `total`, where all it does is convert it,
/// and the value it defines. A loop that goes on with the total reads it too.
fn converted(total: Name, stmts: &[Arc<Statement>], at: usize) -> Option<(usize, Name)> {
    let mut readers = (at + 1..stmts.len()).filter(|later| {
        let mut read = HashSet::new();
        super::once::reads_deep(&stmts[*later], &mut read);
        let held = Body::new(vec![stmts[*later].clone()]);
        read.contains(&total) || held.defined_states().contains(&total)
    });
    let (one, None) = (readers.next()?, readers.next()) else {
        return None;
    };
    match &*stmts[one] {
        Statement::Assign(held) if held.dtype.is_some() && held.value.as_var() == Some(&total) => {
            Some((one, held.name))
        }
        _ => None,
    }
}

// --- the parameters of a value ---------------------------------------------------------------------------

/// `cone` with each expression it reads of the loops `around` it a parameter: the expressions, in the order the cone
/// reads them, and an axis for each parameter. Where the box of those expressions has more cells than the loops
/// themselves, as a row beside its quotient has, the parameters are the loops. The axis of a loop of a named size is
/// that loop's; of any other the extent is not told here.
fn over_what_it_reads(
    cone: &Body,
    ctx: &SimplifyCtx,
    around: &[Around],
) -> (Body, Vec<Expression>, Vec<Arc<Axis>>) {
    let mut taken = Arguments {
        around: (around.iter())
            .map(|(axis, _)| (axis.name, axis.extent.clone()))
            .collect(),
        ctx,
        stem: parameters(cone),
        alone: false,
        args: Vec::new(),
    };
    let mut out = taken.over(cone);
    if taken.cells() > taken.trips() {
        (taken.alone, taken.args) = (true, Vec::new());
        out = taken.over(cone);
    }
    let axes = (taken.args.iter().enumerate())
        .map(|(place, arg)| {
            let named = arg.as_var().map(|name| &taken.around[name]);
            let extent = named.filter(|extent| !extent.is_static());
            let extent = extent.cloned().unwrap_or_else(|| Dim::static_(1));
            Axis::new(&format!("{}{place}", taken.stem), extent, None)
        })
        .collect();
    (out, taken.args, axes)
}

struct Arguments<'a> {
    around: HashMap<Name, Dim>,
    ctx: &'a SimplifyCtx,
    /// What the name of a parameter is ahead of its place.
    stem: String,
    /// Whether a parameter is a loop and never an expression of loops.
    alone: bool,
    args: Vec<Expression>,
}

impl Arguments<'_> {
    fn over(&mut self, body: &Body) -> Body {
        body.map_each(&mut |stmt| {
            let read = |class, expression: &Expression| {
                Ok::<_, std::convert::Infallible>(self.of(expression, class))
            };
            let stmt =
                crate::infallible(Statement::try_map_classed_expressions(stmt, &mut { read }));
            let nested = stmt.nested();
            if nested.is_empty() {
                return stmt;
            }
            // A loop inside hides a loop around it of its name.
            let bound: Vec<(Name, Dim)> = (stmt.binds_axes().iter())
                .filter_map(|name| self.around.remove_entry(name))
                .collect();
            let bodies = nested.iter().map(|inner| self.over(inner)).collect();
            self.around.extend(bound);
            with_bodies(&stmt, bodies)
        })
    }

    /// `expression` with what it reads of the loops around it parameters. An index that reads those loops alone is one
    /// parameter, and so is the part of a sum that does. A value reads each loop as it is.
    fn of(&mut self, expression: &Expression, class: ExprClass) -> Expression {
        let read = expression.free_vars();
        let outer = |name: &Name| self.around.contains_key(name);
        if !read.iter().any(outer) {
            return expression.clone();
        }
        let whole = read.iter().all(outer);
        if expression.as_var().is_some() {
            return self.parameter(expression.clone());
        }
        let tests = (expression.operation()).is_some_and(|(op, _)| op.is_comparison());
        if class == ExprClass::Index && !self.alone && !tests {
            let mut form = affine_terms(expression, class);
            if whole && self.ranged(expression) {
                return self.parameter(affine_sum(form, &|_| unranked()));
            }
            if !whole && form.terms.len() > 1 {
                let outer = |term: &Expression| {
                    (term.free_vars().iter()).all(|name| self.around.contains_key(name))
                };
                let (own, rest): (Vec<_>, Vec<_>) =
                    (form.terms.into_iter()).partition(|(_, term)| outer(term));
                form.terms = rest;
                form.terms = (form.terms.into_iter())
                    .map(|(times, term)| (times, self.of(&term, class)))
                    .collect();
                if !own.is_empty() {
                    let own = super::AffineTerms {
                        terms: own,
                        offset: 0.0,
                        float: false,
                    };
                    let own = affine_sum(own, &|_| unranked());
                    form.terms.push((1.0, self.of(&own, class)));
                }
                return affine_sum(form, &|_| unranked());
            }
        }
        expression.map_children(&mut |child| self.of(child, class))
    }

    fn parameter(&mut self, read: Expression) -> Expression {
        let held = self.args.iter().position(|arg| *arg == read);
        let place = held.unwrap_or_else(|| {
            self.args.push(read);
            self.args.len() - 1
        });
        Expression::var(&format!("{}{place}", self.stem))
    }

    /// Whether `read` has two ends that no named size moves.
    fn ranged(&self, read: &Expression) -> bool {
        (read.free_vars().iter()).all(|name| self.around[name].is_static())
            && Span::of(read, self.ctx).is_some()
    }

    /// How many cells the box of the parameters has, and how many trips the loops they read take, the loops of a
    /// named size left out.
    fn cells(&self) -> i128 {
        let ranged = self.args.iter().filter(|arg| self.ranged(arg));
        ranged
            .filter_map(|arg| Some(i128::from(Span::of(arg, self.ctx)?.extent())))
            .fold(1, i128::saturating_mul)
    }

    fn trips(&self) -> i128 {
        let read: HashSet<Name> = self.args.iter().flat_map(|arg| arg.free_vars()).collect();
        (read.iter())
            .filter_map(|name| self.around[name].as_static())
            .fold(1, |trips, extent| trips.saturating_mul(extent.into()))
    }
}

/// The numbers a parameter's calls pass it: from `lo` to `hi`, all of them `lo` and a whole number of `step`s.
#[derive(Clone, Copy)]
struct Span {
    lo: i64,
    hi: i64,
    step: i64,
}

fn divisor(a: i64, b: i64) -> i64 {
    match b {
        0 => a.abs(),
        _ => divisor(b, a % b),
    }
}

impl Span {
    /// What `read` takes under `ctx`; `None` where it has no ends.
    fn of(read: &Expression, ctx: &SimplifyCtx) -> Option<Span> {
        let Interval { lo, hi } = read.range(ctx)?;
        if lo <= -SYMBOLIC_AXIS_HI || hi >= SYMBOLIC_AXIS_HI - 1 {
            return None;
        }
        let terms = affine_terms(read, ExprClass::Index).terms;
        let step = (terms.iter()).fold(0, |step, (times, _)| divisor(step, *times as i64));
        Some(Span {
            lo: lo as i64,
            hi: hi as i64,
            step,
        })
    }

    fn with(self, other: Span) -> Span {
        Span {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
            step: divisor(divisor(self.step, other.step), self.lo - other.lo),
        }
    }

    fn extent(self) -> i64 {
        (self.hi - self.lo) / self.step.max(1) + 1
    }

    /// The number passed at the place `name` of the box.
    fn passed(self, name: &Name) -> Expression {
        let terms = vec![(self.step.max(1) as f64, Expression::var(name))];
        let form = super::AffineTerms {
            terms,
            offset: self.lo as f64,
            float: false,
        };
        affine_sum(form, &|_| unranked())
    }

    /// The place of the box the number `read` stands at.
    fn place(self, read: &Expression) -> Expression {
        let mut form = affine_terms(read, ExprClass::Index);
        let step = self.step.max(1) as f64;
        form.terms.iter_mut().for_each(|(times, _)| *times /= step);
        form.offset = (form.offset - self.lo as f64) / step;
        affine_sum(form, &|_| unranked())
    }
}

/// Adds to `spans` what the calls of `body` pass each parameter of a subroutine of `made`: `None` for a loop of a named
/// size, which the subroutine is over as it is.
fn spans(
    body: &Body,
    ctx: &SimplifyCtx,
    made: &HashSet<Key>,
    spans: &mut HashMap<Key, Vec<Option<Span>>>,
) {
    for stmt in body.stmts() {
        if let Statement::Call(call) = &**stmt
            && made.contains(&key(&call.target.0))
        {
            let axes = call.target.axes.iter();
            let passed: Vec<Option<Span>> = (axes.zip(call.args.iter()))
                .map(|(axis, arg)| match axis.extent.is_static() {
                    true => Span::of(arg, ctx),
                    false => None,
                })
                .collect();
            let held = spans
                .entry(key(&call.target.0))
                .or_insert_with(|| passed.clone());
            for (held, passed) in held.iter_mut().zip(passed) {
                *held = held.zip(passed).map(|(held, passed)| held.with(passed));
            }
        }
        for inner in stmt.nested() {
            self::spans(&inner, &inner_ctx(ctx, stmt), made, spans);
        }
    }
}

/// `body` with each call of the subroutine `given` for its target, at the places of its box.
fn passing(
    body: &Body,
    spans: &HashMap<Key, Vec<Option<Span>>>,
    given: &HashMap<Key, Arc<Subroutine>>,
) -> Body {
    body.map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Some(stmt.clone());
        };
        let of = |sub: &Arc<Subroutine>| given.get(&key(sub)).unwrap_or(sub).clone();
        let args: Exprs = match spans.get(&key(&call.target.0)) {
            Some(spans) => (call.args.iter().zip(spans))
                .map(|(arg, span)| span.map_or_else(|| arg.clone(), |span| span.place(arg)))
                .collect(),
            None => call.args.clone(),
        };
        Some(Arc::new(Statement::Call(Call {
            name: call.name,
            target: SubroutineRef(of(&call.target.0)),
            args,
            recur: call.recur.as_ref().map(|sub| SubroutineRef(of(&sub.0))),
        })))
    })
}

// --- the values a loop repeats --------------------------------------------------------------------------

/// The values of `body` a loop repeats: it computes one at each of its trips, the same as at another trip, for a
/// reader that is another at each. The loop is one the value does not move with, and it moves with a loop inside that
/// one, or with a loop around it that the two are one nest with, so no place of its own is ahead of the loop. A
/// reduction is no such value, since each is a subroutine, and neither is a load, a constant or a copy of a value
/// that is one already: they compute nothing.
fn repeated(body: &Body, axes: &[Arc<Axis>], result: Option<Name>) -> HashSet<Name> {
    let mut reading = Reading::default();
    let mut around: Vec<Around> = axes.iter().map(|axis| (axis.clone(), false)).collect();
    reading.scope(body, &SimplifyCtx::empty(), &mut around, true);
    if let Some(result) = result {
        let all = axes.iter().map(|axis| axis.name).collect();
        reading.readers.entry(result).or_default().push(all);
    }
    let mut named = HashSet::new();
    for value in &reading.values {
        let moves = &reading.moves[&value.name];
        let innermost = (value.around.iter())
            .rposition(|(name, ..)| moves.of.contains(name) || moves.through.contains_key(name));
        let Some(innermost) = innermost else {
            continue;
        };
        let readers = reading.readers.get(&value.name);
        let repeats = (value.around.iter().enumerate()).any(|(at, (name, extent, folds))| {
            let nest = || {
                let between = innermost + 1..=at;
                !folds
                    && !(value.around[between].iter())
                        .any(|(name, ..)| reading.apart.contains(name))
            };
            *extent != Some(1)
                && !moves.of.contains(name)
                && readers.is_some_and(|readers| readers.iter().any(|moves| moves.contains(name)))
                && (at <= innermost || nest())
        });
        if repeats && !value.copies.is_some_and(|held| named.contains(&held)) {
            named.insert(value.name);
        }
    }
    named
}

/// The loops a value moves with: another value at each trip. A loop it reads only as a quotient or a remainder that
/// takes fewer values than the loop has trips stands with those terms in `through`.
#[derive(Clone, Default)]
struct Moves {
    of: HashSet<Name>,
    through: BTreeMap<Name, Vec<Expression>>,
}

/// A value that computes, the loops around it, each with its extent and whether it folds, and the value it is a copy
/// of.
struct Value {
    name: Name,
    around: Vec<(Name, Option<i64>, bool)>,
    copies: Option<Name>,
}

/// How the values of one body are read.
#[derive(Default)]
struct Reading {
    values: Vec<Value>,
    computed: HashSet<Name>,
    moves: HashMap<Name, Moves>,
    /// Per value, the loops each of its readers moves with.
    readers: HashMap<Name, Vec<HashSet<Name>>>,
    /// The loops that are no one nest with the loop around them: a reduction stands between the two.
    apart: HashSet<Name>,
}

impl Reading {
    fn scope(&mut self, body: &Body, ctx: &SimplifyCtx, around: &mut Vec<Around>, plain: bool) {
        for stmt in body.stmts() {
            let mut moves = self.moved(stmt, ctx, around);
            // A store is another at each trip of every loop around it, and a fold at each trip of what it folds.
            let mut read = moves.of.clone();
            match &**stmt {
                Statement::Write(_) => read.extend(around.iter().map(|(axis, _)| axis.name)),
                Statement::Accum(accum) => read.extend(accum.axes.iter().copied()),
                _ => {}
            }
            for name in stmt.deps() {
                self.readers.entry(name).or_default().push(read.clone());
            }
            if let Statement::Loop(l) = &**stmt {
                around.push((l.axis.clone(), l.is_reduce()));
                self.scope(&l.body, &inner_ctx(ctx, stmt), around, plain);
                around.pop();
                let folded = l.body.defined_states();
                for name in folded {
                    if let Some(moves) = self.moves.get_mut(name) {
                        moves.of.remove(&l.axis.name);
                        moves.through.remove(&l.axis.name);
                    }
                }
                self.stands_apart(folded, around);
                continue;
            }
            let nested = stmt.nested();
            for inner in &nested {
                self.scope(inner, ctx, around, false);
            }
            for name in stmt.defines() {
                if let Some(held) = self.moves.remove(&name) {
                    moves.of.extend(held.of);
                }
                self.moves.insert(name, moves.clone());
            }
            let (name, copies) = match &**stmt {
                Statement::Select(held) => (held.name, None),
                Statement::Assign(held) => match held.value.as_var() {
                    Some(copied) if !self.computed.contains(copied) => continue,
                    copied => (held.name, copied.copied()),
                },
                _ => continue,
            };
            self.computed.insert(name);
            if plain {
                let around = (around.iter())
                    .map(|(axis, folds)| (axis.name, axis.extent.as_static(), *folds))
                    .collect();
                self.values.push(Value {
                    name,
                    around,
                    copies,
                });
            }
        }
    }

    /// The totals `folded` of a loop stand at the innermost loop of `around` they read, ahead of the loop inside it.
    fn stands_apart(&mut self, folded: &[Name], around: &[Around]) {
        for moves in folded.iter().filter_map(|name| self.moves.get(name)) {
            let read = |name: &Name| moves.of.contains(name) || moves.through.contains_key(name);
            let innermost = around.iter().rposition(|(axis, _)| read(&axis.name));
            let next = innermost.and_then(|at| around.get(at + 1));
            self.apart.extend(next.map(|(axis, _)| axis.name));
        }
    }

    /// What `stmt` moves with: what its own expressions do, and what the values it reads do.
    fn moved(&self, stmt: &Statement, ctx: &SimplifyCtx, around: &[Around]) -> Moves {
        let extents: HashMap<Name, Option<i64>> = (around.iter())
            .map(|(axis, _)| (axis.name, axis.extent.as_static()))
            .collect();
        let mut out = Moves::default();
        for expression in stmt.own_expressions() {
            moved_by(&expression, ctx, &extents, &mut out);
        }
        for moves in stmt.deps().iter().filter_map(|name| self.moves.get(name)) {
            out.of.extend(moves.of.iter().copied());
            for (name, terms) in &moves.through {
                let held = out.through.entry(*name).or_default();
                for term in terms {
                    if !held.contains(term) {
                        held.push(term.clone());
                    }
                }
            }
        }
        // A row read as its quotient and as its remainder by one divisor is read at every row.
        let whole: Vec<Name> = (out.through.iter())
            .filter(|(name, terms)| terms.len() > 1 && together(terms, **name, extents[name]))
            .map(|(name, _)| *name)
            .collect();
        out.of.extend(whole);
        let Moves { of, through } = &mut out;
        through.retain(|name, _| !of.contains(name));
        out
    }
}

/// Adds the loops of `extents` that `expression` moves with to `out`.
fn moved_by(
    expression: &Expression,
    ctx: &SimplifyCtx,
    extents: &HashMap<Name, Option<i64>>,
    out: &mut Moves,
) {
    if let Some(name) = expression.as_var() {
        out.of.extend(extents.contains_key(name).then_some(*name));
        return;
    }
    let divides = expression.as_binary().is_some_and(|(op, _, by)| {
        (op.is_division() || op == Operation::Remainder) && by.int_literal().is_some()
    });
    if divides
        && let [name] = expression.free_vars()[..]
        && let Some(Some(extent)) = extents.get(&name)
        && let Some(range) = expression.range(ctx)
        && range.hi - range.lo + 1 < i128::from(*extent)
    {
        out.through
            .entry(name)
            .or_default()
            .push(expression.clone());
        return;
    }
    expression.each_child(&mut |child| moved_by(child, ctx, extents, out));
}

/// Whether `terms`, each of the loop `name` alone, take at each of its trips what they take at no other.
fn together(terms: &[Expression], name: Name, extent: Option<i64>) -> bool {
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    extent.is_some_and(|extent| {
        (0..extent).all(|at| {
            let here = HashMap::from([(name, Num::Int(at))]);
            let taken: Option<Vec<i64>> = (terms.iter())
                .map(|term| term.eval(&here).ok()?.as_int().ok())
                .collect();
            taken.is_some_and(|taken| seen.insert(taken))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::reductions_outlined;
    use crate::normalize::testing::body;
    use crate::text::print::body_text;

    /// A reduction is a subroutine of the loops around it that it reads, and its loop a call of it.
    #[test]
    fn a_reduction_is_a_subroutine_and_its_loop_a_call() {
        let given = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    acc <- add(acc, x) over k\n  y = exp(acc)\n  O[i] = y";
        let out = body_text(&reductions_outlined(&body(given)).unwrap()).unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert!(
            lines[0].starts_with("sub s_") && lines[0].ends_with("(i in 0..4) -> acc:"),
            "{out}"
        );
        assert_eq!(
            lines[1..4],
            [
                "  for k in 0..8:",
                "    x = load X[i, k]",
                "    acc <- add(acc, x) over k"
            ]
        );
        assert_eq!(lines[4], "for i in 0..4:");
        assert!(
            lines[5].starts_with("  acc = call s_") && lines[5].ends_with("[X](i)"),
            "{out}"
        );
        assert_eq!(lines[6..], ["  y = exp(acc)", "  O[i] = y"]);
        // A loop that stores is no reduction to cut out.
        let stores = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    acc <- add(acc, x) over k\n    P[i, k] = acc\n  O[i] = acc";
        assert_eq!(
            body_text(&reductions_outlined(&body(stores)).unwrap()).unwrap(),
            stores
        );
        // A value only the reduction reads goes with it: the kernel that is one reduction only copies it out.
        let read = "for i in 0..4:\n  m = load M[i]\n  for k in 0..8:\n    x = load X[i, k]\n    d = x - m\n    acc <- add(acc, d) over k\n  O[i] = acc";
        let out = body_text(&reductions_outlined(&body(read)).unwrap()).unwrap();
        let kernel: Vec<&str> = out
            .lines()
            .skip_while(|line| *line != "for i in 0..4:")
            .collect();
        assert_eq!(kernel.len(), 3, "{out}");
        assert!(
            kernel[1].starts_with("  acc = call s_") && kernel[2] == "  O[i] = acc",
            "{out}"
        );
    }

    /// A total a later loop goes on with is not cut out rounded by the reader behind both.
    #[test]
    fn a_total_a_later_loop_goes_on_with_is_not_cut_out_rounded() {
        let goes_on = "for k in 0..8:\n  x = load X[k]\n  acc <- add(acc, x) over k\nfor k in 0..8 seed=false:\n  z = load Y[k]\n  acc <- add(acc, z) over k\nf16 y = acc\nO[0] = y";
        let out = body_text(&reductions_outlined(&body(goes_on)).unwrap()).unwrap();
        assert!(out.contains("f16 y = acc\nO[0] = y"), "{out}");
    }
}
