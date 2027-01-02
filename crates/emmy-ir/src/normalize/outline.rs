//! The kernel a cut reads: every value a piece could compute ahead of its readers, a call of a subroutine.
//!
//! The values are the reductions, at any depth, and the repeated work: what reads fewer coordinates than its reader, and
//! so is computed again at each of the others ([`Reading::repeated`]), and what goes into two computations
//! ([`Scope::shared`], [`Reading::name_what_goes_into_two`]). It is a reading of a kernel and no part of its normal
//! form: no body is written so, and no identity is taken of it.
//!
//! A value is made a subroutine with everything it is computed from, the values it reads first, so a subroutine calls
//! the ones its value reads. Its parameters are what its body reads of the loops around it, as it reads them: a
//! column read at `2 * a + b` is a value over the columns, and a key head read at `h / 2` a value over the key heads. Of
//! two such boxes the value is over the one of fewer cells, so head and column in one loop or in two are one value
//! ([`over_what_it_reads`]). Two values whose bodies are one text over their parameters are calls of one
//! subroutine, over the box of what the calls read between them ([`Outline::boxed`]), and so are two that are one value over
//! the same cells however each is spelled ([`super::one_value`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::{AffineTerms, affine_sum, affine_terms, canonical_subroutine, unranked, with_bodies};
use super::{extend_simplify_ctx, inner_ctx};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::{Body, Seed, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx};
use crate::field::{Exprs, Names, SubroutineRef};
use crate::statement::*;
use crate::{Name, Result};

/// `body` with each reduction and each value that is repeated work a call of a subroutine, named by its content: what the cut
/// reads. A value of a step stays where it stands, since no kernel ahead of the steps can compute it.
pub(super) fn reductions_outlined(body: &Body) -> Result<Body> {
    super::one_value::one_value_called(&values_apart(body)?)
}

/// [`reductions_outlined`] with a value that is spelled in two ways twice in it.
pub(super) fn values_apart(body: &Body) -> Result<Body> {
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
pub(super) type Key = (Name, Names);

pub(super) fn key(sub: &Subroutine) -> Key {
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

/// The subroutines of one kernel while it is outlined.
#[derive(Default)]
struct Outline {
    /// Every subroutine the kernel reaches, each after the ones it calls. One that was made here has a parameter for
    /// each expression its body reads, of no extent yet.
    held: Vec<Arc<Subroutine>>,
    made: HashSet<Key>,
    /// The one made for each content, whatever order the statements of a copy stood in.
    one: HashMap<Key, Arc<Subroutine>>,
}

impl Outline {
    /// `body`, over the coordinates `axes` and with its value `result` read outside it, with its values calls.
    fn body(&mut self, body: &Body, axes: &[Arc<Axis>], result: Option<Name>) -> Result<Body> {
        let mut around: Vec<Arc<Axis>> = axes.to_vec();
        let ctx = axes.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
            extend_simplify_ctx(&ctx, axis)
        });
        let reading = Reading::of(body, axes, result);
        let mut scope = Scope {
            named: reading.repeated(),
            alike: reading.alike(),
            defined: body.defined().iter().copied().collect(),
            result,
            ..Scope::default()
        };
        if !scope.alike.is_empty() {
            // Which values two computations share is told by the subroutines they would be, so once they are made.
            Outline::default().scope(body, &ctx, &mut around, &mut scope)?;
            let shared = scope.shared(&reading);
            scope.named.extend(shared);
            scope.alike.clear();
        }
        reading.name_what_goes_into_two(&mut scope.named);
        self.scope(body, &ctx, &mut around, &mut scope)
    }

    fn scope(
        &mut self,
        body: &Body,
        ctx: &SimplifyCtx,
        around: &mut Vec<Arc<Axis>>,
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
                around.push(l.axis.clone());
                let outside = held.inside;
                if l.is_reduce() {
                    held.folds += 1;
                    held.inside = held.folds;
                }
                let inner = self.scope(&l.body, &inner_ctx(ctx, stmt), around, held)?;
                held.inside = outside;
                around.pop();
                let stmt = with_bodies(stmt, vec![inner]);
                let Some(totals) = totals(l) else {
                    out.push(stmt);
                    continue;
                };
                let count = totals.len();
                // The loop goes where every total of it is a call, and stands as it is where one is not.
                let mut calls = Vec::with_capacity(count);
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
                        Some(call) => calls.push((total, reader, call)),
                        None => break,
                    }
                }
                if calls.len() < count {
                    held.ahead.push(stmt.clone());
                    out.push(stmt);
                    continue;
                }
                for (total, reader, call) in calls {
                    taken.extend(reader);
                    held.seen(total, &call, around, true);
                    held.ahead.push(call.clone());
                    out.push(call);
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
            let asked = |name: &&Name| held.named.contains(*name) || held.alike.contains(*name);
            let mut call = match stmt.name().filter(asked) {
                Some(name) => self.call(*name, vec![stmt.clone()], ctx, around, held)?,
                None => None,
            };
            if let (Some(name), Some(made)) = (stmt.name(), &call) {
                let named = held.named.contains(name);
                held.seen(*name, made, around, named);
                call = call.filter(|_| named);
            }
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
        around: &[Arc<Axis>],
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
        let Over {
            body: value,
            args,
            axes,
            ..
        } = over_what_it_reads(&as_read(&cone, &[root]), ctx, around)?;
        let of = |body| Subroutine::new(Name::new("_value"), axes.clone().into(), body, root, None);
        let content = key(&*canonical_subroutine(&of(value.clone())?)?);
        let made = match self.one.get(&content) {
            Some(made) => made.clone(),
            None => {
                // Its statements stand as they stood, so written out again it is the kernel it was.
                let made = canonical_subroutine(&of(standing_as(&value, &cone))?)?;
                self.one.insert(content, made.clone());
                if self.made.insert(key(&made)) {
                    self.held.push(made.clone());
                }
                made
            }
        };
        Ok(Some(Call::of(root, &made, args.into())))
    }

    /// `body`, whose calls pass each parameter what its reader reads, with each subroutine that was made over the box
    /// of what its calls pass it.
    fn boxed(self, body: &Body) -> Result<Body> {
        let mut spans: HashMap<Key, Vec<Option<Span>>> = HashMap::new();
        let held = self.held;
        self::spans(body, &SimplifyCtx::empty(), &self.made, &mut spans);
        // The callers first: what a subroutine passes on is told over its own box.
        let mut own: Vec<(Vec<Arc<Axis>>, Body)> = Vec::with_capacity(held.len());
        for sub in held.iter().rev() {
            let mut at = HashMap::new();
            let mut axes = Vec::with_capacity(sub.axes.len());
            for (place, axis) in sub.axes.iter().enumerate() {
                let passed = spans.get(&key(sub)).map(|spans| spans[place]);
                if passed == Some(None) && axis.extent.is_static() {
                    let why = format!("no range is told of what {} is called at", sub.name);
                    return Err(crate::Error::Value(why));
                }
                let span = passed.flatten();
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
            own.push((axes, stated));
        }
        // Then the callees first: a subroutine is named by what it calls.
        let mut given: HashMap<Key, Arc<Subroutine>> = HashMap::new();
        for (sub, (axes, stated)) in held.iter().zip(own.into_iter().rev()) {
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
#[derive(Default)]
struct Scope {
    /// The values that are made calls beside the reductions.
    named: HashSet<Name>,
    /// The values that may be one with another: the walk says what subroutine each would be and leaves it.
    alike: HashSet<Name>,
    /// Every name the body defines.
    defined: HashSet<Name>,
    /// The value of the body, where it is a subroutine's.
    result: Option<Name>,
    /// The statements ahead of this one, in its scope and the ones around it.
    ahead: Vec<Arc<Statement>>,
    /// How many loops that fold the walk has met, and the one it is inside: `0` is the kernel's own statements.
    folds: usize,
    inside: usize,
    /// Each value the walk met that is a call or may be one.
    met: HashMap<Name, Met>,
}

/// A value as the call it is or would be: the subroutine, the computation it stands in and the place it is read at,
/// each loop by its depth.
struct Met {
    sub: Key,
    at: (usize, Vec<Expression>),
    called: bool,
}

impl Scope {
    fn seen(&mut self, name: Name, call: &Arc<Statement>, around: &[Arc<Axis>], called: bool) {
        if let Statement::Call(call) = &**call {
            let depth: HashMap<Name, Name> = (around.iter().enumerate())
                .map(|(at, axis)| (axis.name, Name::new(&format!("a{at}"))))
                .collect();
            let args = call.args.iter().map(|arg| arg.rename_by(&depth));
            let met = Met {
                sub: key(&call.target.0),
                at: (self.inside, args.collect()),
                called,
            };
            self.met.insert(name, met);
        }
    }

    /// The values that go into more than one computation, the kernel's own statements or a subroutine each: one that is
    /// a call elsewhere, and one computed in two computations or at two places. Where each copy goes into a copy of
    /// its own of one other value, the repeated work is that value's.
    fn shared(&self, reading: &Reading) -> Vec<Name> {
        let mut groups: HashMap<&Key, Vec<Name>> = HashMap::new();
        for (name, met) in &self.met {
            groups.entry(&met.sub).or_default().push(*name);
        }
        let mut out = Vec::new();
        for names in groups.values() {
            if names.iter().all(|name| self.met[name].called) {
                continue;
            }
            let places: HashSet<_> = names.iter().map(|name| &self.met[name].at).collect();
            let copies = places.len();
            let called = names.iter().any(|name| self.met[name].called);
            let into: HashSet<Name> = (names.iter())
                .flat_map(|name| reading.into.get(name).into_iter().flatten().copied())
                .collect();
            let met: Option<HashSet<&Key>> = (into.iter())
                .map(|name| self.met.get(name).map(|met| &met.sub))
                .collect();
            let of_one = met.is_some_and(|met| met.len() == 1) && into.len() >= copies;
            if called || copies > 1 && !of_one {
                out.extend(names);
            }
        }
        out
    }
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

/// The names `stmt` reads, in the order it says them: no order may follow how a name is spelled.
fn reads_of(stmt: &Statement) -> Vec<Name> {
    let said = stmt.own_expressions();
    let said = said.iter().flat_map(|expression| expression.free_vars());
    crate::body::unique(said.chain(stmt.deps()))
}

/// `body`, which stores nothing, with each statement ahead of the first one that reads it, from the values `roots` back:
/// two copies of one computation that stood among other statements are one text. A scope that reads what it folds, or
/// gives one name twice, stands as it is.
pub(super) fn as_read(body: &Body, roots: &[Name]) -> Body {
    let stmts = body.stmts();
    let mut gives: HashMap<Name, usize> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        for name in crate::body::exposed_defines(stmt) {
            if gives.insert(name, at).is_some() {
                return body.clone();
            }
        }
    }
    let reads: Vec<Vec<Name>> = (stmts.iter())
        .map(|stmt| {
            let inner = stmt.nested();
            let inner = inner.iter().flat_map(|inner| inner.iter_stmts());
            let read = inner.flat_map(|stmt| reads_of(&stmt));
            reads_of(stmt).into_iter().chain(read).collect()
        })
        .collect();
    let folds = |at: usize| matches!(&*stmts[at], Statement::Accum(_) | Statement::Init(_));
    let read_as_it_folds = (reads.iter().enumerate()).any(|(at, read)| {
        (read.iter().filter_map(|name| gives.get(name))).any(|given| folds(*given) && *given != at)
    });
    if read_as_it_folds {
        return body.clone();
    }
    let mut out = Vec::with_capacity(stmts.len());
    let mut taken = vec![false; stmts.len()];
    // Each statement waits twice: it opens with what it reads ahead of it, and is taken when it is met again.
    let ends = (0..stmts.len()).filter(|at| folds(*at));
    let ends = ends.chain(roots.iter().filter_map(|name| gives.get(name).copied()));
    let mut waiting: Vec<(usize, bool)> = ends.map(|at| (at, false)).collect();
    waiting.reverse();
    while let Some((at, open)) = waiting.pop() {
        if taken[at] {
            continue;
        }
        if !open {
            waiting.push((at, true));
            let read = reads[at].iter().rev().filter_map(|name| gives.get(name));
            waiting.extend(
                read.filter(|given| **given != at)
                    .map(|given| (*given, false)),
            );
            continue;
        }
        taken[at] = true;
        let nested = stmts[at].nested().into_iter();
        let nested: Vec<Body> = nested.map(|inner| as_read(&inner, roots)).collect();
        out.push(match nested.is_empty() {
            true => stmts[at].clone(),
            false => with_bodies(&stmts[at], nested),
        });
    }
    body.rebuilt(out)
}

/// `body` with the statements of each scope in the order `given`, which holds the same ones, has them in.
fn standing_as(body: &Body, given: &Body) -> Body {
    // A statement is told by a name it gives, the same one whatever order its own body stands in.
    let of = |stmt: &Arc<Statement>| {
        let given = crate::body::exposed_defines(stmt).into_iter();
        given.min_by(|a, b| a.as_str().cmp(b.as_str()))
    };
    let places: HashMap<Option<Name>, usize> = given.stmts().iter().map(of).zip(0..).collect();
    let mut stmts = body.stmts().to_vec();
    stmts.sort_by_key(|stmt| places.get(&of(stmt)).copied());
    let inner = |stmt: &Arc<Statement>| {
        let given = places.get(&of(stmt)).map(|at| given.stmts()[*at].nested());
        let pairs = stmt.nested().into_iter().zip(given.unwrap_or_default());
        with_bodies(
            stmt,
            pairs
                .map(|(body, given)| standing_as(&body, &given))
                .collect(),
        )
    };
    body.rebuilt(stmts.iter().map(inner).collect())
}

// --- the parameters of a value ---------------------------------------------------------------------------

/// A value over the parameters its body has: the body, what its reader passes each, and an axis for each.
struct Over {
    body: Body,
    args: Vec<Expression>,
    axes: Vec<Arc<Axis>>,
    /// The cells of the box of the parameters, a loop of a named size left out.
    cells: i128,
}

/// `cone` over the parameters it reads ([`over_loops`]), or over those it has where each loop it reads by its first
/// digits alone is the loop of those ([`first_digits`]), if their box has fewer cells. A head `c / 128` beside the key
/// column `128 * (c / 384) + k` is a box of 48 heads by 2,048 columns. Read of the 48 heads the column is `k` beside its
/// head, and the value is over 48 by 128, the cells a reader loads.
fn over_what_it_reads(cone: &Body, ctx: &SimplifyCtx, around: &[Arc<Axis>]) -> Result<Over> {
    let plain = over_loops(cone, ctx, around);
    let digits = first_digits(cone, around);
    if digits.is_empty() {
        return Ok(plain);
    }
    let times = |op, name: &Name, by: i64| {
        Expression::apply(op, vec![Expression::var(name), Expression::int(by)])
    };
    let of = (digits.iter())
        .map(|(axis, by)| (axis.name, times(Operation::Multiply, &axis.name, *by)))
        .collect();
    let ctx = (digits.iter()).fold(ctx.clone(), |ctx, (axis, _)| {
        extend_simplify_ctx(&ctx, axis)
    });
    let around: Vec<Arc<Axis>> = (around.iter())
        .map(|axis| {
            let held = digits.iter().find(|(digit, _)| digit.name == axis.name);
            held.map_or_else(|| axis.clone(), |(digit, _)| digit.clone())
        })
        .collect();
    let mut read = over_loops(
        &super::simplify_in(&cone.substitute(&of), &ctx)?,
        &ctx,
        &around,
    );
    if read.cells >= plain.cells {
        return Ok(plain);
    }
    // The reader passes the digits of its own loop.
    let passed = (digits.iter())
        .map(|(axis, by)| (axis.name, times(Operation::Divide, &axis.name, *by)))
        .collect();
    (read.args.iter_mut()).for_each(|arg| *arg = arg.substitute(&passed));
    Ok(read)
}

/// `cone` with each expression it reads of the loops `around` it a parameter: the expressions, in the order the cone
/// reads them, and an axis for each parameter. Where the box of those expressions has more cells than the loops
/// themselves, as a row beside its quotient has, the parameters are the loops. The axis of a loop of a named size is
/// that loop's; of any other the extent is not told here.
fn over_loops(cone: &Body, ctx: &SimplifyCtx, around: &[Arc<Axis>]) -> Over {
    let mut taken = Arguments {
        around: (around.iter())
            .map(|axis| (axis.name, axis.extent.clone()))
            .collect(),
        ctx,
        stem: parameters(cone),
        alone: HashSet::new(),
        args: Vec::new(),
    };
    let mut body = taken.over(cone);
    taken.told_by_others(&mut body, told_by);
    while taken.wider_than_its_loops() {
        taken.args.clear();
        body = taken.over(cone);
        taken.told_by_others(&mut body, told_by);
    }
    // Asked last: the half and the eighth of a loop beside its last digit are that loop, and it is taken for them above.
    taken.told_by_others(&mut body, told_by_first_digits);
    let axes = (taken.args.iter().enumerate())
        .map(|(place, arg)| {
            let named = arg.as_var().map(|name| &taken.around[name]);
            let extent = named.filter(|extent| !extent.is_static());
            let extent = extent.cloned().unwrap_or_else(|| Dim::static_(1));
            Axis::new(&format!("{}{place}", taken.stem), extent, None)
        })
        .collect();
    let cells = (taken.args.iter())
        .filter(|arg| taken.ranged(arg))
        .filter_map(|arg| Span::of(arg, ctx))
        .fold(1, |cells, span| {
            i128::saturating_mul(cells, span.extent().into())
        });
    Over {
        body,
        args: taken.args,
        axes,
        cells,
    }
}

/// The loops of `around` that `cone` reads by their first digits alone, each as the loop of those: every read of it is a
/// quotient, and the greatest number that divides them all, over 1, is what the digits are behind. The axis keeps the
/// name.
fn first_digits(cone: &Body, around: &[Arc<Axis>]) -> Vec<(Arc<Axis>, i64)> {
    fn reads(read: &Expression, by: &mut HashMap<Name, i64>) {
        if let Some((Operation::Divide | Operation::FloorDivide, [of, over])) = read.operation()
            && let (Some(name), Some(over)) = (of.as_var(), over.int_literal())
        {
            let held = by.entry(*name).or_insert(0);
            *held = divisor(*held, over);
            return;
        }
        if let Some(name) = read.as_var() {
            by.insert(*name, 1);
        }
        read.each_child(&mut |child| reads(child, by));
    }
    let mut by = HashMap::new();
    for stmt in cone.iter_stmts() {
        stmt.own_expressions()
            .iter()
            .for_each(|read| reads(read, &mut by));
        stmt.binds_axes().iter().for_each(|name| {
            by.insert(*name, 1);
        });
    }
    (around.iter())
        .filter_map(|axis| {
            let (by, extent) = (*by.get(&axis.name)?, axis.extent.as_static()?);
            let digits = Dim::static_((extent + by - 1) / by);
            (by > 1).then(|| (Axis::new(&axis.name, digits, None), by))
        })
        .collect()
}

struct Arguments<'a> {
    around: HashMap<Name, Dim>,
    ctx: &'a SimplifyCtx,
    /// What the name of a parameter is ahead of its place.
    stem: String,
    /// The loops that are a parameter each, and never part of an expression that is one.
    alone: HashSet<Name>,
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
        if expression.as_var().is_some() {
            return self.parameter(expression.clone());
        }
        let tests = (expression.operation()).is_some_and(|(op, _)| op.is_comparison());
        if class == ExprClass::Index && !tests {
            let mut form = affine_terms(expression, class);
            // The part of the sum that is one parameter, with the number the sum ends in.
            let of_one = |term: &Expression| {
                let mut read = term.free_vars().into_iter();
                read.all(|name| self.around.contains_key(&name) && !self.alone.contains(&name))
            };
            let terms = std::mem::take(&mut form.terms);
            let (own, rest): (Vec<_>, Vec<_>) =
                terms.into_iter().partition(|(_, held)| of_one(held));
            let own = AffineTerms {
                terms: own,
                ..form.clone()
            };
            let one = affine_sum(own.clone(), &|_| unranked());
            let ranged = !own.terms.is_empty() && self.ranged(&one);
            if ranged || own.terms.len() + rest.len() > 1 {
                form.terms = (rest.into_iter())
                    .map(|(times, term)| (times, self.of(&term, class)))
                    .collect();
                if ranged {
                    form.offset = 0.0;
                    form.terms.push((1.0, self.parameter(one)));
                } else {
                    let own = own.terms.into_iter();
                    let own: Vec<_> = own
                        .map(|(times, term)| (times, self.of(&term, class)))
                        .collect();
                    form.terms.extend(own);
                }
                return affine_sum(form, &|_| unranked());
            }
        }
        expression.map_children(&mut |child| self.of(child, class))
    }

    /// Leaves out of `body`, which reads the parameters, each one the others tell: a quotient of a loop that is a
    /// parameter itself, and a sum of others, as `32 * h + c + 64` is beside `h` and `c`. The widest first, and of two
    /// as wide the longer.
    fn told_by_others(&mut self, body: &mut Body, told_by: Told) {
        let names: Vec<Name> = (0..self.args.len())
            .map(|place| Name::new(&format!("{}{place}", self.stem)))
            .collect();
        let extent = |arg: &Expression| Span::of(arg, self.ctx).map_or(i64::MAX, Span::extent);
        let mut order: Vec<usize> = (0..names.len()).collect();
        order.sort_by_cached_key(|place| {
            (
                self.args[*place].as_var().is_some(),
                -extent(&self.args[*place]),
                std::cmp::Reverse(self.args[*place].text().len()),
            )
        });
        let mut left: Vec<usize> = (0..names.len()).collect();
        let mut told: Vec<(Name, Expression)> = Vec::new();
        for place in order {
            let others: Vec<(&Expression, Name)> = (left.iter())
                .filter(|other| **other != place)
                .map(|other| (&self.args[*other], names[*other]))
                .collect();
            if let Some(as_others) = told_by(&self.args[place], &others, self.ctx) {
                left.retain(|other| *other != place);
                told.push((names[place], as_others));
            }
        }
        if told.is_empty() {
            return;
        }
        // One told by others that were left out later reads those as they are told.
        for (name, as_others) in told {
            *body = body.substitute(&HashMap::from([(name, as_others)]));
        }
        let placed = (left.iter().enumerate())
            .map(|(at, place)| (names[*place], Expression::var(&names[at])))
            .collect();
        *body = body.substitute(&placed);
        self.args = left.iter().map(|place| self.args[*place].clone()).collect();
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

    /// Whether some parameters that read loops in common have a box of more cells than those loops have trips, a loop
    /// of a named size left out. Then those of the loops that a parameter reads by itself become `alone`, and all of them
    /// where none is or it was not enough.
    fn wider_than_its_loops(&mut self) -> bool {
        let mut parts: Vec<(HashSet<Name>, i128)> = Vec::new();
        for arg in self.args.iter().filter(|arg| self.ranged(arg)) {
            let mut loops: HashSet<Name> = arg.free_vars().into_iter().collect();
            let mut cells = Span::of(arg, self.ctx).map_or(1, |span| span.extent().into());
            parts.retain(|(held, of_held)| {
                let apart = held.is_disjoint(&loops);
                if !apart {
                    loops.extend(held);
                    cells = i128::saturating_mul(cells, *of_held);
                }
                apart
            });
            parts.push((loops, cells));
        }
        let before = self.alone.len();
        for (loops, cells) in parts {
            let trips = (loops.iter()).filter_map(|name| self.around[name].as_static());
            let trips = trips.fold(1, |trips, extent| {
                i128::saturating_mul(trips, extent.into())
            });
            if cells > trips {
                let own = self
                    .args
                    .iter()
                    .filter_map(|arg| match arg.free_vars()[..] {
                        [name] => Some(name),
                        _ => None,
                    });
                let own = own.filter(|name| loops.contains(name) && !self.alone.contains(name));
                let own: Vec<Name> = own.collect();
                match own.is_empty() {
                    true => self.alone.extend(loops),
                    false => self.alone.extend(own),
                }
            }
        }
        self.alone.len() > before
    }
}

/// What a parameter is over the names of others, where they tell it.
type Told = fn(&Expression, &[(&Expression, Name)], &SimplifyCtx) -> Option<Expression>;

/// `read` over the names of `others`: each loop it reads is one of them, or it is a sum of them and a number.
fn told_by(
    read: &Expression,
    others: &[(&Expression, Name)],
    _: &SimplifyCtx,
) -> Option<Expression> {
    let bare: HashMap<Name, Expression> = (others.iter())
        .filter_map(|(other, name)| Some((*other.as_var()?, Expression::var(name))))
        .collect();
    if read.free_vars().iter().all(|name| bare.contains_key(name)) {
        return Some(read.substitute(&bare));
    }
    let mut form = affine_terms(read, ExprClass::Index);
    let mut sum = Vec::new();
    for (other, name) in others {
        let of = affine_terms(other, ExprClass::Index);
        let by = of
            .terms
            .first()
            .map_or(0.0, |(times, term)| whole(times_of(term, &form) / times));
        if by == 0.0
            || !of
                .terms
                .iter()
                .all(|(times, term)| times_of(term, &form) == by * times)
        {
            continue;
        }
        form.terms
            .retain(|(_, held)| of.terms.iter().all(|(_, term)| term != held));
        form.offset -= by * of.offset;
        sum.push((by, Expression::var(name)));
    }
    if !form.terms.is_empty() || sum.is_empty() {
        return None;
    }
    form.terms = sum;
    Some(affine_sum(form, &|_| unranked()))
}

/// `read` where it is a multiple of the first digits of one of `others` and a number, over the name of that one: beside
/// a column `128 * h + c` of the head `h`, where `c` stays below 128, the head is that column over 128, and beside a query
/// head `v / 128` the key head `v / 256` is half of it.
fn told_by_first_digits(
    read: &Expression,
    others: &[(&Expression, Name)],
    ctx: &SimplifyCtx,
) -> Option<Expression> {
    let over = |of: &Expression, by: i64| {
        Expression::apply(Operation::Divide, vec![of.clone(), Expression::int(by)])
    };
    let parted = |e: &Expression| match e.operation() {
        Some((Operation::Divide | Operation::FloorDivide, [of, by])) => {
            by.int_literal().map(|by| (of.clone(), by))
        }
        _ => None,
    };
    let form = affine_terms(read, ExprClass::Index);
    let (first, held) = form.terms.first()?;
    let (place, by) = parted(held).unwrap_or((held.clone(), 1));
    others.iter().find_map(|(other, name)| {
        // What one of the first digits counts, where `other` holds the same place, parted finer or as `read` has it.
        let whole_of = affine_terms(other, ExprClass::Index);
        let unit = whole_of.terms.iter().find_map(|(times, held)| {
            let (its, least) = parted(held).unwrap_or((held.clone(), 1));
            (its == place && by % least == 0).then_some(by / least * whole(*times) as i64)
        });
        let unit = unit.filter(|unit| *unit > 0)?;
        let digits = over(other, unit).simplify(ctx).ok()?;
        let told = affine_terms(&digits, ExprClass::Index);
        let times = first / times_of(held, &told);
        let same = |(own, held): &(f64, Expression)| times_of(held, &told) * times == *own;
        let all = told.terms.len() == form.terms.len() && form.terms.iter().all(same);
        (all && whole(times) != 0.0).then(|| {
            let as_told = AffineTerms {
                terms: vec![(times, over(&Expression::var(name), unit))],
                offset: form.offset - times * told.offset,
                float: false,
            };
            affine_sum(as_told, &|_| unranked())
        })
    })
}

/// How many times `form` holds `term`.
fn times_of(term: &Expression, form: &AffineTerms) -> f64 {
    let held = form.terms.iter().find(|(_, held)| held == term);
    held.map_or(0.0, |(times, _)| *times)
}

/// `times` where it is a whole number, else `0`.
fn whole(times: f64) -> f64 {
    if times.fract() == 0.0 { times } else { 0.0 }
}

/// The numbers a parameter's calls pass it: from `lo` to `hi`, all of them `lo` and a whole number of `step`s.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Span {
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
    pub(super) fn of(read: &Expression, ctx: &SimplifyCtx) -> Option<Span> {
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

    /// Whether every one of them is a cell of a loop of `extent` trips.
    pub(super) fn within(self, extent: i64) -> bool {
        self.lo >= 0 && self.hi < extent
    }

    fn extent(self) -> i64 {
        (self.hi - self.lo) / self.step.max(1) + 1
    }

    /// The number passed at the place `name` of the box.
    fn passed(self, name: &Name) -> Expression {
        let terms = vec![(self.step.max(1) as f64, Expression::var(name))];
        let form = AffineTerms {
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

// --- the values that are repeated work --------------------------------------------------------------------------

/// The loops a value moves with: another value at each trip. A loop it reads only as a quotient or a remainder that
/// takes fewer values than the loop has trips stands with those terms in `through`.
#[derive(Clone, Default)]
struct Moves {
    of: HashSet<Name>,
    through: BTreeMap<Name, Vec<Expression>>,
}

/// A value that computes, and the value it is a copy of.
struct Value {
    name: Name,
    copies: Option<Name>,
    /// Whether it stands under no condition: one that does is named nowhere.
    plain: bool,
}

/// How the values of one body are read.
#[derive(Default)]
struct Reading {
    values: Vec<Value>,
    computed: HashSet<Name>,
    moves: HashMap<Name, Moves>,
    /// The extent of each loop, and the values computed from what a buffer holds.
    extents: HashMap<Name, Option<i64>>,
    given: HashSet<Name>,
    /// Per value, the loops each of its readers moves with, and the values they define; a store defines its buffer.
    readers: HashMap<Name, Vec<HashSet<Name>>>,
    into: HashMap<Name, HashSet<Name>>,
    /// The buffers the body stores.
    stored: HashSet<Name>,
    /// Per value, a number that two copies of one computation share: what it does and to what, and not where.
    does: HashMap<Name, u64>,
}

impl Reading {
    fn of(body: &Body, axes: &[Arc<Axis>], result: Option<Name>) -> Reading {
        let mut reading = Reading::default();
        let mut around: Vec<Arc<Axis>> = axes.to_vec();
        let own = axes.iter().map(|axis| (axis.name, axis.extent.as_static()));
        reading.extents.extend(own);
        reading.scope(body, &SimplifyCtx::empty(), &mut around, true);
        if let Some(result) = result {
            let all = axes.iter().map(|axis| axis.name).collect();
            reading.readers.entry(result).or_default().push(all);
        }
        reading
    }

    /// The values that are repeated work inside what computes them: one that reads only some of the coordinates a reader
    /// of it reads is computed again at each of the others, wherever a loop order would place it. A reduction is
    /// no such value, since each is a subroutine, and neither is a load, a constant or a copy of a value that is one
    /// already: they compute nothing.
    fn repeated(&self) -> HashSet<Name> {
        let mut named = HashSet::new();
        for value in self.values.iter().filter(|value| value.plain) {
            let moves = &self.moves[&value.name];
            let further = |read: &HashSet<Name>| {
                read.iter().any(|name| {
                    !moves.of.contains(name) && self.extents.get(name) != Some(&Some(1))
                })
            };
            if self.given.contains(&value.name)
                && self
                    .readers
                    .get(&value.name)
                    .is_some_and(|read| read.iter().any(further))
                && !value.copies.is_some_and(|held| named.contains(&held))
            {
                named.insert(value.name);
            }
        }
        named
    }

    /// Adds to `named` each value that goes into two of the computations the values of `named` and the reductions leave:
    /// left out, it would be computed in each. A value's readers stand behind it, so from the last value back each is
    /// asked once.
    fn name_what_goes_into_two(&self, named: &mut HashSet<Name>) {
        let mut goes: HashMap<Name, HashSet<Name>> = HashMap::new();
        for value in self.values.iter().rev() {
            let mut into: HashSet<Name> = HashSet::new();
            for reader in self.into.get(&value.name).into_iter().flatten() {
                match goes.get(reader).filter(|_| !named.contains(reader)) {
                    Some(goes) => into.extend(goes),
                    // The kernel's own statements are one computation, whatever they store.
                    None if self.stored.contains(reader) => {
                        into.insert(Name::from(""));
                    }
                    None => {
                        into.insert(*reader);
                    }
                }
            }
            if into.len() > 1 && value.plain && self.reads_a_loop(value.name) {
                named.insert(value.name);
            }
            goes.insert(value.name, into);
        }
    }

    fn reads_a_loop(&self, name: Name) -> bool {
        let moves = &self.moves[&name];
        !moves.of.is_empty() || !moves.through.is_empty()
    }

    /// The values that read a loop and do what another value does.
    fn alike(&self) -> HashSet<Name> {
        let mut doing: HashMap<u64, Vec<Name>> = HashMap::new();
        for value in self.values.iter().filter(|value| value.plain) {
            if self.reads_a_loop(value.name) {
                doing
                    .entry(self.does[&value.name])
                    .or_default()
                    .push(value.name);
            }
        }
        (doing.into_values().filter(|names| names.len() > 1))
            .flatten()
            .collect()
    }

    /// What `stmt` does and to what: its operation over what the values it reads do, with no loop and no index.
    fn doing(&self, stmt: &Statement) -> u64 {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut state = DefaultHasher::new();
        stmt.ty().name().hash(&mut state);
        stmt.dtype().hash(&mut state);
        stmt.external_reads().hash(&mut state);
        if let Statement::Call(call) = stmt {
            call.target.name.hash(&mut state);
        } else if !matches!(stmt, Statement::Load(_)) {
            for expression in stmt.own_expressions() {
                (expression.rename(&mut |_| Some(Name::from("_")))).hash(&mut state);
            }
        }
        for name in reads_of(stmt) {
            self.does.get(&name).hash(&mut state);
        }
        state.finish()
    }

    fn scope(&mut self, body: &Body, ctx: &SimplifyCtx, around: &mut Vec<Arc<Axis>>, plain: bool) {
        for stmt in body.stmts() {
            let mut moves = self.moved(stmt, ctx, around);
            // A store is another at each trip of every loop around it, and a fold at each trip of what it folds.
            let mut read = moves.of.clone();
            match &**stmt {
                Statement::Write(_) => read.extend(around.iter().map(|axis| axis.name)),
                Statement::Accum(accum) => read.extend(accum.axes.iter().copied()),
                _ => {}
            }
            let given = match &**stmt {
                Statement::Write(write) => {
                    self.stored.insert(write.output);
                    vec![write.output]
                }
                _ => stmt.defines(),
            };
            for name in stmt.deps() {
                self.readers.entry(name).or_default().push(read.clone());
                self.into.entry(name).or_default().extend(&given);
            }
            if let Statement::Loop(l) = &**stmt {
                self.extents.insert(l.axis.name, l.axis.extent.as_static());
                around.push(l.axis.clone());
                self.scope(&l.body, &inner_ctx(ctx, stmt), around, plain);
                around.pop();
                for name in l.body.defined_states() {
                    if let Some(moves) = self.moves.get_mut(name) {
                        moves.of.remove(&l.axis.name);
                        moves.through.remove(&l.axis.name);
                    }
                }
                continue;
            }
            let nested = stmt.nested();
            for inner in &nested {
                self.scope(inner, ctx, around, false);
            }
            let does = self.doing(stmt);
            let given = !stmt.external_reads().is_empty()
                || stmt.deps().iter().any(|name| self.given.contains(name));
            for name in stmt.defines() {
                if given {
                    self.given.insert(name);
                }
                self.does.insert(name, does);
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
            self.values.push(Value {
                name,
                copies,
                plain,
            });
        }
    }

    /// What `stmt` moves with: what its own expressions do, and what the values it reads do.
    fn moved(&self, stmt: &Statement, ctx: &SimplifyCtx, around: &[Arc<Axis>]) -> Moves {
        let extents: HashMap<Name, Option<i64>> = (around.iter())
            .map(|axis| (axis.name, axis.extent.as_static()))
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

/// Whether `terms`, each of the loop `name` alone, are digits of it that tell the trip between them: from the lowest
/// up, `name / by % count` tells the next digit of a loop whose place in every `by` trips is told already.
fn together(terms: &[Expression], name: Name, extent: Option<i64>) -> bool {
    let parts = |term: &Expression, of: &dyn Fn(Operation) -> bool| {
        let (op, whole, by) = term.as_binary()?;
        Some((
            whole.clone(),
            by.int_literal().filter(|by| of(op) && *by > 0)?,
        ))
    };
    let digit = |term: &Expression| {
        let (whole, count) = match parts(term, &|op| op == Operation::Remainder) {
            Some((whole, count)) => (whole, Some(count)),
            None => (term.clone(), None),
        };
        let (whole, by) = parts(&whole, &|op| op.is_division()).unwrap_or((whole, 1));
        (whole.as_var() == Some(&name)).then_some((by, count))
    };
    let mut digits: Vec<(i64, Option<i64>)> = terms.iter().filter_map(digit).collect();
    digits.sort();
    let mut told: i64 = 1;
    for (by, count) in digits {
        if told % by != 0 {
            continue;
        }
        let Some(count) = count else {
            return true;
        };
        let block = by.saturating_mul(count);
        told = if block % told == 0 { block } else { told };
    }
    extent.is_some_and(|extent| told >= extent)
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
            lines[0].starts_with("sub s_") && lines[0].ends_with("(p0 in 0..4) -> v2:"),
            "{out}"
        );
        assert_eq!(
            lines[1..4],
            [
                "  for v0 in 0..8:",
                "    v1 = load X[p0, v0]",
                "    v2 <- add(v2, v1) over v0"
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

    /// A head of six reads the keys of its group of two, `4 * (h / 2) + k`. The value is over heads and `k`, the cells its
    /// readers load, and not over each head and every key column: also where a reader has head and column in one loop.
    #[test]
    fn a_value_read_at_the_keys_of_its_own_group_is_over_those_keys() {
        let value = |head: &str, key: &str, deep: &str| {
            format!(
                "{deep}for v in 0..5:\n{deep}  f32 a = load A[{head}, v]\n{deep}  f32 b = load K[{key}, v]\n{deep}  p = a * b\n{deep}  y <- add(y, p) over v\n"
            )
        };
        let reader = |head: &str, group: &str, column: &str| {
            let y = value(head, &format!("4 * ({group}) + k"), "    ");
            format!(
                "  for k in 0..4:\n{y}    f32 s = load S[{head}, k, {column}]\n    q = y * s\n    z <- add(z, q) over k\n"
            )
        };
        let apart = format!(
            "for h in 0..6:\n  for j in 0..4:\n{}    O[h, j] = z",
            reader("h", "h / 2", "j")
                .replace("\n  ", "\n    ")
                .replacen("  for k", "    for k", 1)
        );
        let joined = format!(
            "for c in 0..24:\n{}  O[c] = z",
            reader("c / 4", "c / 8", "c % 4")
        );
        for text in [&apart, &joined] {
            let out = body_text(&reductions_outlined(&body(text)).unwrap()).unwrap();
            assert!(out.contains("(p0 in 0..6, p1 in 0..4) -> "), "{out}");
            assert!(!out.contains("in 0..12"), "{out}");
        }
    }

    /// A total a later loop goes on with is not cut out rounded by the reader behind both.
    #[test]
    fn a_total_a_later_loop_goes_on_with_is_not_cut_out_rounded() {
        let goes_on = "for k in 0..8:\n  x = load X[k]\n  acc <- add(acc, x) over k\nfor k in 0..8 seed=false:\n  z = load Y[k]\n  acc <- add(acc, z) over k\nf16 y = acc\nO[0] = y";
        let out = body_text(&reductions_outlined(&body(goes_on)).unwrap()).unwrap();
        assert!(out.contains("f16 y = acc\nO[0] = y"), "{out}");
    }

    fn outlined(given: &str) -> String {
        body_text(&reductions_outlined(&body(given)).unwrap()).unwrap()
    }

    /// The parameters of each subroutine of `text`, and the statement that computes its value.
    fn headers(text: &str) -> Vec<String> {
        let mut found: Vec<String> = Vec::new();
        let mut inside = false;
        for line in text.lines() {
            if line.starts_with("sub ") {
                let axes = &line[line.find('(').unwrap()..line.find(" ->").unwrap()];
                found.push(axes.to_string());
                inside = true;
            } else if inside && line.starts_with(' ') {
                // The last statement so far, in place of the one before it.
                let held = found.last_mut().unwrap();
                let axes = held.split(": ").next().unwrap().to_string();
                *held = format!("{axes}: {}", line.trim());
            } else {
                inside = false;
            }
        }
        found
    }

    /// A product a statistic folds is a subroutine as the one the output reads is, and the two are one.
    #[test]
    fn a_reduction_inside_a_reduction_is_a_subroutine_of_its_own() {
        let given = "for i in 0..4:\n  for j in 0..6:\n    for k in 0..5:\n      a = load x[i, k]\n      b = load w[j, k]\n      p0 = a * b\n      h <- add(h, p0) over k\n    q = h * h\n    m <- add(m, q) over j\n  for c in 0..6:\n    for l in 0..5:\n      d = load x[i, l]\n      e = load w[c, l]\n      f = d * e\n      g <- add(g, f) over l\n    o = g / m\n    y[i, c] = o";
        let out = outlined(given);
        // A parameter takes no name the body has already.
        assert_eq!(
            headers(&out),
            [
                "(p_0 in 0..4, p_1 in 0..6): v4 <- add(v4, v3) over v0",
                "(p0 in 0..4): v3 <- add(v3, v2) over v0"
            ],
            "{out}"
        );
        assert_eq!(out.matches("[x, w](").count(), 3, "{out}");
    }

    /// Reads at `2 * a`, `2 * a + 1` and `16 * b + c` are reads of one value over the columns; one alone is over `a`.
    #[test]
    fn a_parameter_is_what_the_body_reads() {
        let sum = |name: &str, at: &str| {
            format!(
                "  for k_{name} in 0..8:\n    x_{name} = load x[k_{name}, {at}]\n    {name} <- add({name}, x_{name}) over k_{name}\n"
            )
        };
        let pair = format!(
            "for a in 0..16:\n{}{}  s = u + v\n  O[a] = s\nfor b in 0..2:\n  for c in 0..16:\n{}    top <- maximum(top, w) over c\n  P[b] = top",
            sum("u", "2 * a"),
            sum("v", "2 * a + 1"),
            sum("w", "16 * b + c")
                .replace("  for", "    for")
                .replace("    x_", "      x_")
                .replace("    w <-", "      w <-"),
        );
        let out = outlined(&pair);
        assert_eq!(
            headers(&out),
            [
                "(p0 in 0..32): v2 <- add(v2, v1) over v0",
                "(p0 in 0..2): v2 <- maximum(v2, v1) over v0"
            ],
            "{out}"
        );
        assert!(out.contains("(2 * a + 1)"), "{out}");
        let alone = format!("for a in 0..16:\n{}  O[a] = u", sum("u", "2 * a"));
        assert_eq!(
            headers(&outlined(&alone)),
            ["(p0 in 0..16): v2 <- add(v2, v1) over v0"]
        );
        // A row beside its quotient is over the row, not over the two.
        let block = "for a in 0..16:\n  for k in 0..8:\n    x = load X[a, k]\n    y = load Y[a / 4, k]\n    z = x * y\n    u <- add(u, z) over k\n  O[a] = u";
        assert_eq!(
            headers(&outlined(block)),
            ["(p0 in 0..16): v4 <- add(v4, v3) over v0"]
        );
    }

    /// Eight query heads over four key heads, both read off one flat column: a score is over the query heads, and the key
    /// head is half of one. So it is where the operands are read by the head's first column.
    #[test]
    fn a_quotient_of_a_quotient_that_is_a_parameter_is_no_other_parameter() {
        let given = |query: &str, key: &str| {
            format!(
                "for i in 0..6:\n  for v in 0..128:\n    for j in 0..6:\n      for d in 0..16:\n        a = load Q[{query}, i]\n        \
                 b = load K[{key}, j]\n        m = a * b\n        s <- add(s, m) over d\n      e = exp(s)\n      \
                 w = load V[v, j]\n      y = e * w\n      o <- add(o, y) over j\n    O[i, v] = o"
            )
        };
        let scores = |query: &str, key: &str| headers(&outlined(&given(query, key))).remove(0);
        let halved = "(p0 in 0..8, p1 in 0..6, p2 in 0..6): v4 <- add(v4, v3) over v0";
        assert_eq!(scores("v / 16, d", "v / 32, d"), halved);
        assert_eq!(scores("16 * (v / 16) + d", "16 * (v / 32) + d"), halved);
        // Three query heads a pair of key heads: neither tells the other, and the eights of the column tell both in
        // fewer cells than 8 by 6.
        let apart = scores("v / 16, d", "v / 24, d");
        assert!(
            apart.starts_with("(p0 in 0..16, p1 in 0..6, p2 in 0..6)"),
            "{apart}"
        );
        // A packed weight's column by its byte, its half of the byte and its block of scales is the column.
        let weight = outlined(
            "for r in 0..8:\n  for c in 0..4:\n    for k in 0..64:\n      b = load B[r, k / 2]\n      h = load T[b, k % 2]\n      \
             z = load S[r, k / 16]\n      w = h * z\n      x = load X[c, k]\n      p = w * x\n      s <- add(s, p) over k\n    O[r, c] = s",
        );
        assert!(
            weight.contains("p1 in 0..64") && !weight.contains("0..32"),
            "{weight}"
        );
    }

    /// A head of 16 columns has a scale of its own and a norm: a column is told of the head, so a value of both is over the
    /// columns alone.
    #[test]
    fn the_first_digits_of_a_parameter_are_no_other_parameter() {
        let text = outlined(
            "for v in 0..128:\n  for d in 0..16:\n    for k in 0..32:\n      w = load W[16 * (v / 32) + d + 64, k]\n      \
             s = load S[v / 32 + 4]\n      a = w * s\n      q <- add(q, a) over k\n    for e in 0..16:\n      \
             for l in 0..32:\n        x = load W[16 * (v / 32) + e + 64, l]\n        t = load S[v / 32 + 4]\n        \
             b = x * t\n        r <- add(r, b) over l\n      c = r * r\n      n <- add(n, c) over e\n    u = q / n\n    \
             z = load T[v, d]\n    y = u * z\n    o <- add(o, y) over d\n  O[v] = o",
        );
        let over: Vec<String> = headers(&text);
        let over: Vec<&str> = (over.iter())
            .map(|header| header.split_once(':').map_or("", |(over, _)| over))
            .collect();
        assert_eq!(
            over,
            [
                "(p0 in 0..64)",
                "(p0 in 0..4)",
                "(p0 in 0..64)",
                "(p0 in 0..128)"
            ]
        );
        // Heads 16 columns apart that read 24: a column does not tell the head.
        let apart = outlined(
            "for h in 0..4:\n  for c in 0..24:\n    for k in 0..32:\n      w = load W[16 * h + c, k]\n      \
             s = load S[h]\n      a = w * s\n      q <- add(q, a) over k\n    O[h, c] = q",
        );
        assert!(headers(&apart)[0].starts_with("(p0 in 0..4, p1 in 0..24)"));
    }

    /// An operand each column computes again is a subroutine, and what loads alone is none.
    #[test]
    fn a_value_a_loop_repeats_is_a_subroutine() {
        let given = |operand: &str| {
            format!(
                "for i in 0..4:\n  for j in 0..6:\n    for k in 0..5:\n      a = load x[i, k]\n{operand}      b = load w[j, k]\n      c = v * b\n      s <- add(s, c) over k\n    O[i, j] = s"
            )
        };
        let out = outlined(&given("      v = exp(a)\n"));
        assert_eq!(
            headers(&out),
            [
                "(p0 in 0..4, p1 in 0..5): v1 = exp(v0)",
                "(p0 in 0..4, p1 in 0..6): v4 <- add(v4, v3) over v0"
            ],
            "{out}"
        );
        assert_eq!(headers(&outlined(&given("      v = a\n"))).len(), 1);
    }

    /// A value that reads only some of the coordinates its reader reads is computed again at each of the others,
    /// wherever a loop order could place it: a row's norm at each cell of the row, a row operand at each column. What
    /// only loads or converts is no value to store, and neither is what every reader reads as widely.
    #[test]
    fn a_value_of_fewer_coordinates_than_its_reader_is_a_subroutine() {
        let norm = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    q = x * x\n    m <- add(m, q) over k\n  a = m / 3.0\n  b = a + 0.5\n  r = rsqrt(b)\n  for j in 0..8:\n    y = load X[i, j]\n    o = y * r\n    O[i, j] = o";
        assert_eq!(
            headers(&outlined(norm)),
            [
                "(p0 in 0..4): v3 <- add(v3, v2) over v0",
                "(p0 in 0..4): v3 = rsqrt(v2)"
            ]
        );
        let outer = |row: &str| {
            format!(
                "for i in 0..4:\n  a = load X[i]\n{row}  for j in 0..6:\n    b = load Z[j]\n    o = v * b\n    O[i, j] = o"
            )
        };
        assert_eq!(
            headers(&outlined(&outer("  v = sigmoid(a)\n"))),
            ["(p0 in 0..4): v1 = sigmoid(v0)"]
        );
        assert!(headers(&outlined(&outer("  v = a\n"))).is_empty());
        assert!(headers(&outlined(&outer("  f32 v = a\n"))).is_empty());
        // The reader took the value into its subroutine, so nothing of it is left in the kernel's own statements.
        let taken = "for i in 0..4:\n  a = load X[i]\n  v = rsqrt(a)\n  for j in 0..6:\n    for k in 0..8:\n      b = load Y[j, k]\n      p = b * v\n      s <- add(s, p) over k\n    O[i, j] = s";
        let out = outlined(taken);
        let kernel = &out[out.rfind("\nfor i").unwrap()..];
        assert_eq!(kernel.matches("call ").count(), 1, "{out}");
        let whole = "for i in 0..4:\n  a = load X[i]\n  v = exp(a)\n  w = v + 1.0\n  O[i] = w";
        assert!(headers(&outlined(whole)).is_empty());
    }

    /// The exponential a sum and the output both take is one subroutine, whatever stands between its statements.
    #[test]
    fn a_value_two_computations_share_is_a_subroutine() {
        let given = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    m <- maximum(m, x) over k\n  for j in 0..8:\n    y = load X[i, j]\n    d = y - m\n    e = exp(d)\n    s <- add(s, e) over j\n  for c in 0..8:\n    z = load X[i, c]\n    f = z - m\n    g = exp(f)\n    o = g / s\n    O[i, c] = o";
        let out = outlined(given);
        assert_eq!(
            headers(&out),
            [
                "(p0 in 0..4): v2 <- maximum(v2, v1) over v0",
                "(p0 in 0..4, p1 in 0..8): v3 = exp(v2)",
                "(p0 in 0..4): v2 <- add(v2, v1) over v0"
            ],
            "{out}"
        );
        assert!(reductions_outlined(&body(&out)).is_ok());
    }
}
