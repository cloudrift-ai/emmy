//! A kernel as it came: the entry points of the normal form with the first writer behind them.
//!
//! The writer of a Loop IR body may guess, and a body it gets wrong is refused and the kernel compiled as it came.
//! So a kernel as it came is the first writer. It takes only steps that keep every cell and its value: calls
//! written out, expressions simplified, a loop of one trip written as that trip, the statements of the kernel
//! placed with a store ahead of what loads its buffer, and a subroutine that stays named by its content. No loops
//! are joined or shared and no repeated value is named. Whether the order left is one the kernel may run in is
//! told by [`super::behind`]. What is here besides is mechanical: a call is the body of its subroutine at the
//! call's arguments, and the value a store writes is a subroutine of the cell it is stored at.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::simplify::simplify_body;
use super::with_bodies;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::Exprs;
use crate::statement::*;
use crate::{Name, Result};

/// Whether `sub` is a plain value of its parameters: no recurrence, and no value of a step of one.
fn plain_value(sub: &Subroutine) -> bool {
    sub.seed.is_none() && sub.open.is_none()
}

/// Every name `body` holds.
fn names_in(body: &Body, out: &mut HashSet<Name>) {
    out.extend(body.defined().iter().copied());
    out.extend(body.free().iter().copied());
    out.extend(body.axis_names().iter().copied());
}

/// `index` as the one sum of its terms: `7 - (7 - i)` is `i`.
fn index_sum(index: &Expression, ranges: &crate::expr::SimplifyCtx) -> Expression {
    use super::canonical::{affine_sum, affine_terms, unranked};
    use crate::expr::ExprClass;
    let sum = affine_sum(affine_terms(index, ExprClass::Index), &|_| unranked());
    sum.simplify_as(ranges, ExprClass::Index).unwrap_or(sum)
}

struct Expansion {
    taken: HashSet<Name>,
    count: usize,
    /// A subroutine whose calls stay, where one is asked to.
    kept: Option<usize>,
}

/// The values already written out where the walk stands: a subroutine at its arguments, and the name that holds it.
type Written = HashMap<(Name, u64, Vec<Expression>), Name>;

impl Expansion {
    fn fresh(&mut self, name: Name) -> Name {
        loop {
            self.count += 1;
            let fresh = Name::new(&format!("{name}__c{}", self.count));
            if self.taken.insert(fresh) {
                return fresh;
            }
        }
    }

    /// `body` with its calls expanded. A subroutine is written out once at each place it is called at: a second
    /// call of it at the same arguments reads the value of the first, whose name `written` holds and `instead`
    /// gives in place of the second call's. A layer reads one producer along many paths, and written out once a
    /// path it would be longer than any budget holds. The statements of an expanded body wait in a list and are
    /// taken in turn, so a chain of calls however long is no deeper than its loops.
    fn scope(
        &mut self,
        body: &Body,
        written: &Written,
        instead: &HashMap<Name, Name>,
    ) -> Result<Body> {
        let (mut written, mut instead) = (written.clone(), instead.clone());
        let mut out = Vec::with_capacity(body.len());
        let mut waiting: Vec<Arc<Statement>> = body.stmts().iter().rev().cloned().collect();
        while let Some(stmt) = waiting.pop() {
            let stmt = super::once::reading_by(&stmt, &instead);
            let nested = stmt.nested();
            if !nested.is_empty() {
                let mut bodies = Vec::with_capacity(nested.len());
                for inner in &nested {
                    bodies.push(self.scope(inner, &written, &instead)?);
                }
                out.push(with_bodies(&stmt, bodies));
                continue;
            }
            let Statement::Call(call) = &*stmt else {
                out.push(stmt.clone());
                continue;
            };
            let sub = &call.target.0;
            if call.recur.is_some()
                || !plain_value(sub)
                || self.kept == Some(Arc::as_ptr(sub) as usize)
            {
                out.push(stmt.clone());
                continue;
            }
            // The place it is called at, each argument as the one sum of its terms: `7 - (7 - i)` is the place `i`.
            // The sum is what tells two places apart, and what the body is written at where it is the shorter.
            let ranges = crate::expr::SimplifyCtx::empty();
            let sums: Vec<Expression> = call
                .args
                .iter()
                .map(|arg| index_sum(arg, &ranges))
                .collect();
            let args: Vec<Expression> = (call.args.iter().zip(&sums))
                .map(|(arg, sum)| match sum.text().len() < arg.text().len() {
                    true => sum.clone(),
                    false => arg.clone(),
                })
                .collect();
            // A subroutine is told by its name and what it holds: a rewrite of the call may hand back another
            // object of the same subroutine.
            let key = (sub.name, sub.body.content_hash(), sums);
            if let Some(held) = written.get(&key) {
                instead.insert(call.name, *held);
                continue;
            }
            written.insert(key, call.name);
            // The body of the subroutine under names of its own, its result under the call's name, at the
            // arguments of the call.
            let mut own: HashMap<Name, Name> = HashMap::new();
            let held: Vec<Name> = (sub.body.defined().iter())
                .chain(sub.body.axis_names().iter())
                .copied()
                .collect();
            for name in held {
                if name != sub.result && !own.contains_key(&name) {
                    own.insert(name, self.fresh(name));
                }
            }
            own.insert(sub.result, call.name);
            let at: HashMap<Name, Expression> = sub.params().into_iter().zip(args).collect();
            for inner in sub.body.stmts().iter().rev() {
                waiting.push(Statement::substitute(&Statement::rename(inner, &own), &at));
            }
        }
        Ok(body.rebuilt(out))
    }
}

/// `body` with each call of a plain value expanded: the body of the subroutine in place of the call, at the call's
/// arguments. A recurrence's call stays, since its steps are a loop.
pub(super) fn expand_calls(body: &Body) -> Result<Body> {
    // The names of an expanded body are all new but its result's, which is the call's: only the names the kernel
    // has itself can meet them.
    let mut taken = HashSet::new();
    names_in(body, &mut taken);
    let expansion = Expansion {
        taken,
        count: 0,
        kept: None,
    };
    { expansion }.scope(body, &HashMap::new(), &HashMap::new())
}

/// [`expand_calls`] but for the calls of `kept`, which stay: a step of a chain written with what stands between
/// it and the step before, and its reads of that step left as calls.
pub(super) fn expand_calls_but(body: &Body, kept: &Arc<Subroutine>) -> Result<Body> {
    let mut taken = HashSet::new();
    names_in(body, &mut taken);
    let expansion = Expansion {
        taken,
        count: 0,
        kept: Some(Arc::as_ptr(kept) as usize),
    };
    { expansion }.scope(body, &HashMap::new(), &HashMap::new())
}

/// `body` with each loop of one trip written as that trip: its statements where the loop stood, at the first value
/// of its coordinate.
///
/// A loop that starts or carries a fold stays, since the fold is started where its loop stands, and so does a
/// window, a loop with a range or a step, a loop one of whose statements reads the coordinate as a value, and a
/// loop that gives its scope a name the kernel binds elsewhere too, which the loop keeps apart.
fn single_trips(body: &Body) -> Body {
    fn bound(body: &Body, counts: &mut HashMap<Name, usize>) {
        for stmt in body.stmts() {
            for name in (stmt.defines().into_iter()).chain(stmt.binds_axes()) {
                *counts.entry(name).or_default() += 1;
            }
            for inner in stmt.nested() {
                bound(&inner, counts);
            }
        }
    }
    fn scope(body: &Body, counts: &HashMap<Name, usize>) -> Body {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts() {
            let nested = stmt.nested();
            let stmt = match nested.is_empty() {
                true => stmt.clone(),
                false => with_bodies(
                    stmt,
                    nested.iter().map(|inner| scope(inner, counts)).collect(),
                ),
            };
            let one = match &*stmt {
                Statement::Loop(l) => {
                    let plain = l.range.is_none() && l.step.is_none() && l.axis.window.is_none();
                    // The names the loop's statements bind for the scope they come to stand in: their own, and
                    // the totals of the folds inside them.
                    let own = l.body.stmts().iter().flat_map(|stmt| stmt.defines());
                    let mut given = own.chain(l.body.defined_states().iter().copied());
                    let as_value =
                        |stmt: &Arc<Statement>| super::behind::names_as_value(stmt, l.axis.name);
                    plain
                        && l.axis.extent.as_static() == Some(1)
                        && !l.unroll
                        && l.body.escaping_states().is_empty()
                        && !l.body.iter_stmts().iter().any(as_value)
                        && given.all(|name| counts.get(&name) == Some(&1))
                }
                _ => false,
            };
            match &*stmt {
                Statement::Loop(l) if one => {
                    let at = HashMap::from([(l.axis.name, Expression::int(0))]);
                    out.extend(
                        l.body
                            .stmts()
                            .iter()
                            .map(|inner| Statement::substitute(inner, &at)),
                    );
                }
                _ => out.push(stmt),
            }
        }
        body.rebuilt(out)
    }
    let mut counts = HashMap::new();
    bound(body, &mut counts);
    scope(body, &counts)
}

/// `body` with each of its statements behind the ones that store a buffer it loads.
///
/// A load of a cell the kernel stores reads what the kernel stores there, wherever the store stands, so a nest that
/// loads a buffer runs behind the nest that stores it. Two statements keep the order they were written in where
/// one reads a name of the other or both store one buffer, and where one updates in place a buffer the other
/// loads: a cell that depends on itself is read as it was written. Where the stores wait on each other the order
/// written stands. Only the statements of the kernel itself are placed; the trips of a loop are for
/// [`super::behind`], which also says whether the order left here is one the kernel may run in.
fn stores_first(body: &Body) -> Body {
    use crate::body::{exposed_defines, free_names};
    let stmts = body.stmts();
    if stmts.len() < 2 {
        return body.clone();
    }
    struct Read {
        loads: HashSet<Name>,
        stores: HashSet<Name>,
        binds: HashSet<Name>,
        reads: HashSet<Name>,
    }
    let read: Vec<Read> = (stmts.iter())
        .map(|stmt| {
            let held = Body::new(vec![stmt.clone()]);
            let (loads, stores) = held.buffers();
            Read {
                loads: loads.iter().copied().collect(),
                stores: stores.iter().copied().collect(),
                // A fold a statement goes on with is read and bound by it.
                binds: (exposed_defines(stmt).into_iter())
                    .chain(held.defined_states().iter().copied())
                    .collect(),
                reads: (free_names(stmt).into_iter())
                    .chain(held.defined_states().iter().copied())
                    .collect(),
            }
        })
        .collect();
    // A cell updated in place depends on itself and is read as written, so what loads its buffer keeps its place.
    let in_place = super::behind::updated_in_place(body);
    let feeds = |from: usize, to: usize| {
        let shared: Vec<&Name> = read[from].stores.intersection(&read[to].loads).collect();
        match shared
            .iter()
            .any(|buffer| in_place.contains(&(from, **buffer)))
        {
            true => None,
            false => Some(!shared.is_empty()),
        }
    };
    // `ahead[later]` holds the statements that stand ahead of `later`.
    let mut ahead: Vec<HashSet<usize>> = vec![HashSet::new(); stmts.len()];
    for (one, first) in read.iter().enumerate() {
        for (other, second) in read.iter().enumerate().skip(one + 1) {
            let named =
                !first.binds.is_disjoint(&second.reads) || !second.binds.is_disjoint(&first.reads);
            let (Some(feeds), Some(fed)) = (feeds(one, other), feeds(other, one)) else {
                ahead[other].insert(one);
                continue;
            };
            let kept = named || !first.stores.is_disjoint(&second.stores);
            match (kept, feeds, fed) {
                // Each loads what the other stores: the order written stands.
                (_, true, true) => return body.clone(),
                (false, false, true) => ahead[one].insert(other),
                (true, false, true) => return body.clone(),
                (true, ..) | (_, true, false) => ahead[other].insert(one),
                (false, false, false) => false,
            };
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(stmts.len());
    let mut placed = vec![false; stmts.len()];
    while order.len() < stmts.len() {
        let next = (0..stmts.len())
            .find(|at| !placed[*at] && ahead[*at].iter().all(|before| placed[*before]));
        let Some(next) = next else {
            return body.clone();
        };
        placed[next] = true;
        order.push(next);
    }
    match order.iter().enumerate().all(|(at, from)| at == *from) {
        true => body.clone(),
        false => Body::new(order.into_iter().map(|at| stmts[at].clone()).collect()),
    }
}

/// `body` with every plain value computed where it is read, and its expressions simplified. A subroutine that
/// stays, a recurrence and what its steps and its start read, is named by its content: one object for one content,
/// so a kernel read back from its text is the kernel it was.
pub(super) fn written_out(body: &Body) -> Result<Body> {
    // A chain of subroutines that are one step is one recurrence before anything is written out: written out, a
    // chain that reads the link before at two cells doubles at every link.
    let rolled = super::roll::chains_rolled(body)?;
    let out = simplify_body(&single_trips(&expand_calls(&rolled)?))?;
    let out = super::behind::loads_behind_stores(&stores_first(&out))?;
    out.map_reached(&mut |kept| super::subroutines::canonical_subroutine(&kept))
}

/// A store with the loops around it and the statements ahead of it at each level.
type Store = (Write, Vec<Loop>, Vec<Arc<Statement>>);

/// The value `body` stores to `output`, as a subroutine of the cell, and the cell it is stored at. `None` where
/// `body` does not store `output` once under plain loops, one loop for each coordinate of the cell: an index that
/// is no loop and no number, a loop the index does not name, and a store under a test are not read here.
pub(super) fn stored_subroutine(
    body: &Body,
    output: Name,
) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    /// The stores of `output` in `scope`, each with the loops around it and the statements ahead of it at each level.
    fn stores(
        scope: &Body,
        output: Name,
        around: &mut Vec<Loop>,
        ahead: &mut Vec<Arc<Statement>>,
        found: &mut Vec<Store>,
        plain: &mut bool,
    ) {
        let held = ahead.len();
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) if write.output == output => {
                    found.push((write.clone(), around.clone(), ahead.clone()));
                }
                Statement::Write(_) => {}
                Statement::Loop(l) => {
                    around.push(l.clone());
                    stores(&l.body, output, around, ahead, found, plain);
                    around.pop();
                    // A loop that stores nothing may hold a value the store reads: a sum.
                    if Body::new(vec![stmt.clone()]).writes().is_empty() {
                        ahead.push(stmt.clone());
                    }
                }
                other if !other.nested().is_empty() => {
                    // A store under a test is no value of its cell alone.
                    if (Body::new(vec![stmt.clone()]).writes().iter()).any(|held| {
                        match &**held.stmt() {
                            Statement::Write(write) => write.output == output,
                            _ => false,
                        }
                    }) {
                        *plain = false;
                    }
                    ahead.push(stmt.clone());
                }
                _ => ahead.push(stmt.clone()),
            }
        }
        ahead.truncate(held);
    }
    let (mut found, mut plain) = (Vec::new(), true);
    stores(
        body,
        output,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut found,
        &mut plain,
    );
    let [(write, around, ahead)] = &found[..] else {
        return Ok(None);
    };
    let [value] = &write.values[..] else {
        return Ok(None);
    };
    if !plain || write.atomic || around.iter().any(|l| l.step.is_some()) {
        return Ok(None);
    }
    // One parameter for each entry of the cell: the loop the entry names, or one position where it is a number.
    let mut axes: Vec<Arc<Axis>> = Vec::with_capacity(write.index.len());
    let mut named: HashSet<Name> = HashSet::new();
    for (at, entry) in write.index.iter().enumerate() {
        match (entry.as_var(), entry.int_literal()) {
            (Some(name), _) => {
                let Some(l) = around.iter().find(|l| l.axis.name == *name) else {
                    return Ok(None);
                };
                if !named.insert(*name) {
                    return Ok(None);
                }
                axes.push(l.axis.clone());
            }
            (None, Some(number)) if number >= 0 => {
                axes.push(Axis::new(
                    &format!("_p{at}"),
                    Dim::static_(number + 1),
                    None,
                ));
            }
            _ => return Ok(None),
        }
    }
    let cone = Body::new(ahead.clone()).cone(&[*value])?;
    if cone.has_side_effects() || !cone.definitions().contains_key(value) {
        return Ok(None);
    }
    // After the cell come the other loops around the store that the value reads, as they stand: the store is
    // taken again at every trip of such a loop, and the caller reads the value at the trip it means.
    let mut at: Vec<Expression> = write.index.to_vec();
    for l in around.iter().filter(|l| !named.contains(&l.axis.name)) {
        if cone.free().contains(&l.axis.name) {
            axes.push(l.axis.clone());
            at.push(Expression::var(&l.axis.name));
        }
    }
    let target = Subroutine::new(Name::new("_stored"), axes.into(), cone, *value, None)?;
    Ok(Some((target, at.into())))
}

/// Whether `l` is a reduction that can stand as a value: a loop that seeds what it folds, stores nothing and holds
/// only plain computations, folds, seeds, loops, branches and calls.
fn is_reduction(l: &Loop) -> bool {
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
    l.seed && l.step.is_none() && !l.body.escaping_states().is_empty() && computes(&l.body)
}

/// `body` with each reduction a subroutine: what the cut reads. A reduction is a loop that seeds what it folds and
/// stores nothing; each total it gives is a subroutine of the loops around it that it reads, named by its content,
/// and the loop is a call of it. A value only the reduction read stands in the subroutine alone.
pub(super) fn reductions_outlined(body: &Body) -> Result<Body> {
    fn scope(body: &Body, around: &mut Vec<Loop>, ahead: &mut Vec<Arc<Statement>>) -> Result<Body> {
        let held = ahead.len();
        let mut out = Vec::with_capacity(body.len());
        let stmts = body.stmts();
        // The statements that went into a subroutine: the one reader of a total, where it only converts it.
        let mut taken: HashSet<usize> = HashSet::new();
        for (at, stmt) in stmts.iter().enumerate() {
            if taken.contains(&at) {
                continue;
            }
            match &**stmt {
                Statement::Loop(l) if is_reduction(l) => {
                    // The totals in the order the loop folds them.
                    let mut totals: Vec<Name> = Vec::new();
                    let leaving = l.body.escaping_states();
                    for held in l.body.accums() {
                        if let Statement::Accum(accum) = &**held.stmt()
                            && leaving.contains(&accum.name)
                            && !totals.contains(&accum.name)
                        {
                            totals.push(accum.name);
                        }
                    }
                    let mut with_loop = ahead.clone();
                    with_loop.push(stmt.clone());
                    let whole = Body::new(with_loop);
                    for total in totals {
                        // A total its one reader only converts is the value that reader holds: the subroutine
                        // gives it converted, as the reader takes it.
                        let readers: Vec<usize> = (at + 1..stmts.len())
                            .filter(|later| {
                                let mut read = HashSet::new();
                                super::once::reads_deep(&stmts[*later], &mut read);
                                // A loop that goes on with the total reads it too.
                                let held = Body::new(vec![stmts[*later].clone()]);
                                read.contains(&total) || held.defined_states().contains(&total)
                            })
                            .collect();
                        let converted =
                            match (&readers[..], readers.first().map(|one| &*stmts[*one])) {
                                ([one], Some(Statement::Assign(held)))
                                    if held.dtype.is_some()
                                        && held.value.as_var() == Some(&total) =>
                                {
                                    Some((*one, held.name))
                                }
                                _ => None,
                            };
                        let (total, whole) = match converted {
                            Some((one, name)) => {
                                taken.insert(one);
                                let mut with_reader = whole.stmts().to_vec();
                                with_reader.push(stmts[one].clone());
                                (name, Body::new(with_reader))
                            }
                            None => (total, whole.clone()),
                        };
                        let cone = whole.cone(&[total])?;
                        let axes: Vec<Arc<Axis>> = (around.iter())
                            .filter(|l| cone.free().contains(&l.axis.name))
                            .map(|l| l.axis.clone())
                            .collect();
                        let args: Exprs = axes
                            .iter()
                            .map(|axis| Expression::var(&axis.name))
                            .collect();
                        let made =
                            Subroutine::new(Name::new("_sum"), axes.into(), cone, total, None)?;
                        let call = Arc::new(Statement::Call(Call {
                            name: total,
                            target: crate::field::SubroutineRef(super::canonical_subroutine(
                                &made,
                            )?),
                            args,
                            recur: None,
                        }));
                        out.push(call.clone());
                        ahead.push(call);
                    }
                }
                Statement::Loop(l) => {
                    around.push(l.clone());
                    let inner = scope(&l.body, around, ahead)?;
                    around.pop();
                    out.push(with_bodies(stmt, vec![inner]));
                }
                other if !other.nested().is_empty() => {
                    let mut bodies = Vec::new();
                    for inner in other.nested() {
                        bodies.push(scope(&inner, around, ahead)?);
                    }
                    out.push(with_bodies(stmt, bodies));
                }
                _ => {
                    out.push(stmt.clone());
                    ahead.push(stmt.clone());
                }
            }
        }
        ahead.truncate(held);
        Ok(body.rebuilt(out))
    }
    let outlined = scope(body, &mut Vec::new(), &mut Vec::new())?;
    // What only a reduction read went into its subroutine, and nothing of the kernel reads it any more.
    Ok(match outlined.ptr_eq(body) {
        true => outlined,
        false => super::once::unread_dropped(&outlined),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;
    use crate::text::print::body_text;

    /// The value a store writes is a subroutine of its cell, a sum over a loop inside it among them.
    #[test]
    fn a_stored_value_is_a_subroutine_of_its_cell() {
        let sum = "for a1 in 0..4:\n  for k in 0..8:\n    x = load X[a1, k]\n    acc <- add(acc, x) over k\n  S[0, a1, 0] = acc";
        let (target, at) = stored_subroutine(&body(sum), Name::new("S"))
            .unwrap()
            .expect("a subroutine");
        assert_eq!(at.len(), 3);
        assert_eq!(target.params().len(), 3);
        assert_eq!(
            body_text(&target.body).unwrap(),
            "for k in 0..8:\n  x = load X[a1, k]\n  acc <- add(acc, x) over k"
        );
    }

    /// A loop the cell does not name is a parameter behind the cell where the value reads it.
    #[test]
    fn a_loop_the_cell_does_not_name_stands_behind_the_cell() {
        let over = "for a0 in 0..1:\n  for a1 in 0..4:\n    x = load X[a0, a1]\n    S[0, a1] = x";
        let (target, at) = stored_subroutine(&body(over), Name::new("S"))
            .unwrap()
            .expect("a subroutine");
        assert_eq!((target.params().len(), at.len()), (3, 3));
    }

    /// A call of a plain value is the body of its subroutine at the call's arguments.
    #[test]
    fn a_call_is_the_body_of_its_subroutine() {
        let called = "sub s(p in 0..4) -> v:\n  x = load X[p]\n  v = exp(x)\nfor i in 0..4:\n  y = call s[X](3 - i)\n  O[i] = y";
        let out = body_text(&expand_calls(&body(called)).unwrap()).unwrap();
        assert_eq!(
            out,
            "for i in 0..4:\n  x__c1 = load X[3 - i]\n  y = exp(x__c1)\n  O[i] = y"
        );
    }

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

    /// A nest that loads a buffer stands behind the nest that stores it, and two stores of one buffer as written.
    #[test]
    fn a_nest_that_loads_a_buffer_stands_behind_the_nest_that_stores_it() {
        let read = "for j in 0..8:\n  v = load B[j]\n  O[j] = v";
        let store = "for k in 0..8:\n  w = load X[k]\n  B[7 - k] = w";
        let stored_first = format!("{store}\n{read}");
        for given in [format!("{read}\n{store}"), stored_first.clone()] {
            assert_eq!(
                body_text(&written_out(&body(&given)).unwrap()).unwrap(),
                stored_first
            );
        }
        let again = "for k in 0..8:\n  w = load Y[k]\n  B[k] = w";
        // A reader ahead of an update in place reads what came in, and stays ahead of it.
        let updated = format!("{read}\nfor k in 0..8:\n  w = load B[k]\n  u = w + 1.0\n  B[k] = u");
        assert_eq!(
            body_text(&written_out(&body(&updated)).unwrap()).unwrap(),
            updated
        );
        let twice = format!("{store}\n{again}");
        assert_eq!(
            body_text(&written_out(&body(&twice)).unwrap()).unwrap(),
            twice
        );
        // Each loads what the other stores: the order written stands. No check tells that every cell of the two
        // depends on itself, so the kernel is refused.
        let cycle = "for i in 0..8:\n  a = load A[i]\n  B[i] = a\nfor i in 0..8:\n  b = load B[i]\n  A[7 - i] = b";
        assert_eq!(body_text(&stores_first(&body(cycle))).unwrap(), cycle);
        assert!(written_out(&body(cycle)).is_err());
    }

    /// A loop of one trip is that trip, and a loop that folds over its one trip stays.
    #[test]
    fn a_loop_of_one_trip_is_its_trip() {
        let given = "for a in 0..1:\n  for k in 0..8:\n    x = load X[a, k]\n    acc <- add(acc, x) over k\n  O[a, 0] = acc";
        assert_eq!(
            body_text(&written_out(&body(given)).unwrap()).unwrap(),
            "for k in 0..8:\n  x = load X[0, k]\n  acc <- add(acc, x) over k\nO[0, 0] = acc"
        );
        let folded = "for i in 0..4:\n  for k in 0..1:\n    x = load X[i, k]\n    acc <- add(acc, x) over k\n  O[i] = acc";
        assert_eq!(
            body_text(&written_out(&body(folded)).unwrap()).unwrap(),
            folded
        );
        // A loop of one trip that starts the fold of a loop inside it stays: gone, the loop around would start it.
        let starts = "for i in 0..4:\n  for a in 0..1:\n    for k in 0..8 seed=false:\n      x = load X[i, k]\n      acc <- add(acc, x) over k\n  O[i] = acc";
        assert_eq!(
            body_text(&written_out(&body(starts)).unwrap()).unwrap(),
            starts
        );
        // A total a later loop goes on with is not cut out rounded by the reader behind both.
        let goes_on = "for k in 0..8:\n  x = load X[k]\n  acc <- add(acc, x) over k\nfor k in 0..8 seed=false:\n  z = load Y[k]\n  acc <- add(acc, z) over k\nf16 y = acc\nO[0] = y";
        let out = body_text(&reductions_outlined(&body(goes_on)).unwrap()).unwrap();
        assert!(out.contains("f16 y = acc\nO[0] = y"), "{out}");
    }

    /// A subroutine called twice at one place is written out once, and a chain of calls however long is expanded.
    #[test]
    fn a_call_at_the_same_place_is_written_out_once() {
        let twice = "sub s(p in 0..4) -> v:\n  x = load X[p]\n  v = exp(x)\nfor i in 0..4:\n  a = call s[X](i)\n  b = call s[X](i)\n  c = call s[X](3 - i)\n  d = a + b\n  e = d + c\n  O[i] = e";
        let out = body_text(&expand_calls(&body(twice)).unwrap()).unwrap();
        assert_eq!(out.matches("load X").count(), 2, "{out}");
        assert!(out.contains("d = a + a"), "{out}");
        // Four hundred subroutines, each calling the one before: as long a chain as a debug build reads and drops.
        let mut chain = String::from("sub s0(p in 0..4) -> v:\n  x = load X[p]\n  v = exp(x)\n");
        for n in 1..400 {
            chain += &format!(
                "sub s{n}(p in 0..4) -> v:\n  x = call s{}[X](p)\n  v = exp(x)\n",
                n - 1
            );
        }
        chain += "for i in 0..4:\n  y = call s399[X](i)\n  O[i] = y";
        let out = expand_calls(&body(&chain)).unwrap();
        assert_eq!(out.stmts().len(), 1);
        // A place written two ways is one place: each step reads the one before at `i` and at `7 - i`.
        let mut mirrored = String::from("sub t0(p in 0..8) -> v:\n  x = load X[p]\n  v = exp(x)\n");
        for n in 1..60 {
            let before = n - 1;
            mirrored += &format!(
                "sub t{n}(p in 0..8) -> v:\n  x = call t{before}[X](p)\n  y = call t{before}[X](7 - p)\n  v = x + y\n"
            );
        }
        mirrored += "for i in 0..8:\n  y = call t59[X](i)\n  O[i] = y";
        let out = body_text(&expand_calls(&body(&mirrored)).unwrap()).unwrap();
        assert!(out.lines().count() < 400, "{} lines", out.lines().count());
    }
}
