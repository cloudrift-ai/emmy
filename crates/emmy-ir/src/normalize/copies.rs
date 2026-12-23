//! Copies: bodies of one computation that may be one body at a stride.
//!
//! A trace leaves a loop of the source unrolled, and what the loop gives stands where its copies meet: a select over
//! the step for what each step outputs, a sum over the taps for a convolution. The states of such a loop are the
//! roll's ([`super::roll`]); the branches of a select ([`super::selects`]) and the terms of a sum ([`super::sums`])
//! are two more families, and the step proof is the one that says of any of the three that it is one body.
//!
//! Written out whole, the copies of a short loop need not look alike: the step is a number in each, and a test of it
//! folds in each its own way (a causal convolution reads three values of its history at the first step and two at the
//! next). So the two rules read a body as the join gives it too, ahead of the writing out ([`merge_given_copies`]),
//! and there a value two of the copies reach is read as a buffer at the cell each names ([`Apart`]): the step is an
//! index of it, and nothing a test has folded. They read it again once it is written out ([`merge_copies`]).
//!
//! Copies are merged where one statement alone reads them, so the rules ask who reads a value. They ask it of a kernel
//! and never of one subroutine: another body may call the same value, or load what this one loads
//! ([`read_elsewhere`]). So the merge is a step of the written-out form, and the operations taken after the rule has
//! made its subroutines merge nothing. The values the rule names are read for copies as the join's are
//! ([`normalize_uncached`](super::normalize_uncached)).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::axes::digits_at;
use super::calls::{self, object};
use super::nests::operations_over_shared_loops;
use super::roll::stored;
use super::selects::merge_select_branches;
use super::subroutines::{RETURN, Unnested, nest, unnest};
use super::sums::merge_terms;
use super::{
    assign, canonicalize_expressions, drop_unread_values, expand_calls, expanded, fresh, inner_ctx,
    one_region_per_sum, read_counts, simplify_body, with_bodies,
};
use crate::body::{Body, Subroutine, free_names};
use crate::expr::{Expression, SimplifyCtx};
use crate::field::{Exprs, Names};
use crate::numbering::{Number, block_number, places, spelled_key, touches};
use crate::statement::*;
use crate::types::{Returned, returned};
use crate::{Error, Name, Result};

/// The buffer a copy's value is stored to while the copies are compared: no body holds it.
pub(super) const COPY: &str = "_copy";

/// A statement under loops alone, where it stands: the place of each loop around it in the body that holds it and
/// then its own, the axes of those loops from the outermost, and their ranges.
pub(super) struct Site {
    pub path: Vec<usize>,
    pub axes: Vec<Name>,
    pub ctx: SimplifyCtx,
    pub stmt: Arc<Statement>,
}

/// Every statement of `body` under loops alone that `wanted` takes, in the order the body holds them.
pub(super) fn sites(body: &Body, wanted: &dyn Fn(&Statement) -> bool) -> Vec<Site> {
    fn walk(
        body: &Body,
        path: &mut Vec<usize>,
        axes: &mut Vec<Name>,
        ctx: &SimplifyCtx,
        wanted: &dyn Fn(&Statement) -> bool,
        out: &mut Vec<Site>,
    ) {
        for (position, stmt) in body.stmts().iter().enumerate() {
            path.push(position);
            match &**stmt {
                Statement::Loop(l) => {
                    axes.push(l.axis.name);
                    walk(&l.body, path, axes, &inner_ctx(ctx, stmt), wanted, out);
                    axes.pop();
                }
                _ if wanted(stmt) => out.push(Site {
                    path: path.clone(),
                    axes: axes.clone(),
                    ctx: ctx.clone(),
                    stmt: stmt.clone(),
                }),
                _ => {}
            }
            path.pop();
        }
    }
    let mut out = Vec::new();
    let empty = SimplifyCtx::empty();
    walk(body, &mut vec![], &mut vec![], &empty, wanted, &mut out);
    out
}

/// What a rule makes of a body at one of its sites ([`merged_at_each`]).
type Merge<'a, T> = dyn Fn(&Body, &Site, &mut Option<T>) -> Result<Option<Body>> + 'a;

/// `body` with what `merge` makes of it at each statement `wanted` takes, one after another, and what nothing reads
/// after it gone. `merge` gives `None` where it merges nothing, and keeps what it asks of a body as it stands in
/// `facts`, empty again after each merge.
pub(super) fn merged_at_each<T>(
    body: &Body,
    wanted: &dyn Fn(&Statement) -> bool,
    merge: &Merge<'_, T>,
) -> Result<Body> {
    // A body that stores nothing is a fragment whose values are all its reader's: none of them can go.
    if body.writes().is_empty() {
        return Ok(body.clone());
    }
    let mut current = drop_unread_values(body);
    let mut found = sites(&current, wanted);
    let mut facts = None;
    // The statements still to read are the last `left` of those found. A merge writes its copy ahead of the
    // statement and leaves unread only what the statement read, so the ones past it stand as they did. The statement
    // is read again, where it is still one: it may hold another run of copies.
    let mut left = found.len();
    while left > 0 {
        match merge(&current, &found[found.len() - left], &mut facts)? {
            Some(merged) => {
                current = drop_unread_values(&merged);
                found = sites(&current, wanted);
                left = left.min(found.len());
                facts = None;
            }
            None => left -= 1,
        }
    }
    Ok(current)
}

/// What the statement at `site` reads through `value`, as a body of its own: the loops around the statement, each
/// holding what `value` is computed from and nothing else, around a store of it where the statement stands. The
/// coordinates of `sigma` are the expressions it gives, and the body is simplified.
pub(super) fn slice(
    root: &Body,
    site: &Site,
    value: &Expression,
    sigma: &HashMap<Name, Expression>,
) -> Result<Body> {
    let named = match value.as_var() {
        Some(name) => *name,
        None => Name::from("_value"),
    };
    let at: Exprs = site.axes.iter().map(|axis| Expression::var(axis)).collect();
    let mut last = vec![Arc::new(Statement::Write(Write {
        output: Name::from(COPY),
        index: at.clone(),
        values: Arc::from([named]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    }))];
    if value.as_var().is_none() {
        last.insert(0, super::assign(&named, value.clone(), None));
    }
    /// The scope `body` on the way to the site: what the statements that lead on read, then those statements.
    fn along(body: &Body, path: &[usize], last: Vec<Arc<Statement>>) -> Result<Body> {
        let lead = match &*body.stmts()[path[0]] {
            Statement::Loop(l) if path.len() > 1 => {
                let inner = along(&l.body, &path[1..], last)?;
                vec![with_bodies(&body.stmts()[path[0]], vec![inner])]
            }
            _ => last,
        };
        let read: Vec<Name> = lead.iter().flat_map(|stmt| free_names(stmt)).collect();
        let cone = body.slice(0, path[0]).cone(&read)?;
        Ok(cone.concat(&lead))
    }
    compared(&read_at(&along(root, &site.path, last)?, sigma))
}

/// `kernel`, the kernel of a copy, with the coordinates of `sigma` read as the expressions it gives inside their
/// loops. The store keeps them as they are: it says which loops stand around the copy.
pub(super) fn read_at(kernel: &Body, sigma: &HashMap<Name, Expression>) -> Body {
    fn inside(body: &Body, sigma: &HashMap<Name, Expression>, read: bool) -> Body {
        body.map_each(&mut |stmt| match &**stmt {
            Statement::Write(_) => stmt.clone(),
            // A reduction folds the axis whatever its value reads there.
            Statement::Accum(accum) if read => Arc::new(Statement::Accum(Accum {
                value: accum.value.substitute(sigma),
                ..accum.clone()
            })),
            Statement::Loop(l) => {
                let shell = with_bodies(stmt, vec![Body::empty()]);
                let shell = match read {
                    true => Statement::substitute(&shell, sigma),
                    false => shell,
                };
                let read = read || sigma.contains_key(&l.axis.name);
                with_bodies(&shell, vec![inside(&l.body, sigma, read)])
            }
            _ if read => Statement::substitute(stmt, sigma),
            _ => stmt.clone(),
        })
    }
    inside(kernel, sigma, false)
}

/// The kernel of a copy as the copies are compared: simplified, each sum in its one spelling, as the normal form
/// has them.
pub(super) fn compared(copy: &Body) -> Result<Body> {
    canonicalize_expressions(&simplify_body(copy)?, &[], true)
}

/// The place of a copy in the family it is one of, while the one body is spelled: no body holds the name.
pub(super) const PLACE: &str = "_place";

impl Site {
    /// `root` with `merged`, the kernel of what some of the copies at this site are one body of, written into the
    /// statement's scope, and the statement `stmt` makes of the value it stores in the statement's place. The place
    /// of a copy is `place`. The statements stand in the innermost scope under names of their own, and leave it
    /// where every other value that can does.
    pub fn with(
        &self,
        root: &Body,
        merged: &Body,
        place: &Expression,
        stmt: &dyn Fn(Name) -> Arc<Statement>,
    ) -> Result<Body> {
        let mut taken = calls::names(root);
        taken.extend(place.free_vars());
        let own = merged.defined().iter().chain(merged.axis_names());
        let rename: HashMap<Name, Name> =
            own.map(|name| (*name, fresh(name, &mut taken))).collect();
        let merged = merged.map_each(&mut |stmt| Statement::rename(stmt, &rename));
        let (flat, around, store) = taken_off(&merged)?;
        // The loops around the statement are the ones around the copy's store, told by the index of the store: each
        // loop an entry spells is its digit of the statement's loop.
        let extent = |name: Name| {
            (around.iter().find(|axis| axis.name == name)).map(|axis| axis.extent.clone())
        };
        let mut here: HashMap<Name, Expression> = (store.index.iter().zip(&self.axes))
            .flat_map(|(at, axis)| {
                digits_at(at, &extent, &Expression::var(axis)).unwrap_or_default()
            })
            .collect();
        here.insert(Name::from(PLACE), place.clone());
        let mut stmts: Vec<Arc<Statement>> =
            (flat.iter().map(|stmt| Statement::substitute(stmt, &here))).collect();
        stmts.push(stmt(store.values[0]));
        Ok(replaced(root, &self.path, stmts))
    }
}

/// `root` with the statements `by` in the place of the one at `path`.
pub(super) fn replaced(root: &Body, path: &[usize], by: Vec<Arc<Statement>>) -> Body {
    let at = path[0];
    let mut stmts = root.stmts()[..at].to_vec();
    match path.len() {
        1 => stmts.extend(by),
        _ => {
            let inner = replaced(&root.stmts()[at].nested()[0], &path[1..], by);
            stmts.push(with_bodies(&root.stmts()[at], vec![inner]));
        }
    }
    stmts.extend(root.stmts()[at + 1..].iter().cloned());
    Body::new(stmts)
}

/// `kernel`, the kernel of a copy, with the loops around its store taken off ([`unnest`]).
pub(super) fn taken_off(kernel: &Body) -> Result<Unnested> {
    unnest(kernel, &|name| name.as_ref() == COPY)
}

/// Whether `kernel`, the kernel of a copy, reads nothing but what it computes: a copy that reads a state of a loop
/// around its statement is a value of that loop's round, and is not cut out of it.
pub(super) fn stands_alone(kernel: &Body) -> Result<bool> {
    let (_, around, _) = taken_off(kernel)?;
    let folded = |axis: &Name| around.iter().any(|around| around.name == *axis);
    Ok(kernel.free().is_empty()
        && !(kernel.iter_stmts().iter()).any(
            |stmt| matches!(&**stmt, Statement::Accum(accum) if accum.axes.iter().any(folded)),
        ))
}

/// Whether `sub` computes: its body holds a reduction, a choice or an operation. A load, a constant, a copy and a
/// conversion compute nothing, and what they read is read through them.
pub(super) fn computes(sub: &Subroutine) -> bool {
    sub.body.iter_stmts().iter().any(|stmt| match &**stmt {
        Statement::Accum(_) | Statement::Select(_) => true,
        Statement::Assign(assign) => {
            assign.value.as_var().is_none() && assign.value.as_literal().is_none()
        }
        _ => false,
    })
}

/// What a subroutine computes, of which buffers.
pub(super) type Content = (Number, Names);

pub(super) fn content(sub: &Subroutine) -> Content {
    (sub.number(), sub.buffers.clone())
}

/// Copies as they are compared: each written out, but for the values two of them reach. Such a value is no one
/// copy's, and a copy reads it as a buffer at the cell its call names. It is known by its content: a trace gives each
/// reader of a value a definition of its own. A recurrence stays a call, whichever copy
/// reads it: what it starts from tells the first copy of a walk from the others ([`placed`](super::selects::placed)).
pub(super) struct Apart {
    pub copies: Vec<Body>,
    shared: HashMap<Name, Arc<Subroutine>>,
}

impl Apart {
    pub fn of(copies: Vec<Body>) -> Result<Apart> {
        let called = |copy: &Body| {
            (copy.iter_stmts().iter()).any(
                |stmt| matches!(&**stmt, Statement::Call(call) if !call.target.is_recurrence()),
            )
        };
        let mut apart = Apart {
            copies: Vec::with_capacity(copies.len()),
            shared: HashMap::new(),
        };
        if !copies.iter().any(called) {
            apart.copies = copies;
            return Ok(apart);
        }
        // How many copies reach each value.
        let mut reached: HashMap<Content, usize> = HashMap::new();
        for copy in &copies {
            let mut here = HashSet::new();
            copy.map_reached(&mut |sub| {
                here.insert(content(&sub));
                Ok::<_, Error>(sub)
            })?;
            for value in here {
                *reached.entry(value).or_default() += 1;
            }
        }
        let mut done = HashMap::new();
        for copy in &copies {
            let read = apart.read(copy, &reached, &mut done)?;
            apart.copies.push(expanded(&read)?);
        }
        Ok(apart)
    }

    /// `body` with each call of a value two copies reach a load of that value's buffer.
    fn read(
        &mut self,
        body: &Body,
        reached: &HashMap<Content, usize>,
        done: &mut HashMap<usize, Arc<Subroutine>>,
    ) -> Result<Body> {
        body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            let target = &call.target.0;
            if target.is_recurrence() || target.is_open() {
                return Ok(Some(stmt.clone()));
            }
            if computes(target) && reached[&content(target)] > 1 {
                let of = content(target);
                let held = self.shared.iter().find(|(_, sub)| content(sub) == of);
                let buffer = match held {
                    Some((buffer, _)) => *buffer,
                    None => Name::new(&format!("_shared{}", self.shared.len())),
                };
                self.shared.insert(buffer, target.clone());
                let dtype = returned(target, &mut Returned::new());
                return Ok(Some(Load::of(call.name, buffer, call.args.clone(), dtype)));
            }
            call.try_map_subroutines(stmt, &mut |sub| {
                if let Some(found) = done.get(&object(sub)) {
                    return Ok(found.clone());
                }
                let body = self.read(&sub.body, reached, done)?;
                let found = sub.with_parts(sub.axes.clone(), body, None)?;
                done.insert(object(sub), found.clone());
                Ok(found)
            })
            .map(Some)
        })
    }

    /// `body`, made of the copies, with each read of a value they share the call it was.
    pub fn called(&self, body: &Body) -> Body {
        read_by_calls(body, &self.shared)
    }
}

/// `body` with each load of a buffer of `values` a call of the subroutine it holds, at the cell the load names.
pub(super) fn read_by_calls(body: &Body, values: &HashMap<Name, Arc<Subroutine>>) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) if values.contains_key(&load.input) => {
                Call::of(load.names[0], &values[&load.input], load.index.clone())
            }
            _ => stmt.clone(),
        })
    })
}

/// Whether `copy` is the one body of the copies `known` at its place, `there`: the two are one kernel, and `there`
/// reads inside its buffers. A copy at an edge holds less than the one body does there: what a test or a zero of its
/// own folded away is gone from it, and the one body goes on reading it. So each read of `there` lies between the
/// start of its buffer and a cell `copy` or one of `known` reads.
pub(super) fn is_copy(there: &Body, copy: &Body, known: &[&Body]) -> Result<bool> {
    if !one_kernel(there, copy)? {
        return Ok(false);
    }
    let loads = |body: &Body| {
        let found = touches(body, &SimplifyCtx::empty()).into_iter();
        found.filter(|held| matches!(*held.stmt, Statement::Load(_)))
    };
    let read = places(known.iter().chain([&copy]).flat_map(|body| loads(body)));
    Ok(places(loads(there)).iter().all(|(place, entries)| {
        let read = read.get(place).map_or(&[][..], |read| &read[..]);
        let last = read
            .iter()
            .filter_map(|held| held.range)
            .map(|range| range.hi);
        let last = last.max();
        entries.iter().all(|entry| match entry.range {
            Some(range) => range.lo >= 0 && last.is_some_and(|last| range.hi <= last),
            // An index with no range is inside where a copy spells it too.
            None => read.iter().any(|held| held.index == entry.index),
        })
    }))
}

/// Whether `one` and `other` are one kernel over the same buffers. A body that is no kernel (an extent below one) is no copy of anything.
///
/// A body moved to another place can hold a loop that takes no trip there, where the range it walks stands for a guard
/// of the place. A total of such a loop is its start, and the start of a maximum or a minimum is an infinity, which
/// the folds that compare the two take as a finite value: `x * 0` is no longer nothing. So a body that holds such a
/// total is no copy of anything, and a range stands for a guard only where every total under it starts from a number.
pub(super) fn one_kernel(one: &Body, other: &Body) -> Result<bool> {
    let kernel = |body: &Body| -> Result<Option<Number>> {
        let body = expand_calls(body)?;
        if starts_infinite(&body, &SimplifyCtx::empty()) {
            return Ok(None);
        }
        let body = operations_over_shared_loops(&body)?;
        Ok(Some(block_number(&body, &spelled_key)))
    };
    let Ok(Some(one)) = kernel(one) else {
        return Ok(false);
    };
    Ok(Some(one) == kernel(other)?)
}

/// Whether a loop of `body` takes no trip under `ctx` and folds a total that starts from an infinity there.
fn starts_infinite(body: &Body, ctx: &SimplifyCtx) -> bool {
    body.stmts().iter().any(|stmt| {
        let infinite = |inner: &Arc<Statement>| match &**inner {
            Statement::Accum(a) => {
                (a.op.known().and_then(|op| op.info().neutral)).is_some_and(f64::is_infinite)
            }
            _ => false,
        };
        match &**stmt {
            Statement::Loop(l) if l.walk().is_empty(ctx) && l.body.stmts().iter().any(infinite) => {
                true
            }
            _ => {
                let inner = inner_ctx(ctx, stmt);
                stmt.nested()
                    .iter()
                    .any(|child| starts_infinite(child, &inner))
            }
        }
    })
}

/// The subroutines `body` calls, one for each call.
fn called(body: &Body) -> Vec<Arc<Subroutine>> {
    (body.iter_stmts().iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Call(call) => Some(call.target.0.clone()),
            _ => None,
        })
        .collect()
}

/// How often each value is called by `calls`.
fn counted(calls: &[Arc<Subroutine>]) -> HashMap<Content, usize> {
    let mut counts = HashMap::new();
    for sub in calls {
        *counts.entry(content(sub)).or_default() += 1;
    }
    counts
}

/// `body` with the copies that meet in a select or a sum one body, read as the join gives it: `body` itself where it
/// calls nothing but recurrences, and the writing out has nothing to fold.
pub(super) fn merge_given_copies(body: &Body) -> Result<Body> {
    // How many calls of each value the whole kernel holds: a copy one body reads once has another reader where
    // another body calls it. The definitions keep their names while their bodies are merged.
    let mut calls = called(body);
    body.map_reached(&mut |sub: Arc<Subroutine>| {
        calls.extend(called(&sub.body));
        Ok::<_, Error>(sub)
    })?;
    if calls.iter().all(|sub| sub.is_recurrence()) {
        return Ok(body.clone());
    }
    let counts = counted(&calls);
    let counts = calls.iter().map(|sub| (sub.name, counts[&content(sub)]));
    merged_in_each(body, &counts.collect())
}

/// `body`, a kernel written out, with the copies that meet in a select or a sum one body.
pub(super) fn merge_copies(body: &Body) -> Result<Body> {
    merged_in_each(body, &HashMap::new())
}

/// `body` with its copies merged, in it and in every subroutine it reaches, each after the ones it reads. `counts`
/// are the calls the kernel holds of each subroutine, none where it is written out. The sums and the selects are
/// opened first, in all of them: a part of a sum is read in the one sum it is part of, not merged ahead of the rest.
fn merged_in_each(body: &Body, counts: &HashMap<Name, usize>) -> Result<Body> {
    let body = match counts.is_empty() {
        true => body.clone(),
        false => in_each(body, &|kernel| opened(kernel, counts))?,
    };
    in_each(&body, &|kernel| merged(kernel, counts))
}

/// `body` and the kernel of every subroutine it reaches, each after the ones it reads, as `rule` makes them.
pub(super) fn in_each(body: &Body, rule: &dyn Fn(&Body) -> Result<Body>) -> Result<Body> {
    let reached = body.map_reached(&mut |sub: Arc<Subroutine>| {
        let kernel = nest(&sub, RETURN);
        let made = rule(&kernel)?;
        if made.ptr_eq(&kernel) {
            return Ok(sub);
        }
        let (body, axes, result) = stored(&made, Name::from(RETURN))?;
        let axes = (axes.into_iter().zip(sub.axes.iter()))
            .map(|(bound, given)| bound.unwrap_or_else(|| given.clone()))
            .collect();
        Subroutine::new(sub.name, axes, body, result, sub.seed.clone())
    })?;
    rule(&reached)
}

/// The values of `kernel` another body of the kernel may read too, where `counts` are the calls it holds of each
/// subroutine: a call of one another body calls, a call this body holds under another name too, and a value that
/// computes nothing, which is no subroutine however many bodies read it. None where the kernel is written out, and one
/// body holds every reader of a value.
fn read_elsewhere(kernel: &Body, counts: &HashMap<Name, usize>) -> HashSet<Name> {
    if counts.is_empty() {
        return HashSet::new();
    }
    let here = counted(&called(kernel));
    let stmts = kernel.iter_stmts();
    // Two calls of one subroutine at one cell are one value under two names.
    let mut cells: HashMap<(Content, &Exprs), usize> = HashMap::new();
    for stmt in stmts.iter() {
        if let Statement::Call(call) = &**stmt {
            *cells
                .entry((content(&call.target.0), &call.args))
                .or_default() += 1;
        }
    }
    let read = stmts.iter().filter(|stmt| match &***stmt {
        Statement::Call(call) => {
            let of = content(&call.target.0);
            counts.get(&call.target.0.name) > here.get(&of) || cells[&(of, &call.args)] > 1
        }
        Statement::Load(_) => true,
        Statement::Assign(assign) => assign.value.as_var().is_some(),
        _ => false,
    });
    read.flat_map(|stmt| stmt.defines()).collect()
}

/// `kernel` with the copies that meet in its own selects and sums merged.
fn merged(kernel: &Body, counts: &HashMap<Name, usize>) -> Result<Body> {
    let one = one_region_per_sum(kernel);
    let elsewhere = read_elsewhere(&one, counts);
    let merged = merge_terms(&merge_select_branches(&one, &elsewhere)?, &elsewhere)?;
    // What was joined alone says nothing: the writing out joins a sum again.
    Ok(match merged.ptr_eq(&one) {
        true => kernel.clone(),
        false => merged,
    })
}

/// `kernel` with each term of a sum that is a call of a sum the terms of that sum, and each branch of a select that
/// is a call of a select the branches of that select: copies stacked one at a time are one family. A value called at
/// several places stays the value it is: written out at each, a chain of sums doubles at every link.
fn opened(kernel: &Body, counts: &HashMap<Name, usize>) -> Result<Body> {
    let mut current = kernel.clone();
    loop {
        let definitions = current.definitions().clone();
        let called = |name: &Name| match definitions.get(name).map(|at| &**at.stmt()) {
            Some(Statement::Call(call)) => Some(call.clone()),
            _ => None,
        };
        let reads = read_counts(&current, &HashSet::new());
        let mut open: HashSet<Name> = HashSet::new();
        for stmt in current.iter_stmts() {
            for name in members(&stmt) {
                if let Some(call) = called(&name)
                    && reads[&name] == 1
                    && counts.get(&call.target.0.name) == Some(&1)
                    && let Some(inner) = result_of(&call.target.0)
                    && inner.ty() == stmt.ty()
                    && !members(&inner).is_empty()
                {
                    open.insert(name);
                }
            }
        }
        if open.is_empty() {
            return Ok(current);
        }
        let mut taken = calls::names(&current);
        let mut made = 0;
        current = current.map(&mut |stmt| match &**stmt {
            Statement::Call(call) if open.contains(&call.name) => {
                let (mut stmts, result) = calls::opened(call, &mut taken, &mut made);
                stmts.push(assign(&call.name, Expression::var(&result), None));
                Some(stmts)
            }
            _ => Some(vec![stmt.clone()]),
        });
    }
}

/// The values `stmt` chooses among or adds up, where a copy may be one of them: none where it is neither a select nor
/// a sum at the type its operands have.
fn members(stmt: &Statement) -> Vec<Name> {
    match stmt {
        Statement::Select(select) => select.branches.iter().map(|branch| branch.value).collect(),
        Statement::Assign(sum) => super::sums::terms(sum).map_or(vec![], |terms| {
            terms
                .terms
                .iter()
                .filter_map(|(_, term)| term.as_var().copied())
                .collect()
        }),
        _ => vec![],
    }
}

/// The statement that defines what `sub` returns, through the calls that pass a value on as it is.
fn result_of(sub: &Arc<Subroutine>) -> Option<Arc<Statement>> {
    let mut sub = sub.clone();
    loop {
        if sub.is_recurrence() || sub.is_open() {
            return None;
        }
        let stmt = sub.body.definitions().get(&sub.result)?.stmt().clone();
        match &*stmt {
            Statement::Call(call) => sub = call.target.0.clone(),
            Statement::Assign(sum) if sum.dtype.is_some() => return None,
            _ => return Some(stmt),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// `steps` steps of a state as a trace leaves them, each a subroutine: a step mixes the state's rows and adds the
    /// convolution of its token, and the output of a step is the state after it times the convolution's activation.
    /// The convolution reads three values of a history ahead of the first token.
    fn chunk(steps: i64) -> String {
        let mut lines = Vec::new();
        let buffers = "[W, H, X]";
        lines.push(format!(
            "sub stream(t in 0..{}, c in 0..8) -> v:
  h = load H[t < 3 ? t : 0, c]
  x = load X[3 <= t ? t - 3 : 0, c]
  v = select:
    h when t < 3
    x when true
sub taps(t in 0..{steps}, c in 0..8) -> v:",
            steps + 3
        ));
        for k in 0..4 {
            lines.push(format!(
                "  w{k} = load W[c, {k}]
  x{k} = call stream[H, X](t + {k}, c)
  p{k} = w{k} * x{k}"
            ));
        }
        lines.push(
            "  s = p0 + p1
  r = s + p2
  v = r + p3"
                .to_owned(),
        );
        for t in 0..steps {
            let before = match t {
                0 => "old = load S[i]".to_owned(),
                _ => format!("old = call state{}[S, A, W, H, X](i)", t - 1),
            };
            let row = |at: &str| {
                before
                    .replace("(i)", &format!("({at})"))
                    .replace("[i]", &format!("[{at}]"))
            };
            lines.push(format!(
                "sub state{t}(i in 0..8) -> v:
  for j in 0..8:
    {}
    a = load A[i, j]
    p = a * old
    s <- add(s, p) over j
  c = call taps{buffers}({t}, i)
  v = s + c
sub out{t}(i in 0..8) -> v:
  n = call state{t}[S, A, W, H, X](i)
  c = call taps{buffers}({t}, i)
  e = silu(c)
  v = n * e",
                row("j")
            ));
        }
        lines.push(format!("for t in 0..{steps}:\n  for i in 0..8:"));
        for t in 0..steps {
            lines.push(format!("    o{t} = call out{t}[S, A, W, H, X](i)"));
        }
        lines.push("    v = select:".to_owned());
        for t in 0..steps - 1 {
            lines.push(format!("      o{t} when {t} == t"));
        }
        lines.push(format!("      o{} when true\n    out[t, i] = v", steps - 1));
        lines.join("\n")
    }

    #[test]
    fn what_each_step_outputs_is_written_once_whatever_the_number_of_steps() {
        // The lines of the form, each subroutine under one name: it is named after what it computes, its extents
        // included, and those follow the number of steps.
        let form = |steps: i64| {
            let seen = text(&normalize_body(&body(&chunk(steps))).unwrap());
            let spelled = seen.replace(&format!("in 0..{steps}"), "in 0..T");
            let mut named = spelled.split("s_");
            let first = named.next().unwrap_or_default().to_owned();
            named.fold(first, |text, rest| text + "s" + &rest[12..])
        };
        let first = form(2);
        for once in ["silu(", "load W", "load A", "load H", "load X", "= select:"] {
            assert_eq!(first.matches(once).count(), 1, "{once}: {first}");
        }
        for steps in [3, 5, 6] {
            assert_eq!(form(steps), first);
        }
    }

    #[test]
    fn the_parts_a_sum_is_added_in_decide_nothing() {
        // A row of four taps, added one at a time in the order `taps`. Each sum so far is a subroutine, as a trace
        // leaves it.
        let form = |taps: &[usize]| {
            let mut given = String::new();
            for k in 0..4 {
                given += &format!(
                    "sub tap{k}(t in 0..5, c in 0..8) -> p:
  w = load W[c, {k}]
  x = load X[t + {k} < 3 ? 0 : t + {k} - 3, c]
  h = load H[t + {k} < 3 ? t + {k} : 0, c]
  v = select:
    h when t + {k} < 3
    x when true
  p = w * v\n"
                );
            }
            let mut sum = format!("tap{}[W, X, H]", taps[0]);
            for (at, k) in taps[1..].iter().enumerate() {
                given += &format!(
                    "sub sum{at}(t in 0..5, c in 0..8) -> s:
  a = call {sum}(t, c)
  b = call tap{k}[W, X, H](t, c)
  s = a + b\n"
                );
                sum = format!("sum{at}[W, X, H]");
            }
            given += &format!(
                "for t in 0..5:\n  for c in 0..8:\n    v = call {sum}(t, c)\n    out[t, c] = v"
            );
            text(&normalize_body(&body(&given)).unwrap())
        };
        let first = form(&[0, 1, 2, 3]);
        assert_eq!(first.matches("load W").count(), 1, "{first}");
        for taps in permutations(&[0, 1, 2, 3]) {
            assert_eq!(form(&taps), first, "{taps:?}");
        }
    }

    #[test]
    fn copies_stored_over_the_digits_of_a_loop_read_back_at_its_digits() {
        // The halves of a rotation meet in a select over a loop of 72, and the halves of each half over 36: the loop a
        // merged copy is stored over is cut into digits, and the copy reads each digit of the statement's loop.
        let given = "sub c(p0 in 0..4, p1 in 0..36) -> v:
  x = load P[p0, 0]
  y = load P[p0, 1]
  a = load C[x, p1 < 18 ? p1 : 0]
  b = load C[y, p1 < 18 ? 0 : p1 - 18]
  v = select:
    a when p1 < 18
    b when true
sub h(p0 in 0..4, p1 in 0..72) -> v:
  l = call c[P, C](p0, p1 < 36 ? p1 : 0)
  r = call c[P, C](p0, p1 < 36 ? 0 : p1 - 36)
  q0 = load Q[p0, p1 < 36 ? p1 : 0]
  q1 = load Q[p0, p1 < 36 ? 0 : p1 - 36]
  m = l * q0
  n = r * q1
  v = select:
    m when p1 < 36
    n when true
for i in 0..4:
  for j in 0..72:
    v = call h[P, C, Q](i, j)
    out[i, j] = v";
        crate::memo::clear_all();
        let seen = text(&crate::normalize::written_out(&body(given)).unwrap());
        let expected = "for a0 in 0..4:
  for a1 in 0..2:
    for a2 in 0..2:
      in0 = load P[a0, a2]
      for a3 in 0..18:
        in1 = load Q[a0, 18 * a2 + a3]
        in2 = load C[in0, a3]
        v0 = in1 * in2
        out[a0, 36 * a1 + 18 * a2 + a3] = v0";
        assert_eq!(seen, expected);
    }
}
