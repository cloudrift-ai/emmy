//! Copies: the terms of a sum that are one value a step apart are one reduction over the steps, and the branches of
//! a select that are one value a step apart, each picked at one value of a coordinate, are that value at the
//! coordinate.
//!
//! A trace leaves a short loop of the source unrolled, and what the loop gave stands where its copies meet: a sum
//! over the taps of a convolution. The rule for what is a subroutine names the copies, as calls of one subroutine
//! whose arguments differ by a whole number each. Where one sum alone reads them and they stand a step apart from
//! the first to the last, they are the values a loop over the steps adds up. The call in that loop is written out
//! like any other, and the rule reads the kernel again. It is to a sum what the roll is to a chain of steps
//! ([`super::roll`]).
//!
//! A sum alone: copies a product reads stay the calls they are, which is the form every case of them was given.
//! The copies are read of a kernel and never of one subroutine: another body may call the same value.
//!
//! A loop of the source whose trips a trace wrote out as tests of the step leaves a select instead: `r0 when 0 == t`,
//! `r1 when 1 == t`, each `r` the same load or the same call at the next place. The tests name every value of the
//! coordinate once, so the select is that load or call at the coordinate, and the copies go ([`pick`]). One branch may
//! hold a value spelled another way, as the first trip of a walk reads what the walk starts from: it is the copy at
//! its place where the two are one kernel written out ([`one_value`]).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::fold::read_counts;
use super::subroutines::{RETURN, storing_nest};
use super::{calls, with_bodies, written_out};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{Expression, IntegerPolyhedron, QuasiAffine, SimplifyCtx};
use crate::field::{Exprs, Names};
use crate::statement::*;

/// `body`, a kernel with its repeated work named, with every run of copies a sum reads one reduction over their
/// steps ([`fold`]); `body` itself where it holds none.
pub(crate) fn copies_folded(body: &Body) -> Body {
    let read = Read {
        counts: read_counts(body, &HashSet::new()),
        defined: (body.iter_stmts().into_iter())
            .filter(|stmt| {
                matches!(
                    &**stmt,
                    Statement::Load(_) | Statement::Call(_) | Statement::Let(_)
                )
            })
            .flat_map(|stmt| {
                stmt.defines()
                    .into_iter()
                    .map(move |name| (name, stmt.clone()))
            })
            .collect(),
        trips: (body.iter_stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Loop(l) if l.range.is_none() && l.step.is_none() => {
                    Some((l.axis.name, l.axis.extent.as_static()?))
                }
                _ => None,
            })
            .collect(),
    };
    let mut taken = calls::names(body);
    let mut found = false;
    let folded = scope(body, &read, &mut taken, &mut found);
    if found { folded } else { body.clone() }
}

/// What the copies of a kernel are read with: how many statements read each value, the load, the call or the number
/// that defines one, and how many trips each loop takes from zero.
struct Read {
    counts: HashMap<Name, usize>,
    defined: HashMap<Name, Arc<Statement>>,
    trips: HashMap<Name, i64>,
}

fn scope(body: &Body, read: &Read, taken: &mut HashSet<Name>, found: &mut bool) -> Body {
    let mut stmts: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let nested = stmt.nested();
        stmts.push(match nested.is_empty() {
            true => stmt.clone(),
            false => {
                let bodies = nested.iter().map(|b| scope(b, read, taken, found));
                with_bodies(stmt, bodies.collect())
            }
        });
    }
    while let Some(next) = fold(&stmts, &read.counts, taken).or_else(|| pick(&stmts, read)) {
        (stmts, *found) = (next, true);
    }
    body.rebuilt(stmts)
}

/// `stmts`, the statements of one scope, with the first select that picks among copies by a coordinate the copy at
/// that coordinate, or `None` where it holds none. The branches of such a select but the last each hold at one value
/// of one coordinate, and the last at the one value left of its loop. What they pick are loads of one buffer or
/// calls of one subroutine, and from branch to branch each argument moves by one whole number for each value the
/// coordinate moves: the select is that load or call with the coordinate where the numbers stood. Of calls, one
/// branch may be a value that is no call of the subroutine and is the call at its place all the same ([`one_value`]).
/// A copy only the select read goes with it.
fn pick(stmts: &[Arc<Statement>], read: &Read) -> Option<Vec<Arc<Statement>>> {
    for (at, stmt) in stmts.iter().enumerate() {
        let Statement::Select(select) = &**stmt else {
            continue;
        };
        let Some(made) = at_the_coordinate(select, read) else {
            continue;
        };
        let gone = |held: &Arc<Statement>| {
            let picked = |name: &Name| select.branches.iter().any(|branch| branch.value == *name);
            let defined = held.defines();
            !defined.is_empty()
                && defined
                    .iter()
                    .all(|name| picked(name) && read.counts.get(name) == Some(&1))
        };
        let mut out: Vec<Arc<Statement>> = Vec::with_capacity(stmts.len());
        for (place, held) in stmts.iter().enumerate() {
            if place == at {
                out.push(Arc::new(made.clone()));
            } else if !gone(held) {
                out.push(held.clone());
            }
        }
        return Some(out);
    }
    None
}

/// The load or the call `select` is at the coordinate its tests name ([`pick`]), or `None`.
fn at_the_coordinate(select: &Select, read: &Read) -> Option<Statement> {
    let (last, tested) = select.branches.split_last()?;
    if !last.select.is_truthy() {
        return None;
    }
    // The value of the coordinate each branch holds at.
    let mut places: Vec<(Name, i64)> = Vec::with_capacity(select.branches.len());
    for branch in tested {
        let (held, rest) = IntegerPolyhedron::of(&branch.select, &|_| true);
        let [(name, value)] = &held.pinned()[..] else {
            return None;
        };
        if !rest.is_empty() || held.constraints().len() != 1 || !value.terms.is_empty() {
            return None;
        }
        places.push((*name, value.constant));
    }
    let coordinate = places.first()?.0;
    let trips = *read.trips.get(&coordinate)?;
    let mut places: Vec<i64> = (places.into_iter())
        .map(|(name, at)| (name == coordinate && (0..trips).contains(&at)).then_some(at))
        .collect::<Option<_>>()?;
    let left: Vec<i64> = (0..trips).filter(|at| !places.contains(at)).collect();
    let [rest] = left[..] else {
        return None;
    };
    places.push(rest);
    if places.len() as i64 != trips {
        return None;
    }
    // The copies, and what they are but for their arguments.
    let copies: Vec<&Statement> = (select.branches.iter())
        .map(|branch| read.defined.get(&branch.value).map(|held| &**held))
        .collect::<Option<_>>()?;
    let arguments = |of: &Statement, copy: &Statement| -> Option<Vec<Expression>> {
        match (of, copy) {
            (Statement::Load(first), Statement::Load(load))
                if (first.input, first.dtype, first.carried)
                    == (load.input, load.dtype, load.carried)
                    && load.names.len() == 1 =>
            {
                Some(load.index.to_vec())
            }
            (Statement::Call(first), Statement::Call(call))
                if first.target == call.target && first.recur == call.recur =>
            {
                Some(call.args.to_vec())
            }
            _ => None,
        }
    };
    // The branches that are copies of one, each by where it stands: all of them, or all but one.
    let (base, alike) = (0..copies.len().min(2))
        .map(|base| {
            let alike: Vec<(usize, Vec<Expression>)> = (copies.iter().enumerate())
                .filter_map(|(at, copy)| Some((at, arguments(copies[base], copy)?)))
                .collect();
            (base, alike)
        })
        .find(|(_, alike)| alike.len() + 1 >= copies.len() && alike.len() >= 2)?;
    // What each argument moves by where the coordinate moves by one.
    let first = &alike[0].1;
    let stand: Vec<Vec<i64>> = (alike.iter())
        .map(|(_, copy)| apart(first, copy))
        .collect::<Option<_>>()?;
    let stood: Vec<i64> = alike.iter().map(|(at, _)| places[*at]).collect();
    let by = stride(&stand, &stood)?;
    let copy_at = |name: Name, coordinate: Expression| -> Option<Statement> {
        let past = Expression::binary(
            Operation::Subtract,
            coordinate,
            Expression::int(places[alike[0].0]),
        );
        let general = moved_on(first, &by, &past);
        Some(match copies[base] {
            Statement::Load(load) => Statement::Load(Load {
                names: Names::from([name]),
                index: general,
                ..load.clone()
            }),
            Statement::Call(call) => Statement::Call(Call {
                name,
                args: general,
                ..call.clone()
            }),
            _ => return None,
        })
    };
    if let Some(other) = (0..copies.len()).find(|at| alike.iter().all(|(alike, _)| alike != at)) {
        let copy = copy_at(select.name, Expression::int(places[other]))?;
        if !matches!(copy, Statement::Call(_)) || !one_value(copies[other], &copy, read) {
            return None;
        }
    }
    copy_at(select.name, Expression::var(&coordinate))
}

/// Whether two statements that each define one value define the same one: the kernels that store them at the
/// coordinates they read are one kernel written out. A call of a recurrence before its first step is a read of its
/// seed there, so what a walk starts from is the walk's value at that step.
fn one_value(one: &Statement, other: &Statement, read: &Read) -> bool {
    let read_at = |stmt: &Statement| match stmt {
        Statement::Load(load) => load.index.to_vec(),
        Statement::Call(call) => call.args.to_vec(),
        _ => Vec::new(),
    };
    let bound: BTreeSet<Name> = (read_at(one).iter().chain(&read_at(other)))
        .flat_map(|at| at.free_vars().iter().copied().collect::<Vec<_>>())
        .collect();
    let Some(cells) = (bound.iter())
        .map(|name| Some(Axis::new(name, Dim::static_(*read.trips.get(name)?), None)))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let kernel = |stmt: &Statement| {
        let value = *stmt.defines().first()?;
        written_out(&storing_nest(
            vec![Arc::new(stmt.clone())],
            &cells,
            value,
            RETURN,
        ))
        .ok()
    };
    kernel(one).is_some_and(|one| kernel(other).is_some_and(|other| one == other))
}

/// The arguments `args` with each moved on by its number of `by` as often as `past` says.
fn moved_on(args: &[Expression], by: &[i64], past: &Expression) -> Exprs {
    let moved = args.iter().zip(by).map(|(arg, by)| match by {
        0 => arg.clone(),
        _ => {
            let moved = Expression::binary(Operation::Multiply, Expression::int(*by), past.clone());
            Expression::binary(Operation::Add, arg.clone(), moved)
        }
    });
    moved.collect()
}

/// How far the arguments `later` stand from the arguments `first`, each a whole number, or `None`.
fn apart(first: &[Expression], later: &[Expression]) -> Option<Vec<i64>> {
    if first.len() != later.len() {
        return None;
    }
    let ctx = SimplifyCtx::empty();
    let pairs = first.iter().zip(later.iter());
    pairs
        .map(|(one, other)| {
            let other = QuasiAffine::with_others(other, &ctx)?;
            other
                .plus(&QuasiAffine::with_others(one, &ctx)?, -1)?
                .number()
        })
        .collect()
}

/// `stmts`, the statements of one scope, with the first run of copies it holds added up by a loop, or `None` where
/// it holds none. A run is two calls or more of one subroutine that one sum reads, each once, as terms, and that
/// stand a step apart: the arguments of each are those of the one before and the same whole numbers. The loop runs
/// over the steps from the first, calls the subroutine at each and adds up what it gives; the sum reads that total
/// where it read the calls.
fn fold(
    stmts: &[Arc<Statement>],
    counts: &HashMap<Name, usize>,
    taken: &mut HashSet<Name>,
) -> Option<Vec<Arc<Statement>>> {
    let called = |operand: &Expression| {
        let name = operand.as_var()?;
        let at = stmts.iter().position(|stmt| stmt.defines() == [*name])?;
        match &*stmts[at] {
            Statement::Call(call) if call.recur.is_none() && counts.get(name) == Some(&1) => {
                Some((at, call))
            }
            _ => None,
        }
    };
    for (at, stmt) in stmts.iter().enumerate() {
        let Statement::Assign(reader) = &**stmt else {
            continue;
        };
        let Some((op @ Operation::Add, [_, _])) = reader.value.operation() else {
            continue;
        };
        let operands = reader.value.chain(op);
        let calls: Vec<(usize, &Call)> = operands.iter().filter_map(called).collect();
        for (_, first) in &calls {
            // The copies of this subroutine, each with how far it stands from the first, in the order of the steps.
            let mut run: Vec<(Vec<i64>, usize)> = (calls.iter())
                .filter(|(_, call)| call.target == first.target)
                .filter_map(|(place, call)| Some((apart(&first.args, &call.args)?, *place)))
                .collect();
            run.sort();
            // The copies in the order of how far each stands from the first: one place on from each to the next.
            let stand: Vec<Vec<i64>> = (run.iter())
                .map(|(stands, _)| {
                    stands
                        .iter()
                        .zip(&run[0].0)
                        .map(|(at, from)| at - from)
                        .collect()
                })
                .collect();
            let places: Vec<i64> = (0..run.len() as i64).collect();
            let Some(step) = stride(&stand, &places) else {
                continue;
            };
            let Statement::Call(base) = &*stmts[run[0].1] else {
                continue;
            };
            let axis = fresh(&reader.name, taken);
            let (copy, total) = (fresh(&base.name, taken), fresh(&reader.name, taken));
            let call = Statement::Call(Call {
                name: copy,
                args: moved_on(&base.args, &step, &Expression::var(&axis)),
                ..base.clone()
            });
            let folded = Statement::Accum(Accum {
                name: total,
                value: Expression::var(&copy),
                op: ElementwiseOp::Known(op),
                dtype: None,
                axes: Names::from([axis]),
                base: None,
            });
            let over = Statement::Loop(Loop {
                axis: Axis::new(&axis, Dim::static_(run.len() as i64), None),
                body: Body::new(vec![Arc::new(call), Arc::new(folded)]),
                unroll: false,
                seed: true,
                unrolled: false,
                range: None,
                step: None,
            });
            let gone: Vec<Name> = run
                .iter()
                .flat_map(|(_, place)| stmts[*place].defines())
                .collect();
            let kept = operands
                .iter()
                .filter(|o| !o.as_var().is_some_and(|name| gone.contains(name)));
            let rest: Vec<Expression> = kept.cloned().chain([Expression::var(&total)]).collect();
            let value = match rest.len() {
                1 => rest[0].clone(),
                _ => Expression::apply(op, rest),
            };
            let reads = Statement::Assign(Assign {
                value,
                ..reader.clone()
            });
            let mut out: Vec<Arc<Statement>> = Vec::with_capacity(stmts.len());
            for (place, held) in stmts.iter().enumerate() {
                if place == at {
                    out.extend([Arc::new(over.clone()), Arc::new(reads.clone())]);
                } else if !run.iter().any(|(_, gone)| *gone == place) {
                    out.push(held.clone());
                }
            }
            return Some(out);
        }
    }
    None
}

/// What each argument of a copy moves by from one place to the next: the copies `stand` so far from the first, each
/// argument by a whole number, and are at `places`, and each stands that amount for every place it is past the
/// first. `None` where one does not, where two are at one place, or where no argument moves.
fn stride(stand: &[Vec<i64>], places: &[i64]) -> Option<Vec<i64>> {
    let mut by: Option<Vec<i64>> = None;
    for (stands, place) in stand.iter().zip(places).skip(1) {
        let past = place - places[0];
        if past == 0 || stands.iter().any(|stands| stands % past != 0) {
            return None;
        }
        let here: Vec<i64> = stands.iter().map(|stands| stands / past).collect();
        if by.as_ref().is_some_and(|by| *by != here) {
            return None;
        }
        by = Some(here);
    }
    by.filter(|by| by.iter().any(|by| *by != 0))
}
