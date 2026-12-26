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

use super::canonical::{AffineTerms, affine_node, affine_sum, affine_terms};
use super::definitions::fresh;
use super::fold::read_counts;
use super::subroutines::{RETURN, storing_nest};
use super::{calls, extend_simplify_ctx, unranked, with_bodies, written_out};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{ExprClass, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::field::Names;
use crate::solver::Placed;
use crate::statement::*;

/// `body`, a kernel with its repeated work named, with every run of copies a sum reads one reduction over their
/// steps ([`fold`]); `body` itself where it holds none.
pub(crate) fn copies_folded(body: &Body) -> Body {
    folded_of(body, true)
}

/// `body`, a kernel written out, with every run of loads a sum reads one reduction over their steps: a sum written
/// out over the cells of a buffer is the loop that adds them up. It is read ahead of the rule for what is a
/// subroutine, which names no load and would put the sum in a subroutine, where no copy is read.
pub(crate) fn loads_folded(body: &Body) -> Body {
    folded_of(body, false)
}

/// [`copies_folded`] of `body`, of its `calls` too or of its loads alone.
fn folded_of(body: &Body, calls: bool) -> Body {
    let read = Read {
        calls,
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
        ranges: (body.iter_stmts().iter()).fold(SimplifyCtx::empty(), |ctx, stmt| match &**stmt {
            Statement::Loop(l) => extend_simplify_ctx(&ctx, &l.axis),
            _ => ctx,
        }),
        stored: body.buffers().1.iter().copied().collect(),
    };
    let mut taken = calls::names(body);
    let mut found = false;
    let folded = scope(body, &read, &mut taken, &mut found);
    if found { folded } else { body.clone() }
}

/// What the copies of a kernel are read with: how many statements read each value, the load, the call or the number
/// that defines one, how many trips each loop takes from zero, the ranges of the loops, and the buffers the kernel
/// stores.
struct Read {
    counts: HashMap<Name, usize>,
    defined: HashMap<Name, Arc<Statement>>,
    trips: HashMap<Name, i64>,
    ranges: SimplifyCtx,
    stored: HashSet<Name>,
    /// Whether a call is a copy, as a load is.
    calls: bool,
}

/// A copy a sum reads: a call of a subroutine, or a load of a buffer the kernel does not store. A load computes
/// nothing, so no rule names it, and a sum written out over the cells of a buffer holds its loads as they are.
#[derive(Clone, Copy)]
enum Copied<'a> {
    Call(&'a Call),
    Load(&'a Load),
}

impl<'a> Copied<'a> {
    fn of(stmt: &'a Statement, read: &Read) -> Option<Copied<'a>> {
        match stmt {
            Statement::Call(call) if read.calls && call.recur.is_none() => Some(Copied::Call(call)),
            Statement::Load(load)
                if load.names.len() == 1
                    && load.carried == Name::from("")
                    && !read.stored.contains(&load.input) =>
            {
                Some(Copied::Load(load))
            }
            _ => None,
        }
    }

    /// Where the copy is taken: the arguments of a call, the index of a load.
    fn at(self) -> &'a [Expression] {
        match self {
            Copied::Call(call) => &call.args[..],
            Copied::Load(load) => &load.index[..],
        }
    }

    /// Whether `other` is a copy of the same thing: one subroutine, or one buffer at one type.
    fn of_one(self, other: Copied) -> bool {
        match (self, other) {
            (Copied::Call(one), Copied::Call(other)) => one.target == other.target,
            (Copied::Load(one), Copied::Load(other)) => {
                one.input == other.input && one.dtype == other.dtype
            }
            _ => false,
        }
    }

    fn name(self) -> Name {
        match self {
            Copied::Call(call) => call.name,
            Copied::Load(load) => load.names[0],
        }
    }

    /// The copy named `name`, taken at `at`.
    fn taken(self, name: Name, at: Vec<Expression>) -> Statement {
        match self {
            Copied::Call(call) => Statement::Call(Call {
                name,
                args: at.into(),
                ..call.clone()
            }),
            Copied::Load(load) => Statement::Load(Load {
                names: Arc::from([name]),
                index: at.into(),
                ..load.clone()
            }),
        }
    }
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
    let picked = |stmts: &[Arc<Statement>]| read.calls.then(|| pick(stmts, read)).flatten();
    while let Some(next) = fold(&stmts, read, taken).or_else(|| picked(&stmts)) {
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
    // The value of the coordinate each branch holds at. A nest of loops is one loop, so the coordinate a test names
    // may be a digit of that loop, `a0 / 32 % 4`: an expression the test says is a number, as a name is.
    let pinned = |test: &Expression| -> Option<(Expression, i64)> {
        let (held, rest) = IntegerPolyhedron::of(test, &|_| true);
        if let [(name, value)] = &held.pinned()[..]
            && rest.is_empty()
            && held.constraints().len() == 1
            && value.terms.is_empty()
        {
            return Some((Expression::var(name), value.constant));
        }
        match test.as_binary()? {
            (Operation::Equal, at, digit) | (Operation::Equal, digit, at)
                if at.int_literal().is_some() =>
            {
                Some((digit.clone(), at.int_literal()?))
            }
            _ => None,
        }
    };
    let places: Vec<(Expression, i64)> = (tested.iter())
        .map(|branch| pinned(&branch.select))
        .collect::<Option<_>>()?;
    let coordinate = places.first()?.0.clone();
    // How many values it takes, from zero: the trips of a loop, or what a digit of one ranges over.
    let trips = match coordinate.as_var() {
        Some(name) => *read.trips.get(name)?,
        None => {
            let taken = coordinate
                .exact_range(&read.ranges)
                .filter(|taken| taken.lo == 0)?;
            i64::try_from(taken.hi).ok()? + 1
        }
    };
    let mut places: Vec<i64> = (places.into_iter())
        .map(|(named, at)| (named == coordinate && (0..trips).contains(&at)).then_some(at))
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
    // What each argument is at any value of the coordinate.
    let rows: Vec<(&[Expression], i64)> = (alike.iter())
        .map(|(at, copy)| (&copy[..], places[*at]))
        .collect();
    let placed = Placed::of(&rows, &read.ranges).filter(Placed::moves)?;
    let copy_at = |name: Name, coordinate: Expression| -> Option<Statement> {
        let general = placed.at(&coordinate);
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
    copy_at(select.name, coordinate)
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
        .flat_map(|at| at.free_vars())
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

/// `stmts`, the statements of one scope, with the first run of copies it holds added up by a loop, or `None` where
/// it holds none. A run is two calls or more of one subroutine, or two loads or more of one buffer the kernel does not
/// store, that one sum reads, each once, as terms, and that stand a step apart: the arguments of each are those of the one before and the same whole numbers. The loop runs
/// over the steps from the first, calls the subroutine at each and adds up what it gives; the sum reads that total
/// where it read the calls.
fn fold(
    stmts: &[Arc<Statement>],
    read: &Read,
    taken: &mut HashSet<Name>,
) -> Option<Vec<Arc<Statement>>> {
    let counts = &read.counts;
    let called = |operand: &Expression| {
        let name = operand.as_var()?;
        let at = stmts.iter().position(|stmt| stmt.defines() == [*name])?;
        let copy = Copied::of(&stmts[at], read)?;
        (counts.get(name) == Some(&1)).then_some((at, copy))
    };
    for (at, stmt) in stmts.iter().enumerate() {
        let Statement::Assign(reader) = &**stmt else {
            continue;
        };
        // The sum is read as its terms, each taken some number of times: copies taken alike are one run.
        let op = Operation::Add;
        let sums = (reader.value.operation())
            .is_some_and(|(op, args)| affine_node(op, args, ExprClass::Value));
        if !sums {
            continue;
        }
        let form = affine_terms(&reader.value, ExprClass::Value);
        let calls: Vec<(usize, Copied, f64)> = (form.terms.iter())
            .filter_map(|(by, term)| called(term).map(|(at, copy)| (at, copy, *by)))
            .collect();
        for (from, first, taken_by) in &calls {
            // The copies of this subroutine, each with how far it stands from the first, in the order of the steps.
            // The solver places a pair the way its arguments rise, so a copy behind the first is asked the other
            // way round, and stands as far back as the first stands ahead of it.
            let ahead = |one: Copied, other: Copied| {
                let pair = [(one.at(), 0), (other.at(), 1)];
                Placed::of(&pair, &read.ranges).map(|placed| placed.by)
            };
            let apart = |place: usize, call: Copied| match place == *from {
                true => Some(vec![0; first.at().len()]),
                false => ahead(*first, call).or_else(|| {
                    let back = ahead(call, *first)?;
                    Some(back.iter().map(|by| -by).collect())
                }),
            };
            let mut run: Vec<(Vec<i64>, usize)> = (calls.iter())
                .filter(|(_, call, by)| call.of_one(*first) && by == taken_by)
                .filter_map(|(place, call, _)| Some((apart(*place, *call)?, *place)))
                .collect();
            run.sort();
            // The copies in the order of how far each stands from the first: one place on from each to the next.
            let args = |place: usize| Copied::of(&stmts[place], read).map(Copied::at);
            let rows: Option<Vec<(&[Expression], i64)>> = (run.iter().enumerate())
                .map(|(at, (_, place))| Some((args(*place)?, at as i64)))
                .collect();
            let placed = rows.and_then(|rows| Placed::of(&rows, &read.ranges));
            let Some(placed) =
                placed.filter(|placed| placed.moves() && placed.side == run.len() as u128)
            else {
                continue;
            };
            let Some(base) = Copied::of(&stmts[run[0].1], read) else {
                continue;
            };
            let axis = fresh(&reader.name, taken);
            let (copy, total) = (fresh(&base.name(), taken), fresh(&reader.name, taken));
            let call = base.taken(copy, placed.at(&Expression::var(&axis)).to_vec());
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
            let kept = (form.terms.iter())
                .filter(|(_, term)| !term.as_var().is_some_and(|name| gone.contains(name)));
            let rest = kept.cloned().chain([(*taken_by, Expression::var(&total))]);
            let rest = AffineTerms {
                terms: rest.collect(),
                offset: form.offset,
                float: form.float,
            };
            let value = affine_sum(rest, &|_| unranked());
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
