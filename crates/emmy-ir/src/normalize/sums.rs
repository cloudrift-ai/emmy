//! Sums in parts: the terms of one sum that are one computation at places in a row are one reduction over all of them,
//! whatever parts they were given in: two reductions added, a reduction and the trips beside it, or every trip
//! written out. A sum is to its terms what a buffer is to its stores ([`super::siblings::nests_that_go_on`]).
//!
//! A term is read with all it computes, as the kernel that stores it alone, and two terms are compared by the normal
//! form of those. Terms that are taken another number of times are parts of no one reduction, and so is a term that
//! something else reads: the sum would compute it a second time. The total of a reduction by another operation is a
//! value like any other.
//!
//! It is read of a kernel written out, ahead of the rule for what is a subroutine: the rule would put a sum that a
//! loop repeats in a subroutine, where no term is read.

use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::axes::{loops_from_their_first_trip, loops_walked_forwards};
use super::canonical::{AffineTerms, affine_node, affine_sum, affine_terms};
use super::digits::nests_as_one_loop;
use super::fold::read_counts;
use super::siblings::{compared, each_reduction_made, formed, named_apart, one_walk};
use super::{
    assign, calls, distinct_names, folded, inner_ctx, rename_ssa_sequential, topological_sort,
    unranked, with_bodies,
};
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{ExprClass, Expression, SimplifyCtx};
use crate::field::Names;
use crate::numbering::{Apart, Told, role_key, roles};
use crate::statement::*;
use crate::types::{type_under, value_types};
use crate::{Name, Result};

/// `body`, a kernel written out, with the parts of every sum that are one reduction made it; `body` itself where it
/// holds none.
pub(crate) fn sums_in_parts(body: &Body) -> Result<Body> {
    let mut out = body.clone();
    loop {
        let kernel = Kernel {
            body: &out,
            counts: OnceCell::new(),
            roles: OnceCell::new(),
        };
        let Some(joined) = under(&kernel, &out, &mut Vec::new(), &mut Vec::new())? else {
            return Ok(out);
        };
        out = rename_ssa_sequential(&topological_sort(&joined)?);
    }
}

/// The whole kernel, and what is read of it once for all its scopes.
struct Kernel<'a> {
    body: &'a Body,
    counts: OnceCell<HashMap<Name, usize>>,
    roles: OnceCell<HashMap<Name, usize>>,
}

impl Kernel<'_> {
    /// How often each name is read.
    fn counts(&self) -> &HashMap<Name, usize> {
        (self.counts).get_or_init(|| read_counts(self.body, &HashSet::new()))
    }

    /// The role of each buffer, which no name of one decides.
    fn roles(&self) -> &HashMap<Name, usize> {
        self.roles.get_or_init(|| roles(self.body, None))
    }
}

/// A term of a sum that the sum alone reads: how many times it is taken, what it computes, and where it is the total
/// of a reduction, that reduction.
struct Part {
    by: f64,
    name: Name,
    body: Body,
    walk: Option<Walk>,
}

/// A reduction that adds up one total, everything it computes inside its outermost loop `l`, which takes the trips from
/// zero to `end`.
struct Walk {
    l: Loop,
    extent: i64,
    end: Expression,
}

fn sum(one: &Expression, other: &Expression) -> Expression {
    let sum = Expression::binary(Operation::Add, one.clone(), other.clone());
    sum.simplify(&SimplifyCtx::empty()).unwrap_or(sum)
}

impl Walk {
    /// The reduction whose total is the value `name` of `body`, where the last statement of it is one: a loop that
    /// starts the total, adds to it in one place and reads it nowhere while it runs, another value at each trip.
    fn of(body: &Body, name: Name, op: Operation) -> Option<Walk> {
        let (last, ahead) = body.stmts().split_last()?;
        let Statement::Loop(l) = &**last else {
            return None;
        };
        let total = folded(l, name)?;
        let reads =
            |stmt: &&Arc<Statement>| stmt.nested().is_empty() && stmt.deps().contains(&name);
        let stmts = l.body.iter_stmts();
        let alone = stmts.iter().filter(reads).count() <= 1
            && stmts
                .iter()
                .filter(|stmt| stmt.defines().contains(&name))
                .count()
                == 1;
        let folds = total.op.known() == Some(op) && total.base.is_none();
        let moves =
            (stmts.iter()).any(|stmt| stmt.own_expressions().iter().any(|e| e.reads(l.axis.name)));
        if !(moves && l.seed && l.step.is_none() && l.axis.window.is_none() && folds && alone) {
            return None;
        }
        let extent = l.axis.extent.as_static()?;
        let (start, end) = match &l.range {
            None => (0, Expression::int(extent)),
            Some((start, end)) => (start.int_literal()?, end.clone()),
        };
        let inside = ahead.iter().chain(l.body.stmts()).cloned().collect();
        let l = Loop {
            range: None,
            body: Body::new(inside),
            ..l.clone()
        };
        let walk = Walk {
            l,
            extent: extent - start,
            end: sum(&end, &Expression::int(-start)),
        };
        Some(walk.moved(&Expression::int(start)))
    }

    /// The reduction with each trip the one `by` further on. A fold names the loops it folds over, and those stay.
    fn moved(self, by: &Expression) -> Walk {
        let on = HashMap::from([(
            self.l.axis.name,
            sum(&Expression::var(&self.l.axis.name), by),
        )]);
        let body = self.l.body.map(&mut |stmt| {
            Some(vec![match &**stmt {
                Statement::Accum(a) => Arc::new(Statement::Accum(Accum {
                    value: a.value.substitute(&on),
                    ..a.clone()
                })),
                _ => Statement::map_expressions(stmt, &mut |e| e.substitute(&on)),
            }])
        });
        Walk {
            l: Loop { body, ..self.l },
            ..self
        }
    }

    /// The reduction over the trips from zero to `end`, on an axis of `extent`.
    fn over(&self, extent: i64, end: Expression) -> Walk {
        let axis = Axis::new(&self.l.axis.name, Dim::static_(extent), None);
        Walk {
            l: Loop {
                axis,
                ..self.l.clone()
            },
            extent,
            end,
        }
    }

    /// What the reduction folds into `name` at the trip `at`, as statements that give `name` that value. A maximum
    /// over one trip is no such value: it holds what the loop starts from too. `None` where a loop inside folds it.
    fn trip(&self, name: Name, at: &Expression) -> Option<Vec<Arc<Statement>>> {
        let there = HashMap::from([(self.l.axis.name, at.clone())]);
        let mut folds = false;
        let stmts = self.l.body.stmts().iter().map(|stmt| match &**stmt {
            Statement::Accum(a) if a.name == name => {
                folds = true;
                assign(&name, a.value.substitute(&there), a.dtype)
            }
            _ => Statement::substitute(stmt, &there),
        });
        let stmts = stmts.collect();
        folds.then_some(stmts)
    }

    fn statement(&self) -> Arc<Statement> {
        let whole = self.end.int_literal() == Some(self.extent);
        Arc::new(Statement::Loop(Loop {
            range: (!whole).then(|| (Expression::int(0), self.end.clone())),
            ..self.l.clone()
        }))
    }
}

/// `body`, which stands in the loops `around`, with the loops a reduction of it folds over one loop, walked forwards.
/// Beside another total they may have to stay as they are, and here the reduction stands alone.
fn as_one_loop(body: &Body, around: &[Loop]) -> Result<Body> {
    let ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, held| {
        inner_ctx(&ctx, &Statement::Loop(held.clone()))
    });
    let turned = loops_from_their_first_trip(&loops_walked_forwards(body)?)?;
    nests_as_one_loop(&turned, &ctx)
}

/// The kernel that stores the value `name` of `stmts` at the loops `around` it.
fn storing(stmts: &[Arc<Statement>], name: Name, around: &[Loop]) -> Body {
    let store = Statement::Write(Write {
        output: Name::from(TERM),
        index: (around.iter())
            .map(|held| Expression::var(&held.axis.name))
            .collect(),
        values: Arc::from([name]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    });
    Body::new(stmts.iter().cloned().chain([Arc::new(store)]).collect())
}

/// The buffer a term is stored in to be compared.
const TERM: &str = "_term";

/// `scope`, under the loops `around` and the values `above` of their bodies, with the first parts of a sum that are one
/// reduction made it; `None` where it holds none.
fn under(
    kernel: &Kernel,
    scope: &Body,
    above: &mut Vec<Arc<Statement>>,
    around: &mut Vec<Loop>,
) -> Result<Option<Body>> {
    let computes = |stmt: &&Arc<Statement>| !stmt.has_side_effects();
    for (at, stmt) in scope.stmts().iter().enumerate() {
        let Statement::Loop(l) = &**stmt else {
            continue;
        };
        let depth = above.len();
        let beside = scope.stmts().iter().filter(computes);
        above.extend(beside.filter(|other| !Arc::ptr_eq(other, stmt)).cloned());
        around.push(l.clone());
        let inner = under(kernel, &l.body, above, around)?;
        above.truncate(depth);
        around.pop();
        if let Some(inner) = inner {
            let mut stmts = scope.stmts().to_vec();
            stmts[at] = with_bodies(stmt, vec![inner]);
            return Ok(Some(Body::new(stmts)));
        }
    }
    let ahead: Vec<Arc<Statement>> = (above.iter())
        .chain(scope.stmts().iter().filter(computes))
        .cloned()
        .collect();
    let ahead = Body::new(ahead);
    // The last reader first: a maximum that another one reads is read with it.
    for (at, stmt) in scope.stmts().iter().enumerate().rev() {
        let Statement::Assign(reader) = &**stmt else {
            continue;
        };
        let counts = kernel.counts();
        let Some((op, form)) = terms(reader, scope, counts) else {
            continue;
        };
        let alone: Vec<(f64, Name, Body)> = (form.terms.iter())
            .filter_map(|(by, term)| Some((*by, *term.as_var()?)))
            .filter(|(_, name)| counts.get(name) == Some(&1))
            .map(|(by, name)| Ok((by, name, ahead.cone(&[name])?)))
            .collect::<Result<_>>()?;
        // A part goes with another only where the two are taken as often and read the same buffers
        // ([`one_reduction`]), which is told ahead of reading either as one loop: most terms of most sums stand alone.
        let reads: Vec<HashSet<Name>> = (alone.iter())
            .map(|(_, _, cone)| cone.buffers().0.iter().copied().collect())
            .collect();
        let met = |at: &usize| {
            let alike =
                |other: &usize| alone[*other].0 == alone[*at].0 && reads[*other] == reads[*at];
            (0..alone.len()).any(|other| other != *at && alike(&other))
        };
        let parts: Vec<Part> = (0..alone.len())
            .filter(met)
            .map(|at| {
                let (by, name, cone) = &alone[at];
                let body = as_one_loop(cone, around)?;
                let walk = Walk::of(&body, *name, op);
                Ok(Part {
                    by: *by,
                    name: *name,
                    body,
                    walk,
                })
            })
            .collect::<Result<_>>()?;
        // A part that reads a total a loop around it still folds stands at no trip of its own.
        let folds = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Accum(_) => true,
            Statement::Loop(l) => !l.seed,
            _ => false,
        };
        let parts: Vec<Part> = (parts.into_iter())
            .filter(|part| !part.body.is_empty() && !part.body.stmts().iter().any(folds))
            .collect();
        let Some((gone, one, held)) = one_reduction(&parts, op, around, kernel)? else {
            continue;
        };
        let one = as_one_loop(&Body::new(vec![one]), around)?;
        let one = one.stmts()[0].clone();
        let (one, names) = named_apart(&one, &mut calls::names(kernel.body));
        let total = names[&held];
        let by = parts[gone[0]].by;
        let is_gone = |term: &Expression| {
            gone.iter()
                .any(|part| term.as_var() == Some(&parts[*part].name))
        };
        // What a maximum starts from is a number, and beside a total that starts from it that number adds nothing.
        let starts = |term: &Expression| {
            let number = term.as_literal().map(|held| held.value.as_f64());
            op != Operation::Add && number.is_some() && number == op.seed()
        };
        let rest = (form.terms.iter()).filter(|(_, term)| !is_gone(term) && !starts(term));
        let value = AffineTerms {
            terms: rest
                .cloned()
                .chain([(by, Expression::var(&total))])
                .collect(),
            ..form.clone()
        };
        let reads = Statement::Assign(Assign {
            value: match op {
                Operation::Add => affine_sum(value, &|_| unranked()),
                _ => {
                    let operands = value.terms.into_iter().map(|(_, term)| term);
                    let chain = |one, other| Expression::apply(op, vec![one, other]);
                    operands.reduce(chain).expect("the total is one")
                }
            },
            ..reader.clone()
        });
        let mut stmts = scope.stmts().to_vec();
        stmts.splice(at..=at, [one, Arc::new(reads)]);
        return Ok(Some(Body::new(stmts)));
    }
    Ok(None)
}

/// What `reader` adds up or takes the largest or the smallest of, two values at least: the operation, and its terms.
/// A maximum of a maximum the reader alone reads is one of all their operands.
fn terms(
    reader: &Assign,
    scope: &Body,
    counts: &HashMap<Name, usize>,
) -> Option<(Operation, AffineTerms)> {
    let (op, args) = reader.value.operation()?;
    if affine_node(op, args, ExprClass::Value) {
        let form = affine_terms(&reader.value, ExprClass::Value);
        return (form.terms.len() > 1).then_some((Operation::Add, form));
    }
    if !matches!(op, Operation::Maximum | Operation::Minimum) {
        return None;
    }
    let mut found: Vec<Expression> = Vec::new();
    let mut open = vec![reader.value.clone()];
    while let Some(e) = open.pop() {
        let named = |name: &Name| {
            let value = scope.stmts().iter().find_map(|stmt| match &**stmt {
                Statement::Assign(held) if held.name == *name && held.dtype.is_none() => {
                    Some(&held.value)
                }
                _ => None,
            });
            value.filter(|_| counts.get(name) == Some(&1))
        };
        let read = e.as_var().and_then(named).unwrap_or(&e);
        match read.operation() {
            Some((held, args)) if held == op => open.extend(args.iter().rev().cloned()),
            _ => found.push(e),
        }
    }
    let terms = found.into_iter().map(|e| (1.0, e)).collect();
    let (offset, float) = (0.0, false);
    Some((
        op,
        AffineTerms {
            terms,
            offset,
            float,
        },
    ))
}

/// `body` with each quotient and each remainder of the coordinates of the loops `around` a name of its own, one name for
/// one expression over all the bodies `named` has met.
fn digits_named(body: &Body, around: &[Loop], named: &mut Vec<(Expression, Name)>) -> Body {
    fn within(e: &Expression, around: &[Loop], named: &mut Vec<(Expression, Name)>) -> Expression {
        let digit = matches!(
            e.operation(),
            Some((Operation::Divide | Operation::Remainder, _))
        );
        let read = e.free_vars();
        let outside = |name: &Name| around.iter().any(|held| held.axis.name == *name);
        if digit && !read.is_empty() && read.iter().all(outside) {
            let met = named.iter().position(|(digit, _)| digit == e);
            let at = met.unwrap_or_else(|| {
                named.push((e.clone(), Name::new(&format!("digit_{}", named.len()))));
                named.len() - 1
            });
            return Expression::var(&named[at].1);
        }
        e.map_children(&mut |child| within(child, around, named))
    }
    body.map(&mut |stmt| {
        Some(vec![Statement::map_expressions(stmt, &mut |e| {
            within(e, around, named)
        })])
    })
}

/// Two or more parts that are one reduction, by their places, that reduction and its total.
type Joined = (Vec<usize>, Arc<Statement>, Name);

/// The first of `parts` that are one reduction.
///
/// A reduction goes on where another part ends where its trips past its own, or the one ahead of its first, are the
/// other part. Where no part is such a reduction, the parts of one computation are its trips: they are one walk by the
/// proof the roll of a recurrence takes, all of them or none. They stand in the order of their integers, and the end
/// that comes first is the one of the lesser integers with each buffer told by its role.
fn one_reduction(
    parts: &[Part],
    op: Operation,
    around: &[Loop],
    kernel: &Kernel,
) -> Result<Option<Joined>> {
    let alike = |one: &Part, other: &Part| {
        let reads = |part: &Part| {
            part.body
                .buffers()
                .0
                .iter()
                .copied()
                .collect::<HashSet<_>>()
        };
        one.by == other.by && reads(one) == reads(other)
    };
    let told = |stmts: &[Arc<Statement>], name: Name| -> Result<Told> {
        compared(&storing(stmts, name, around), around)
    };
    let is: Vec<Option<Told>> = (parts.iter().enumerate())
        .map(|(at, part)| {
            let met =
                (parts.iter().enumerate()).any(|(other, with)| at != other && alike(part, with));
            met.then(|| told(part.body.stmts(), part.name)).transpose()
        })
        .collect::<Result<_>>()?;
    for (at, part) in parts.iter().enumerate() {
        let Some(walk) = &part.walk else {
            continue;
        };
        for (other, with) in parts.iter().enumerate() {
            if at == other || !alike(part, with) {
                continue;
            }
            let one = (1, Expression::int(1));
            let (more, end) = match &with.walk {
                Some(walk) => (walk.extent, walk.end.clone()),
                None => one.clone(),
            };
            let behind = (walk.end.clone(), more, end);
            let ahead = (Expression::int(-1), one.0, one.1);
            for (from, more, end) in [behind, ahead] {
                let trip = with
                    .walk
                    .is_none()
                    .then(|| walk.trip(part.name, &from))
                    .flatten();
                let next = trip
                    .unwrap_or_else(|| vec![walk.over(more, end.clone()).moved(&from).statement()]);
                if Some(told(&next, part.name)?) != is[other] {
                    continue;
                }
                let whole = walk.over(walk.extent + more, sum(&walk.end, &end));
                let whole = match from.int_literal() {
                    Some(-1) => whole.moved(&from),
                    _ => whole,
                };
                return Ok(Some((vec![at, other], whole.statement(), part.name)));
            }
        }
    }
    // A loop starts what it folds. Nought adds nothing, and what a maximum starts from is a number of its own: values
    // that no reduction folded yet are no reduction's.
    if op != Operation::Add {
        return Ok(None);
    }
    // The trips, each under the digits of the loops around it read as names: the comparison tells the number a sum of
    // names adds, and not the one beside a quotient.
    let mut digits: Vec<(Expression, Name)> = Vec::new();
    let mut trips: Vec<Option<Body>> = Vec::with_capacity(parts.len());
    for (part, met) in parts.iter().zip(&is) {
        let body = met.as_ref().map(|_| {
            let named = digits_named(
                &storing(part.body.stmts(), part.name, &[]),
                around,
                &mut digits,
            );
            formed(&named, &[])
        });
        trips.push(body.transpose()?);
    }
    let digits: HashMap<Name, Expression> = digits
        .into_iter()
        .map(|(digit, name)| (name, digit))
        .collect();
    let skeleton = |at: usize| trips[at].as_ref().map(|body| body.skeleton());
    for (first, part) in parts.iter().enumerate() {
        let run: Vec<usize> = (0..parts.len())
            .filter(|at| {
                let one = skeleton(*at).is_some() && skeleton(*at) == skeleton(first);
                one && alike(part, &parts[*at])
            })
            .collect();
        if run.len() < 2 || run[0] != first {
            continue;
        }
        let mut stood: Vec<(Vec<i64>, Body)> = (run.iter())
            .filter_map(|at| trips[*at].clone())
            .map(|body| (body.told().integers, body))
            .collect();
        stood.sort_by(|a, b| a.0.cmp(&b.0));
        // One value taken several times is no walk.
        if stood.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            continue;
        }
        let mut bodies: Vec<Body> = stood.into_iter().map(|(_, body)| body).collect();
        let by_role = |body: &Body| Apart::of(body, &role_key(kernel.roles())).values();
        if by_role(&bodies[bodies.len() - 1]) < by_role(&bodies[0]) {
            bodies.reverse();
        }
        let Some((axis, step, steps)) = one_walk(&bodies) else {
            continue;
        };
        // Sums of another number of terms each are parts of one sum, or none: no walk is made of those.
        let grows = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Loop(l) => {
                (l.range.iter()).any(|(from, to)| from.reads(axis.name) || to.reads(axis.name))
            }
            _ => false,
        };
        if step.iter_stmts().iter().any(grows) {
            continue;
        }
        let Some((store, stmts)) = step.stmts().split_last() else {
            continue;
        };
        let Statement::Write(write) = &**store else {
            continue;
        };
        if steps < run.len() {
            continue;
        }
        let total = Name::from("_total");
        let adds = Arc::new(Statement::Accum(Accum {
            name: total,
            value: Expression::var(&write.values[0]),
            op: ElementwiseOp::Known(Operation::Add),
            dtype: None,
            axes: Names::from([axis.name]),
            base: None,
        }));
        let whole = Loop::over(
            axis,
            Body::new(stmts.iter().cloned().chain([adds]).collect()),
        );
        // The digits stand for coordinates around the sum again, so no loop inside may be called as one of those.
        let read = digits.values().flat_map(|digit| digit.free_vars());
        let mut taken: HashSet<Name> = read.collect();
        taken.extend(calls::names(&Body::new(vec![whole.clone()])));
        let (whole, names) = named_apart(&whole, &mut taken);
        return Ok(Some((
            run,
            Statement::substitute(&whole, &digits),
            names[&total],
        )));
    }
    Ok(None)
}

/// `body` with each sum of one value over the trips of a loop that many times the value: a loop of 3 trips that adds `x`
/// is `3.0 * x`, as `x + x + x` is. The loop is left one trip, which the steps behind this one take away. A loop that ends at a coordinate takes no number of trips, and stays.
pub(super) fn one_value_over_a_loop(body: &Body) -> Result<Body> {
    let types = OnceCell::new();
    let mut parted = false;
    let made = body.try_map(&mut |stmt| {
        let trips = match &**stmt {
            Statement::Loop(l) if l.body.writes().is_empty() => number_of_trips(l),
            _ => None,
        };
        let Some(trips) = trips else {
            return Ok(Some(vec![stmt.clone()]));
        };
        // Beside other reductions a sum leaves the loop alone.
        let types = types.get_or_init(|| value_types(body));
        let made = each_reduction_made(stmt, &mut |part| Ok(one_value_taken(part, trips, types)))?;
        Ok::<_, crate::Error>(Some(match made {
            Some((each, several)) => {
                parted |= several;
                each
            }
            None => vec![stmt.clone()],
        }))
    })?;
    Ok(match parted {
        true => distinct_names(&made),
        false => made,
    })
}

/// How many trips `l` takes, where it states a number of them, two at least, that a value can be taken exactly.
fn number_of_trips(l: &Loop) -> Option<i64> {
    let trips = match &l.range {
        None => l.axis.extent.as_static()?,
        Some((start, end)) => end.int_literal()? - start.int_literal()?,
    };
    let plain = l.step.is_none() && !l.unroll && !l.unrolled && l.axis.window.is_none();
    (plain && trips > 1 && f64::from(trips as f32) as i64 == trips).then_some(trips)
}

/// `stmt`, a loop of `trips` trips, as a loop of one trip that takes what each of its sums adds `trips` times. `None`
/// where something in it reads the coordinate, or where it folds anything but sums at `f32` that nothing reads while
/// they run.
fn one_value_taken(
    stmt: &Arc<Statement>,
    trips: i64,
    types: &HashMap<Name, DType>,
) -> Option<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        return None;
    };
    let axis = l.axis.name;
    let stmts = l.body.iter_stmts();
    let folds = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Accum(a) if a.axes.contains(&axis) => Some(a.clone()),
        _ => None,
    };
    let totals: Vec<Accum> = stmts.iter().filter_map(folds).collect();
    let sums = totals.iter().all(|a| {
        let reads = |stmt: &&Arc<Statement>| {
            stmt.nested().is_empty()
                && (stmt.deps().contains(&a.name) || stmt.defines().contains(&a.name))
        };
        a.op.known() == Some(Operation::Add)
            && a.base.is_none()
            && !a.value.reads(a.name)
            && stmts.iter().filter(reads).count() == 1
            && types.get(&a.name) == Some(&DType::F32)
            && type_under(&a.value, types) == Some(DType::F32)
    });
    // A fold that names no loop goes on from trip to trip of this one.
    let named =
        (stmts.iter()).all(|stmt| !matches!(&**stmt, Statement::Accum(a) if a.axes.is_empty()));
    let moves = (stmts.iter()).any(|stmt| stmt.own_expressions().iter().any(|e| e.reads(axis)));
    if totals.is_empty() || !sums || !named || moves {
        return None;
    }
    let body = l.body.map(&mut |stmt| {
        let Some(total) = folds(stmt) else {
            return Some(vec![stmt.clone()]);
        };
        let times = Expression::float(trips as f64);
        let value = Expression::binary(Operation::Multiply, times, total.value.clone());
        Some(vec![Arc::new(Statement::Accum(Accum { value, ..total }))])
    });
    Some(Arc::new(Statement::Loop(Loop {
        axis: Axis::new(&axis, Dim::static_(1), None),
        range: None,
        body,
        ..l.clone()
    })))
}
