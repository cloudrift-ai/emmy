//! One operation per definition: the granularity every definition of the normal form has, a sum one region of terms
//! and a sign on the product and not on a factor of it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::fold::read_counts;
use super::{assign, folded, unranked, with_bodies, without_accum};
use crate::Name;
use crate::body::{Body, exposed_defines};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression};
use crate::normalize::canonical::{AffineTerms, affine_node, affine_sum, affine_terms};
use crate::order::ordering_constraints;
use crate::statement::*;
use crate::types::{computed_at, computes, type_under, value_types};

/// Every definition one operation over names and literals: a nested operation node of an `Assign`'s value is a
/// definition of its own ahead of its reader, and an `Accum` sums a name or a literal. An affine region (a sum with its
/// differences, negations and literal scales — the affine form) is one node, as a sum is one operation, and an affine
/// definition read exactly once, inside an affine reader, joins the reader's region. `exposed` names are read from
/// outside the body and keep their statements. The step is a canonical form: it decides nothing, and a chain of named
/// temps and one tree are one body up to the single-reader guard — a value two statements read stays a definition,
/// whatever its readers are.
pub fn one_operation_per_definition(body: &Body, exposed: &HashSet<Name>) -> Body {
    definitions(body, exposed, false)
}

/// [`one_operation_per_definition`] of a Loop IR body, where a sum is one region wherever its terms stand: an affine
/// definition joins every sum that reads it, however many do, in a scope under its own too, and what two sums then
/// share is a value again by [`common_parts`]. Which scope holds a term follows from the loops
/// around the value, so the same sum under other loops would be spelled as another value, and what is a subroutine
/// is read off the values as they are spelled. A kernel's scopes are its schedule: a sum its passes wrote in an outer
/// scope stays there.
pub(crate) fn one_region_per_sum(body: &Body) -> Body {
    definitions(body, &HashSet::new(), true)
}

fn definitions(body: &Body, exposed: &HashSet<Name>, across: bool) -> Body {
    let mut taken = calls::names(body);
    let split = scope(body, Split::All, &mut taken);
    let counts = read_counts(&split, exposed);
    let types = across.then(|| value_types(&split));
    merge_affine(&split, &counts, types.as_ref())
}

/// The states of `body` that are read while they run. Such a state has another value at each read, and what reads
/// it is spelled into no other place.
pub(super) fn running_states(body: &Body) -> HashSet<Name> {
    let mut running: HashSet<Name> = HashSet::new();
    body.walk(&mut |here| {
        if let Statement::Loop(l) = &**here.stmt() {
            let runs = |name: &&Name| {
                folded(l, **name).is_some_and(|accum| accum.axes.contains(&l.axis.name))
                    && without_accum(here.stmt(), **name).is_none()
            };
            running.extend(l.body.defined_states().iter().filter(runs));
        }
    });
    running
}

/// `body` with the sign of a factor the sign of the product, and the sign of what a sum folds the sign of the sum.
/// Rounding is symmetric, so both are exact but for the sign of a zero, which a reduction takes from its seed already.
/// A sign moves outwards until a sum of terms takes it in, whoever else reads what it is taken off. A number that
/// what a sum folds is taken by stands behind the sum as the sign does, where both are `f32`: the sum of `2.0 * x` is
/// twice the sum of `x`, up to the rounding of the product. And a sum that folds a sum of terms is a sum for each
/// term, the sums added behind the loop: the terms of a reduction are of one kind, so the reduction of `q + q * k` and
/// the two reductions of `q` and of `q * k` are one form.
pub(crate) fn signs_outwards(body: &Body) -> Body {
    let mut taken = calls::names(body);
    let running = running_states(body);
    let mut types: Option<HashMap<Name, DType>> = None;
    let mut signed: HashMap<Name, Expression> = HashMap::new();
    let mut scales: HashMap<Name, (f64, Expression)> = HashMap::new();
    let mut kinds: HashMap<Name, Vec<(f64, Expression)>> = HashMap::new();
    let states: HashSet<Name> = body.defined_states().iter().copied().collect();
    for stmt in body.iter_stmts() {
        if let Statement::Assign(a) = &*stmt
            && let Some(value) = negated(&a.value)
            && value.free_vars().iter().all(|name| !running.contains(name))
            // The negation of an unsigned integer is no negation where another type reads it, and one that is
            // converted is converted ahead of its readers.
            && let types = types.get_or_insert_with(|| value_types(body))
            && let Some(dtype) = computed_at(a, types)
            && dtype.is_none_or(|dtype| !dtype.is_whole())
        {
            signed.insert(a.name, value);
        }
        if let Statement::Assign(a) = &*stmt
            && let Some((by, value)) = taken_by_a_number(&a.value)
            && value.free_vars().iter().all(|name| !running.contains(name))
            && let types = types.get_or_insert_with(|| value_types(body))
            && computed_at(a, types) == Some(Some(DType::F32))
            && type_under(&value, types) == Some(DType::F32)
        {
            scales.insert(a.name, (by, value));
        }
        if let Statement::Assign(a) = &*stmt
            && let Some(terms) = terms_added(&a.value)
            // A term that is the total of another reduction stays in its sum: the loops of a total are one nest.
            && (a.value.free_vars().iter()).all(|name| !states.contains(name))
            && let types = types.get_or_insert_with(|| value_types(body))
            && computed_at(a, types) == Some(Some(DType::F32))
            && (terms.iter()).all(|(_, term)| type_under(term, types) == Some(DType::F32))
        {
            kinds.insert(a.name, terms);
        }
    }
    if signed.is_empty() && scales.is_empty() && kinds.is_empty() {
        return body.clone();
    }
    let read = Outwards {
        signed,
        scales,
        kinds,
        running,
    };
    signs_in(body, &read, &[], &mut taken)
}

/// What [`signs_outwards`] read of a body: what each negated value is the negation of, what each value a number
/// takes is taken by, the terms of each sum of several, and the states read while they run.
struct Outwards {
    signed: HashMap<Name, Expression>,
    scales: HashMap<Name, (f64, Expression)>,
    kinds: HashMap<Name, Vec<(f64, Expression)>>,
    running: HashSet<Name>,
}

/// The terms `value` adds up, where it is a sum of two or more and adds no number.
fn terms_added(value: &Expression) -> Option<Vec<(f64, Expression)>> {
    let (op, args) = value.operation()?;
    if !affine_node(op, args, ExprClass::Value) {
        return None;
    }
    let form = affine_terms(value, ExprClass::Value);
    let sums = form.terms.len() > 1
        && form.offset == 0.0
        && (form.terms.iter()).all(|(by, _)| by.is_finite() && *by != 0.0);
    sums.then_some(form.terms)
}

/// The number `value` takes one value by, and that value, where it is no sign: `2.0 * x`.
fn taken_by_a_number(value: &Expression) -> Option<(f64, Expression)> {
    let (op, args) = value.operation()?;
    if !affine_node(op, args, ExprClass::Value) {
        return None;
    }
    let form = affine_terms(value, ExprClass::Value);
    let [(by, term)] = &form.terms[..] else {
        return None;
    };
    let scales = form.offset == 0.0 && by.is_finite() && *by != 0.0 && by.abs() != 1.0;
    scales.then(|| (*by, term.clone()))
}

/// What `value` is the negation of, where it is one: a sum whose every term is taken away.
fn negated(value: &Expression) -> Option<Expression> {
    let (op, args) = value.operation()?;
    if !affine_node(op, args, ExprClass::Value) {
        return None;
    }
    let mut form = affine_terms(value, ExprClass::Value);
    let away = form.terms.iter().all(|(by, _)| *by < 0.0) && form.offset <= 0.0;
    if form.terms.is_empty() || !away {
        return None;
    }
    form.terms.iter_mut().for_each(|(by, _)| *by = -*by);
    form.offset = if form.offset == 0.0 {
        0.0
    } else {
        -form.offset
    };
    Some(affine_sum(form, &|_| unranked()))
}

/// [`signs_outwards`] of one scope under loops over `around`: `signed` is what each negated value is the negation of,
/// and `running` the states read while they run.
fn signs_in(body: &Body, read: &Outwards, around: &[Name], taken: &mut HashSet<Name>) -> Body {
    let (signed, scales, running) = (&read.signed, &read.scales, &read.running);
    let minus = |value: Expression| Expression::apply(Operation::Negative, vec![value]);
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        if let Statement::Assign(a) = &**stmt
            && let Some((op @ (Operation::Multiply | Operation::Divide), args)) =
                a.value.operation()
            && let held = args.iter().map(|arg| signed.get(arg.as_var()?))
            && let held = held.collect::<Vec<_>>()
            && held.iter().any(Option::is_some)
        {
            let plain = args.iter().zip(&held);
            let plain = plain.map(|(arg, held)| held.unwrap_or(arg).clone());
            let value = Expression::apply(op, plain.collect());
            let odd = held.iter().flatten().count() % 2 == 1;
            let product = if odd { fresh(&a.name, taken) } else { a.name };
            out.push(assign(&product, value, a.dtype));
            if odd {
                out.push(assign(&a.name, minus(Expression::var(&product)), a.dtype));
            }
            continue;
        }
        let given = stmt;
        let mut stmt = given.clone();
        let mut behind: Vec<Arc<Statement>> = Vec::new();
        let mut within = around.to_vec();
        if let Statement::Loop(l) = &**given {
            within.push(l.axis.name);
            // The reductions this loop is the outermost of.
            for name in l.body.defined_states() {
                let Some(accum) = folded(l, *name) else {
                    continue;
                };
                if accum.op.known() != Some(Operation::Add)
                    || accum.base.is_some()
                    || !l.seed
                    || running.contains(name)
                    || accum.axes.iter().any(|axis| around.contains(axis))
                {
                    continue;
                }
                let folds = accum.value.as_var();
                let float = accum.dtype.is_none_or(|dtype| dtype == DType::F32);
                // One update alone is taken apart: a second one folds another value into the same total.
                let updates = stmt.nested()[0].iter_stmts();
                let updates = updates.iter().filter(
                    |held| matches!(&***held, Statement::Accum(held) if held.name == *name),
                );
                let once = updates.count() == 1;
                let terms: Vec<(f64, Expression)> = match (
                    folds.and_then(|name| signed.get(name)),
                    folds.and_then(|name| scales.get(name)),
                    folds.and_then(|name| read.kinds.get(name)),
                ) {
                    (Some(value), _, _) => vec![(-1.0, value.clone())],
                    (None, Some((by, value)), _) if float => vec![(*by, value.clone())],
                    (None, None, Some(terms)) if float && once => terms.clone(),
                    _ => continue,
                };
                let sums: Vec<Name> = terms.iter().map(|_| fresh(name, taken)).collect();
                let renamed = stmt.nested()[0].map(&mut |inner| match &**inner {
                    Statement::Accum(held) if held.name == *name => {
                        let apart = sums.iter().zip(&terms).map(|(sum, (_, value))| {
                            Arc::new(Statement::Accum(Accum {
                                name: *sum,
                                value: value.clone(),
                                ..held.clone()
                            }))
                        });
                        Some(apart.collect())
                    }
                    _ => Some(vec![inner.clone()]),
                });
                stmt = with_bodies(&stmt, vec![renamed]);
                let total = match (&terms[..], &sums[..]) {
                    ([(by, _)], [sum]) if *by == -1.0 => minus(Expression::var(sum)),
                    _ => {
                        let taken = terms.iter().zip(&sums);
                        let terms = taken.map(|((by, _), sum)| (*by, Expression::var(sum)));
                        let form = AffineTerms {
                            terms: terms.collect(),
                            offset: 0.0,
                            float: true,
                        };
                        affine_sum(form, &|_| unranked())
                    }
                };
                behind.push(assign(name, total, accum.dtype));
            }
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies = nested
                .iter()
                .map(|child| signs_in(child, read, &within, taken));
            let bodies = bodies.collect();
            stmt = with_bodies(&stmt, bodies);
        }
        out.push(stmt);
        out.extend(behind);
    }
    body.rebuilt(out)
}

/// Every affine definition written through into each later `Assign` that reads it at a place every node above which
/// is affine, however many read it. The reader stands in the definition's scope, or with `across` in a scope under
/// it. The definition stays for the readers that are no sum, and goes where none is left. Two things keep a
/// definition a value for a reader, each read off the computation. Where a name the definition reads is redefined
/// ahead of the reader, the statement that holds the reader moves up to the definition with every statement between
/// that it depends on, and none of those may redefine it (a read of an accumulator between two updates observes the
/// first): what the reader reads says which value it sees, not where the text wrote it. And both compute in one
/// type: a definition that is converted ahead of its reader keeps the rounding it has, and an integer one its wrap;
/// what they read may have another type where [`sums_at`] says so.
/// `across` gives the types. A kernel states its own and computes every value once: there a definition joins the one
/// sum that reads it, where it says no type.
fn merge_affine(
    body: &Body,
    counts: &HashMap<Name, usize>,
    across: Option<&HashMap<Name, DType>>,
) -> Body {
    let mut stmts: Vec<Arc<Statement>> = body
        .stmts()
        .iter()
        .map(|stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                stmt.clone()
            } else {
                with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|child| merge_affine(child, counts, across))
                        .collect(),
                )
            }
        })
        .collect();
    let mut index = 0;
    while index < stmts.len() {
        index += 1;
        let Statement::Assign(definition) = &*stmts[index - 1].clone() else {
            continue;
        };
        let name = definition.name;
        let once = counts.get(&name).copied() == Some(1);
        if !affine_node_of(&definition.value) || !(once || across.is_some()) {
            continue;
        }
        let read = |stmts: &[Arc<Statement>]| {
            let reads = |stmt: &Arc<Statement>| crate::body::free_names(stmt).contains(&name);
            stmts.iter().any(reads)
        };
        let redefines = |stmt: &Arc<Statement>| {
            let defines = exposed_defines(stmt);
            defines.iter().any(|name| definition.value.reads(*name))
        };
        let was_read = read(&stmts[index..]);
        let mut behind = false;
        for at in index..stmts.len() {
            let through = written_through(&stmts[at], definition, across);
            behind |= redefines(&stmts[at]);
            if through == stmts[at] {
                continue;
            }
            let mut moved = vec![at];
            if behind {
                let incoming = ordering_constraints(&body.rebuilt(stmts.clone()), true);
                for j in (index..at).rev() {
                    if moved.iter().any(|m| incoming[*m].contains(&j)) {
                        moved.push(j);
                    }
                }
            }
            if moved.iter().any(|j| redefines(&stmts[*j])) {
                continue;
            }
            stmts[at] = through;
            if behind {
                let (up, down): (Vec<usize>, Vec<usize>) =
                    (index..=at).partition(|j| moved.contains(j));
                let span: Vec<_> = up.iter().chain(&down).map(|j| stmts[*j].clone()).collect();
                stmts.splice(index..=at, span);
            }
        }
        // A definition no statement read is not this step's to drop.
        if was_read && !read(&stmts[index..]) {
            index -= 1;
            stmts.remove(index);
        }
    }
    body.rebuilt(stmts)
}

/// `stmt` with `definition` written into the sum it is where that reads it, and with `across` into the sums under it.
fn written_through(
    stmt: &Arc<Statement>,
    definition: &Assign,
    across: Option<&HashMap<Name, DType>>,
) -> Arc<Statement> {
    let name = definition.name;
    if let Statement::Assign(target) = &**stmt {
        let joined = Some(target)
            .filter(|target| affine_path(&target.value, name))
            .and_then(|target| joined(definition, target, across));
        return joined.map_or(stmt.clone(), |joined| Arc::new(Statement::Assign(joined)));
    }
    let nested = stmt.nested();
    if across.is_none() || !nested.iter().any(|body| body.free().contains(&name)) {
        return stmt.clone();
    }
    let under = |inner: &Arc<Statement>| written_through(inner, definition, across);
    let bodies = nested
        .iter()
        .map(|body| body.rebuilt(body.stmts().iter().map(under).collect()));
    with_bodies(stmt, bodies.collect())
}

/// `target`, a sum that reads `definition` at a place every node above which is affine, with the definition written
/// through: `None` where the two do not compute in one type (see [`merge_affine`]).
fn joined(
    definition: &Assign,
    target: &Assign,
    across: Option<&HashMap<Name, DType>>,
) -> Option<Assign> {
    let held = HashMap::from([(definition.name, definition.value.clone())]);
    let joined = target.value.substitute(&held);
    let one_type = match across {
        Some(types) => computed_at(definition, types).is_some_and(|own| match own {
            Some(own) => {
                let target = Assign {
                    value: joined.clone(),
                    ..target.clone()
                };
                computes(&target, types) == Some(own) && sums_at(&joined, types)
            }
            None => sums_at(&joined, types),
        }),
        None => definition.dtype.is_none(),
    };
    one_type.then(|| {
        // Like terms are one term here, so a chain of sums each read twice does not double at a link.
        let form = affine_terms(&joined, ExprClass::Value);
        Assign {
            value: affine_sum(form, &|_| unranked()),
            ..target.clone()
        }
    })
}

/// `body` with the common part of two sums a value of its own: the one step that shares what [`merge_affine`] wrote
/// through. A part is the terms, the constant among them, that two sums hold at the same multiples, where they compute
/// something: an addition, or a product by a literal. A value is no negated sum, as [`signs_outwards`] leaves none: a
/// part every term of which is added is also the part of a sum that takes every one of them away, and that sum takes
/// its value away. The sums are those of one scope that read no running state, each against the others and against
/// the sums of the scopes around it. The largest parts are taken first. A sum that holds two of them that share a term
/// reads neither: which of the two it would read is no fact of the computation. A part that is the whole of a sum is
/// read as that sum; any other is a new value ahead of its first reader, where two sums at least read it. A sum reads
/// a part only where writing the part through again gives the sum back ([`joined`]), so the types decide here as they
/// do there, and the form is final. The step is the Loop IR normal form's: a kernel body states its types, and a new
/// value there would have none.
pub(crate) fn common_parts(body: &Body) -> Body {
    let mut taken = calls::names(body);
    let (types, running) = (value_types(body), running_states(body));
    parts_in(body, &[], &types, &running, &mut taken)
}

type Term = (f64, Expression);

/// The terms of `value`, its constant one of them, and whether a float literal fed it.
fn terms_of(value: &Expression) -> (Vec<Term>, bool) {
    let mut form = affine_terms(value, ExprClass::Value);
    if form.offset != 0.0 {
        form.terms.push((form.offset, Expression::float(1.0)));
    }
    (form.terms, form.float)
}

/// The sum of `terms` as [`terms_of`] gives them.
fn sum_of(mut terms: Vec<Term>, float: bool) -> Expression {
    let constant = terms
        .iter()
        .position(|(_, term)| term.as_literal().is_some());
    let offset = constant.map_or(0.0, |at| terms.remove(at).0);
    let form = AffineTerms {
        terms,
        offset,
        float,
    };
    affine_sum(form, &|_| unranked())
}

/// The sign at which `terms` holds every term of `part`: the opposite one only for a part that adds every term.
fn holds(terms: &[Term], part: &[Term]) -> Option<f64> {
    let signs = [1.0, -1.0];
    let signs = &signs[..1 + usize::from(part.iter().all(|(times, _)| *times > 0.0))];
    let held = |sign: f64| {
        let held = |(times, term): &Term| terms.contains(&(sign * times, term.clone()));
        part.iter().all(held)
    };
    signs.iter().copied().find(|sign| held(*sign))
}

fn parts_in(
    body: &Body,
    outer: &[Assign],
    types: &HashMap<Name, DType>,
    running: &HashSet<Name>,
    taken: &mut HashSet<Name>,
) -> Body {
    let same =
        |one: &[Term], other: &[Term]| one.len() == other.len() && holds(one, other) == Some(1.0);
    let meet = |one: &[Term], other: &[Term]| {
        let met = |(_, term): &Term| other.iter().any(|(_, held)| held == term);
        one.iter().any(met)
    };
    let sums = |stmts: &[Arc<Statement>]| -> Vec<(usize, Assign)> {
        let runs = |name: &Name| running.contains(name);
        let sum = |(at, stmt): (usize, &Arc<Statement>)| match &**stmt {
            Statement::Assign(a)
                if affine_node_of(&a.value) && !a.value.free_vars().iter().any(runs) =>
            {
                Some((at, a.clone()))
            }
            _ => None,
        };
        stmts.iter().enumerate().filter_map(sum).collect()
    };
    let mut stmts: Vec<Arc<Statement>> = body.stmts().to_vec();
    'parts: loop {
        let here = sums(&stmts);
        let values = || outer.iter().chain(here.iter().map(|(_, sum)| sum));
        let mut parts: Vec<Vec<Term>> = Vec::new();
        for (_, one) in &here {
            let (mine, _) = terms_of(&one.value);
            for other in values().filter(|other| other.name != one.name) {
                let (their, _) = terms_of(&other.value);
                // What both hold, and what one adds and the other takes away.
                for (sign, added) in [(1.0, None), (-1.0, Some(true)), (-1.0, Some(false))] {
                    let shared = |(times, term): &&Term| {
                        added.is_none_or(|added| added == (*times > 0.0))
                            && their.contains(&(sign * times, term.clone()))
                    };
                    let mut part: Vec<Term> = mine.iter().filter(shared).cloned().collect();
                    let scales =
                        |(times, term): &Term| times.abs() != 1.0 && term.as_literal().is_none();
                    if part.len() < 2 && !part.iter().any(scales) {
                        continue;
                    }
                    if part.iter().all(|(times, _)| *times < 0.0) {
                        part.iter_mut().for_each(|(times, _)| *times = -*times);
                    }
                    if !parts.iter().any(|known| same(known, &part)) {
                        parts.push(part);
                    }
                }
            }
        }
        parts.sort_by_key(|part| std::cmp::Reverse(part.len()));
        for part in &parts {
            let rival = |other: &&Vec<Term>| {
                other.len() == part.len() && !same(other, part) && meet(other, part)
            };
            let whole = values().find(|value| same(&terms_of(&value.value).0, part));
            let mut value = whole.cloned();
            let mut next = stmts.clone();
            let mut first = None;
            let mut readers = usize::from(whole.is_some());
            for (at, holder) in &here {
                let (mine, float) = terms_of(&holder.value);
                let rivals = || parts.iter().filter(rival);
                let Some(sign) = holds(&mine, part)
                    .filter(|_| whole.is_none_or(|whole| whole.name != holder.name))
                    .filter(|_| !rivals().any(|other| holds(&mine, other).is_some()))
                else {
                    continue;
                };
                let value = value.get_or_insert_with(|| Assign {
                    name: fresh(&holder.name, taken),
                    value: sum_of(part.clone(), float),
                    dtype: None,
                });
                let mut rest = mine.clone();
                rest.retain(|term| !meet(std::slice::from_ref(term), part));
                rest.push((sign, Expression::var(&value.name)));
                let read = Assign {
                    value: sum_of(rest, float),
                    ..holder.clone()
                };
                let back = joined(value, &read, Some(types)).map(|back| terms_of(&back.value));
                if back.is_some_and(|(back, mark)| mark == float && same(&back, &mine)) {
                    next[*at] = Arc::new(Statement::Assign(read));
                    first.get_or_insert(*at);
                    readers += 1;
                }
            }
            if let (Some(value), Some(first), true) = (value, first, readers > 1) {
                // A new value stands ahead of its first reader: its terms are terms of that reader.
                if whole.is_none() {
                    next.insert(first, Arc::new(Statement::Assign(value)));
                }
                stmts = next;
                continue 'parts;
            }
        }
        break;
    }
    let around: Vec<Assign> = outer
        .iter()
        .cloned()
        .chain(sums(&stmts).into_iter().map(|(_, sum)| sum))
        .collect();
    let mut under = |stmt: &Arc<Statement>| {
        let nested = stmt.nested();
        let bodies = nested
            .iter()
            .map(|child| parts_in(child, &around, types, running, taken));
        match nested.is_empty() {
            true => stmt.clone(),
            false => with_bodies(stmt, bodies.collect()),
        }
    };
    body.rebuilt(stmts.iter().map(&mut under).collect())
}

/// Whether the sum `value` computes what it does in whatever order its terms are added. Two whole-number terms of
/// another type than the sum would meet at their own type, and one is negated and scaled by an integer as one: a byte
/// wraps. So one may be added as it is, or subtracted behind a term that is added, and any may be scaled by a float.
fn sums_at(value: &Expression, types: &HashMap<Name, DType>) -> bool {
    let form = affine_terms(value, ExprClass::Value);
    let sum = type_under(value, types);
    let other: Vec<f64> = form
        .terms
        .iter()
        .filter(|(_, term)| {
            type_under(term, types).is_some_and(|held| held.is_whole() && Some(held) != sum)
        })
        .map(|(times, _)| *times)
        .filter(|times| times.abs() == 1.0 || !form.float && times.fract() == 0.0)
        .collect();
    let adds = form.terms.iter().any(|(times, _)| *times > 0.0);
    matches!(other[..], [] | [1.0]) || other == [-1.0] && adds
}

/// Whether every node of `value` above an occurrence of `name` is an affine node, the root included: the occurrence
/// sits inside the value's affine region.
fn affine_path(value: &Expression, name: Name) -> bool {
    if matches!(&**value, Expr::Var(n) if *n == name) {
        return true;
    }
    if !value.reads(name) {
        return false;
    }
    affine_node_of(value)
        && value
            .children()
            .iter()
            .filter(|child| child.reads(name))
            .all(|child| affine_path(child, name))
}

/// Every sum of a Loop IR body computed at one type: a sum of whole numbers inside a sum of another type is a value of
/// its own, ahead of its reader. Read before any step takes a sum apart, a value as it is written is what it computes,
/// and the steps that take a sum apart then put back only terms of one type.
pub(crate) fn sums_at_one_type(body: &Body) -> Body {
    let types = value_types(body);
    let split = scope(body, Split::Narrow(&types), &mut calls::names(body));
    match split == *body {
        true => body.clone(),
        false => split,
    }
}

/// `body` with what `how` splits off each value defined ahead of it.
fn scope(body: &Body, how: Split, taken: &mut HashSet<Name>) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    for stmt in body.stmts() {
        let nested = stmt.nested();
        let stmt = if nested.is_empty() {
            stmt.clone()
        } else {
            with_bodies(
                stmt,
                nested
                    .iter()
                    .map(|child| scope(child, how, taken))
                    .collect(),
            )
        };
        match &*stmt {
            Statement::Assign(a) => {
                let said = match how {
                    Split::Narrow(types) => computes(a, types),
                    Split::All => None,
                };
                let region = how.region(&a.value, said);
                let value = split(&a.value, &a.name, how, region, &mut out, taken);
                out.push(if value == a.value {
                    stmt.clone()
                } else {
                    assign(&a.name, value, a.dtype)
                });
            }
            Statement::Accum(acc) => {
                // An accumulation sums a name or a literal: its value's operation is a definition ahead of it.
                let value = part(&acc.value, &acc.name, how, None, &mut out, taken);
                out.push(if value == acc.value {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Accum(Accum {
                        value,
                        ..acc.clone()
                    }))
                });
            }
            _ => out.push(stmt.clone()),
        }
    }
    body.rebuilt(out)
}

/// What [`scope`] defines ahead of a value: every node below its root but those of the root's affine region (`All`),
/// or only each sum of whole numbers inside a sum of another type, by the body's types (`Narrow`).
#[derive(Clone, Copy)]
enum Split<'a> {
    All,
    Narrow(&'a HashMap<Name, DType>),
}

impl Split<'_> {
    /// The type of the affine region `value` opens, where it opens one: `said`, what its statement computes at, where
    /// `value` is a statement's ([`computes`]), else the type its operands give it. `Some(None)` where no type is told.
    fn region(self, value: &Expression, said: Option<DType>) -> Option<Option<DType>> {
        affine_node_of(value).then(|| match self {
            Split::All => None,
            Split::Narrow(types) => said.or_else(|| type_under(value, types)),
        })
    }

    /// Whether the affine `node` joins the region of a sum computed at `sum`: a sum computes at one type, so a sum of
    /// whole numbers of another type is a definition of its own, as it would be read from one (a byte wraps). A sum
    /// of a type the body does not say takes every node in.
    fn joins(self, node: &Expression, sum: Option<DType>) -> bool {
        match (self, sum) {
            (Split::Narrow(types), Some(sum)) => {
                type_under(node, types).is_none_or(|own| !own.is_whole() || own == sum)
            }
            _ => true,
        }
    }
}

/// `value` with every node below its root defined ahead of it, except the nodes of the root's own affine region when
/// the root opens one (`region`, its type).
fn split(
    value: &Expression,
    base: &Name,
    how: Split,
    region: Option<Option<DType>>,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    value.map_children(&mut |child| part(child, base, how, region, out, taken))
}

/// `node` with the nodes below it defined, itself defined too unless it is a name, a literal or a node of the
/// enclosing affine region; where the split is `Narrow`, only a sum that leaves the region it stands in is.
fn part(
    node: &Expression,
    base: &Name,
    how: Split,
    region: Option<Option<DType>>,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    let joins = region.is_some_and(|sum| affine_node_of(node) && how.joins(node, sum));
    let own = match joins {
        true => region,
        false => how.region(node, None),
    };
    let rebuilt = split(node, base, how, own, out, taken);
    let leaves = region.is_some() && affine_node_of(node) && !joins;
    let defined = matches!(how, Split::All) || leaves;
    if matches!(&*rebuilt, Expr::Var(_) | Expr::Literal(_)) || joins || !defined {
        return rebuilt;
    }
    let name = fresh(base, taken);
    out.push(assign(&name, rebuilt, None));
    Expression::var(&name)
}

fn affine_node_of(value: &Expression) -> bool {
    value
        .operation()
        .is_some_and(|(op, args)| affine_node(op, args, ExprClass::Value))
}

/// A name no statement holds yet, spelled after `base`: it joins `taken`.
pub(crate) fn fresh(base: &Name, taken: &mut HashSet<Name>) -> Name {
    let mut index = 0;
    loop {
        let name = Name::new(&format!("{base}__e{index}"));
        if taken.insert(name) {
            return name;
        }
        index += 1;
    }
}
