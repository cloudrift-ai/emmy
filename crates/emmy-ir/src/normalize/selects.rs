//! The select step: a select says each thing it tests once, in one statement.
//!
//! - A select that picks another select is one select, whoever else reads the inner one: the inner branches each
//!   under the outer branch's test.
//! - A branch that reads, where it holds, the very cell the branch after it reads is that branch: where the test
//!   says the row is `s + 2`, a read of row `s + 2` is a read of row `i`.
//! - Two branches side by side that bind one value, the second under no test, are one. So are two with a third between
//!   them that the first keeps a part from: the third holds the rest of its own test alone, whichever side of that part
//!   the source tested.
//! - A branch no point reaches is gone, and the last branch left is under no test where no point is left past it.
//! - Branches that are one body at a stride of the coordinate their tests bound are one branch: that body at the
//!   coordinate ([`merge_select_branches`]). An edge branch is among them where it is that body at its place, with a
//!   state read before its first step written as its seed.
//!
//! What a choice is made of has one spelling too: a mask by coordinates is a select ([`masks_as_selects`]), a choice of
//! two plain values by their own values a `where` ([`plain_selects_as_wheres`]), and an operation on a choice of
//! literals the choice of what it gives ([`operations_into_choices`]).
//!
//! A scatter of a row into a matrix is lowered as a test on the row inside a test on the columns, each with its own
//! copy of what stays. After this step it is one select: the new cells under both tests, else the cell as it was.
//! A Python loop over chunks leaves the tracer unrolled: one copy of the chunk's work per chunk, each a branch of a
//! select that tests the chunk. After this step the work is written once, however many chunks there are.
//! What a test says is read off its integer polyhedron, however the test is spelled; the canonical spelling of the
//! joined test is the canonical order's (`canonical::condition_canonical`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::canonical::{affine_node, compared_integers, stand_ins, stood_for, with_stand_ins};
use super::copies::{
    Apart, PLACE, Site, is_copy, merged_at_each, one_kernel, read_at, replaced, slice,
    stands_alone, taken_off,
};
use super::definitions::fresh;
use super::demand::{Facts, read_under, truth};
use super::fold::{Infinities, settled};
use super::{assign, coordinates, expanded, inner_ctx, read_counts, with_bodies};
use crate::body::{Body, free_names};
use crate::dtype::{DType, promote};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::numbering::{By, Proved, prove};
use crate::statement::*;
use crate::types::value_types;
use crate::{Name, Result};

// --- a choice of two plain values -----------------------------------------------------------------------------

/// `body` with every select of two branches, the second taken when the first is not, written as `where` where what
/// only one branch reads holds no load, no recurrence read and no call: one spelling for a choice between two plain
/// values, which computes both and keeps one. A value only one branch reads is computed only where that branch's
/// test holds, so a select that guards a load that way stays a select: a load outside its test may fall outside
/// its buffer. A value both branches read, or something else reads too, is computed everywhere already. A test that
/// reads a coordinate stays a select's: a value reads values, not coordinates.
pub fn plain_selects_as_wheres(body: &Body) -> Body {
    plain_selects_in(body, &HashSet::new(), &value_types(body))
}

/// [`plain_selects_as_wheres`] in a scope whose enclosing scopes define the values `outer`.
fn plain_selects_in(body: &Body, outer: &HashSet<Name>, types: &HashMap<Name, DType>) -> Body {
    let stmts = body.stmts();
    let defined: HashMap<Name, usize> = stmts
        .iter()
        .enumerate()
        .flat_map(|(at, stmt)| stmt.defines().into_iter().map(move |name| (name, at)))
        .collect();
    // Who reads each name of this scope: a statement by its place, a select's branch by its place and branch.
    let mut readers: HashMap<Name, HashSet<(usize, Option<usize>)>> = HashMap::new();
    for (at, stmt) in stmts.iter().enumerate() {
        match &**stmt {
            Statement::Select(select) => {
                for (branch, held) in select.branches.iter().enumerate() {
                    readers
                        .entry(held.value)
                        .or_default()
                        .insert((at, Some(branch)));
                    for name in held.select.free_vars() {
                        readers.entry(name).or_default().insert((at, None));
                    }
                }
            }
            _ => {
                for name in free_names(stmt) {
                    readers.entry(name).or_default().insert((at, None));
                }
            }
        }
    }
    // What branch `branch` of the select at `at` alone reads, by place: each value all of whose readers are in it.
    let alone = |at: usize, branch: usize, value: Name| -> Vec<usize> {
        let mut held: HashSet<(usize, Option<usize>)> = HashSet::from([(at, Some(branch))]);
        let mut places: Vec<usize> = Vec::new();
        let mut frontier = vec![value];
        while let Some(name) = frontier.pop() {
            let Some(place) = defined.get(&name).copied() else {
                continue;
            };
            if places.contains(&place) || !readers.get(&name).is_some_and(|by| by.is_subset(&held))
            {
                continue;
            }
            places.push(place);
            held.insert((place, None));
            frontier.extend(free_names(&stmts[place]));
        }
        places
    };
    let plain = |place: usize| matches!(&*stmts[place], Statement::Assign(_) | Statement::Let(_));
    let values: HashSet<Name> = outer
        .iter()
        .copied()
        .chain(defined.keys().copied())
        .collect();
    let out: Vec<Arc<Statement>> = stmts
        .iter()
        .enumerate()
        .map(|(at, stmt)| {
            let nested = stmt.nested();
            if !nested.is_empty() {
                return with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|inner| plain_selects_in(inner, &values, types))
                        .collect(),
                );
            }
            match &**stmt {
                Statement::Select(select)
                    if select.branches.len() == 2
                        && select.branches[1].select.is_truthy()
                        && select.branches[0]
                            .select
                            .free_vars()
                            .iter()
                            .all(|name| values.contains(name))
                        && (0..2).all(|branch| {
                            alone(at, branch, select.branches[branch].value)
                                .into_iter()
                                .all(plain)
                        }) =>
                {
                    let [chosen, otherwise] = [&select.branches[0], &select.branches[1]];
                    Arc::new(Statement::Assign(Assign {
                        name: select.name,
                        value: Expression::apply(
                            Operation::Where,
                            vec![
                                chosen.select.clone(),
                                Expression::var(chosen.value.as_ref()),
                                Expression::var(otherwise.value.as_ref()),
                            ],
                        ),
                        dtype: types.get(&select.name).copied(),
                    }))
                }
                _ => stmt.clone(),
            }
        })
        .collect();
    if out
        .iter()
        .zip(stmts)
        .all(|(new, old)| Arc::ptr_eq(new, old))
    {
        body.clone()
    } else {
        Body::new(out)
    }
}

// --- what a choice is made of ---------------------------------------------------------------------------------

/// `body` with each `where` by a test of coordinates a select by that test: a value reads values and not coordinates,
/// so a mask is one spelling whether a comparison of two ranges makes it or a select. It stays a `where` where a
/// select of what it picks from would have another type.
pub(crate) fn masks_as_selects(body: &Body) -> Body {
    let mut tests: HashMap<Name, Expression> = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Statement::Let(held) = &*stmt
            && let Some((op, _)) = held.value.operation()
            && (op.is_comparison() || op == Operation::LogicalAnd)
        {
            tests.insert(held.name, held.value.clone());
        }
    }
    if tests.is_empty() {
        return body.clone();
    }
    let types = value_types(body);
    let mut taken = calls::names(body);
    spliced(body, &mut |stmt| {
        let Statement::Assign(mask) = &**stmt else {
            return None;
        };
        let Some((Operation::Where, [test, arms @ ..])) = mask.value.operation() else {
            return None;
        };
        let test = tests.get(test.as_var()?)?;
        let dtype = *types.get(&mask.name)?;
        let given = arms.iter().map(|arm| match arm.as_var() {
            Some(name) => types.get(name).copied(),
            None => arm.as_literal().map(|_| dtype),
        });
        let given: Option<Vec<DType>> = given.collect();
        if promote(Some(Operation::Where), &given?) != dtype {
            return None;
        }
        let tests = [test.clone(), truth(true)];
        let arms = tests.into_iter().zip(arms.iter().cloned());
        Some(choice(mask.name, arms, dtype, &types, &mut taken))
    })
}

/// `body` with an operation on a choice the choice of what the operation gives, where every branch but at most one
/// gives a literal or a value that is there already: `exp(i < j ? -inf : x)` is `i < j ? 0 : exp(x)`, and a `where` by a
/// choice of true and false is the choice by its test. A sum and a scale stay outside, and a sum takes them in, but for
/// a choice of an infinity: the sum is that infinity there, and no term of it can be taken out. A
/// literal its type rounds is a value like any other: the operation reads what it was rounded to. What the operation
/// gives of a literal has the type the operation computes at, so one the body says none of stays outside.
pub(crate) fn operations_into_choices(body: &Body) -> Result<Body> {
    let mut literals: HashMap<Name, Expression> = HashMap::new();
    let mut selects: HashMap<Name, Select> = HashMap::new();
    for stmt in body.iter_stmts() {
        match &*stmt {
            Statement::Let(held) => {
                if let Some(literal) = held.value.as_literal()
                    && held
                        .dtype
                        .is_none_or(|dtype| dtype.holds(literal.value.as_f64()))
                {
                    literals.insert(held.name, held.value.clone());
                }
            }
            Statement::Select(select)
                if select.branches.last().is_some_and(|b| b.select.is_truthy()) =>
            {
                selects.insert(select.name, select.clone());
            }
            _ => {}
        }
    }
    if selects.is_empty() {
        return Ok(body.clone());
    }
    let types = value_types(body);
    let infinities = Infinities::of(body);
    let mut taken = calls::names(body);
    let mut failed = None;
    let out = spliced(body, &mut |stmt| {
        let Statement::Assign(on) = &**stmt else {
            return None;
        };
        let (select, arms) = match given_by(on, &selects, &literals, &infinities, &types) {
            Ok(found) => found?,
            Err(err) => {
                failed.get_or_insert(err);
                return None;
            }
        };
        let dtype = types.get(&on.name).copied()?;
        let tests = select.branches.iter().map(|branch| branch.select.clone());
        // What the operation gives of a literal is a literal of its type, or it is computed as any other value is.
        let holds = |arm: &Expression| match arm.as_literal() {
            Some(literal) => !dtype.is_whole() || dtype.holds(literal.value.as_f64()),
            None => true,
        };
        (arms.iter().all(holds))
            .then(|| choice(on.name, tests.zip(arms), dtype, &types, &mut taken))
    });
    match failed {
        Some(err) => Err(err),
        None => Ok(out),
    }
}

/// The choice the operation `on` reads and what the operation gives of each branch, where it computes at most one.
fn given_by<'a>(
    on: &Assign,
    selects: &'a HashMap<Name, Select>,
    literals: &HashMap<Name, Expression>,
    infinities: &Infinities,
    types: &HashMap<Name, DType>,
) -> Result<Option<(&'a Select, Vec<Expression>)>> {
    let Some((op, args)) = on.value.operation() else {
        return Ok(None);
    };
    let sum = affine_node(op, args, ExprClass::Value);
    for name in &on.value.free_vars() {
        let Some(select) = selects.get(name) else {
            continue;
        };
        let infinite = |branch: &SelectBranch| {
            let literal = literals
                .get(&branch.value)
                .and_then(|value| value.as_literal());
            literal.is_some_and(|lit| lit.value.as_f64().is_infinite())
        };
        if sum && !select.branches.iter().any(infinite) {
            continue;
        }
        // A quotient of integers is a whole number, which folding two literals is not.
        if op == Operation::Divide && types.get(name).is_some_and(|dtype| dtype.is_whole()) {
            continue;
        }
        let mut arms = Vec::with_capacity(select.branches.len());
        let mut computed = 0;
        for branch in select.branches.iter() {
            let literal = literals.get(&branch.value);
            let held = literal.cloned();
            let held = held.unwrap_or_else(|| Expression::var(&branch.value));
            let arm = on.value.substitute(&HashMap::from([(*name, held)]));
            let arm = match arm.operation() {
                Some((Operation::Where, [test, yes, no])) if test.as_literal().is_some() => {
                    if test.is_truthy() { yes } else { no }.clone()
                }
                _ => match settled(&arm, infinities, types) {
                    Some(value) => value,
                    None => arm.simplify_as(&SimplifyCtx::empty(), ExprClass::Value)?,
                },
            };
            if arm.as_var().is_none() && arm.as_literal().is_none() {
                // An operation on a literal and a value is one more than the choice took, but for a sum, which takes
                // every term anyway.
                computed += if literal.is_some() && !sum { 2 } else { 1 };
            }
            arms.push(arm);
        }
        if computed <= 1 {
            return Ok(Some((select, arms)));
        }
    }
    Ok(None)
}

/// The select `name` of `arms`, each with the test it is taken under, with the values it picks from defined ahead of
/// it: a literal and what an arm computes say the type `dtype` of the choice, and a value the choice's type does not
/// hold as it is (an integer of another type, a float of more bits, any float in an integer choice) is converted ahead
/// of it, so a branch that is all that is left of an operation is at the type the operation gave.
pub(crate) fn choice(
    name: Name,
    arms: impl Iterator<Item = (Expression, Expression)>,
    dtype: DType,
    types: &HashMap<Name, DType>,
    taken: &mut HashSet<Name>,
) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    let mut branches: Vec<SelectBranch> = Vec::new();
    for (select, arm) in arms {
        let other = |name: &Name| {
            types.get(name).is_some_and(|held| {
                let wider = !held.is_whole()
                    && !dtype.is_whole()
                    && promote(None, &[*held, dtype]) == dtype;
                *held != dtype && !wider
            })
        };
        let held = (arm.as_var()).filter(|held| !other(held));
        let value = held.copied().unwrap_or_else(|| fresh(&name, taken));
        if arm.as_literal().is_some() {
            out.push(Arc::new(Statement::Let(Let {
                name: value,
                value: arm,
                dtype: Some(dtype),
            })));
        } else if held.is_none() {
            out.push(assign(&value, arm, Some(dtype)));
        }
        branches.push(SelectBranch { value, select });
    }
    out.push(Arc::new(Statement::Select(Select {
        name,
        branches: branches.into(),
    })));
    Body::new(out)
}

/// `body` with each statement `by` gives others for those others.
pub(crate) fn spliced(body: &Body, by: &mut dyn FnMut(&Arc<Statement>) -> Option<Body>) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let nested = stmt.nested();
        if !nested.is_empty() {
            let bodies = nested.iter().map(|child| spliced(child, by)).collect();
            out.push(with_bodies(stmt, bodies));
            continue;
        }
        match by(stmt) {
            Some(others) => out.extend(others.stmts().iter().cloned()),
            None => out.push(stmt.clone()),
        }
    }
    body.rebuilt(out)
}

// --- one select ---------------------------------------------------------------------------------------------

/// `body` with every select of a select written as one select, and every branch that binds what the next one binds
/// folded into it.
pub fn flatten_selects(body: &Body) -> Result<Body> {
    let (mut selects, mut loads) = (HashMap::new(), HashMap::new());
    scope(body, &mut selects, &mut loads, &SimplifyCtx::empty())
}

/// One scope of `body`, beside the selects and the cells the scopes around it hold: a select another one picks may
/// stand further out than it.
fn scope(
    body: &Body,
    selects: &mut HashMap<Name, Select>,
    loads: &mut HashMap<Name, Cell>,
    ctx: &SimplifyCtx,
) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| scope(child, selects, loads, &inner))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        match &*stmt {
            Statement::Load(load) if load.names.len() == 1 => {
                loads.insert(load.names[0], Cell::Load(load.clone()));
            }
            Statement::Recur(recur) => {
                loads.insert(recur.name, Cell::Recur(recur.args.to_vec()));
            }
            Statement::Select(select) => {
                let one = one_select(select, selects, loads, ctx)?;
                if one != *select {
                    stmt = Arc::new(Statement::Select(one.clone()));
                }
                selects.insert(one.name, one);
            }
            _ => {}
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

fn one_select(
    select: &Select,
    selects: &HashMap<Name, Select>,
    loads: &HashMap<Name, Cell>,
    ctx: &SimplifyCtx,
) -> Result<Select> {
    // A branch that picks a select holds that select's branches, each under the branch's test.
    let mut branches: Vec<SelectBranch> = Vec::new();
    for branch in select.branches.iter() {
        let inner = selects.get(&branch.value).filter(|inner| {
            inner
                .branches
                .last()
                .is_some_and(|last| last.select.is_truthy())
        });
        let Some(inner) = inner else {
            branches.push(branch.clone());
            continue;
        };
        for held in inner.branches.iter() {
            let select = if held.select.is_truthy() {
                branch.select.clone()
            } else if branch.select.is_truthy() {
                held.select.clone()
            } else {
                Expression::binary(
                    Operation::LogicalAnd,
                    branch.select.clone(),
                    held.select.clone(),
                )
            };
            branches.push(SelectBranch {
                value: held.value,
                select,
            });
        }
    }
    // Two branches that bind one value are one, where the points their tests hold are one range and every branch
    // between them binds that value too or holds none of the later one's points: none of those is taken by another.
    let polyhedron =
        |branch: &SelectBranch| IntegerPolyhedron::of(&branch.select, &coordinates(ctx));
    for later in (1..branches.len()).rev() {
        let (next, other) = polyhedron(&branches[later]);
        if !other.is_empty() {
            continue;
        }
        for earlier in (0..later).rev() {
            let (here, one) = polyhedron(&branches[earlier]);
            let alike = branches[earlier].value == branches[later].value;
            if let Some(both) = here.union(&next).filter(|_| alike && one.is_empty()) {
                let bounds = both.constraints().iter().map(|held| {
                    let op = match held.equality {
                        true => Operation::Equal,
                        false => Operation::LessEqual,
                    };
                    Expression::binary(op, Expression::int(0), held.sum.expression())
                });
                let test = bounds
                    .reduce(|one, other| Expression::binary(Operation::LogicalAnd, one, other));
                branches[earlier].select = test.unwrap_or_else(|| truth(true)).simplify(ctx)?;
                branches.remove(later);
                break;
            }
            let apart = one.is_empty() && next.constraints().iter().any(|held| here.refutes(held));
            if !alike && !apart {
                break;
            }
        }
    }
    // A branch that reads, where it holds, the cell the branch after it reads binds that branch's value.
    for position in (0..branches.len().saturating_sub(1)).rev() {
        let (here, next) = (&branches[position], &branches[position + 1]);
        if here.value != next.value && same_cell(here, next, loads, ctx)? {
            branches[position].value = next.value;
        }
    }
    if let [.., kept, under, last] = &branches[..]
        && last.select.is_truthy()
        && (kept.value == last.value || same_cell(kept, last, loads, ctx)?)
        && let Some(test) = all_but_kept(&kept.select, &under.select)
    {
        let under = SelectBranch {
            value: under.value,
            select: test,
        };
        let at = branches.len() - 3;
        branches.splice(at..at + 2, [under]);
    }
    // Two branches side by side that bind one value, the second under no test, are the second.
    let mut position = 0;
    while position + 1 < branches.len() {
        if branches[position].value == branches[position + 1].value
            && branches[position + 1].select.is_truthy()
        {
            branches.remove(position);
            position = position.saturating_sub(1);
        } else {
            position += 1;
        }
    }
    Ok(Select {
        name: select.name,
        branches: reached(&branches, ctx).into(),
    })
}

/// The test that holds where `under` does and `kept`, which is `under` and one test more, does not.
fn all_but_kept(kept: &Expression, under: &Expression) -> Option<Expression> {
    let tests = |test: &Expression| test.chain(Operation::LogicalAnd);
    let (kept, under_all) = (tests(kept), tests(under));
    if !under_all.iter().all(|test| kept.contains(test)) {
        return None;
    }
    let mut more = kept.iter().filter(|test| !under_all.contains(test));
    let (Some(one), None) = (more.next(), more.next()) else {
        return None;
    };
    let rest = one.complement()?;
    Some(Expression::binary(
        Operation::LogicalAnd,
        under.clone(),
        rest,
    ))
}

// --- what a branch takes ------------------------------------------------------------------------------------

/// Whether `stmt` is a select.
fn is_select(stmt: &Statement) -> bool {
    matches!(stmt, Statement::Select(_))
}

/// The values of one coordinate from `lo` to `hi`, both included.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Span {
    coordinate: Name,
    lo: i128,
    hi: i128,
}

impl Span {
    fn width(&self) -> i128 {
        self.hi - self.lo + 1
    }
}

/// The values `test` holds for, where it bounds one coordinate and says nothing else: the coordinate's range cut to
/// the bounds, `lo` past `hi` where no value is left.
fn bounded(test: &Expression, ctx: &SimplifyCtx) -> Option<Span> {
    let (held, rest) = IntegerPolyhedron::of(test, &coordinates(ctx));
    if !rest.is_empty() || held.is_empty() {
        return None;
    }
    // Every constraint bounds one coordinate, the same one, at a coefficient of one: the range is all it says.
    let mut bound = held.constraints().iter().map(|constraint| {
        let mut terms = constraint.sum.terms.iter();
        match (terms.next(), terms.next()) {
            (Some((name, coefficient)), None) if coefficient.abs() == 1 => Some(*name),
            _ => None,
        }
    });
    let coordinate = bound.next()??;
    if !bound.all(|name| name == Some(coordinate)) {
        return None;
    }
    let range = ctx.ranges.get(&coordinate)?;
    let (low, high) = held.range_of(coordinate, &|_| false);
    Some(Span {
        coordinate,
        lo: low.map_or(range.lo, |low| range.lo.max(low.constant.into())),
        hi: high.map_or(range.hi, |high| range.hi.min(i128::from(high.constant) - 1)),
    })
}

/// What a branch takes of the points the branches before it left: whether any point reaches it, and the values of
/// one coordinate it takes, where its test bounds that coordinate alone and those values are one range.
#[derive(Clone, Copy)]
struct Reach {
    reached: bool,
    span: Option<Span>,
}

/// The part of `ranges` from `lo` to `hi`.
fn within(ranges: &[(i128, i128)], lo: i128, hi: i128) -> Vec<(i128, i128)> {
    ranges
        .iter()
        .map(|&(from, to)| (from.max(lo), to.min(hi)))
        .filter(|(from, to)| from <= to)
        .collect()
}

/// What each branch takes, and whether no point is left past the last one.
///
/// A select is read in order: a branch takes the points its test holds for that no branch before it took. The
/// values each coordinate still holds are tracked exactly through the tests that bound that coordinate alone, and
/// any other test takes none away, so a point that is left always holds a value that is left. Within a run of
/// branches side by side that bound one coordinate, a branch takes exactly the points of its span among those that
/// reach the run, and no two spans share a value.
fn reach(branches: &[SelectBranch], ctx: &SimplifyCtx) -> (Vec<Reach>, bool) {
    let mut left: HashMap<Name, Vec<(i128, i128)>> = HashMap::new();
    let mut none_left = false;
    // The coordinate the branch before bounds: a branch under no test takes what is left of it.
    let mut before: Option<Name> = None;
    let mut out = Vec::with_capacity(branches.len());
    for branch in branches {
        // The values of `before` the branch takes, or `None` where its test says something else.
        let taken = if none_left {
            Some(Vec::new())
        } else if branch.select.is_truthy() {
            none_left = true;
            before.map(|coordinate| left[&coordinate].clone())
        } else if let Some(test) = bounded(&branch.select, ctx) {
            let held = left.entry(test.coordinate).or_insert_with(|| {
                let range = &ctx.ranges[&test.coordinate];
                vec![(range.lo, range.hi)]
            });
            let taken = within(held, test.lo, test.hi);
            if !taken.is_empty() {
                let (below, above) = (test.lo - 1, test.hi + 1);
                *held = [
                    within(held, i128::MIN, below),
                    within(held, above, i128::MAX),
                ]
                .concat();
            }
            none_left = held.is_empty();
            before = Some(test.coordinate);
            Some(taken)
        } else {
            before = None;
            None
        };
        let span = match (taken.as_deref(), before) {
            (Some(&[(lo, hi)]), Some(coordinate)) => Some(Span { coordinate, lo, hi }),
            _ => None,
        };
        out.push(Reach {
            reached: !taken.is_some_and(|taken| taken.is_empty()),
            span,
        });
    }
    (out, none_left)
}

/// [`reach`] with each integer of coordinates the tests compare that is no sum of them, a chunk's number as a
/// quotient, read as a coordinate over the values it takes: a select is read as it is where a subroutine's
/// parameter stands for that integer. With it, the integer each such coordinate stands for.
fn reach_through(
    branches: &[SelectBranch],
    ctx: &SimplifyCtx,
) -> (Vec<Reach>, bool, HashMap<Name, Expression>) {
    let coordinate = |name: Name| ctx.ranges.contains_key(&name).then_some(0);
    let mut compared = Vec::new();
    for branch in branches {
        compared_integers(&branch.select, &coordinate, &mut compared);
    }
    let mut taken: Vec<Name> = ctx.ranges.keys().copied().collect();
    taken.extend(branches.iter().flat_map(|branch| branch.select.free_vars()));
    compared.retain(|(integer, _)| integer.has_range(ctx));
    let stands = stand_ins(compared, taken);
    let mut told = ctx.clone();
    for (stand, integer, _) in &stands {
        told.ranges
            .extend(integer.range(ctx).map(|range| (*stand, range)));
    }
    let tested: Vec<SelectBranch> = branches
        .iter()
        .map(|branch| SelectBranch {
            value: branch.value,
            select: with_stand_ins(&branch.select, &stands),
        })
        .collect();
    let (reach, none_left) = reach(&tested, &told);
    (reach, none_left, stood_for(&stands))
}

/// `span` as a range of a coordinate of `ctx`: itself where it is one, and where its coordinate stands for the
/// quotient of a coordinate that starts at zero by a number (`stood`), the values of that coordinate whose quotient
/// lies in it. `None` for any other integer: its values are no one range of a coordinate.
fn of_coordinate(span: Span, stood: &HashMap<Name, Expression>, ctx: &SimplifyCtx) -> Option<Span> {
    let Some(integer) = stood.get(&span.coordinate) else {
        return Some(span);
    };
    let (Operation::Divide, [whole, by]) = integer.operation()? else {
        return None;
    };
    let (coordinate, by) = (*whole.as_var()?, i128::from(by.int_literal()?));
    let range = ctx.ranges.get(&coordinate).filter(|range| range.lo == 0)?;
    (by > 0 && span.lo >= 0).then(|| Span {
        coordinate,
        lo: span.lo * by,
        hi: (span.hi * by + by - 1).min(range.hi),
    })
}

/// The values of one coordinate each branch of `chosen` takes, its first value and its last, where it takes one range
/// of one.
pub(super) fn taken(chosen: &Select, ctx: &SimplifyCtx) -> Vec<Option<(Name, i128, i128)>> {
    let (reach, _) = reach(&chosen.branches, ctx);
    let span = |reach: Reach| reach.span.map(|span| (span.coordinate, span.lo, span.hi));
    reach.into_iter().map(span).collect()
}

/// `branches` without those no point reaches, the last of the rest under no test where no point is left past it,
/// each integer of coordinates the tests compare read as a coordinate ([`reach_through`]), and each test beside what
/// the ones ahead of it leave (`j < i` after `j < i`).
fn reached(branches: &[SelectBranch], ctx: &SimplifyCtx) -> Vec<SelectBranch> {
    let (reach, mut none_left, _) = reach_through(branches, ctx);
    let mut left = Facts::default();
    let mut kept = Vec::with_capacity(branches.len());
    for (branch, reach) in branches.iter().zip(&reach) {
        if reach.reached && !left.with(&branch.select, ctx).is_empty() {
            kept.push(branch.clone());
            left = left.without(&branch.select, ctx);
        }
    }
    none_left |= left.is_empty();
    match kept.last_mut() {
        Some(last) if none_left => last.select = truth(true),
        Some(_) => {}
        // A select no point reaches binds nothing anywhere: it stays as written.
        None => return branches.to_vec(),
    }
    kept
}

/// A read of one cell: a load of a buffer, or a recurrence's read of itself at its arguments.
enum Cell {
    Load(Load),
    Recur(Vec<Expression>),
}

/// Whether `here` and `next` read one cell of one buffer, or of the recurrence, wherever `here`'s test holds: their
/// indices are the same once every coordinate the test's polyhedron pins is spelled as what it equals. The
/// coordinates are the axes in scope, which `ctx` holds the ranges of.
fn same_cell(
    here: &SelectBranch,
    next: &SelectBranch,
    loads: &HashMap<Name, Cell>,
    ctx: &SimplifyCtx,
) -> Result<bool> {
    let (a, b) = match (loads.get(&here.value), loads.get(&next.value)) {
        (Some(Cell::Load(a)), Some(Cell::Load(b)))
            if a.input == b.input && a.dtype == b.dtype && a.carried == b.carried =>
        {
            (&a.index[..], &b.index[..])
        }
        (Some(Cell::Recur(a)), Some(Cell::Recur(b))) => (&a[..], &b[..]),
        _ => return Ok(false),
    };
    if a.len() != b.len() {
        return Ok(false);
    }
    let (held, _) = IntegerPolyhedron::of(&here.select, &coordinates(ctx));
    let pinned: HashMap<Name, Expression> = held
        .pinned()
        .into_iter()
        .map(|(name, value)| (name, value.expression()))
        .collect();
    if pinned.is_empty() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if x.substitute(&pinned).simplify(ctx)? != y.substitute(&pinned).simplify(ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

// --- branches at a stride ------------------------------------------------------------------------------------

/// `body` with the branches of a select that are one body at a stride written once, as that body at the
/// coordinate. The branches stand side by side and take successive ranges of one width of one coordinate, each
/// from a multiple of the width: successive values (`1 == c`, `2 == c`), or the chunks of a concatenation
/// (`t < 8`, `t < 16`), where the body is at the quotient. The step proof decides which of them are one body with
/// every integer moving by one amount from each to the next, and a branch that is another body stays a branch.
/// The values `elsewhere` have a reader outside `body` too.
pub(super) fn merge_select_branches(body: &Body, elsewhere: &HashSet<Name>) -> Result<Body> {
    merged_at_each(body, &is_select, &|root, site, reads| {
        merged_at(root, site, elsewhere, reads)
    })
}

/// The runs of branches that may be copies of one body, each in the order of its ranges: branches side by side
/// that take successive ranges of one width of one coordinate. Each range starts at a multiple of the width, so a
/// coordinate's place in its range is its remainder by the width, which is never the remainder of a negative value:
/// generated code truncates one where the normal form floors it.
fn runs(reach: &[Reach]) -> Vec<Vec<(usize, Span)>> {
    let fit: Vec<(usize, Span)> = reach
        .iter()
        .enumerate()
        .filter_map(|(position, reach)| {
            let span = reach.span.filter(|span| span.lo % span.width() == 0)?;
            Some((position, span))
        })
        .collect();
    let beside = |(at, a): &(usize, Span), (next, b): &(usize, Span)| {
        at + 1 == *next && a.coordinate == b.coordinate && a.width() == b.width()
    };
    let mut runs = Vec::new();
    for group in fit.chunk_by(beside) {
        let mut group = group.to_vec();
        group.sort_by_key(|(_, span)| span.lo);
        runs.extend(
            group
                .chunk_by(|(_, a), (_, b)| a.hi + 1 == b.lo)
                .filter(|run| run.len() > 1)
                .map(<[_]>::to_vec),
        );
    }
    runs
}

/// `root` with one run of copies among the branches of `site`'s select merged, or `None` where it holds none.
/// `reads` holds how often each name of `root` is read, once it was counted. A copy that is a choice itself stands in
/// the select as its own branches ([`flatten_selects`]), so the select is read by its copies too ([`by_span`]).
fn merged_at(
    root: &Body,
    site: &Site,
    elsewhere: &HashSet<Name>,
    reads: &mut Option<HashMap<Name, usize>>,
) -> Result<Option<Body>> {
    if let Some(merged) = merged_branches(root, site, elsewhere, reads)? {
        return Ok(Some(merged));
    }
    let Statement::Select(chosen) = &*site.stmt else {
        return Ok(None);
    };
    let mut tested: Vec<Name> = Vec::new();
    for name in (chosen.branches.iter()).flat_map(|branch| branch.select.free_vars()) {
        if site.ctx.ranges.contains_key(&name) && !tested.contains(&name) {
            tested.push(name);
        }
    }
    for coordinate in tested {
        if let Some((root, site)) = by_span(root, site, chosen, coordinate)
            && let Some(merged) = merged_branches(&root, &site, elsewhere, &mut None)?
        {
            return Ok(Some(merged));
        }
    }
    Ok(None)
}

/// `root` and `site` with the branches of the site's select `chosen` that take one range of `coordinate`, each but
/// the last under a test of something else too, one branch that binds a select of them: `a when 0 == c && i < 3`,
/// `b when 0 == c` is `0 == c` of `a when i < 3`, `b`. `None` where no two branches do.
fn by_span(root: &Body, site: &Site, chosen: &Select, coordinate: Name) -> Option<(Body, Site)> {
    let ctx = &site.ctx;
    let of_it = |e: &Expression| e.free_vars().into_iter().eq([coordinate]);
    // The branches a test of the coordinate alone decides, and the one no test does, which takes what they leave.
    let plain = |branch: &&SelectBranch| {
        branch.select.is_truthy() || of_it(&branch.select) && bounded(&branch.select, ctx).is_some()
    };
    let alone: Vec<SelectBranch> = chosen.branches.iter().filter(plain).cloned().collect();
    let mut spans = reach(&alone, ctx).0.into_iter().map(|reach| reach.span);
    let mut taken: HashSet<Name> = super::calls::names(root);
    let (mut inner, mut branches) = (Vec::new(), Vec::new());
    // The branches since the last one decided so.
    let mut under: Vec<SelectBranch> = Vec::new();
    for branch in chosen.branches.iter() {
        if !plain(&branch) {
            under.push(branch.clone());
            continue;
        }
        // What each of them tests beside the range this branch takes, for as many as take it.
        let last = branch.select.is_truthy();
        let span = spans.next().flatten();
        let beside = |of: &SelectBranch| {
            let (bounds, rest): (Vec<_>, Vec<_>) =
                (of.select.chain(Operation::LogicalAnd).into_iter()).partition(of_it);
            let all = |tests: Vec<Expression>| {
                (tests.into_iter()).reduce(|a, b| Expression::binary(Operation::LogicalAnd, a, b))
            };
            let within = match all(bounds) {
                Some(bounds) => bounded(&bounds, ctx) == span,
                None => last,
            };
            let select = all(rest).filter(|_| within && span.is_some())?;
            Some(SelectBranch {
                value: of.value,
                select,
            })
        };
        let mut held: Vec<SelectBranch> = under.iter().rev().map_while(beside).collect();
        under.truncate(under.len() - held.len());
        branches.append(&mut under);
        let mut branch = branch.clone();
        if !held.is_empty() {
            held.reverse();
            held.push(SelectBranch {
                value: branch.value,
                select: truth(true),
            });
            branch.value = fresh(&chosen.name, &mut taken);
            inner.push(Arc::new(Statement::Select(Select {
                name: branch.value,
                branches: held.into(),
            })));
        }
        branches.push(branch);
    }
    if inner.is_empty() {
        return None;
    }
    branches.append(&mut under);
    let stmt = Arc::new(Statement::Select(Select {
        name: chosen.name,
        branches: branches.into(),
    }));
    let mut path = site.path.clone();
    *path.last_mut()? += inner.len();
    inner.push(stmt.clone());
    let root = replaced(root, &site.path, inner);
    let site = Site {
        path,
        axes: site.axes.clone(),
        ctx: ctx.clone(),
        stmt,
    };
    Some((root, site))
}

/// [`merged_at`], a branch at a time.
fn merged_branches(
    root: &Body,
    site: &Site,
    elsewhere: &HashSet<Name>,
    reads: &mut Option<HashMap<Name, usize>>,
) -> Result<Option<Body>> {
    let Statement::Select(chosen) = &*site.stmt else {
        return Ok(None);
    };
    // A chunk's number is read where it is a coordinate and where it is a coordinate's quotient: the copies are
    // then ranges of that coordinate, as wide as the divisor.
    let (mut reach, _, stood) = reach_through(&chosen.branches, &site.ctx);
    for reach in &mut reach {
        reach.span = reach
            .span
            .and_then(|span| of_coordinate(span, &stood, &site.ctx));
    }
    for run in runs(&reach) {
        let (coordinate, width) = (run[0].1.coordinate, run[0].1.width() as i64);
        let slices = run
            .iter()
            .map(|(position, span)| {
                let value = Expression::var(&chosen.branches[*position].value);
                slice(root, site, &value, &within_span(span))
            })
            .collect::<Result<Vec<Body>>>()?;
        let apart = Apart::of(slices)?;
        let slices = &apart.copies;
        for slice in slices {
            if !stands_alone(slice)? {
                return Ok(None);
            }
        }
        // The copies from the first one that are one body at a stride, else those from the next one, and where no two
        // stand so, one and the copy ahead of it: the first chunk of two reads what the walk starts from.
        let mut found: Vec<(usize, Proved)> = (0..run.len() - 1)
            .filter_map(|start| Some((start, prove(&slices[start..]).ok()?)))
            .collect();
        if found.is_empty() {
            for (ahead, pair) in slices.windows(2).enumerate() {
                found.extend(alone(&pair[1], &pair[0], -1)?.map(|proved| (ahead, proved)));
            }
        }
        for (start, proved) in found {
            let ahead = usize::from(proved.steps == 1);
            let steps = proved.steps + ahead;
            let copies = &run[start..start + steps];
            // The merge takes out of the body the copies the select alone reads. A copy another statement reads
            // stays, so merging fewer than two of the others would add the one body and take none away.
            let reads = reads.get_or_insert_with(|| read_counts(root, elsewhere));
            let its = |(position, _): &&(usize, Span)| {
                reads.get(&chosen.branches[*position].value) == Some(&1)
            };
            if copies.iter().filter(its).count() < 2 {
                continue;
            }
            let (lo, hi) = (copies[0].1.lo, copies[copies.len() - 1].1.hi);
            let test = lies_in(&Expression::var(&coordinate), lo, hi).simplify(&site.ctx)?;
            // The step a point stands at: the range its coordinate lies in, counted from the first copy's. A point
            // the copies leave to another branch stands at the first step: the one body is computed there too,
            // and reads inside its buffers where the first copy did.
            let chunk = Expression::binary(
                Operation::Divide,
                Expression::var(&coordinate),
                Expression::int(width),
            );
            let origin = run[start].1.lo as i64 / width;
            let mut step = Expression::binary(Operation::Subtract, chunk, Expression::int(origin));
            if !test.is_truthy() {
                step = Expression::new(Expr::Ternary(test.clone(), step, Expression::int(0)));
            }
            let place = Expression::binary(
                Operation::Subtract,
                Expression::var(PLACE),
                Expression::int(ahead as i64),
            );
            let Ok(moved) = proved.at(&By::Walk(place), 0..steps as i64) else {
                continue;
            };
            let merged: Vec<usize> = copies.iter().map(|(position, _)| *position).collect();
            let select = |value| one_branch(chosen, &merged, value, &test, &site.ctx);
            return site
                .with(root, &apart.called(&moved), &step, &select)
                .map(Some);
        }
    }
    let beside = reach.iter().zip(&reach[1..]).enumerate();
    for (position, spans) in beside {
        let (Some(a), Some(b)) = (spans.0.span, spans.1.span) else {
            continue;
        };
        if a.coordinate != b.coordinate || (a.hi + 1 != b.lo && b.hi + 1 != a.lo) {
            continue;
        }
        let both = [(position, a), (position + 1, b)];
        let reads = reads.get_or_insert_with(|| read_counts(root, elsewhere));
        let alone = |at: usize| reads.get(&chosen.branches[at].value) == Some(&1);
        if !both.iter().all(|(at, _)| alone(*at)) {
            continue;
        }
        for (one, other) in [(both[0], both[1]), (both[1], both[0])] {
            if let Some(merged) = covered(root, site, chosen, one, other)? {
                return Ok(Some(merged));
            }
        }
    }
    Ok(None)
}

/// `root` with the branches `one` and `other` of `site`'s select, two branches side by side, one branch: the body of
/// `one`, where that body at the values `other` takes is what `other` computes ([`is_copy`]). `None` where it is not.
///
/// An edge the source writes apart is the body beside it at the edge: the first steps of a causal convolution read a
/// history the later ones do not, and the body that reads either reads none of it past them. What `one` is guarded by
/// because it is computed at every value is read under the values it takes, so that its guards say nothing there.
fn covered(
    root: &Body,
    site: &Site,
    chosen: &Select,
    (at, one): (usize, Span),
    (beside, other): (usize, Span),
) -> Result<Option<Body>> {
    let value = |position: usize| Expression::var(&chosen.branches[position].value);
    let coordinate = Expression::var(&one.coordinate);
    let mine = slice(root, site, &value(at), &HashMap::new())?;
    let mine = read_under(&mine, &lies_in(&coordinate, one.lo, one.hi), &site.ctx)?;
    let theirs = slice(root, site, &value(beside), &within_span(&other))?;
    let apart = Apart::of(vec![mine, theirs])?;
    let [mine, theirs] = &apart.copies[..] else {
        return Ok(None);
    };
    // Written out, a copy has names of its own: the store says which of them the coordinate is.
    let (_, _, store) = taken_off(mine)?;
    let place = site.axes.iter().position(|axis| *axis == one.coordinate);
    let Some(named) = place.and_then(|place| store.index[place].as_var().copied()) else {
        return Ok(None);
    };
    let there = |span: &Span| {
        let here = Span {
            coordinate: named,
            ..*span
        };
        expanded(&read_at(mine, &within_span(&here)))
    };
    // Most edges are another kernel, which the body at their values tells alone.
    let (edge, theirs) = (there(&other)?, expanded(theirs)?);
    if !stands_alone(&theirs)? || !one_kernel(&edge, &theirs)? {
        return Ok(None);
    }
    let here = there(&one)?;
    if !stands_alone(&here)? || !is_copy(&edge, &theirs, &[&here])? {
        return Ok(None);
    }
    let mine = read_at(mine, &HashMap::from([(named, Expression::var(PLACE))]));
    let (lo, hi) = (one.lo.min(other.lo), one.hi.max(other.hi));
    let test = lies_in(&coordinate, lo, hi).simplify(&site.ctx)?;
    // A point the two leave to another branch computes the body too: it stands at the first value they take.
    let step = match test.is_truthy() {
        true => coordinate,
        false => Expression::new(Expr::Ternary(
            test.clone(),
            coordinate,
            Expression::int(lo as i64),
        )),
    };
    let select = |value| one_branch(chosen, &[at, beside], value, &test, &site.ctx);
    site.with(root, &apart.called(&mine), &step, &select)
        .map(Some)
}

/// `lo <= value <= hi`.
pub(super) fn lies_in(value: &Expression, lo: i128, hi: i128) -> Expression {
    let at =
        |low: Expression, high: Expression| Expression::binary(Operation::LessEqual, low, high);
    Expression::binary(
        Operation::LogicalAnd,
        at(Expression::int(lo as i64), value.clone()),
        at(value.clone(), Expression::int(hi as i64)),
    )
}

/// `chosen` with one branch, `value` under `test`, in the place of the first of the branches `merged`.
fn one_branch(
    chosen: &Select,
    merged: &[usize],
    value: Name,
    test: &Expression,
    ctx: &SimplifyCtx,
) -> Arc<Statement> {
    let mut branches = Vec::new();
    for (position, branch) in chosen.branches.iter().enumerate() {
        if !merged.contains(&position) {
            branches.push(branch.clone());
        } else if merged.iter().all(|other| position <= *other) {
            branches.push(SelectBranch {
                value,
                select: test.clone(),
            });
        }
    }
    Arc::new(Statement::Select(Select {
        name: chosen.name,
        branches: reached(&branches, ctx).into(),
    }))
}

/// Whether `copy`, a branch's body, is the proved body at the step `step` ([`is_copy`]), with a recurrence read before
/// its first step written as its seed.
///
/// The first chunk of a walk reads what its state starts from. A trace writes a zero start as a number, and what
/// reads it folds away, so the first chunk's body is shorter than the others' and no stride pairs it with them. The
/// others' body, put at the first chunk's place, reads the state before its first step, which is the seed: with the
/// seed written in, the normal form folds it the same way. An edge the source writes another way is another kernel,
/// and stays a branch.
pub(super) fn placed(proved: &Proved, step: i64, copy: &Body) -> Result<bool> {
    placed_from(proved, step, copy, &Ok)
}

/// [`placed`], where `copy` is what `from` makes of the proved body at its step.
pub(super) fn placed_from(
    proved: &Proved,
    step: i64,
    copy: &Body,
    from: &dyn Fn(Body) -> Result<Body>,
) -> Result<bool> {
    let at = |step: i64| proved.at(&By::Step(step), 0..1);
    match (at(step), at(0), at(proved.steps as i64 - 1)) {
        (Ok(there), Ok(first), Ok(last)) => is_copy(&from(there)?, copy, &[&first, &last]),
        _ => Ok(false),
    }
}

/// The step `body` is, told from `beside`, which is that step at the place `by` from it and another body as it stands.
pub(super) fn alone(body: &Body, beside: &Body, by: i64) -> Result<Option<Proved>> {
    for proved in Proved::alone(body, beside, by) {
        if placed(&proved, by, beside)? {
            return Ok(Some(proved));
        }
    }
    Ok(None)
}

/// The coordinate of `span` at the values of the span: its place in a range of that width, past the start of the
/// span.
fn within_span(span: &Span) -> HashMap<Name, Expression> {
    let place = Expression::binary(
        Operation::Remainder,
        Expression::var(&span.coordinate),
        Expression::int(span.width() as i64),
    );
    let pinned = Expression::binary(Operation::Add, place, Expression::int(span.lo as i64));
    HashMap::from([(span.coordinate, pinned)])
}

#[cfg(test)]
mod tests {
    use super::flatten_selects;
    use crate::normalize::testing::*;

    const NESTED: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      new = load N[s, j]
      row = recur(s - 1, s + 2, j)
      old = recur(s - 1, i, j)
      inner = select:
        new when j < s + 2
        row when true
      v = select:
        inner when s + 2 == i
        old when true
      _return[s, i, j] = v
      out[i, j] = v
";

    #[test]
    fn a_select_of_a_select_is_one_select_and_a_branch_that_reads_the_next_ones_cell_is_gone() {
        let seen = text(&flatten_selects(&body(NESTED)).unwrap());
        // The select it took in is read by nothing now, and leaves with the values nothing reads.
        let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
        assert!(
            chosen
                .trim_start()
                .starts_with("new when s + 2 == i && j < s + 2\n        old when true"),
            "{seen}"
        );
    }

    #[test]
    fn a_select_takes_in_one_that_stands_in_a_loop_around_it() {
        let seen = text(
            &flatten_selects(&body(
                "
for i in 0..8:
  a = load A[i]
  b = load B[i]
  inner = select:
    a when i < 5
    b when true
  for j in 0..4:
    c = load C[j]
    v = select:
      c when i < 3
      inner when true
    out[i, j] = v
",
            ))
            .unwrap(),
        );
        let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
        assert!(chosen.contains("a when i < 5"), "{seen}");
    }

    /// A causal convolution of a history of three values ahead of `x`, the steps that read the history apart from
    /// the ones that read none of it.
    const EDGE: &str = "
for c in 0..5:
  for k in 0..4:
    w = load w[k]
    h = load h[c + k < 3 ? c + k : 0]
    x = load x[c + k < 3 ? 0 : c + k - 3]
    y = select:
      h when c + k < 3
      x when true
    a = w * y
    p <- add(p, a) over k
  for k in 0..4:
    w = load w[k]
    x = load x[(c < 3 ? 0 : c - 3) + k]
    a = w * x
    q <- add(q, a) over k
  v = select:
    p when c < 3
    q when true
  out[c] = v
";

    #[test]
    fn a_branch_that_is_the_one_beside_it_at_its_points_is_that_branch() {
        let whole = EDGE
            .split("  for k in 0..4:\n    w = load w[k]\n    x = load x[(c")
            .next()
            .unwrap();
        let whole = normal(&format!("{whole}  out[c] = p\n"));
        assert_eq!(normal(EDGE), whole);
        // The edge is read where the others are and the others at the edge, whichever of the two is written out whole.
        let guarded = EDGE.replace("c + k", "(c < 3 ? c : 0) + k");
        assert_eq!(normal(&guarded), whole);
    }

    #[test]
    fn the_second_chunk_of_two_is_the_chunk_it_is_in_a_walk_of_more() {
        // The first chunk reads what the state starts from, so the two are no two copies. The second alone says what a
        // chunk is, and at the place ahead it is the first.
        let walk = |first: &str, steps: usize| {
            let (mut more, mut tests) = (String::new(), String::new());
            for n in 1..steps {
                more.push_str(&format!(
                    "    q{n} = load q[8 * {n} + i]
    s{n} = call S[a, z]({n} - 1, i)
    p{n} = q{n} * s{n}
"
                ));
                tests.push_str(&format!("      p{n} when {n} == c\n"));
            }
            normal(&format!(
                "sub start(i in 0..8) -> s:
  s = load z[i]
sub S(t in 0..{steps}, i in 0..8) -> s seed start[z]:
  x = load a[8 * t + i]
  back = recur(t - 1, i)
  s = x * back
for c in 0..{steps}:
  for i in 0..8:
    q0 = load q[{first}]
    s0 = load z[i]
    p0 = q0 * s0
{more}    v = select:
{tests}      p0 when true
    out[c, i] = v"
            ))
        };
        for steps in [2, 3] {
            let seen = walk("i", steps);
            assert!(!seen.contains("select"), "{steps} {seen}");
            assert!(seen.contains("](a0 - 1, a1)"), "{steps} {seen}");
            // A first chunk that reads its input elsewhere is another body, and stays a branch.
            let other = walk("7 - i", steps);
            assert!(other.contains("select"), "{steps} {other}");
        }
    }

    #[test]
    fn an_operation_goes_into_a_choice_of_literals() {
        let chosen = |literal: &str, load: &str| {
            let source = format!(
                "let {literal}\nfor i in 0..8:\n  {load}x = load X[i]\n  c = select:\n    a when i < 3\n    x when true\n  e = exp(c)\n  out[i] = e"
            );
            let formed = crate::normalize::written_out(&body(&source)).unwrap();
            text(&formed)
        };
        let mask = chosen("a = -inf", "f32 ");
        assert!(
            mask.contains("let f32 v") && mask.contains("= 0.0"),
            "{mask}"
        );
        assert!(mask.contains("= exp(in0)"), "{mask}");
        // What it gives of a literal has the type it computes at: f16 over f16, f32 over bf16.
        for (literal, load, dtype) in [
            ("f16 a = 0.5", "f16 ", "let f16 v"),
            ("bf16 a = 0.5", "bf16 ", "let f32 v"),
        ] {
            let seen = chosen(literal, load);
            assert!(
                seen.contains(dtype) && seen.contains("= exp(in0)"),
                "{seen}"
            );
        }
        // A tenth is not a tenth in f16, f16 does not reach the next, and the last says no type.
        for (literal, load) in [
            ("f16 a = 0.1", "f16 "),
            ("f16 a = -100000.0", "f16 "),
            ("f16 a = 0.5", ""),
        ] {
            let seen = chosen(literal, load);
            assert!(!seen.contains("= exp(in0)"), "{seen}");
        }
    }

    #[test]
    fn an_operation_on_two_values_stays_outside_their_choice() {
        let seen = normal(
            "for i in 0..8:\n  f32 x = load X[i]\n  f32 y = load Y[i]\n  c = select:\n    y when i < 3\n    x when true\n  e = exp(c)\n  out[i] = e",
        );
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
    }

    #[test]
    fn a_mask_is_one_choice_however_it_is_spelled() {
        // A causal mask over scores: a test of the two coordinates, its opposite with the branches turned, a select. Of
        // f16 scores too: a choice has the type of its values, whatever its test is.
        for dtype in ["f32", "f16"] {
            let masked = |mask: &str| {
                normal(&format!(
                    "for i in 0..4:\n  for j in 0..4:\n    {dtype} x = load X[i, j]\n    {dtype} y = load Y[i, j]\n{mask}    out[i, j] = v"
                ))
            };
            let select = masked(&format!(
                "    let {dtype} n = -2.5\n    v = select:\n      x when j <= i\n      n when true\n"
            ));
            for mask in [
                format!(
                    "    let {dtype} n = -2.5\n    v = select:\n      n when i < j\n      x when true\n"
                ),
                "    let bool t = j <= i\n    v = where(t, x, -2.5)\n".to_string(),
                "    let bool t = i < j\n    v = where(t, -2.5, x)\n".to_string(),
                "    let t = i < j\n    v = where(t, -2.5, x)\n".to_string(),
            ] {
                assert_eq!(masked(&mask), select, "{dtype}: {mask}");
            }
            // A test of two values is a value: what it picks stays an operation.
            let values = masked("    t = y <= x\n    v = where(t, x, -2.5)\n");
            assert!(
                values.contains("where(") && !values.contains("select"),
                "{values}"
            );
        }
    }

    #[test]
    fn copies_that_are_choices_are_merged_where_their_branches_stand_in_the_select() {
        // Each step of `k` is a choice by `i` too. The last step's branches hold no test of `k`: nothing else is left.
        let step = |k: usize| {
            format!(
                "
    a{k} = load A[i + {k}]
    e{k} = exp(a{k})
    b{k} = load B[i + {k}]
    n{k} = sin(b{k})
"
            )
        };
        let flat = format!(
            "
for i in 0..8:
  for k in 0..3:
{}{}{}    v = select:
      e0 when 0 == k && i < 2
      n0 when 0 == k
      e1 when 1 == k && i < 2
      n1 when 1 == k
      e2 when i < 2
      n2 when true
    out[i, k] = v
",
            step(0),
            step(1),
            step(2)
        );
        let one = "
for i in 0..8:
  for k in 0..3:
    a = load A[i + k]
    e = exp(a)
    b = load B[i + k]
    n = sin(b)
    v = select:
      e when i < 2
      n when true
    out[i, k] = v
";
        assert_eq!(normal(&flat), normal(one));
    }

    #[test]
    fn a_branch_beside_another_body_stays() {
        // One tap more than the body beside it has at the first steps.
        let seen = normal(&EDGE.replace("c + k < 3", "c + k < 4"));
        assert!(seen.contains("select"), "{seen}");
        assert_eq!(seen.matches("<- add").count(), 2, "{seen}");
    }

    #[test]
    fn a_branch_reads_the_next_ones_cell_however_its_test_is_spelled() {
        for test in ["i < s + 3 && s + 2 <= i", "i - s == 2", "i == s + 2"] {
            let seen = text(
                &flatten_selects(&body(
                    &NESTED.replace("inner when s + 2 == i", &format!("inner when {test}")),
                ))
                .unwrap(),
            );
            let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
            assert!(chosen.contains("old when true"), "{seen}");
            assert!(!chosen.contains("row when"), "{test}: {seen}");
        }
    }

    #[test]
    fn a_select_another_statement_reads_is_taken_in_like_any_other() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace("out[i, j] = v", "out[i, j] = inner"))).unwrap(),
        );
        // The inner select stays for its other reader, and the select that picks it holds its branches.
        assert!(seen.contains("inner = select:"), "{seen}");
        let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
        assert!(
            chosen.contains("new when") && !chosen.contains("inner when"),
            "{seen}"
        );
    }

    #[test]
    fn a_branch_that_reads_another_cell_stays() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace(
                "row = recur(s - 1, s + 2, j)",
                "row = recur(s - 1, s + 1, j)",
            )))
            .unwrap(),
        );
        assert!(seen.contains("row when s + 2 == i"), "{seen}");
    }

    #[test]
    fn a_branch_no_point_reaches_is_gone() {
        let chosen = |tests: [&str; 3]| {
            let seen = text(
                &flatten_selects(&body(&format!(
                    "for r in 0..12:
  for c in 0..12:
    a = load A[c]
    b = load B[c]
    d = load D[c]
    v = select:
      a when {}
      b when {}
      d when {}
    out[r, c] = v",
                    tests[0], tests[1], tests[2]
                )))
                .unwrap(),
            );
            let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
            let branches = chosen.lines().filter(|line| line.contains(" when "));
            branches
                .map(|line| line.trim().to_string())
                .collect::<Vec<_>>()
        };
        // The second test takes every point the first left: the third branch is gone, and the second tests nothing.
        assert_eq!(
            chosen(["c < 4", "4 <= c", "true"]),
            ["a when c < 4", "b when true"]
        );
        // A test in the middle of the range leaves two ranges, and what the tests after it take is still exact.
        assert_eq!(
            chosen(["4 <= c && c < 8", "4 <= c && c < 8", "true"]),
            ["a when 4 <= c && c < 8", "d when true"]
        );
        assert_eq!(
            chosen(["4 <= c && c < 8", "c < 4", "8 <= c"]),
            ["a when 4 <= c && c < 8", "b when c < 4", "d when true"]
        );
        // A test that says something else takes no value away.
        assert_eq!(chosen(["c < 4", "c % 2 == 0", "true"]).len(), 3);
        // A test of two coordinates leaves the points it fails at to the ones after it.
        assert_eq!(
            chosen(["c < r", "c < r", "true"]),
            ["a when c < r", "d when true"]
        );
        assert_eq!(
            chosen(["c < r", "r <= c", "true"]),
            ["a when c < r", "b when true"]
        );
        // A chunk's number is read as a coordinate is: the tests of the quotient leave no point.
        assert_eq!(
            chosen(["1 <= c / 4", "c / 4 < 1", "true"]),
            ["a when 1 <= c / 4", "b when true"]
        );
    }

    /// Four chunks of eight: one copy of the work per chunk, each a branch of a select that tests the chunk. Chunk
    /// `n` reads the buffer `buffers[n]` through the function `ops[n]`.
    fn chunks(ops: [&str; 4], buffers: [&str; 4]) -> String {
        format!(
            "for c in 0..4:
  for i in 0..8:
    for m in 0..8:
      k0 = load k[m]
      s0 <- add(s0, k0) over m
      k1 = load k[m + 8]
      s1 <- add(s1, k1) over m
      k2 = load k[m + 16]
      s2 <- add(s2, k2) over m
      k3 = load k[m + 24]
      s3 <- add(s3, k3) over m
    q0 = load {}[c < 1 ? i : 0]
    q1 = load {}[(1 == c ? i : 0) + 8]
    q2 = load {}[(2 == c ? i : 0) + 16]
    q3 = load {}[(3 <= c ? i : 0) + 24]
    p0 = {}(q0) * s0
    p1 = {}(q1) * s1
    p2 = {}(q2) * s2
    p3 = {}(q3) * s3
    let f32 zero = 0.0
    v = select:
      p3 when 3 <= c
      p2 when 2 == c
      p1 when 1 == c
      p0 when c < 1
      zero when true
    out[c, i] = v",
            buffers[0], buffers[1], buffers[2], buffers[3], ops[0], ops[1], ops[2], ops[3]
        )
    }

    #[test]
    fn a_choice_of_two_plain_values_by_a_value_is_a_where_and_one_that_guards_a_load_stays_a_select()
     {
        // Two plain values under a test of a value: computing both and keeping one is the choice, spelled `where`.
        let plain = normal(
            "for i in 0..8:
  x = load X[i]
  t = x > 0.0
  y = x * 2.0
  z = x + 1.0
  v = select:
    y when t
    z when true
  out[i] = v",
        );
        assert!(!plain.contains("select"), "{plain}");
        assert!(plain.contains("where("), "{plain}");
        // A test of a coordinate stays a select's: a value reads values, not coordinates.
        let coordinate = normal(
            "for i in 0..8:
  x = load X[i]
  y = x * 2.0
  z = x + 1.0
  v = select:
    y when i < 4
    z when true
  out[i] = v",
        );
        assert!(coordinate.contains("select"), "{coordinate}");
        // A branch that loads only where its test holds: a load at `i - 1` falls outside its buffer at `i == 0`.
        let guarded = normal(
            "for i in 0..8:
  x = load X[i]
  v = select:
    w when 1 <= i
    x when true
  w = load X[i - 1]
  out[i] = v",
        );
        assert!(guarded.contains("select"), "{guarded}");
    }

    fn normal(given: &str) -> String {
        let normal = crate::normalize::normalize_body(&body(given)).unwrap();
        let again = crate::normalize::testing::afresh(&text(&normal));
        assert!(
            again == normal,
            "the normal form is final:\n{}\nagain:\n{}",
            text(&normal),
            text(&again)
        );
        text(&normal)
    }

    #[test]
    fn branches_that_are_one_body_at_a_stride_are_that_body_at_the_coordinate() {
        let seen = normal(&chunks(["exp"; 4], ["q"; 4]));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches("load q[8 * a0 + a2]").count(), 1, "{seen}");
        assert_eq!(seen.matches("load k[8 * a0 + a1]").count(), 1, "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        // The text is the same at any number of chunks but for the extent.
        let fewer = normal(
            &chunks(["exp"; 4], ["q"; 4])
                .replace("for c in 0..4", "for c in 0..3")
                .replace("p3 when 3 <= c\n      p2 when 2 == c", "p2 when 2 <= c"),
        );
        assert_eq!(fewer.replace("0..3", "0..4"), seen);
        // The order the branches are written in decides nothing: each test says its own range.
        let shuffled = normal(&chunks(["exp"; 4], ["q"; 4]).replace(
            "p3 when 3 <= c\n      p2 when 2 == c\n      p1 when 1 == c\n      p0 when c < 1",
            "p1 when 1 == c\n      p3 when 3 == c\n      p0 when 0 == c\n      p2 when 2 == c",
        ));
        assert_eq!(shuffled, seen);
    }

    #[test]
    fn a_branch_that_is_another_body_stays_a_branch() {
        // The first chunk takes a logarithm where the others take an exponential.
        let seen = normal(&chunks(["log", "exp", "exp", "exp"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(seen.matches("load q[").count(), 2, "{seen}");
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
        // So does the last, and the two in the middle are still one body.
        let seen = normal(&chunks(["log", "exp", "exp", "sin"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 3, "{seen}");
        assert_eq!(seen.matches("exp(").count(), 1, "{seen}");
        // A chunk that reads another buffer is another body, whatever it computes.
        let seen = normal(&chunks(["exp"; 4], ["r", "q", "q", "q"]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(seen.matches("load r[").count(), 1, "{seen}");
        assert_eq!(seen.matches("load q[").count(), 1, "{seen}");
        // One copy alone is no stride: nothing is merged.
        let apart = normal(&chunks(["log", "exp", "sin", "cos"], ["q"; 4]));
        assert_eq!(apart.matches(" when ").count(), 4, "{apart}");
    }

    #[test]
    fn copies_merge_where_the_select_alone_reads_two_of_them() {
        // A chunk stored on its own too stays in the body whatever the select does. Where that leaves the select one
        // copy of its own, merging would add the one body and take nothing away: the four stay.
        let stored = |chunks_stored: &[usize]| {
            let stores: String = chunks_stored
                .iter()
                .map(|n| format!("\n    other{n}[c, i] = p{n}"))
                .collect();
            // Read written out: the exponent is read at four cells, and the normal form keeps it as one subroutine.
            let given = chunks(["exp"; 4], ["q"; 4])
                .replace("    out[c, i] = v", &format!("    out[c, i] = v{stores}"));
            normal(&given);
            let formed = crate::normalize::normalize_body(&body(&given)).unwrap();
            text(&crate::normalize::written_out(&formed).unwrap())
        };
        let kept = stored(&[0, 1, 2]);
        assert_eq!(kept.matches(" when ").count(), 4, "{kept}");
        assert_eq!(kept.matches("exp(").count(), 4, "{kept}");
        // Two copies of its own are one body, and the two stored chunks stay for their stores.
        let merged = stored(&[0, 1]);
        assert!(!merged.contains("select"), "{merged}");
        assert_eq!(merged.matches("exp(").count(), 3, "{merged}");
    }

    #[test]
    fn two_runs_of_copies_in_one_select_are_two_bodies() {
        let seen = normal(&chunks(["log", "log", "exp", "exp"], ["q"; 4]));
        assert_eq!(seen.matches(" when ").count(), 2, "{seen}");
        assert_eq!(
            (seen.matches("log(").count(), seen.matches("exp(").count()),
            (1, 1),
            "{seen}"
        );
        // Each body is computed at every chunk, and at a chunk its branch does not take it reads where its first
        // copy read: a read no branch takes stays inside its buffer.
        assert!(
            seen.contains("load q[8 * (a0 - 2 < 0 ? a0 : 0) + a1]"),
            "{seen}"
        );
        assert!(
            seen.contains("load q[8 * (a0 - 2 < 0 ? 0 : a0 - 2) + a1 + 16]"),
            "{seen}"
        );
    }

    #[test]
    fn branches_over_ranges_of_one_width_are_one_body_at_the_quotient() {
        // A concatenation tests ranges of the joined coordinate, each read after the ones before it failed. The
        // sums are written inside the loop over that coordinate, or ahead of it, where no chunk's sum reads it:
        // merged, the one sum reads the chunk, and stands inside.
        let sums = |indent: &str| {
            let sum = |n: usize| {
                format!(
                    "{indent}  k{n} = load k[m + {}]\n{indent}  s{n} <- add(s{n}, k{n}) over m\n",
                    8 * n
                )
            };
            format!(
                "{indent}for m in 0..8:\n{}",
                (0..4).map(sum).collect::<String>()
            )
        };
        let chunks = |ahead: &str, inside: &str| {
            format!(
                "{ahead}for t in 0..32:
{inside}  x = load q[t]
  p0 = x * s0
  p1 = x * s1
  p2 = x * s2
  p3 = x * s3
  v = select:
    p0 when t < 8
    p1 when t < 16
    p2 when t < 24
    p3 when true
  out[t] = v"
            )
        };
        let seen = normal(&chunks("", &sums("  ")));
        assert!(!seen.contains("select"), "{seen}");
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
        // The one sum is read at the quotient of the joined coordinate, which every chunk's rows share: it is
        // repeated work, a subroutine over the four chunks.
        assert!(seen.contains("(p0 in 0..4) -> acc0:"), "{seen}");
        assert!(seen.contains("load k[8 * p0 + a0]"), "{seen}");
        assert!(seen.contains("](a0 / 8)"), "{seen}");
        assert_eq!(normal(&chunks(&sums(""), "")), seen);
        // A test that compares the chunk's number, the coordinate's quotient, says the same ranges: one form.
        let by_number = chunks("", &sums("  ")).replace(
            "p0 when t < 8\n    p1 when t < 16\n    p2 when t < 24\n    p3 when true",
            "p2 when 2 == t / 8\n    p0 when 0 == t / 8\n    p3 when 3 == t / 8\n    p1 when true",
        );
        assert_eq!(normal(&by_number), seen);
    }

    #[test]
    fn a_merged_branch_takes_no_point_from_a_branch_between_its_copies() {
        // `other` takes rows four to seven ahead of the copy that tests the same rows, which no point reaches: the
        // copies at rows eight on are one body, and rows four to seven keep the other value.
        let seen = normal(
            "for t in 0..16:
  a = load A[t]
  b = load B[t]
  c = exp(a)
  d = log(b)
  let f32 zero = 0.0
  v = select:
    c when 12 <= t
    d when 4 <= t && t < 8
    c when 4 <= t && t < 8
    c when 8 <= t && t < 12
    zero when true
  out[t] = v",
        );
        assert!(seen.contains("when a0 - 3 > 0 && a0 - 8 < 0"), "{seen}");
        assert_eq!(seen.matches(" when ").count(), 3, "{seen}");
        assert_eq!(seen.matches("log(").count(), 1, "{seen}");
    }

    /// A walk over four chunks whose output reads the state a chunk back. The first chunk reads the zero the walk
    /// starts from, which a trace writes as a number: `first` is what that chunk multiplies its input by.
    fn walk(first: &str) -> String {
        let chunk = |n: usize| {
            format!(
                "    q{n} = load q[({n} == c ? i : 0) + {}]
    s{n} = call S[a](({n} == c ? c : 1) - 1, {n} == c ? i : 0)
    p{n} = q{n} * s{n}
",
                8 * n
            )
        };
        format!(
            "sub S(t in 0..3, i in 0..8) -> s seed 0.0:
  x = load a[8 * t + i]
  back = recur(t - 1, i)
  s = x + back
for c in 0..4:
  for i in 0..8:
    q0 = load q[c < 1 ? i : 0]
    {first}
    p0 = q0 * z0
{}{}{}    v = select:
      p1 when 1 == c
      p2 when 2 == c
      p3 when 3 <= c
      p0 when true
    out[c, i] = v",
            chunk(1),
            chunk(2),
            chunk(3)
        )
    }

    #[test]
    fn an_edge_branch_joins_the_copies_where_it_is_their_body_at_its_place() {
        // The first chunk multiplies by the zero the state starts from: the others' body there, with the state
        // before its first step written as its seed, is the same kernel, and the select goes.
        let seen = normal(&walk("let f32 z0 = 0.0"));
        assert!(!seen.contains("select"), "{seen}");
        assert!(seen.contains("](a0 - 1, a1)"), "{seen}");
        // A first chunk that starts from anything else is another kernel, and stays a branch.
        let other = normal(&walk("let f32 z0 = 1.0"));
        assert_eq!(other.matches(" when ").count(), 2, "{other}");
    }

    #[test]
    fn a_range_stands_for_a_guard_only_where_its_totals_start_from_a_number() {
        // Where the guard fails the product is nothing either way, but the maximum over a range that takes no trip
        // there is its start, minus infinity, and the product there would be no number: the maximum keeps its whole
        // axis. A sum starts from zero, and its range does stand for the guard.
        let guarded = |op: &str| {
            normal(&format!(
                "
for i in 0..4:
  for k in 0..2:
    f32 x = load X[k]
    t <- {op}(t, x) over k
  let f32 z = 0.0
  g = select:
    t when 0 < i / 2
    z when true
  f32 w = load W[0]
  f32 u = load W[i / 2]
  f32 d = w - u
  f32 v = g * d
  O[i] = v
"
            ))
        };
        let maximum = guarded("maximum");
        assert!(!maximum.contains("0..2 * "), "{maximum}");
        let sum = guarded("add");
        assert!(sum.contains("0..2 * "), "{sum}");
    }

    #[test]
    fn the_side_of_an_inner_choice_the_outer_one_gives_anyway_is_the_last() {
        let choice = |inner: &str| {
            let given = format!(
                "
for i in 0..8:
  for j in 0..8:
    n = load N[j]
    new = exp(n)
    old = load X[i, j]
    inner = select:
{inner}
    v = select:
      inner when i == 7
      old when true
    out[i, j] = v
"
            );
            text(&crate::normalize::normalize_body(&body(&given)).unwrap())
        };
        let one = choice("      new when j < 7\n      old when true");
        assert!(one.contains("v0 when a0 - 7 == 0 && a1 - 7 < 0"), "{one}");
        // A test is spelled without the range: the last column and the columns before it are two tests.
        let last = choice("      old when j == 7\n      new when true");
        assert!(
            last.contains("v0 when a0 - 7 == 0 && a1 - 7 != 0"),
            "{last}"
        );
        assert_eq!(choice("      new when j != 7\n      old when true"), last);
        let first = choice("      new when 0 < j\n      old when true");
        assert!(first.contains("v0 when a0 - 7 == 0 && a1 > 0"), "{first}");
    }

    /// Two branches that bind one value are one where their tests together are one range: a diagonal and the cells
    /// below it, two quadrants, two ranges that overlap, a band in two parts, ends that are coordinates, a range that
    /// holds no point, and pieces of a square that are one only taken in an order other than the written one. A branch
    /// between them that binds another value and may hold a point of the later one keeps them apart. Two ranges with a
    /// row between, a corner left out, and a square in five pieces no two of which are a range, stay apart.
    #[test]
    fn two_ranges_that_together_are_one_range_are_one() {
        let chosen = |n: usize, tests: &str| {
            normal(&format!(
                "for i in 0..{n}:\n  for j in 0..{n}:\n    x = load X[i, j]\n    y = load Y[i, j]\n    v = select:\n{tests}      y when true\n    O[i, j] = v"
            ))
        };
        let of = |tests: &[&str]| {
            tests
                .iter()
                .map(|test| format!("      x when {test}\n"))
                .collect::<String>()
        };
        let one: [(usize, &[&str], &str); 10] = [
            (4, &["i < j", "i == j"], "i <= j"),
            (4, &["i < 2 && j < 2", "i < 2 && 2 <= j"], "i < 2"),
            (4, &["i < 3 && j < 2", "1 <= i && j < 2"], "j < 2"),
            (
                6,
                &["i <= j && j < i + 1", "i + 1 <= j && j < i + 3"],
                "i <= j && j < i + 3",
            ),
            (6, &["j < i", "i <= j && j < i + 2"], "j < i + 2"),
            (4, &["i < 2", "j < i && i < j"], "i < 2"),
            (4, &["i < 2", "4 <= i"], "i < 2"),
            (4, &["i == 1", "i == 0", "i == 2"], "i < 3"),
            (
                2,
                &["i == 0 && j == 0", "i == 1", "i == 0 && j == 1"],
                "true",
            ),
            (
                3,
                &["i == 0 && j == 0", "1 <= i && j < 2", "i == 0 && j == 1"],
                "j < 2",
            ),
        ];
        for (n, parts, whole) in one {
            assert_eq!(chosen(n, &of(parts)), chosen(n, &of(&[whole])), "{parts:?}");
        }
        let between = "      x when i < 2\n      y when i == 2 && j == 0\n      x when 2 <= i\n";
        let kept = chosen(4, between);
        assert_eq!(kept.matches("in0 when").count(), 2, "{kept}");
        let pinwheel = [
            "i == 0 && j < 2",
            "i < 2 && j == 2",
            "i == 2 && 1 <= j",
            "1 <= i && j == 0",
            "i == 1 && j == 1",
        ];
        let apart: [(usize, &[&str], usize); 5] = [
            (4, &["i < 1", "2 <= i"], 2),
            (4, &["i < 2", "j < 2"], 2),
            (4, &["i < 2 && j < 1", "i < 2 && 2 <= j"], 2),
            (4, &["i < 2", "2 <= i && j < 3"], 2),
            (3, &pinwheel, 5),
        ];
        for (n, parts, branches) in apart {
            let kept = chosen(n, &of(parts));
            assert_eq!(kept.matches("in0 when").count(), branches, "{kept}");
        }
    }
}
