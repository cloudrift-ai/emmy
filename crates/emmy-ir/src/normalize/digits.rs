//! The loops of a nest as one loop: a nest of free loops walks one coordinate, and a read of one of its loops alone is
//! a quotient or a remainder of that coordinate.
//!
//! A loop of 2 around a loop of 4 is a loop of 8: the outer coordinate is `h / 4` and the inner one `h % 4`. Loops
//! that an index reads together as one coordinate, `3 * a + b` with `b` over three values, are joined first and in
//! the order the read says, so that index reads the loop itself; then every loop left is joined with the one inside
//! it.
//!
//! Whether names are read together as one number is asked of the solver ([`one_number`]): the sum that reads them is
//! one argument at one place, and they are one number where the solver gives them one parameter.
//!
//! The join is the last step of the normal form, taken once the rule for what is a subroutine has settled: the rule
//! reads a quotient of a coordinate as its digit wherever it stands ([`crate::solver`]), so it waits for no loop to
//! be joined, and this step writes the kernel's own loops.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::axes::{free, free_chain};
use super::{extend_simplify_ctx, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, Digits, Expression, Interval, SimplifyCtx, affine_form};
use crate::solver::digits::{cut, divisors_in};
use crate::solver::solve;
use crate::statement::{Loop, Statement};
use crate::{Name, Result};

/// One coordinate a nest walks: its loop, and its extent.
#[derive(Clone)]
struct Walked {
    held: Loop,
    extent: i64,
}

/// `body`, the statements of a nest, with `f` applied to each expression of it, and the result simplified under the
/// ranges `ctx`.
pub(super) fn with_expressions_simplified(
    body: &Body,
    ctx: &SimplifyCtx,
    f: &dyn Fn(&Expression) -> Expression,
) -> Result<Body> {
    let mut failed = None;
    let out = body.map(&mut |stmt| {
        Some(vec![Statement::map_expressions(stmt, &mut |e| {
            let made = f(e);
            match made == *e {
                true => made,
                false => made.simplify(ctx).unwrap_or_else(|error| {
                    failed = Some(error);
                    made
                }),
            }
        })])
    });
    match failed {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

/// A coordinate of a nest: its name, and how many values it takes.
pub(super) type Walk = (Name, i64);

/// The names `sum` reads as the digits of one number, the least significant first; `None` where they are none.
/// `extent` says how many values a name takes. The sum is one argument at one place, and the solver ([`solve`]) says
/// its box: the names are one number where they are one parameter that takes every cell of them once, and what the
/// place passes for it is the number they spell ([`Digits::spelled`]) in the order it takes them, forward or back.
pub(super) fn one_number(sum: &Affine, extent: &dyn Fn(Name) -> Option<i64>) -> Option<Digits> {
    let (mut ctx, mut cells) = (SimplifyCtx::empty(), 1u128);
    for name in sum.terms.keys() {
        let extent = extent(*name).filter(|extent| *extent >= 1)?;
        ctx = ctx.extend(name, Interval::new(0, i128::from(extent) - 1), None);
        cells = cells.checked_mul(u128::try_from(extent).ok()?)?;
    }
    let solved = solve(&[vec![sum.expression()]], &[&ctx], &|_| false)?;
    let ([side], [passed]) = (&solved.sides[..], &solved.passed[0][..]) else {
        return None;
    };
    let passed = Affine::of(passed, &|_| true)?;
    let mut named: Vec<(Name, i64)> = (passed.terms.keys())
        .map(|name| Some((*name, extent(*name)?)))
        .collect::<Option<_>>()?;
    named.sort_by_key(|(name, _)| Reverse(passed.terms[name].unsigned_abs()));
    let digits = Digits::spelled(named)?;
    let least = passed.terms[&digits.first()?.name];
    let spelled = (digits.iter())
        .all(|digit| digit.by.checked_mul(least) == passed.terms.get(&digit.name).copied());
    (*side == cells && spelled).then_some(digits)
}

/// [`one_number`] where the sum is the number itself, which adds no number and takes its least digit once.
pub(super) fn number_itself(sum: &Affine, extent: &dyn Fn(Name) -> Option<i64>) -> Option<Digits> {
    one_number(sum, extent).filter(|digits| digits.sum() == *sum)
}

/// The number a sum that takes each name by `terms` takes `inner` by, where it reads `outer` and `inner` together as
/// one coordinate: they are the two digits of one number ([`one_number`]), `outer` over `inner`.
fn together(terms: &BTreeMap<Name, i64>, outer: Walk, inner: Walk) -> Option<i64> {
    let extent = |name: Name| {
        let held = [outer, inner].into_iter().find(|held| held.0 == name);
        held.map(|held| held.1)
    };
    let sum = Affine {
        terms: terms.clone(),
        constant: 0,
    };
    match one_number(&sum, &extent)?[..] {
        [low, high] if low.name == inner.0 && high.name == outer.0 => terms.get(&low.name).copied(),
        _ => None,
    }
}

/// Whether some expression of `body` reads `outer` and `inner` together as one coordinate ([`together`]).
pub(super) fn read_together(body: &Body, outer: Walk, inner: Walk) -> bool {
    fn within(e: &Expression, outer: Walk, inner: Walk) -> bool {
        let both = affine_form(e, &|name| name == outer.0 || name == inner.0)
            .is_some_and(|(_, terms)| together(&terms, outer, inner).is_some());
        both || (e.children().iter()).any(|child| within(child, outer, inner))
    }
    body.iter_stmts()
        .iter()
        .any(|stmt| (stmt.own_expressions().iter()).any(|e| within(e, outer, inner)))
}

/// `e` with the coordinates `outer` and `inner` read as the one coordinate `flat`, which is `outer` by the extent of
/// `inner` and `inner`: a sum that takes them so reads `flat`, and any other read of one of them its quotient or
/// what that leaves.
fn as_one(e: &Expression, outer: Walk, inner: Walk, flat: Name) -> Expression {
    let (a, b) = (outer.0, inner.0);
    let reads = |e: &Expression| e.reads(a) || e.reads(b);
    if !reads(e) {
        return e.clone();
    }
    let one = Expression::var(&flat);
    let part = |op: Operation| Expression::binary(op, one.clone(), Expression::int(inner.1));
    let times = |held: Expression, by: i64| {
        Expression::binary(Operation::Multiply, Expression::int(by), held)
    };
    match affine_form(e, &|name| name == a || name == b) {
        Some((anchor, terms)) => {
            let terms = match together(&terms, outer, inner) {
                Some(by) => vec![times(one.clone(), by)],
                None => {
                    let taken = |name: Name| terms.get(&name).copied().unwrap_or(0);
                    let parts = [
                        (taken(a), part(Operation::Divide)),
                        (taken(b), part(Operation::Remainder)),
                    ];
                    let held = parts.into_iter().filter(|(by, _)| *by != 0);
                    held.map(|(by, part)| times(part, by)).collect()
                }
            };
            terms.into_iter().fold(anchor, |sum, term| {
                Expression::binary(Operation::Add, sum, term)
            })
        }
        None => e.map_children(&mut |child| as_one(child, outer, inner, flat)),
    }
}

/// `body` with the coordinates of `outer` and `inner` read as the one coordinate they are together ([`as_one`]), and
/// that coordinate; `None` where one of them has no static extent. `ctx` are the ranges around the two.
fn joined(
    body: &Body,
    outer: &Axis,
    inner: &Axis,
    ctx: &SimplifyCtx,
) -> Result<Option<(Body, Arc<Axis>)>> {
    let (a, b) = (outer.name, inner.name);
    let (Some(taken), Some(by)) = (outer.extent.as_static(), inner.extent.as_static()) else {
        return Ok(None);
    };
    let flat = Name::new(&format!("{a}_{b}"));
    let axis = Axis::new(&flat, Dim::static_(taken * by), None);
    let ctx = extend_simplify_ctx(ctx, &axis);
    let read = with_expressions_simplified(body, &ctx, &|e| as_one(e, (a, taken), (b, by), flat))?;
    Ok(Some((read, axis)))
}

/// [`joined`] where the two are read only together: `None` too where a read takes the one coordinate apart again.
pub(super) fn joined_whole(
    body: &Body,
    outer: &Axis,
    inner: &Axis,
    ctx: &SimplifyCtx,
) -> Result<Option<(Body, Arc<Axis>)>> {
    let whole = |(read, axis): &(Body, Arc<Axis>)| {
        divisors(read, axis.name, &extend_simplify_ctx(ctx, axis)).is_empty()
    };
    Ok(joined(body, outer, inner, ctx)?.filter(whole))
}

/// The numbers the statements of `body` divide the coordinate `name` by, or take its remainder by.
pub(super) fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx) -> BTreeSet<i64> {
    let mut out = BTreeSet::new();
    for stmt in body.iter_stmts() {
        for e in stmt.own_expressions() {
            divisors_in(&e, name, ctx, &mut out);
        }
    }
    out
}

/// The nest `outer` heads as one loop; `None` where it is one already, or stays as it is.
fn as_one_loop(outer: &Loop, ctx: &SimplifyCtx) -> Result<Option<Arc<Statement>>> {
    let (chain, given) = free_chain(outer);
    let walked: Option<Vec<Walked>> = (chain.iter())
        .map(|held| {
            let (held, extent) = (held.clone(), held.axis.extent.as_static()?);
            Some(Walked { held, extent })
        })
        .collect();
    let Some(mut loops) = walked else {
        return Ok(None);
    };
    // A nest that reads its own store back along a loop runs that loop's rounds in order, and is left as it is.
    if chain.iter().any(|held| given.reads_back(&held.axis.name)) {
        return Ok(None);
    }
    let under = |loops: &[Walked]| {
        (loops.iter()).fold(ctx.clone(), |ctx, walked| {
            extend_simplify_ctx(&ctx, &walked.held.axis)
        })
    };
    let mut terminal = given.clone();
    // Loops read together are joined first, in the order their reads say; then every loop left with the one inside
    // it.
    let mut rest = false;
    'joined: loop {
        for outer in 0..loops.len() {
            for inner in (0..loops.len()).filter(|inner| *inner != outer) {
                let (high, low) = (&loops[outer], &loops[inner]);
                let (a, b) = (&high.held.axis, &low.held.axis);
                let adjacent = rest && inner == outer + 1;
                if !adjacent
                    && !read_together(&terminal, (a.name, high.extent), (b.name, low.extent))
                {
                    continue;
                }
                let Some((read, axis)) = joined(&terminal, a, b, &under(&loops))? else {
                    continue;
                };
                let extent = high.extent * low.extent;
                let held = Loop {
                    axis,
                    ..high.held.clone()
                };
                terminal = read;
                loops[outer] = Walked { held, extent };
                loops.remove(inner);
                continue 'joined;
            }
        }
        if !rest {
            rest = true;
            continue 'joined;
        }
        break;
    }
    if loops.len() == chain.len() {
        return Ok(None);
    }
    let made = (loops.iter().rev()).fold(terminal, |body, walked| walked.held.around(body));
    Ok(Some(made.stmts()[0].clone()))
}

/// `outer`, a loop that folds over itself and the one loop it holds, as one loop: every reduction of the inner loop
/// folds over both. `None` where they are not so.
fn folded_together(outer: &Loop, ctx: &SimplifyCtx) -> Result<Option<Arc<Statement>>> {
    let [only] = outer.body.stmts() else {
        return Ok(None);
    };
    let Statement::Loop(inner) = &**only else {
        return Ok(None);
    };
    let whole = |l: &Loop| l.range.is_none() && l.step.is_none() && !l.unroll && !l.unrolled;
    let (a, b) = (outer.axis.name, inner.axis.name);
    let both = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Accum(accum) => {
            accum.axes.len() == 2 && [a, b].iter().all(|axis| accum.axes.contains(axis))
        }
        _ => true,
    };
    let folds = inner.body.accums().len();
    if !whole(outer)
        || !whole(inner)
        || inner.seed
        || folds == 0
        || !inner.body.iter_stmts().iter().all(both)
    {
        return Ok(None);
    }
    let Some((read, axis)) = joined(&inner.body, &outer.axis, &inner.axis, ctx)? else {
        return Ok(None);
    };
    let body = read.map(&mut |stmt| {
        Some(vec![match &**stmt {
            Statement::Accum(accum) => Arc::new(Statement::Accum(crate::statement::Accum {
                axes: [axis.name].into(),
                ..accum.clone()
            })),
            _ => stmt.clone(),
        }])
    });
    Ok(Some(Arc::new(Statement::Loop(Loop {
        axis,
        body,
        ..outer.clone()
    }))))
}

/// `body` with every nest of free loops one loop ([`as_one_loop`]), and every two loops a reduction folds over one
/// loop ([`folded_together`]). `ctx` are the ranges of the coordinates around it.
pub fn nests_as_one_loop(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let stmts: Result<Vec<Arc<Statement>>> = (body.stmts().iter())
        .map(|stmt| {
            let Statement::Loop(l) = &**stmt else {
                return Ok(stmt.clone());
            };
            if free(l)
                && let Some(made) = as_one_loop(l, ctx)?
            {
                return Ok(made);
            }
            if let Some(made) = folded_together(l, ctx)? {
                return Ok(made);
            }
            let inner = nests_as_one_loop(&l.body, &extend_simplify_ctx(ctx, &l.axis))?;
            Ok(match inner.ptr_eq(&l.body) {
                true => stmt.clone(),
                false => with_bodies(stmt, vec![inner]),
            })
        })
        .collect();
    Ok(body.rebuilt(stmts?))
}

/// `body` with every free loop over the digits its reads say, the most significant outermost: a loop read through a
/// quotient or a remainder by a number is the loops of its digits, and every read of it is a sum of them. A loop of
/// 8 read at `h / 4` and at `h % 4` is a loop of 2 around a loop of 4.
///
/// The normal form writes a nest of free loops as one loop ([`nests_as_one_loop`]). This is that loop as the nest its
/// reads name, for a reader that reasons in loops: the Tile lift places a kernel by the loops of its grid, and says
/// which block owns a cell by the loop a call names. It is a reading and no part of the normal form: the kernel
/// computes the same cells. A loop whose statements read their own store back along it runs its rounds in order, and
/// stays as it is.
pub fn loops_in_their_digits(body: &Body) -> Result<Body> {
    fn within(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
        let stmts: Result<Vec<Arc<Statement>>> = (body.stmts().iter())
            .map(|stmt| {
                let Statement::Loop(l) = &**stmt else {
                    return Ok(stmt.clone());
                };
                let (name, inside) = (l.axis.name, extend_simplify_ctx(ctx, &l.axis));
                let whole = free(l) && l.axis.window.is_none() && !l.body.reads_back(&name);
                let digits = (l.axis.extent.as_static().filter(|_| whole))
                    .and_then(|extent| cut(name, extent, &divisors(&l.body, name, &inside), false));
                let Some(digits) = digits else {
                    let inner = within(&l.body, &inside)?;
                    return Ok(match inner.ptr_eq(&l.body) {
                        true => stmt.clone(),
                        false => with_bodies(stmt, vec![inner]),
                    });
                };
                let loops: Vec<Loop> = (digits.iter().rev())
                    .map(|digit| Loop {
                        axis: Axis::new(&digit.name, Dim::static_(digit.extent), None),
                        ..l.clone()
                    })
                    .collect();
                let under = (loops.iter()).fold(ctx.clone(), |ctx, held| {
                    extend_simplify_ctx(&ctx, &held.axis)
                });
                let at = [(name, digits.sum().expression())].into();
                let read = with_expressions_simplified(&l.body, &under, &|e| e.substitute(&at))?;
                let made = (loops.iter().rev())
                    .fold(within(&read, &under)?, |body, held| held.around(body));
                Ok(made.stmts()[0].clone())
            })
            .collect();
        Ok(body.rebuilt(stmts?))
    }
    within(body, &SimplifyCtx::empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXTENTS: [(&str, i64); 3] = [("a", 2), ("b", 4), ("c", 8)];

    fn extent(name: Name) -> Option<i64> {
        let held = EXTENTS.iter().find(|(held, _)| Name::from(*held) == name);
        held.map(|(_, extent)| *extent)
    }

    fn sum(text: &str) -> Affine {
        Affine::of(&crate::expr::parse(text).unwrap(), &|_| true).unwrap()
    }

    #[test]
    fn a_sum_with_no_gap_and_no_overlap_is_one_number_in_its_digits() {
        let digits = number_itself(&sum("32 * a + 8 * b + c"), &extent).unwrap();
        let names: Vec<Name> = digits.iter().map(|digit| digit.name).collect();
        assert_eq!(names, ["c", "b", "a"].map(Name::from));
        assert_eq!(digits.extent(), Some(64));
        // A gap, an overlap and a name of no extent are no number; one a number is added to, or taken some whole
        // times, is not the number itself.
        for other in [
            "64 * a + 8 * b + c",
            "16 * a + 8 * b + c",
            "32 * a + 8 * b + d",
        ] {
            assert!(one_number(&sum(other), &extent).is_none(), "{other}");
        }
        for other in ["32 * a + 8 * b + c + 1", "64 * a + 16 * b + 2 * c"] {
            assert!(one_number(&sum(other), &extent).is_some(), "{other}");
            assert!(number_itself(&sum(other), &extent).is_none(), "{other}");
        }
    }

    #[test]
    fn a_number_taken_some_whole_times_back_is_read_in_the_same_digits() {
        let digits = one_number(&sum("0 - 12 * a - 3 * b"), &extent).unwrap();
        let names: Vec<Name> = digits.iter().map(|digit| digit.name).collect();
        assert_eq!(names, ["b", "a"].map(Name::from));
    }

    /// The two loops are one coordinate in the order the sum takes them, whatever it takes the number by.
    #[test]
    fn two_loops_are_read_together_in_the_order_the_sum_says() {
        let terms = |text: &str| sum(text).terms;
        let (a, b) = ((Name::from("a"), 2), (Name::from("b"), 4));
        assert_eq!(together(&terms("12 * a + 3 * b"), a, b), Some(3));
        assert_eq!(together(&terms("12 * a + 3 * b"), b, a), None);
        assert_eq!(together(&terms("3 * a + 2 * b"), a, b), None);
    }
    /// The reader's form of a kernel written as one loop: the nest its reads name.
    fn read_in_digits(given: &str) -> String {
        use crate::normalize::testing::{body, text};
        text(&loops_in_their_digits(&body(given)).unwrap())
    }

    #[test]
    fn a_loop_read_by_quotients_is_the_nest_of_its_digits() {
        let given = "for a in 0..256:
  x = load q[a / 128, a / 8 % 16, a % 8]
  y = load k[a / 128, a / 32 % 4, a % 8]
  v = x * y
  stack[a / 128, a / 32 % 4, a / 8 % 4, a % 8] = v";
        let read = "for a_d0 in 0..2:
  for a_d1 in 0..4:
    for a_d2 in 0..4:
      for a_d3 in 0..8:
        x = load q[a_d0, 4 * a_d1 + a_d2, a_d3]
        y = load k[a_d0, a_d1, a_d3]
        v = x * y
        stack[a_d0, a_d1, a_d2, a_d3] = v";
        assert_eq!(read_in_digits(given), read);
        // The nest stands in its digits, and is read as it is.
        assert_eq!(read_in_digits(read), read);
    }

    #[test]
    fn a_loop_read_whole_and_a_loop_that_folds_stay_one_loop() {
        let whole = "for a in 0..32:
  x = load X[a]
  out[a] = x";
        assert_eq!(read_in_digits(whole), whole);
        let folds = "for i in 0..4:
  for k in 0..32:
    x = load X[i, k / 8, k % 8]
    s <- add(s, x) over k
  out[i] = s";
        assert_eq!(read_in_digits(folds), folds);
    }
}
