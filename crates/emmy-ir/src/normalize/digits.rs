//! The digits of a loop: a coordinate read through a quotient or a remainder by a number is cut into the loops of
//! its digits, and every index that read it is affine in them.
//!
//! A loop of 8 read at `h / 4` and at `h % 4` is a loop of 2 around a loop of 4: the quotient is the outer
//! coordinate, the remainder the inner one, and the loop itself is `4 * a0 + a1`. Loops that are read together as
//! one coordinate, `3 * a + b` with `b` over three values, are one loop, so the digits a nest has are read off the
//! flat coordinate alone and not off how the nest was given: loops read only together stay one loop, and a nest cut
//! one way is cut the way its reads say.
//!
//! The divisors a coordinate is read by are taken from the least. Each that is a multiple of the one before it, and
//! divides the extent, is a digit boundary: `h / 4` and `h / 2` of a loop of 8 give three digits of 2. One that does
//! not nest in those keeps its quotient, which is then a quotient of the digits: `h / 3` beside `h / 2`.
//!
//! The cut takes a division out of every trip and adds no work, so it decides nothing: it is a canonical form like
//! the fold of a constant. It is the last step of the normal form, taken once the rule for what is a subroutine has
//! settled: the rule reads a quotient of a coordinate as its digit wherever it stands ([`super::solve`]), so it
//! waits for no loop to be cut, and this step writes the kernel's own loops as the rule read them.
//!
//! The coordinates a value reads are cut by the same rule where a subroutine is made of it ([`super::solve`]): what
//! the value passes for a parameter is then a sum of digits, and no quotient of a coordinate.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::axes::{free, free_chain};
use super::{extend_simplify_ctx, with_bodies};
use crate::axis::{Axis, Dim, SYMBOLIC_AXIS_HI};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Digits, Expression, Interval, QuasiAffine, SimplifyCtx, Term, affine_form};
use crate::statement::{Loop, Statement};
use crate::{Name, Result};

/// PROTOTYPE: the opposite form. The loops of a nest are one loop, and a read of one of them alone is a quotient or a
/// remainder of it; no loop is cut into its digits.
const FLAT: bool = true;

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

/// The number a sum that takes each name by `terms` takes `inner` by, where it reads `outer` and `inner` together as
/// one coordinate: they are its two digits ([`Digits::scaled`]), `outer` taken by the extent of `inner` times that.
fn together(terms: &BTreeMap<Name, i64>, outer: Walk, inner: Walk) -> Option<i64> {
    let extent = |name: Name| {
        let held = [outer, inner].into_iter().find(|held| held.0 == name);
        held.map(|held| held.1)
    };
    match Digits::scaled(terms, &extent)?[..] {
        [low, high] if low.name == inner.0 && high.name == outer.0 => Some(low.by),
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

/// The numbers `e` divides the coordinate `name` by, or takes its remainder by, into `out`: the divisor of each
/// quotient of the coordinate alone that the quasi-affine sum of `e` holds, read under the ranges `ctx`. A remainder
/// is its quotient there, and a digit, `(x / 4) % 2`, the quotients by 4 and by 8, so the coordinate is cut at both
/// ends of the digit at once. A quotient of the coordinate and a number, `(x + 1) / 4`, is no digit of it.
pub(super) fn divisors_in(e: &Expression, name: Name, ctx: &SimplifyCtx, out: &mut BTreeSet<i64>) {
    fn held(sum: &QuasiAffine, name: Name, ctx: &SimplifyCtx, out: &mut BTreeSet<i64>) {
        for term in sum.terms.keys() {
            match term {
                Term::Name(_) => {}
                Term::Quotient(of, by) => {
                    let alone = of.constant == 0
                        && of.terms.len() == 1
                        && of.terms.get(&Term::Name(name)) == Some(&1);
                    if alone {
                        out.insert(*by);
                    }
                    held(of, name, ctx, out);
                }
                Term::Other(_) => {
                    for child in term.expression().children() {
                        divisors_in(&child, name, ctx, out);
                    }
                }
            }
        }
    }
    match QuasiAffine::with_others(e, ctx) {
        Some(sum) => held(&sum, name, ctx, out),
        None => (e.children().iter()).for_each(|child| divisors_in(child, name, ctx, out)),
    }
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

/// The extents of the digits a coordinate of `extent` values read by `divisors` is cut into, the most significant
/// first: one extent where no divisor cuts it. With `short` a divisor that does not divide the extent cuts it too,
/// and the last block is short: a loop runs whole blocks, and what a value reads of a coordinate need not.
pub(super) fn digits_of(extent: i64, divisors: &BTreeSet<i64>, short: bool) -> Vec<i64> {
    let mut kept: Vec<i64> = Vec::new();
    for by in divisors {
        let nests = kept.last().is_none_or(|last| by % last == 0);
        if *by < extent && (short || extent % by == 0) && nests {
            kept.push(*by);
        }
    }
    let mut digits = Vec::with_capacity(kept.len() + 1);
    let mut of = extent;
    for by in kept.iter().rev() {
        digits.push((of + by - 1) / by);
        of = *by;
    }
    digits.push(of);
    digits
}

/// The coordinate `name` in digits of the extents `extents`, the most significant first, each named after it: the
/// coordinate is their sum.
pub(super) fn spelled(name: Name, extents: &[i64]) -> Option<Digits> {
    let named = |(place, extent): (usize, &i64)| (Name::new(&format!("{name}_d{place}")), *extent);
    Digits::spelled(extents.iter().enumerate().map(named))
}

/// The coordinate `name` of `extent` values in the digits the divisors `by` cut it into ([`digits_of`]), each named
/// after it ([`spelled`]); `None` where they leave it whole.
pub(super) fn cut(name: Name, extent: i64, by: &BTreeSet<i64>, short: bool) -> Option<Digits> {
    let extents = digits_of(extent, by, short);
    (extents.len() > 1)
        .then(|| spelled(name, &extents))
        .flatten()
}

/// Expressions read with their coordinates in digits ([`in_their_digits`]): what each holds then, the ranges they
/// stand under with those of the digits, and the digits of each coordinate that was cut.
pub(super) struct InDigits {
    pub held: Vec<Expression>,
    pub ctx: SimplifyCtx,
    pub cut: BTreeMap<Name, Digits>,
}

impl InDigits {
    /// What each digit is of the coordinate it was cut from: the quotient by what the digit is taken by, and of
    /// that what the digit's values leave.
    pub fn back(&self) -> HashMap<Name, Expression> {
        let (binary, int) = (Expression::binary, Expression::int);
        let digits =
            (self.cut.iter()).flat_map(|(name, cut)| cut.iter().map(move |digit| (name, digit)));
        digits
            .map(|(name, digit)| {
                let over = binary(Operation::Divide, Expression::var(name), int(digit.by));
                let left = binary(Operation::Remainder, over, int(digit.extent));
                (digit.name, left)
            })
            .collect()
    }
}

/// What `read` holds, with each coordinate it reads through a quotient or a remainder by a number in its digits, as
/// the loops of a nest are ([`digits_of`]): it is then a sum of them and no quotient, `x / 8` the block and `x / 4`
/// twice the block and the half of it. With `short` a coordinate the divisor does not divide is cut all the same,
/// its last block short. This is the one way a place is read in its digits: the solver reads every place of a table
/// so, and a nest the loops another nest may share.
pub(super) fn in_their_digits(read: &[Expression], ctx: &SimplifyCtx, short: bool) -> InDigits {
    let (mut ctx, mut at, mut found) = (ctx.clone(), HashMap::new(), BTreeMap::new());
    let names: BTreeSet<Name> = read.iter().flat_map(|held| held.free_vars()).collect();
    for name in names {
        let mut by = BTreeSet::new();
        (read.iter()).for_each(|held| divisors_in(held, name, &ctx, &mut by));
        // A coordinate of a symbolic axis has no digits: its range ends at no number.
        let counted = |range: &&Interval| range.lo == 0 && range.hi < SYMBOLIC_AXIS_HI;
        let Some(range) = ctx.ranges.get(&name).filter(counted) else {
            continue;
        };
        let Some(digits) = cut(name, range.hi as i64 + 1, &by, short) else {
            continue;
        };
        for digit in digits.iter() {
            let range = Interval::new(0, i128::from(digit.extent) - 1);
            ctx = ctx.extend(&digit.name, range, None);
        }
        at.insert(name, digits.sum().expression());
        found.insert(name, digits);
    }
    let held = read.iter().map(|held| {
        let made = held.substitute(&at);
        made.simplify(&ctx).unwrap_or(made)
    });
    InDigits {
        held: held.collect(),
        ctx,
        cut: found,
    }
}

/// The nest `outer` heads with each of its coordinates in its digits; `None` where it stands so already.
fn in_digits(outer: &Loop, ctx: &SimplifyCtx) -> Result<Option<Arc<Statement>>> {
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
    // The digits each coordinate was given in, the most significant first: those of the loops read together as it.
    let mut members: Vec<Vec<i64>> = loops.iter().map(|walked| vec![walked.extent]).collect();
    let mut terminal = given.clone();
    let (mut rest, mut one) = (false, false);
    // Loops read together as one coordinate are one loop.
    'joined: loop {
        for outer in 0..loops.len() {
            for inner in (0..loops.len()).filter(|inner| *inner != outer) {
                let (high, low) = (&loops[outer], &loops[inner]);
                let (a, b) = (&high.held.axis, &low.held.axis);
                // PROTOTYPE: loops read together are joined first, in the order their reads say; then every loop
                // left with the one inside it.
                let adjacent = FLAT && rest && inner == outer + 1;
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
                let digits = members[inner].clone();
                members[outer].extend(digits);
                members.remove(inner);
                one = true;
                continue 'joined;
            }
        }
        if FLAT && !rest {
            rest = true;
            continue 'joined;
        }
        break;
    }
    if FLAT {
        if !one {
            return Ok(None);
        }
        let made = (loops.iter().rev()).fold(terminal, |body, walked| walked.held.around(body));
        return Ok(Some(made.stmts()[0].clone()));
    }
    // Each coordinate is cut into the digits its reads say. A nest that stands in those digits as it was given is
    // left as it is: the loops it was given as are its digits.
    let ranges = under(&loops);
    let digits: Vec<Vec<i64>> = (loops.iter())
        .map(|walked| {
            let by = divisors(&terminal, walked.held.axis.name, &ranges);
            digits_of(walked.extent, &by, false)
        })
        .collect();
    if digits == members {
        return Ok(None);
    }
    let mut nest: Vec<Walked> = Vec::with_capacity(loops.len());
    let mut at: HashMap<Name, Expression> = HashMap::new();
    for (walked, digits) in loops.iter().zip(&digits) {
        if digits.len() == 1 {
            nest.push(walked.clone());
            continue;
        }
        let name = walked.held.axis.name;
        let Some(cut) = spelled(name, digits) else {
            return Ok(None);
        };
        for digit in cut.iter().rev() {
            let axis = Axis::new(&digit.name, Dim::static_(digit.extent), None);
            let held = Loop {
                axis,
                ..walked.held.clone()
            };
            let extent = digit.extent;
            nest.push(Walked { held, extent });
        }
        at.insert(name, cut.sum().expression());
    }
    let body = with_expressions_simplified(&terminal, &under(&nest), &|e| e.substitute(&at))?;
    let made = nest
        .iter()
        .rev()
        .fold(body, |body, walked| walked.held.around(body));
    Ok(Some(made.stmts()[0].clone()))
}

/// `outer`, a loop that folds over itself and the one loop it holds, as one loop where the two are read only
/// together as one coordinate: every reduction of the inner loop folds over both, and no read of either is left
/// that is not the one coordinate. `None` where they are not.
fn folded_together(outer: &Loop, ctx: &SimplifyCtx) -> Result<Option<Arc<Statement>>> {
    let [only] = outer.body.stmts() else {
        return Ok(None);
    };
    let Statement::Loop(inner) = &**only else {
        return Ok(None);
    };
    let whole = |l: &Loop| l.range.is_none() && l.step.is_none() && !l.unroll && !l.unrolled;
    let (a, b) = (outer.axis.name, inner.axis.name);
    let extents = [outer, inner].map(|held| held.axis.extent.as_static());
    let [Some(taken), Some(extent)] = extents else {
        return Ok(None);
    };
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
        || (!FLAT && !read_together(&inner.body, (a, taken), (b, extent)))
    {
        return Ok(None);
    }
    let made = match FLAT {
        true => joined(&inner.body, &outer.axis, &inner.axis, ctx)?,
        false => joined_whole(&inner.body, &outer.axis, &inner.axis, ctx)?,
    };
    let Some((read, axis)) = made else {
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

/// `body` with every nest of free loops over the digits of its coordinates ([`in_digits`]), and every two loops a
/// reduction folds over that are read only together one loop ([`folded_together`]). `ctx` are the ranges of the
/// coordinates around it.
pub fn loops_in_their_digits(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let stmts: Result<Vec<Arc<Statement>>> = (body.stmts().iter())
        .map(|stmt| {
            let Statement::Loop(l) = &**stmt else {
                return Ok(stmt.clone());
            };
            if free(l)
                && let Some(made) = in_digits(l, ctx)?
            {
                return Ok(made);
            }
            if let Some(made) = folded_together(l, ctx)? {
                return Ok(made);
            }
            let inner = loops_in_their_digits(&l.body, &extend_simplify_ctx(ctx, &l.axis))?;
            Ok(match inner.ptr_eq(&l.body) {
                true => stmt.clone(),
                false => with_bodies(stmt, vec![inner]),
            })
        })
        .collect();
    Ok(body.rebuilt(stmts?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Interval, parse};

    /// A coordinate is cut where the quasi-affine sum of an index divides it alone: at both ends of a digit, under
    /// a whole multiple that left the quotient, and inside a choice. A quotient of the coordinate and a number, or
    /// of a multiple of it, is no digit of it.
    #[test]
    fn the_divisors_of_a_coordinate_are_those_of_its_quotients_alone() {
        let ctx = SimplifyCtx::empty()
            .extend("x", Interval::new(0, 63), None)
            .extend("y", Interval::new(0, 3), None);
        for (index, by) in [
            ("x / 4 % 2", &[4, 8][..]),
            ("x % 8 + x / 2", &[2, 8]),
            ("(8 * y + x) / 4", &[4]),
            ("(x + 16) / 8", &[8]),
            ("x / 4 < 2 ? x / 2 : 0", &[2, 4]),
            ("(x + 1) / 4", &[]),
            ("3 * x / 8", &[]),
            ("y / 4", &[]),
        ] {
            let mut found = BTreeSet::new();
            divisors_in(&parse(index).unwrap(), Name::new("x"), &ctx, &mut found);
            assert_eq!(found.into_iter().collect::<Vec<_>>(), by, "{index}");
        }
    }
}
