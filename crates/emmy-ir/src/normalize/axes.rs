//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, a
//! coordinate (a loop, or a nest of loops read as one) is the loops of the digits its reads need, and an outer
//! free-loop chain takes row-major output storage order.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::definitions::fresh;
use super::outline::sum_of;
use super::{assign, canonicalize_expressions, substituted, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, free_ssa};
use crate::elementwise::Operation;
use crate::expr::simplify::gcd;
use crate::expr::{Affine, Expr, ExprClass, Expression, affine_form};
use crate::field::AxisRef;
use crate::normalize::affine_terms;
use crate::numbering::{Chains, Key, descriptor, digest, role};
use crate::statement::*;
use crate::{Name, Result};

// --- size-one axes ----------------------------------------------------------------------------------------

/// Inline every free loop of extent one, its axis a literal zero.
pub fn drop_size_one_free_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        if let Statement::Loop(l) = &**stmt
            && !l.is_reduce()
            && let Some(only) = l.one_trip()
        {
            return Some(
                l.body
                    .stmts()
                    .iter()
                    .map(|c| at_trip(c, &l.axis.name, &only))
                    .collect(),
            );
        }
        Some(vec![stmt.clone()])
    })
}

/// `stmt` of a loop over `axis` that takes one trip, at the trip `only`: what folds under it folds over its own axes
/// alone.
fn at_trip(stmt: &Arc<Statement>, axis: &Name, only: &Expression) -> Arc<Statement> {
    let stmt = match &**stmt {
        Statement::Accum(a) if a.axes.contains(axis) => {
            let axes = a.axes.iter().filter(|held| *held != axis).copied();
            Arc::new(Statement::Accum(Accum {
                axes: axes.collect(),
                ..a.clone()
            }))
        }
        _ => stmt.clone(),
    };
    let nested = stmt.nested().into_iter();
    let nested: Vec<Body> = nested
        .map(|body| body.map_each(&mut |inner| at_trip(inner, axis, only)))
        .collect();
    let stmt = if nested.is_empty() {
        stmt
    } else {
        with_bodies(&stmt, nested)
    };
    substituted(&stmt, axis, only.clone())
}

/// Whether `stmt` computes or stores values and does nothing else, the reductions inside it among them.
fn computes(stmt: &Statement) -> bool {
    match stmt {
        Statement::Loop(l) => l.body.stmts().iter().all(|inner| computes(inner)),
        Statement::Accum(_) | Statement::Call(_) | Statement::Recur(_) | Statement::Write(_) => {
            true
        }
        _ => stmt.is_pure(),
    }
}

/// Inline a canonical extent-one reduction as its single update, the reductions inside it as they are. The update folds
/// the seed a kernel starts the reduction from into its value, as the loop did (a base names the step's own running
/// value instead), and a read of the accumulator ahead of the update reads the step before, which the one step has none
/// of: the seed, bound by a `Let` the reads ahead are renamed to.
pub fn drop_size_one_reduce_axes(body: &Body) -> Body {
    body.map(&mut |stmt| {
        let Statement::Loop(l) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        if !l.is_reduce() {
            return Some(vec![stmt.clone()]);
        }
        let Some(only) = l.one_trip() else {
            return Some(vec![stmt.clone()]);
        };
        let accums: Vec<&Accum> = l
            .body
            .stmts()
            .iter()
            .filter_map(|m| match &**m {
                Statement::Accum(a) => Some(a),
                _ => None,
            })
            .collect();
        let names: HashSet<&Name> = accums.iter().map(|a| &a.name).collect();
        if names.len() != accums.len() || !l.body.stmts().iter().all(|m| computes(m)) {
            return Some(vec![stmt.clone()]);
        }
        let mut taken = calls::names(&l.body);
        let mut seeds: HashMap<Name, Name> = HashMap::new();
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for a in &accums {
            let read = l.body.stmts().iter().any(|m| {
                !matches!(&**m, Statement::Accum(x) if x.name == a.name)
                    && free_ssa(m).contains(&a.name)
            });
            if !(read || a.base.is_none()) {
                continue;
            }
            let Some(seed) = a.op.seed() else {
                return Some(vec![stmt.clone()]);
            };
            let mut index = 0;
            let bound = loop {
                let candidate = Name::new(&format!("{}__seed{index}", a.name));
                if taken.insert(candidate) {
                    break candidate;
                }
                index += 1;
            };
            seeds.insert(a.name, bound);
            out.push(Arc::new(Statement::Let(Let {
                name: bound,
                value: Expression::float(seed),
                dtype: a.dtype,
            })));
        }
        for member in l.body.stmts() {
            let member = at_trip(member, &l.axis.name, &only);
            let seed = match &*member {
                Statement::Accum(a) => seeds.remove(&a.name),
                _ => None,
            };
            let member = if seeds.is_empty() {
                member
            } else {
                Statement::rename_with(&member, &|name| seeds.get(&name).copied())
            };
            match &*member {
                // The one update folds the value it started from — its base as renamed (the step's own running value,
                // or the seed of a sibling accumulator updated later in the step) or its own bound seed. A seed that IS
                // the op's neutral element (a sum's zero, a product's one) folds away here, whatever the operands'
                // types: the one update is its value, at the accumulator's dtype. A clamped stand-in (a maximum's
                // `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral
                // element.
                Statement::Accum(a) => {
                    let Some(op) = a.op.known() else {
                        return Some(vec![stmt.clone()]);
                    };
                    let combined = match (&a.base, seed) {
                        (Some(base), _) => {
                            Expression::apply(op, vec![Expression::var(base), a.value.clone()])
                        }
                        (None, Some(_))
                            if op.info().neutral.is_some_and(|n| Some(n) == op.seed()) =>
                        {
                            a.value.clone()
                        }
                        (None, Some(seed)) => {
                            Expression::apply(op, vec![Expression::var(&seed), a.value.clone()])
                        }
                        // The first pass bound a seed for every accumulator without a base.
                        (None, None) => return Some(vec![stmt.clone()]),
                    };
                    out.push(assign(&a.name, combined, a.dtype))
                }
                _ => out.push(member),
            }
        }
        Some(out)
    })
}

// --- the digits of a coordinate ----------------------------------------------------------------------------

/// Every coordinate as the loops its reads cut it into, the highest digit outermost: a loop, or a nest of loops that
/// are read as one coordinate, is one coordinate, and its reads cut it where they need it, by a quotient or a remainder
/// (`h / 3`, `h % 3`). The coordinate they spell (`3 * q + r`) stands where it stood, so the quotient folds to the digit
/// above and the remainder to the digits below, and an index reads its loops by sums alone. Loops no read tells apart
/// are one loop. The divisors are taken in one order ([`digits`]), and a read by one not taken keeps its quotient. A loop
/// that walks a range or steps is kept as it is.
pub fn split_coordinates(body: &Body) -> Result<Body> {
    body.try_map(&mut |stmt| {
        Ok(Some(vec![match &**stmt {
            Statement::Loop(l) => over_digits(l)?.unwrap_or_else(|| stmt.clone()),
            _ => stmt.clone(),
        }]))
    })
}

/// The loops from `l` inwards that are one coordinate, the outermost first: a loop over a whole range of trips whose
/// body is values and one loop over a whole range of trips goes on into that loop, where every fold over either is a
/// fold over both.
fn nest_of(l: &Loop) -> Vec<&Loop> {
    let whole = |l: &Loop| {
        l.range.is_none() && l.step.is_none() && l.axis.extent.as_static().is_some_and(|n| n > 0)
    };
    let mut nest = vec![l];
    while let [.., outer] = nest[..] {
        let stmts = outer.body.stmts();
        let mut loops = stmts.iter().filter_map(|stmt| match &**stmt {
            Statement::Loop(inner) => Some(inner),
            _ => None,
        });
        let (Some(inner), None) = (loops.next(), loops.next()) else {
            break;
        };
        let values = stmts.iter().all(|stmt| match &**stmt {
            Statement::Loop(_) | Statement::Call(_) | Statement::Recur(_) => true,
            other => other.is_pure(),
        });
        if !(whole(outer) && whole(inner) && values && inner.seed != inner.is_reduce()) {
            break;
        }
        let mut together = true;
        outer.body.walk(&mut |here| {
            if let Statement::Accum(accum) = &**here.stmt() {
                together &=
                    accum.axes.contains(&outer.axis.name) == accum.axes.contains(&inner.axis.name);
            }
        });
        if !together {
            break;
        }
        nest.push(inner);
    }
    nest
}

/// The coordinate `l` and the loops [`nest_of`] it are, as the loops of its digits; `None` where those are the loops
/// it stands as.
fn over_digits(l: &Loop) -> Result<Option<Arc<Statement>>> {
    if l.range.is_some() || l.step.is_some() {
        return Ok(None);
    }
    let nest = nest_of(l);
    let extents: Vec<i64> = nest
        .iter()
        .filter_map(|l| l.axis.extent.as_static().filter(|n| *n > 0))
        .collect();
    if extents.len() < nest.len() {
        return Ok(None);
    }
    let mut taken = HashSet::new();
    // The nest as one loop over its coordinate, each loop of it the digit of the coordinate its place spells.
    let coordinate = match &nest[..] {
        [] | [_] => l.clone(),
        [.., innermost] => {
            taken = calls::names(&l.body);
            taken.insert(l.axis.name);
            let name = fresh(&l.axis.name, &mut taken);
            let at = Expression::var(&name);
            let names: Vec<Name> = nest.iter().map(|held| held.axis.name).collect();
            let mut stmts = Vec::new();
            for held in &nest[..nest.len() - 1] {
                let own = held.body.stmts().iter();
                stmts.extend(
                    own.filter(|stmt| !matches!(&***stmt, Statement::Loop(_)))
                        .cloned(),
                );
            }
            stmts.extend(innermost.body.stmts().iter().cloned());
            Loop {
                axis: Axis::new(&name, Dim::static_(extents.iter().product()), None),
                body: as_coordinate(&Body::new(stmts), &names, &radix(&extents), &at),
                ..l.clone()
            }
        }
    };
    let (axis, extent) = (coordinate.axis.name, extents.iter().product());
    let (stored, read) = divisors(&coordinate.body, axis, extent);
    let digits =
        digits(extent, stored.into_iter().chain(read)).unwrap_or_else(|| vec![(1, extent)]);
    if digits.iter().map(|(_, n)| *n).eq(extents.iter().copied()) {
        return Ok(None);
    }
    if taken.is_empty() {
        taken = calls::names(&l.body);
        taken.insert(l.axis.name);
    }
    let names: Vec<Name> = digits.iter().map(|_| fresh(&axis, &mut taken)).collect();
    let spelling = spelled(&digits, &names);
    // The coordinate's place in what folds over it is its digits' (the substitution spells them so), and the outermost
    // seeds the fold.
    let folds = coordinate.is_reduce();
    let mut body = coordinate
        .body
        .map_each(&mut |stmt| substituted(stmt, &axis, spelling.clone()));
    for (place, ((_, digit), name)) in digits.iter().zip(&names).enumerate().rev() {
        let seed = match place {
            0 => coordinate.seed,
            _ => !folds,
        };
        let axis = Axis::new(name, Dim::static_(*digit), None);
        body = loop_over(
            axis,
            body,
            &Loop {
                seed,
                ..coordinate.clone()
            },
        );
    }
    Ok(body.stmts().first().cloned())
}

/// The divisors of `extent` that `body` reads the coordinate `name` by, in a quotient or a remainder of a sum of
/// multiples of it or of its digits: `(k * name + rest) / d` reads it by `d` over what `d` shares with `k`, and a
/// digit `name / s % m` in place of `name` by `s` times that, where that cuts the digit. A divisor that does not divide
/// the extent cuts no digit, so it reads nothing. Those of a store's index come apart from those of the reads: a store
/// holds one value per cell, so its index is the loops, and the reads are cut to fit it.
pub(super) fn divisors(body: &Body, name: Name, extent: i64) -> (BTreeSet<i64>, BTreeSet<i64>) {
    use Operation::{Divide, FloorDivide, Remainder};
    let (mut stored, mut read) = (BTreeSet::new(), BTreeSet::new());
    body.walk(&mut |here| {
        let out = match &**here.stmt() {
            Statement::Write(_) => &mut stored,
            _ => &mut read,
        };
        for expression in here.stmt().own_expressions() {
            for term in expression.subterms() {
                let Some((Divide | FloorDivide | Remainder, left, right)) = term.as_binary() else {
                    continue;
                };
                let Some(d) = right.int_literal().filter(|d| *d > 1) else {
                    continue;
                };
                for (k, atom) in affine_terms(left, ExprClass::Index).terms {
                    if let Some((s, m)) = digit_of(&atom, name)
                        && k.fract() == 0.0
                        && let by = d / gcd((k as i64).abs(), d)
                        && m.is_none_or(|m| m % by == 0)
                        && let by = s * by
                        && 1 < by
                        && by < extent
                        && extent % by == 0
                    {
                        out.insert(by);
                    }
                }
            }
        }
    });
    (stored, read)
}

/// The digit of the coordinate `name` that `atom` is, however its quotients and remainders by literals are spelled:
/// `name / s % m` as `(s, Some(m))`, a quotient alone with no `m`, the coordinate itself `(1, None)`. A quotient or a
/// remainder of a digit by a literal that divides its `m` is a digit too: `name % 24 / 4` is `name / 4 % 6`.
fn digit_of(atom: &Expression, name: Name) -> Option<(i64, Option<i64>)> {
    use Operation::{Divide, FloorDivide, Remainder};
    if atom.as_var() == Some(&name) {
        return Some((1, None));
    }
    let (op, inner, by) = atom.as_binary()?;
    let by = by.int_literal().filter(|by| *by > 0)?;
    match (op, digit_of(inner, name)?) {
        (Divide | FloorDivide, (s, m)) if m.is_none_or(|m| m % by == 0) => {
            Some((s * by, m.map(|m| m / by)))
        }
        (Remainder, (s, m)) if m.is_none_or(|m| m % by == 0) => Some((s, Some(by))),
        _ => None,
    }
}

/// The digits of a coordinate, the highest first: the multiple of each and its extent.
pub(crate) type Digits = Vec<(i64, i64)>;

/// The digits a coordinate of `extent` has by `divisors`, taken in their order, or `None` where they cut it into no
/// more than one digit. One that does not nest with those taken, dividing or a multiple of each, cuts nothing; a read
/// by it keeps its quotient. The order is a store's divisors, then the others, each smaller first.
pub(crate) fn digits(extent: i64, divisors: impl IntoIterator<Item = i64>) -> Option<Digits> {
    let mut taken: BTreeSet<i64> = BTreeSet::new();
    for divisor in divisors {
        if 1 < divisor
            && divisor < extent
            && extent % divisor == 0
            && taken.iter().all(|t| divisor % t == 0 || t % divisor == 0)
        {
            taken.insert(divisor);
        }
    }
    let mut out = Vec::with_capacity(taken.len() + 1);
    let mut below = 1;
    for end in taken.into_iter().chain([extent]) {
        out.push((below, end / below));
        below = end;
    }
    out.reverse();
    (out.len() > 1).then_some(out)
}

/// `body` over the coordinate `at` whose digits `digits` are the loops or cells `names`, each of them its digit of it:
/// a sum of them that spells a run of digits is one number of `at` ([`runs_folded`]), and one read alone is its digit.
/// Nothing is simplified, so a body of any size is read at once.
pub(super) fn as_coordinate(
    body: &Body,
    names: &[Name],
    digits: &[(i64, i64)],
    at: &Expression,
) -> Body {
    let sigma: HashMap<Name, Expression> = names
        .iter()
        .copied()
        .zip(digit_values(at, digits))
        .collect();
    let fold = &mut |e: &Expression| runs_folded(e, names, digits, at);
    body.map_stmts(&mut |stmt| Some(Statement::map_expressions(stmt, fold)))
        .map_each(&mut |stmt| Statement::substitute(stmt, &sigma))
}

/// `e` with each sum of the loops `names`, the digits `digits` of the coordinate `at`, that spells a run of them as
/// one number written as that number: `6 * a + 2 * b` over loops of 2 and 3 is `2 * (at / 1 % 6)`, read as `2 * at`.
/// A loop the sum holds alone stays its name.
fn runs_folded(
    e: &Expression,
    names: &[Name],
    digits: &[(i64, i64)],
    at: &Expression,
) -> Expression {
    let form = affine_terms(e, ExprClass::Index);
    let place = |atom: &Expression| {
        atom.as_var()
            .and_then(|name| names.iter().position(|held| held == name))
    };
    if form.float
        || form
            .terms
            .iter()
            .all(|(k, atom)| k.fract() != 0.0 || place(atom).is_none())
    {
        return e.map_children(&mut |child| runs_folded(child, names, digits, at));
    }
    let mut scales = vec![0; names.len()];
    let mut terms = Vec::new();
    for (k, atom) in form.terms {
        match place(&atom).filter(|_| k.fract() == 0.0) {
            Some(held) => scales[held] += k as i64,
            None => terms.push((k as i64, runs_folded(&atom, names, digits, at))),
        }
    }
    let mut first = 0;
    while first < names.len() {
        let mut last = first;
        while last + 1 < names.len()
            && scales[last] != 0
            && scales[last] == scales[last + 1] * digits[last + 1].1
        {
            last += 1;
        }
        let (multiple, span) = (
            digits[last].0,
            digits[first].0 * digits[first].1 / digits[last].0,
        );
        match (scales[first], first == last) {
            (0, _) => {}
            (k, true) => terms.push((k, Expression::var(&names[first]))),
            (_, false) => {
                let mut digit = at.clone();
                if multiple > 1 {
                    digit = Expression::binary(Operation::Divide, digit, Expression::int(multiple));
                }
                if first > 0 {
                    digit = Expression::binary(Operation::Remainder, digit, Expression::int(span));
                }
                terms.push((scales[last], digit));
            }
        }
        first = last + 1;
    }
    sum_of(terms, form.offset as i64)
}

/// The digits of a coordinate whose digits have `extents`, the highest first: each multiple is the product of the
/// extents below it.
pub(crate) fn radix(extents: &[i64]) -> Digits {
    let mut below = 1;
    let mut out: Digits = (extents.iter().rev())
        .map(|extent| {
            let multiple = below;
            below *= extent;
            (multiple, *extent)
        })
        .collect();
    out.reverse();
    out
}

/// The value of each digit of `coordinate`, the highest first: `coordinate / s % n` for the digit of multiple `s` over
/// `n` values, where the highest takes no `% n` and a multiple of one no `/ s`.
pub(crate) fn digit_values(coordinate: &Expression, digits: &[(i64, i64)]) -> Vec<Expression> {
    let digit = |(at, (multiple, extent)): (usize, &(i64, i64))| {
        let mut digit = match multiple {
            1 => coordinate.clone(),
            _ => Expression::binary(
                Operation::Divide,
                coordinate.clone(),
                Expression::int(*multiple),
            ),
        };
        if at > 0 {
            digit = Expression::binary(Operation::Remainder, digit, Expression::int(*extent));
        }
        digit
    };
    digits.iter().enumerate().map(digit).collect()
}

/// The coordinate its `digits` spell, each under its name.
pub(crate) fn spelled(digits: &[(i64, i64)], names: &[Name]) -> Expression {
    crate::expr::simplify::summed(
        digits
            .iter()
            .zip(names)
            .map(|(&(multiple, _), name)| (multiple, Expression::var(name))),
    )
}

/// The loops `entry`, an index entry, spells as the digits of one coordinate, the highest first, each with its value
/// at the cell `at` of that coordinate: `at / s % n` for the digit of multiple `s` over `n` values, where the highest
/// takes no `% n` and a multiple of one no `/ s`, so a loop the entry names alone is `at` itself. `extent` gives a
/// loop's extent, and `None` for a name that is no loop. `None` where the entry is no such sum: it holds a constant,
/// or a multiple is not the product of the extents of the digits below it.
pub(crate) fn digits_at(
    entry: &Expression,
    extent: &dyn Fn(Name) -> Option<Dim>,
    at: &Expression,
) -> Option<Vec<(Name, Expression)>> {
    let sum = Affine::of(entry, &|name| extent(name).is_some())?;
    let mut terms: Vec<(i64, Name)> = (sum.terms.into_iter())
        .map(|(name, multiple)| (multiple, name))
        .collect();
    terms.sort_by_key(|(multiple, _)| std::cmp::Reverse(*multiple));
    if sum.constant != 0 || terms.is_empty() {
        return None;
    }
    // The highest digit's extent says nothing of where the digits stand.
    let extents: Vec<i64> = (terms.iter().enumerate())
        .map(|(place, (_, name))| match place {
            0 => Some(1),
            _ => extent(*name)?.as_static(),
        })
        .collect::<Option<_>>()?;
    let digits = radix(&extents);
    if !digits
        .iter()
        .zip(&terms)
        .all(|((multiple, _), (held, _))| multiple == held)
    {
        return None;
    }
    Some(
        terms
            .iter()
            .map(|(_, name)| *name)
            .zip(digit_values(at, &digits))
            .collect(),
    )
}

/// The cells of a store at `index` by their axes, `None` for an entry of one position, and what each loop of `around`,
/// the loops around the store, reads of them.
pub(super) type StoredCells = (Vec<Option<Arc<Axis>>>, HashMap<Name, Expression>);

/// The cells a store at `index` fills, the one at entry `i` named `called(i)`. An entry spells a cell by the loops of
/// its digits, one loop where the cell was not cut, and each loop reads its digit of the cell ([`digits_at`]). An
/// error where an entry is neither that nor a constant, or two spell one loop: such a store is not one value a cell.
pub(super) fn stored_cells(
    index: &[Expression],
    around: &[Arc<Axis>],
    called: &dyn Fn(usize) -> Name,
) -> Result<StoredCells> {
    let axis = |name: Name| around.iter().rfind(|axis| axis.name == name);
    let extent = |name: Name| axis(name).map(|axis| axis.extent.clone());
    let mut digit_of: HashMap<Name, Expression> = HashMap::new();
    let mut cells = Vec::with_capacity(index.len());
    for (place, entry) in index.iter().enumerate() {
        if entry.int_literal().is_some() {
            cells.push(None);
            continue;
        }
        let refused = || crate::Error::Value(format!("the entry {entry} of a store is no cell"));
        let cell = called(place);
        let digits = digits_at(entry, &extent, &Expression::var(&cell)).ok_or_else(refused)?;
        cells.push(Some(match &digits[..] {
            [(name, _)] => axis(*name)
                .ok_or_else(refused)?
                .renamed(&mut |_| Some(cell)),
            _ => {
                let positions = digits.iter().map(|(name, _)| extent(*name)?.as_static());
                let positions: Option<i64> = positions.product();
                Axis::new(&cell, Dim::static_(positions.ok_or_else(refused)?), None)
            }
        }));
        for (name, digit) in digits {
            if digit_of.insert(name, digit).is_some() {
                return Err(refused());
            }
        }
    }
    Ok((cells, digit_of))
}

// --- the free-axis order ----------------------------------------------------------------------------------

/// Where one free axis stands in a store, row-major: how many positions of the index are inside the innermost one that
/// reads it, and its multiple there. A larger one of either is further out, so the high digit of a coordinate is
/// outside the low one.
type StoragePlace = (usize, i64);

/// The place the stores of `stmts` carry `axis` at, where they agree on one.
fn storage_place(stmts: &Body, axis: &Name) -> Option<StoragePlace> {
    let mut places: Vec<StoragePlace> = Vec::new();
    for write in stmts.writes() {
        let Statement::Write(w) = &**write.stmt() else {
            continue;
        };
        let mut held = None;
        for (position, expression) in w.index.iter().enumerate() {
            if !expression.reads(*axis) {
                continue;
            }
            let multiple = match affine_form(expression, &|name| name == **axis) {
                Some((_, multiples)) => *multiples.get(axis)?,
                None => 1,
            };
            held = Some((w.index.len() - position - 1, multiple));
        }
        places.extend(held);
    }
    let first = places.first()?;
    places.iter().all(|place| place == first).then_some(*first)
}

pub(crate) fn loop_over(axis: AxisRef, body: Body, l: &Loop) -> Body {
    Body::new(vec![Arc::new(Statement::Loop(Loop {
        axis,
        body,
        ..l.clone()
    }))])
}

/// Permute distinct items once modulo transpositions proven to preserve the whole form.
pub(crate) fn orders_modulo_transpositions<T: Clone>(
    items: &[T],
    interchangeable: &dyn Fn(&T, &T) -> bool,
) -> Vec<Vec<T>> {
    let mut classes: Vec<Vec<T>> = Vec::new();
    for item in items {
        match classes
            .iter_mut()
            .find(|group| interchangeable(item, &group[0]))
        {
            Some(group) => group.push(item.clone()),
            None => classes.push(vec![item.clone()]),
        }
    }
    let mut out = Vec::new();
    fn walk<T: Clone>(
        classes: &[Vec<T>],
        remaining: &mut Vec<usize>,
        positions: &mut Vec<usize>,
        out: &mut Vec<Vec<T>>,
    ) {
        if remaining.iter().all(|count| *count == 0) {
            let mut offsets = vec![0; classes.len()];
            let mut order = Vec::new();
            for &class in positions.iter() {
                order.push(classes[class][offsets[class]].clone());
                offsets[class] += 1;
            }
            out.push(order);
            return;
        }
        for class in 0..classes.len() {
            if remaining[class] == 0 {
                continue;
            }
            remaining[class] -= 1;
            positions.push(class);
            walk(classes, remaining, positions, out);
            positions.pop();
            remaining[class] += 1;
        }
    }
    let mut remaining: Vec<usize> = classes.iter().map(|group| group.len()).collect();
    walk(&classes, &mut remaining, &mut Vec::new(), &mut out);
    out
}

pub(crate) fn rename_axes(body: &Body, mapping: &HashMap<Name, Name>) -> Body {
    let sigma: HashMap<Name, Expression> = mapping
        .iter()
        .map(|(name, replacement)| (*name, Expression::new(Expr::Var(*replacement))))
        .collect();
    body.map_each(&mut |stmt| Statement::substitute(stmt, &sigma))
}

/// A body's content as a key: its identity digest. The digest reads no name a value or a buffer was given and no
/// order the statements stand in, so a body keys alike however the round before wrote it down.
fn content_key(body: &Body) -> Key {
    Key::Num(digest(body, None, Chains::Flat).0)
}

/// `terminal` in the loops `order`, outermost first, its expressions spelled as these loops order them: how it was
/// spelled under the loops it had says nothing.
pub(crate) fn nest_over(terminal: &Body, order: &[Loop]) -> Result<Body> {
    let nest = (order.iter().rev()).fold(terminal.clone(), |body, held| {
        loop_over(held.axis.clone(), body, held)
    });
    canonicalize_expressions(&nest, &[], true)
}

/// The loops of `chain`, a nest's free loops or some of them, in order, outermost first, read off `terminal`, the
/// nest with every statement in its innermost loop.
fn ordered_chain(terminal: &Body, chain: &[Loop]) -> Result<Vec<Loop>> {
    let depths: Vec<Option<StoragePlace>> = chain
        .iter()
        .map(|l| storage_place(terminal, &l.axis.name))
        .collect();
    let distinct_depths: HashSet<Option<StoragePlace>> = depths.iter().copied().collect();
    Ok(
        if depths.iter().all(|d| d.is_some()) && distinct_depths.len() == depths.len() {
            let mut pairs: Vec<(StoragePlace, Loop)> = depths
                .iter()
                .flatten()
                .copied()
                .zip(chain.iter().cloned())
                .collect();
            pairs.sort_by_key(|(depth, _)| std::cmp::Reverse(*depth));
            pairs.into_iter().map(|(_, l)| l).collect()
        } else {
            let metadata: HashMap<Name, Key> = chain
                .iter()
                .map(|l| {
                    (
                        l.axis.name,
                        descriptor(&l.axis, &Statement::Loop(l.clone())),
                    )
                })
                .collect();
            let mut source_counts: HashMap<Name, usize> = HashMap::new();
            for l in chain {
                if let Some(source) = l.axis.source_axis() {
                    *source_counts.entry(source.name).or_default() += 1;
                }
            }
            // A coordinate carried by a consistent output position has a fixed row-major role; an unresolved one stays
            // outside the known output suffix, then its structural role breaks ties.
            let place = |l: &Loop, depth: &Option<StoragePlace>| {
                let source_arity = l.axis.source_axis().map_or(1, |source| {
                    source_counts.get(&source.name).copied().unwrap_or(1)
                });
                let storage_order = match depth {
                    None => Key::tuple([Key::Int(0)]),
                    Some((depth, multiple)) => {
                        Key::tuple([Key::Int(1), Key::Int(-(*depth as i64)), Key::Int(-multiple)])
                    }
                };
                Key::tuple([
                    storage_order,
                    metadata[&l.axis.name].clone(),
                    Key::Int(source_arity as i64),
                ])
            };
            let places: Vec<Key> = (chain.iter().zip(&depths))
                .map(|(l, depth)| place(l, depth))
                .collect();
            let mut role_of: HashMap<Name, Key> = HashMap::new();
            for (focus, place) in chain.iter().zip(&places) {
                // What the nest computes over a loop is read only where its place does not tell it from the others.
                if places.iter().filter(|other| *other == place).count() == 1 {
                    role_of.insert(focus.axis.name, place.clone());
                    continue;
                }
                let axes: Vec<Name> = chain.iter().map(|l| l.axis.name).collect();
                let at = axes.iter().position(|name| *name == focus.axis.name);
                let role = role(terminal, None, &axes, at.unwrap_or_default(), &[])?;
                let role = role.map_or(Key::None, |(number, _)| Key::Num(number));
                let role = Key::tuple([place.clone(), role]);
                role_of.insert(focus.axis.name, role);
            }
            let mut groups: BTreeMap<Key, Vec<Loop>> = BTreeMap::new();
            for l in chain {
                groups
                    // Every loop of the chain took its role in the loop above.
                    .entry(role_of.get(&l.axis.name).cloned().unwrap_or(Key::None))
                    .or_default()
                    .push(l.clone());
            }
            let interchangeable = |left: &Loop, right: &Loop| -> bool {
                if metadata[&left.axis.name] != metadata[&right.axis.name] {
                    return false;
                }
                if let (Some(ls), Some(rs)) = (left.axis.source_axis(), right.axis.source_axis())
                    && ls.name != rs.name
                    && (source_counts.get(&ls.name).copied() != Some(1)
                        || source_counts.get(&rs.name).copied() != Some(1))
                {
                    return false;
                }
                let swapped = rename_axes(
                    terminal,
                    &HashMap::from([
                        (left.axis.name, right.axis.name),
                        (right.axis.name, left.axis.name),
                    ]),
                );
                swapped == *terminal
            };
            let candidate =
                |order: &[Loop]| nest_over(terminal, order).map(|nest| content_key(&nest));
            let per_group: Vec<Vec<Vec<Loop>>> = groups
                .values()
                .map(|group| orders_modulo_transpositions(group, &interchangeable))
                .collect();
            if per_group.iter().all(|orders| orders.len() == 1) {
                return Ok(per_group.into_iter().flatten().flatten().collect());
            }
            let mut keyed: Vec<Result<(Key, Vec<Loop>)>> = Vec::new();
            fn product(
                groups: &[Vec<Vec<Loop>>],
                chosen: &mut Vec<Loop>,
                f: &mut dyn FnMut(&[Loop]),
            ) {
                if groups.is_empty() {
                    f(chosen);
                    return;
                }
                for choice in &groups[0] {
                    let len = chosen.len();
                    chosen.extend(choice.iter().cloned());
                    product(&groups[1..], chosen, f);
                    chosen.truncate(len);
                }
            }
            product(&per_group, &mut Vec::new(), &mut |order| {
                keyed.push(candidate(order).map(|key| (key, order.to_vec())));
            });
            let keyed = keyed.into_iter().collect::<Result<Vec<_>>>()?;
            let best = keyed
                .into_iter()
                .min_by(|(one, _), (other, _)| one.cmp(other));
            best.map_or_else(Vec::new, |(_, order)| order)
        },
    )
}

/// The free loops `chain` of one nest in storage order, outermost first, read off `terminal`, the nest with every
/// statement in its innermost loop. A loop the nest reads its own store back along (`Body::reads_back`) stands outside
/// the loops it does not. Each of the two groups takes row-major output storage order: by the position of the store's
/// index that reads each axis, then by its multiple there. Where the store does not order it, by what the body does
/// with each axis and then by the nest of the least identity: both read off the body's digest, never off its text,
/// which names values and orders statements as the round before left them.
pub(crate) fn storage_order(terminal: &Body, chain: &[Loop]) -> Result<Vec<Loop>> {
    let (back, free): (Vec<Loop>, Vec<Loop>) = chain
        .iter()
        .cloned()
        .partition(|l| terminal.reads_back(&l.axis.name));
    let mut sorted = ordered_chain(terminal, &back)?;
    sorted.extend(ordered_chain(terminal, &free)?);
    Ok(sorted)
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A loop read by a quotient and a remainder is the loops of its digits, and one written over its digits stays:
    /// the two spellings of one computation have one form.
    #[test]
    fn a_coordinate_read_by_its_digits_is_the_loops_of_its_digits() {
        let digits = "for a0 in 0..2:
  f32 in0 = load X[a0]
  for a1 in 0..3:
    f32 in1 = load Y[a1]
    v0 = in0 + in1
    T[3 * a0 + a1] = v0";
        let flat = "for h in 0..6:
  f32 x = load X[h / 3]
  f32 y = load Y[h % 3]
  v = x + y
  T[h] = v";
        assert_eq!(final_form(flat), digits);
        assert_eq!(final_form(digits), digits);
    }

    /// A divisor that does not divide the extent cuts no digit and leaves the cut by the others: a loop of 6 read by
    /// `h / 2`, and by 4 in `(4 * h + c) / 16`, is its loops of 3 and 2, as it is written over them.
    #[test]
    fn a_divisor_that_does_not_divide_the_extent_reads_nothing() {
        let flat = "for h in 0..6:\n  for c in 0..4:\n    f32 x = load X[(4 * h + c) / 16]\n    f32 y = load Y[h / 2]\n    \
                    v = x * y\n    O[h, c] = v";
        let digits = "for a in 0..3:\n  for b in 0..2:\n    for c in 0..4:\n      f32 x = load X[(8 * a + 4 * b + c) / 16]\n      \
                      f32 y = load Y[a]\n      v = x * y\n      O[2 * a + b, c] = v";
        assert_eq!(final_form(flat), final_form(digits));
    }

    /// A cell of a recurrence is a coordinate: a step that reads it by a quotient cuts it into a cell for each digit,
    /// and the step reads each alone.
    #[test]
    fn a_step_that_reads_its_cell_by_a_quotient_reads_the_digits_of_its_parameter() {
        let normal = final_form(
            "sub start(i in 0..4) -> z:
  f32 z = load S[i]
sub walk(t in 0..2, i in 0..4) -> s seed start[S]:
  let i64 iq = i / 2
  f32 a = load A[iq]
  back = recur(t - 1, i)
  s = a * back
for i in 0..4:
  s = call walk[A, S](1, i)
  O[i] = s",
        );
        assert!(normal.contains("recur(p0 - 1, p1, p2)"), "{normal}");
        assert!(!normal.contains("/ 2"), "{normal}");
    }

    /// A coordinate read whole in a value of another type is the sum of its digits there, a sum of whole numbers: it
    /// takes the form that sum takes when the kernel is written over the digits.
    #[test]
    fn a_coordinate_in_a_value_of_another_type_is_the_sum_of_its_digits() {
        let digits = "for a in 0..2:\n  for b in 0..2:\n    i64 s = 2 * a + b\n    P[a, b] = s";
        let flat = "for h in 0..4:\n  i64 s = h\n  P[h / 2, h % 2] = s";
        assert_eq!(final_form(flat), final_form(digits));
        // The sum appears once the quotient folds: `4 * (h / 4)` is `4 * a`.
        let digits = "for a in 0..3:\n  for b in 0..4:\n    i64 i = load I[a, b]\n    bool v = i + 4 * a < 8\n    O[a, b] = v";
        let flat = "for h in 0..12:\n  i64 i = load I[h / 4, h % 4]\n  bool v = i + 4 * (h / 4) < 8\n  O[h / 4, h % 4] = v";
        assert_eq!(final_form(flat), final_form(digits));
    }

    /// A quotient or a remainder of any affine sum of a coordinate reads it by the divisor over what the divisor shares
    /// with its multiple: `(3 - h) / 2` and `(h + 1) / 2` read `h` by 2. The loop is the loops of its digits, and the
    /// quotient then takes its high digit out (`(2 * a + b + 1) / 2` is `a + (b + 1) / 2`): the kernel written over the
    /// digits has the same form.
    #[test]
    fn a_quotient_of_a_sum_of_a_coordinate_reads_its_digits() {
        for (a, b) in [
            (
                "for h in 0..4:\n  f32 y = load Y[(3 - h) / 2]\n  O[h] = y",
                "for a in 0..2:\n  for b in 0..2:\n    f32 y = load Y[1 - a]\n    O[2 * a + b] = y",
            ),
            (
                "for h in 0..4:\n  f32 x = load X[(h + 1) / 2]\n  f32 y = load Y[h % 2]\n  v = x * y\n  O[h] = v",
                "for a in 0..2:\n  for b in 0..2:\n    f32 x = load X[a + (b + 1) / 2]\n    f32 y = load Y[b]\n    v = x * y\n    O[2 * a + b] = v",
            ),
            (
                "for g in 0..4:\n  f32 x = load X[(3 - g) / 2, (3 - g) % 2]\n  O[g] = x",
                "for c in 0..2:\n  for d in 0..2:\n    f32 x = load X[1 - c, 1 - d]\n    O[2 * c + d] = x",
            ),
        ] {
            assert_eq!(final_form(a), final_form(b));
        }
    }

    /// A fold over several loops repeats its update at every trip of each: the loop of a coordinate the value does not
    /// read stays, so a sum over two rows and three cells is the sum over all six trips.
    #[test]
    fn a_fold_stands_in_every_loop_it_folds_over() {
        let both = "for c in 0..2:\n  for a in 0..3 seed=false:\n    f32 x = load X[a]\n    t <- add(t, x) over c, a\nO[0] = t";
        let normal = final_form(both);
        assert!(
            normal.contains("for a0 in 0..2:") && normal.contains("over a0, a1"),
            "{normal}"
        );
    }

    /// A fold over a row and its cells and a fold over the cells alone are two folds: one is seeded once, the other at
    /// every row. Neither the merge of sibling loops nor the merge of equal folds makes them one.
    #[test]
    fn a_fold_over_a_row_and_its_cells_is_no_fold_over_the_cells() {
        for op in ["add", "maximum"] {
            let normal = final_form(&format!(
                "for a in 0..2:\n  for b in 0..2 seed=false:\n    f32 x = load X[a, b]\n    t <- add(t, x) over a, b\n  \
                 for c in 0..2:\n    f32 y = load X[a, c]\n    u <- {op}(u, y) over c\n  P[a] = u\nO[0] = t"
            ));
            assert_eq!(normal.matches(" <- ").count(), 2, "{normal}");
            assert_eq!(normal.matches("seed=false").count(), 1, "{normal}");
        }
    }

    /// A fold that repeats its update in a loop that seeds nothing and one that updates once are two folds of one value,
    /// and a loop that goes on with a fold is not one with a loop that starts another. A fold over two loops leaves the
    /// loop that stores, as a fold over one does.
    #[test]
    fn folds_of_one_value_over_other_loops_are_two() {
        let repeated = "for a in 0..2:\n  f32 x = load X[a]\n  for b in 0..3 seed=false:\n    t <- add(t, x) over a, b\n  \
                        u <- add(u, x) over a\nO[0] = t\nO[1] = u";
        let normal = final_form(repeated);
        assert_eq!(normal.matches(" <- ").count(), 2, "{normal}");
        let started = "for k in 0..3:\n  f32 y = load Y[k]\n  f32 x = load X[k]\n  for b in 0..2 seed=false:\n    \
                       s <- add(s, y) over k, b\n  for c in 0..2:\n    t <- add(t, x) over c\n  O[k] = t\nP[0] = s";
        let normal = final_form(started);
        assert_eq!(normal.matches("for ").count(), 4, "{normal}");
        assert_eq!(normal.matches("seed=false").count(), 1, "{normal}");
    }

    /// The high terms of a test share a factor that is neither coefficient: `4 * a + 6 * b + c < 8` is `2 * a + 3 * b <
    /// 4` for `c` in `0..2`, the form of the test with no low term.
    #[test]
    fn a_test_takes_the_common_factor_of_its_high_terms() {
        let test = |sum: &str| {
            format!(
                "for a in 0..2:\n  for b in 0..3:\n    for c in 0..2:\n      bool t = {sum} < 8\n      O[a, b, c] = t"
            )
        };
        assert_eq!(
            final_form(&test("4 * a + 6 * b + c")),
            final_form(&test("4 * a + 6 * b"))
        );
    }

    /// One fold over two loops and one fold over the coordinate they spell have one form: the fold over one loop, since
    /// no read tells the two loops apart.
    #[test]
    fn a_fold_over_the_loops_of_a_coordinate_is_the_fold_over_it() {
        for op in ["add", "maximum"] {
            let both = format!(
                "for i in 0..3:\n  for a in 0..2:\n    for b in 0..4 seed=false:\n      x = load X[i, 4 * a + b]\n      \
                 t <- {op}(t, x) over a, b\n  O[i] = t"
            );
            let one = format!(
                "for i in 0..3:\n  for h in 0..8:\n    x = load X[i, h]\n    t <- {op}(t, x) over h\n  O[i] = t"
            );
            assert_eq!(final_form(&both), final_form(&one));
            assert!(!final_form(&both).contains("seed=false"));
        }
    }

    /// A test of a coordinate cut into digits is a test of the high digit where the low one cannot move it across the
    /// bound: `4 * a + b < 4` is `a == 0`, whichever spelling the kernel is given.
    #[test]
    fn a_test_of_a_coordinate_cut_into_digits_tests_its_high_digit() {
        let flat = "for h in 0..8:\n  f32 x = load X[h / 4]\n  f32 y = load Y[h]\n  v = select:\n    x when h < 4\n    \
                    y when true\n  O[h] = v";
        let digits = "for a in 0..2:\n  for b in 0..4:\n    f32 x = load X[a]\n    f32 y = load Y[4 * a + b]\n    \
                      v = select:\n      x when 4 * a + b < 4\n      y when true\n    O[4 * a + b] = v";
        let normal = final_form(flat);
        assert!(normal.contains("when 0 == a"), "{normal}");
        assert_eq!(final_form(digits), normal);
    }

    /// A loop of no trips spells no digit, and a nest of such loops is no coordinate: it stays as it is.
    #[test]
    fn loops_of_no_trips_are_no_coordinate() {
        let source =
            "for a in 0..0:\n  for b in 0..0:\n    f32 x = load X[a, b]\n    T[3 * a + b] = x";
        normalize_body(&body(source)).unwrap();
    }

    /// Loops that no read tells apart are one coordinate, and a coordinate no read cuts is one loop: a nest of two
    /// loops read only as `3 * a + b` and one loop of six have one form.
    #[test]
    fn loops_read_only_together_are_one_loop() {
        let one = "for a0 in 0..6:
  f32 in0 = load X[a0]
  T[a0] = in0";
        let nest =
            "for a in 0..2:\n  for b in 0..3:\n    f32 x = load X[3 * a + b]\n    T[3 * a + b] = x";
        assert_eq!(final_form(nest), one);
        // A read of one of them alone keeps the two loops.
        let apart =
            "for a in 0..2:\n  for b in 0..3:\n    f32 x = load X[3 * a + b]\n    U[a, b] = x";
        assert!(
            final_form(apart).contains("for a1 in 0..3"),
            "{}",
            final_form(apart)
        );
    }

    /// A quotient of a sum that holds a digit of a coordinate reads the coordinate as the same sum of its digits
    /// does: the loops of `j` cut into digits and the loops of `i` and `j` joined into one coordinate meet one cut,
    /// and the form settles.
    #[test]
    fn a_quotient_of_a_sum_of_a_digit_reads_the_coordinate_by_its_divisor() {
        let walk = "for i in 0..4:
  for j in 0..4:
    for l in j..6 of 6:
      for m in 0..3:
        x = load X[j, l / 2]
        s <- add(s, x) over m
      t <- add(t, s) over l
    P[i, j] = t";
        let normal = final_form(walk);
        assert!(normal.contains("in 0..2"), "{normal}");
    }

    /// Divisors that divide one another cut the coordinate into as many digits, the highest outermost.
    #[test]
    fn nested_divisors_cut_a_coordinate_into_every_digit() {
        let flat = "for h in 0..8:
  f32 x = load X[h / 4]
  f32 y = load Y[h / 2]
  f32 z = load Z[h % 2]
  v = x + y
  w = v + z
  T[h] = w";
        let digits = "for a0 in 0..2:
  f32 in0 = load X[a0]
  for a1 in 0..2:
    f32 in1 = load Y[2 * a0 + a1]
    for a2 in 0..2:
      f32 in2 = load Z[a2]
      v0 = in0 + in1 + in2
      T[4 * a0 + 2 * a1 + a2] = v0";
        assert_eq!(final_form(flat), digits);
        assert_eq!(final_form(digits), digits);
    }

    /// A digit stands where its multiple puts it in the store, so the cut's order of the loops is their storage order,
    /// whatever stands around them.
    #[test]
    fn a_digit_stands_in_the_order_of_the_store() {
        let cut = "for a0 in 0..512:
  for a1 in 0..16:
    for a2 in 0..3:
      for a3 in 0..128:
        in0 = load X[a0, 128 * a1 + a3]
        T[a0, 3 * a1 + a2, a3] = in0";
        assert_eq!(final_form(cut), cut);
    }

    /// Divisors that do not nest take one order: a store's first, then the reads', each smaller first. A loop of 6
    /// read by `h / 2` and `h / 3` is cut by 2; one stored at `h / 3` and read at `h / 2` is cut by 3, so its store is
    /// over its loops and the read keeps a quotient.
    #[test]
    fn divisors_that_do_not_nest_take_a_stores_first_then_the_smaller() {
        let reads = "for h in 0..6:\n  f32 x = load X[h / 3]\n  f32 y = load Y[h / 2]\n  v = x + y\n  T[h] = v";
        let normal = final_form(reads);
        assert!(
            normal.contains("in 0..2:") && normal.contains("Y[a0]"),
            "{normal}"
        );
        let stored = "for h in 0..6:\n  f32 x = load X[h / 2, h % 2]\n  T[h / 3, h % 3] = x";
        let normal = final_form(stored);
        assert!(normal.contains("T[a0, a1] = "), "{normal}");
        assert!(normal.contains(" / 2"), "{normal}");
    }

    /// A divisor that does not divide the extent spells no digits: the loop keeps its quotient. Of two that do not
    /// divide one another the smaller cuts, and the read by the other keeps a quotient of the sum of the digits.
    #[test]
    fn a_coordinate_keeps_its_quotient_where_no_digits_spell_it() {
        let apart = "for a0 in 0..7:
  f32 in0 = load X[a0 / 3]
  T[a0] = in0";
        assert_eq!(final_form(apart), apart);
        let crossed = "for a0 in 0..6:
  f32 in0 = load X[a0 / 3, a0 / 2]
  T[a0] = in0";
        let smaller = "for a0 in 0..3:
  for a1 in 0..2:
    f32 in0 = load X[(2 * a0 + a1) / 3, a0]
    T[2 * a0 + a1] = in0";
        assert_eq!(final_form(crossed), smaller);
        assert_eq!(final_form(smaller), smaller);
    }

    /// A reduction over a coordinate read by its digits is one over the digits.
    #[test]
    fn a_reduction_over_a_coordinate_read_by_its_digits_runs_over_the_digits() {
        let flat = "for i in 0..4:
  for k in 0..256:
    f32 w = load W[i, k]
    f32 s = load S[i, k / 128]
    p = w * s
    acc <- add(acc, p) over k
  O[i] = acc";
        let digits = "for a0 in 0..4:
  for a1 in 0..2:
    f32 in0 = load S[a0, a1]
    for a2 in 0..128 seed=false:
      f32 in1 = load W[a0, 128 * a1 + a2]
      v0 = in0 * in1
      acc0 <- add(acc0, v0) over a1, a2
  O[a0] = acc0";
        assert_eq!(final_form(flat), digits);
        assert_eq!(final_form(digits), digits);
    }

    /// A loop one nest reads by a quotient and a sibling nest reads whole. In one loop, both nests take its digits; in
    /// two, the sibling's loop stays whole and the merge leaves the nests apart, since no extent of the one is the
    /// other's. Two forms of one computation: nothing cuts a whole loop by a sibling's digits.
    #[test]
    fn a_quotient_in_one_nest_cuts_its_loop_and_not_a_sibling_loop() {
        let joined = "for h in 0..6:
  f32 x = load X[h / 3]
  T[h] = x
  f32 y = load Y[h]
  U[h] = y";
        let apart = "for h in 0..6:
  f32 x = load X[h / 3]
  T[h] = x
for g in 0..6:
  f32 y = load Y[g]
  U[g] = y";
        assert_eq!(
            final_form(joined),
            "for a0 in 0..2:
  f32 in0 = load X[a0]
  for a1 in 0..3:
    f32 in1 = load Y[3 * a0 + a1]
    U[3 * a0 + a1] = in1
    T[3 * a0 + a1] = in0"
        );
        assert_eq!(
            final_form(apart),
            "for a0 in 0..6:
  f32 in0 = load Y[a0]
  U[a0] = in0
for a1 in 0..2:
  f32 in1 = load X[a1]
  for a2 in 0..3:
    T[3 * a1 + a2] = in1"
        );
    }

    /// A loop over one row is what it does there, whatever it holds: a reduction inside it is no reason to stay.
    #[test]
    fn a_loop_of_one_row_around_a_reduction_is_that_reduction() {
        let normal = |given: &str| text(&normalize_body(&body(given)).unwrap());
        let alone = normal(
            "for i in 0..8:
  for j in 0..4:
    x = load X[i, j, i]
    s <- add(s, x) over j
  u = exp(s)
  O[i] = u",
        );
        let around = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(around, alone);
        // A value it reads off a recurrence is one like any other.
        let walked = |sum: &str| {
            normal(&format!(
                "sub walk(t in 0..8, i in 0..4) -> s seed 1.0:
  f32 x = load X[t, i]
  back = recur(t - 1, i)
  s = x * back
for i in 0..4:
  last = call walk[X](7, i)
{sum}
  O[i] = u"
            ))
        };
        assert_eq!(
            walked(
                "  for k in 2..3 of 8:\n    v = call walk[X](k, i)\n    d = last - v\n    t <- add(t, d) over k\n  u = exp(t)"
            ),
            walked("  v = call walk[X](2, i)\n  d = last - v\n  u = exp(d)")
        );
        // One that goes on from row to row folds over its own axis alone.
        let both = normal(
            "for i in 0..8:
  for k in i..i + 1 of 8:
    for j in 0..4:
      x = load X[i, j, k]
      s <- add(s, x) over k, j
    u = exp(s)
    t <- add(t, u) over k
  O[i] = t",
        );
        assert_eq!(both, alone);
    }

    /// A nest takes the order its store gives it, whether it stands alone or beside a scalar the kernel loads ahead
    /// of it: the two are one kernel up to that load.
    #[test]
    fn a_nest_beside_a_scalar_is_ordered_as_one_that_stands_alone() {
        let alone = "for j in 0..4:
  for i in 0..8:
    x = load X[i, j]
    y = exp(x)
    O[i, j] = y";
        let beside = "p = load P[0]
for j in 0..4:
  for i in 0..8:
    x = load X[i, j]
    y = x * p
    O[i, j] = y";
        let first = text(&normalize_body(&body(alone)).unwrap());
        assert!(
            first.starts_with("for a0 in 0..8:\n  for a1 in 0..4:"),
            "{first}"
        );
        let second = text(&normalize_body(&body(beside)).unwrap());
        assert!(
            second.contains("for a0 in 0..8:\n  for a1 in 0..4:"),
            "{second}"
        );
    }

    /// Two stores that name two loops of one extent in opposite orders do not order the nest. What the body does
    /// with each loop does, read off its content: the same kernel written with its statements in another order,
    /// its values under other names and its loops the other way round is one form.
    #[test]
    fn a_nest_its_stores_do_not_order_follows_no_name_and_no_statement_order() {
        let one = "for i in 0..8:
  for j in 0..8:
    a = load X[i]
    b = load Y[j]
    c = a - b
    A[i, j] = c
    B[j, i] = c";
        let other = "for q in 0..8:
  for p in 0..8:
    zb = load Y[q]
    za = load X[p]
    zc = za - zb
    B[q, p] = zc
    A[p, q] = zc";
        let first = text(&normalize_body(&body(one)).unwrap());
        let second = text(&normalize_body(&body(other)).unwrap());
        assert_eq!(first, second);
        assert_eq!(text(&afresh(&first)), first);
    }

    /// A nest that stores one buffer with an axis first and another with that axis last, and loads the first a
    /// position back along it: the two stores do not agree on where the axis stands. It stands outermost, the loop
    /// the nest reads its own store back along, and the other loops take the order the two stores agree on.
    #[test]
    fn a_loop_the_nest_reads_its_own_store_back_along_stands_outermost() {
        let given = "for a0 in 0..2:
  for a1 in 0..8:
    for a2 in 0..8:
      for a3 in 0..8:
        for a4 in 0..4:
          in0 = load g[a0, 4 * a3 + a4]
          acc0 <- add(acc0, in0) over a4
        v0 = exp(acc0)
        for a5 in 0..4:
          in1 = load v[a0, 4 * a3 + a5, a1]
          in2 = load k[a0, 4 * a3 + a5, a2]
          v1 = in2 * in1
          acc1 <- add(acc1, v1) over a5
        v2 = load s[a3 - 1, a0, a1, a2]
        v3 = v2 * v0
        v4 = acc1 + v3
        out[a0, a1, a2, a3] = v4
        s[a3, a0, a1, a2] = v4";
        let first = text(&crate::normalize::written_out(&body(given)).unwrap());
        assert!(first.starts_with("for a0 in 0..8:\n  for a1 in 0..2:\n"));
        assert!(first.contains("out[a1, a3, a4, a0] = ") && first.contains("s[a0, a1, a3, a4] = "));
        assert_eq!(
            text(&crate::normalize::written_out(&body(&first)).unwrap()),
            first
        );
    }
}
