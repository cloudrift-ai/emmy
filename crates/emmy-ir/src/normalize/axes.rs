//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, and an
//! outer free-loop chain takes row-major output storage order.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::calls;
use super::definitions::fresh;
use super::{assign, canonicalize_expressions, simplify_body, substituted, with_bodies};
use crate::axis::{Axis, Dim};
use crate::body::{Body, free_ssa};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, affine_form};
use crate::field::AxisRef;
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

// --- one loop per sum --------------------------------------------------------------------------------------

/// `body` with one loop over what a sum reads as one coordinate: a sum of sums that reads a buffer at `4 * a + b`, with
/// `b` over four cells, is the sum over `c`, where `a` is `c / 4` and `b` is `c % 4`, and so is one fold over both
/// loops. A value of `a` alone between the two loops keeps them, and so does a body that reads `c` only by its digits.
pub(crate) fn one_loop_per_sum(body: &Body) -> Result<Body> {
    let mut taken = body.axis_names().clone();
    body.try_map_stmts(&mut |stmt| {
        Ok(Some(match one_loop(stmt, &mut taken)? {
            Some(one) => one,
            None => stmt.clone(),
        }))
    })
}

/// The loop nest `stmt` as one loop, where it is a sum of sums over a coordinate it reads whole.
fn one_loop(stmt: &Arc<Statement>, taken: &mut HashSet<Name>) -> Result<Option<Arc<Statement>>> {
    let Statement::Loop(outer) = &**stmt else {
        return Ok(None);
    };
    let [inner, sums @ ..] = outer.body.stmts() else {
        return Ok(None);
    };
    let Statement::Loop(inner) = &**inner else {
        return Ok(None);
    };
    // A fold over both loops stands in the inner one alone, which does not seed it.
    let over_both = !inner.seed && sums.is_empty();
    let cells = |l: &Loop, folds: bool| {
        (l.axis.extent.as_static()).filter(|_| folds && l.range.is_none() && l.step.is_none())
    };
    let (Some(rows), Some(count)) = (
        cells(outer, outer.is_reduce() || over_both),
        cells(inner, inner.is_reduce()),
    ) else {
        return Ok(None);
    };
    let (both, one) = ([outer.axis.name, inner.axis.name], [inner.axis.name]);
    // What the outer loop folds is what the inner one folded, by the same operation and at the same type.
    let mut folds: HashMap<Name, &Accum> = HashMap::new();
    for sum in sums {
        match &**sum {
            Statement::Accum(sum) if sum.axes[..] == [outer.axis.name] => {
                match sum.value.as_var() {
                    Some(value) if folds.insert(*value, sum).is_none() => {}
                    _ => return Ok(None),
                }
            }
            _ => return Ok(None),
        }
    }
    let cell = fresh(&Name::from("_cell"), taken);
    let digit = |op| Expression::binary(op, Expression::var(&cell), Expression::int(count));
    let at = HashMap::from([
        (outer.axis.name, digit(Operation::Divide)),
        (inner.axis.name, digit(Operation::Remainder)),
    ]);
    let mut held = Vec::new();
    for given in inner.body.stmts() {
        let member = Statement::substitute(given, &at);
        held.push(match (&**given, &*member) {
            // One fold over both loops, which the inner loop does not seed.
            (Statement::Accum(given), Statement::Accum(fold))
                if given.axes[..] == both && over_both =>
            {
                Arc::new(Statement::Accum(Accum {
                    axes: [cell].into(),
                    ..fold.clone()
                }))
            }
            (Statement::Accum(given), Statement::Accum(fold))
                if given.axes[..] == one && inner.seed =>
            {
                match folds.remove(&fold.name) {
                    Some(sum) if sum.op == fold.op && sum.dtype == fold.dtype => {
                        Arc::new(Statement::Accum(Accum {
                            value: fold.value.clone(),
                            axes: [cell].into(),
                            ..sum.clone()
                        }))
                    }
                    _ => return Ok(None),
                }
            }
            (Statement::Accum(_), _) => return Ok(None),
            _ => member,
        });
    }
    if !folds.is_empty() {
        return Ok(None);
    }
    let axis = Axis::new(&cell, Dim::static_(rows * count), None);
    let joined = simplify_body(&loop_over(axis, Body::new(held), outer))?;
    let whole = joined
        .iter_stmts()
        .iter()
        .any(|stmt| reads_whole(stmt, cell));
    Ok(whole.then(|| joined.stmts()[0].clone()))
}

/// Whether some expression of `stmt` reads `cell` as it is, not by a quotient or a remainder alone.
fn reads_whole(stmt: &Arc<Statement>, cell: Name) -> bool {
    fn whole(e: &Expression, cell: Name) -> bool {
        match e.operation() {
            Some((op, [held, _]))
                if held.as_var() == Some(&cell)
                    && (op.is_division() || op == Operation::Remainder) =>
            {
                false
            }
            _ if e.as_var() == Some(&cell) => true,
            _ => {
                let mut found = false;
                (**e).each_child(&mut |child| found |= whole(child, cell));
                found
            }
        }
    }
    let mut found = false;
    Statement::map_expressions(stmt, &mut |e| {
        found |= whole(e, cell);
        e.clone()
    });
    found
}

// --- the free-axis order ----------------------------------------------------------------------------------

/// The innermost row-major output-coordinate depth carrying one free axis.
pub(crate) fn output_storage_depth(stmts: &Body, axis: &Name) -> Option<usize> {
    let mut depths: Vec<usize> = Vec::new();
    for write in stmts.writes() {
        let Statement::Write(w) = &**write.stmt() else {
            continue;
        };
        let mut positions = Vec::new();
        for (position, expression) in w.index.iter().enumerate() {
            if !expression.reads(*axis) {
                continue;
            }
            if let Some((_, coeffs)) = affine_form(expression, &|name| name == **axis)
                && coeffs.get(axis).copied().unwrap_or(0) != 1
            {
                return None;
            }
            positions.push(position);
        }
        if let Some(last) = positions.last() {
            depths.push(w.index.len() - last - 1);
        }
    }
    match depths.first() {
        Some(first) if depths.iter().all(|d| d == first) => Some(*first),
        _ => None,
    }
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
    let depths: Vec<Option<usize>> = chain
        .iter()
        .map(|l| output_storage_depth(terminal, &l.axis.name))
        .collect();
    let distinct_depths: HashSet<Option<usize>> = depths.iter().copied().collect();
    Ok(
        if depths.iter().all(|d| d.is_some()) && distinct_depths.len() == depths.len() {
            let mut pairs: Vec<(usize, Loop)> = depths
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
            let place = |l: &Loop, depth: &Option<usize>| {
                let source_arity = l.axis.source_axis().map_or(1, |source| {
                    source_counts.get(&source.name).copied().unwrap_or(1)
                });
                let storage_order = match depth {
                    None => Key::tuple([Key::Int(0), Key::Int(0)]),
                    Some(d) => Key::tuple([Key::Int(1), Key::Int(-(*d as i64))]),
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
/// the loops it does not. Each of the two groups takes row-major output storage order: by the depth the store carries
/// each axis at. Where the store does not order it, by what the body does with each axis and then by the nest of the least identity:
/// both read off the body's digest, never off its text, which names values and orders statements as the round before
/// left them.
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

    /// A sum of sums read only at `4 * a + b`, and one fold over both loops, are the sum over one loop; so is a maximum
    /// of maxima. A value of `a` alone between the loops keeps two, and so does a read of the two apart.
    #[test]
    fn a_sum_of_sums_read_as_one_coordinate_is_one_loop() {
        let normal = |given: &str| text(&normalize_body(&body(given)).unwrap());
        let nest = |inner: &str, read: &str, between: &str, fold: &str| {
            normal(&format!(
                "for i in 0..3:\n  for a in 0..2:\n{between}    for b in 0..4{inner}:\n      f32 x = load X[{read}]\n{fold}  O[i] = t"
            ))
        };
        let one = |op: &str| {
            normal(&format!(
                "for i in 0..3:\n  for c in 0..8:\n    f32 x = load X[i, c]\n    t <- {op}(t, x) over c\n  O[i] = t"
            ))
        };
        let sums = |op: &str| format!("      s <- {op}(s, x) over b\n    t <- {op}(t, s) over a\n");
        assert_eq!(nest("", "i, 4 * a + b", "", &sums("add")), one("add"));
        assert_eq!(
            nest("", "i, 4 * a + b", "", &sums("maximum")),
            one("maximum")
        );
        let both = "      t <- add(t, x) over a, b\n";
        assert_eq!(nest(" seed=false", "i, 4 * a + b", "", both), one("add"));
        let weighed =
            "      f32 y = x * w\n      s <- add(s, y) over b\n    t <- add(t, s) over a\n";
        let kept = nest("", "i, 4 * a + b", "    f32 w = load W[a]\n", weighed);
        assert!(kept.contains("in 0..4:"), "{kept}");
        let apart = nest("", "i, a, b", "", &sums("add"));
        assert!(apart.contains("in 0..4:"), "{apart}");
    }
}
