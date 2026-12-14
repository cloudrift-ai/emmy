//! The axis steps: a free loop of extent one is inlined, a canonical extent-one reduction is its single update, and an
//! outer free-loop chain takes row-major output storage order.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::{assign, canonicalize_expressions, substituted, with_bodies};
use crate::body::{Body, free_ssa};
use crate::expr::{Expr, Expression, affine_form};
use crate::field::AxisRef;
use crate::numbering::{Chains, Key, digest};
use crate::order::is_protocol;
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
                    .map(|c| substituted(c, &l.axis.name, only.clone()))
                    .collect(),
            );
        }
        Some(vec![stmt.clone()])
    })
}

/// Inline a canonical extent-one reduction as its single update. The update folds the seed a kernel starts the
/// reduction from into its value, as the loop did (a base names the step's own running value instead), and a read of
/// the accumulator ahead of the update reads the step before, which the one step has none of: the seed, bound by a
/// `Let` the reads ahead are renamed to.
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
        if accums.is_empty()
            || names.len() != accums.len()
            || l.body
                .stmts()
                .iter()
                .any(|m| !(m.is_pure() || matches!(**m, Statement::Accum(_))))
        {
            return Some(vec![stmt.clone()]);
        }
        let mut taken: HashSet<Name> = l.body.ssa_uses().clone();
        l.body.walk(&mut |here| taken.extend(here.stmt().defines()));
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
            let member = substituted(member, &l.axis.name, only.clone());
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
                // or the seed of a sibling accumulator updated later in the step) or its own bound seed. A seed that
                // IS the op's neutral element (a sum's zero, a product's one) folds away here, whatever the operands'
                // types: the one update is its value, at the accumulator's dtype. A clamped stand-in (a maximum's
                // `-1e30`) keeps the one operation the loop ran, since a masked `-inf` meets it, not the neutral element.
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

/// The order every store agrees on for a chain of free loops, outermost first. A store orders the axes it carries
/// by their index positions, and stores of different rank agree where they order every pair they both carry the
/// same way. `None` where no store carries some pair together, two stores order a pair differently, or a store
/// carries an axis with a stride.
fn agreed_storage_order(stmts: &Body, chain: &[Loop]) -> Option<Vec<Loop>> {
    let count = chain.len();
    let mut ahead: Vec<Vec<Option<bool>>> = vec![vec![None; count]; count];
    for write in stmts.writes() {
        let Statement::Write(w) = &**write.stmt() else {
            continue;
        };
        let mut carried: Vec<Option<usize>> = Vec::with_capacity(count);
        for l in chain {
            let axis = &l.axis.name;
            let mut last = None;
            for (position, expression) in w.index.iter().enumerate() {
                if !expression.reads(*axis) {
                    continue;
                }
                if let Some((_, coeffs)) = affine_form(expression, &|name| name == **axis)
                    && coeffs.get(axis).copied().unwrap_or(0) != 1
                {
                    return None;
                }
                last = Some(position);
            }
            carried.push(last);
        }
        for one in 0..count {
            for other in 0..count {
                let (Some(here), Some(there)) = (carried[one], carried[other]) else {
                    continue;
                };
                if one == other {
                    continue;
                }
                if here == there || ahead[one][other].is_some_and(|known| known != (here < there)) {
                    return None;
                }
                ahead[one][other] = Some(here < there);
            }
        }
    }
    let mut ranked: Vec<(usize, Loop)> = Vec::with_capacity(count);
    for (one, l) in chain.iter().enumerate() {
        let mut outer = 0;
        for other in (0..count).filter(|other| *other != one) {
            outer += usize::from(!ahead[one][other]?);
        }
        ranked.push((outer, l.clone()));
    }
    let ranks: HashSet<usize> = ranked.iter().map(|(rank, _)| *rank).collect();
    if ranks.len() != count {
        return None;
    }
    ranked.sort_by_key(|(rank, _)| *rank);
    Some(ranked.into_iter().map(|(_, l)| l).collect())
}

pub(crate) fn loop_over(axis: AxisRef, body: Body, l: &Loop) -> Body {
    Body::new(vec![Arc::new(Statement::Loop(Loop {
        axis,
        body,
        unroll: l.unroll,
        seed: l.seed,
        unrolled: l.unrolled,
        range: l.range.clone(),
        step: l.step.clone(),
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

/// Sort each outer free-loop chain. A loop the nest reads its own store back along (`reads_back`), the steps of a
/// state it carries, stands outside the loops it does not. Each of the two groups takes row-major output storage
/// order: by the depth every store carries each axis at,
/// or, where stores of different rank carry them at different depths, by the order the stores agree on. Where the
/// stores do not order it, by what the body does with each axis and then by the nest of the least identity: both
/// read off the body's digest, never off its text, which names values and orders statements as the round before
/// left them. A nest that stands beside other statements (a
/// scalar the kernel loads ahead of it) is ordered as one that stands alone: what stands beside a nest says nothing
/// of its order, and a kernel written out again would otherwise keep the order its nest took while it stood alone.
pub fn canonicalize_free_axis_order(body: &Body) -> Result<Body> {
    if body.len() == 1 {
        return ordered_nest(body);
    }
    let stmts = body
        .stmts()
        .iter()
        .map(|stmt| Ok(ordered_nest(&Body::new(vec![stmt.clone()]))?.stmts()[0].clone()))
        .collect::<Result<Vec<_>>>()?;
    Ok(body.rebuilt(stmts))
}

/// Whether `stmt` stands wherever its readers do: a value, or a block with no effect (a reduction). Placement holds
/// each at the shallowest scope that binds what it reads, so where one stands between the loops of a nest follows
/// the order of the loops, and says nothing of it.
fn free_to_move(stmt: &Arc<Statement>) -> bool {
    match stmt.nested().is_empty() {
        true => stmt.is_pure() || matches!(**stmt, Statement::Call(_)),
        false => {
            !stmt.has_side_effects()
                && !stmt
                    .nested()
                    .iter()
                    .flat_map(|child| child.iter_stmts())
                    .any(|member| is_protocol(&member))
        }
    }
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
        } else if let Some(agreed) = agreed_storage_order(terminal, chain) {
            agreed
        } else {
            let axis_metadata = |l: &Loop| -> Result<Key> {
                let mut mapping: HashMap<Name, Name> =
                    HashMap::from([(l.axis.name, Name::from("__axis__"))]);
                for (depth, source) in l.axis.sources().iter().enumerate() {
                    mapping
                        .entry(source.name)
                        .or_insert_with(|| format!("__parent{depth}__").into());
                }
                let renamed = Statement::rename(&Arc::new(Statement::Loop(l.clone())), &mapping);
                let Statement::Loop(renamed) = &*renamed else {
                    return Ok(Key::None);
                };
                Ok(Key::tuple([
                    Key::text(crate::axis::spell_axis(&renamed.axis, None)?),
                    Key::Bool(renamed.unroll),
                    Key::Bool(renamed.seed),
                ]))
            };
            let metadata: HashMap<Name, Key> = chain
                .iter()
                .map(|l| Ok((l.axis.name, axis_metadata(l)?)))
                .collect::<Result<_>>()?;
            let mut source_counts: HashMap<Name, usize> = HashMap::new();
            for l in chain {
                if let Some(source) = l.axis.source_axis() {
                    *source_counts.entry(source.name).or_default() += 1;
                }
            }
            let mut role_of: HashMap<Name, Key> = HashMap::new();
            for (focus, depth) in chain.iter().zip(&depths) {
                let mapping: HashMap<Name, Name> = chain
                    .iter()
                    .map(|l| {
                        (
                            l.axis.name,
                            Name::from(if l.axis.name == focus.axis.name {
                                "__self__"
                            } else {
                                "__other__"
                            }),
                        )
                    })
                    .collect();
                // The current nest orders affine sums too; compare roles independently of that order to avoid cycles.
                let focused = canonicalize_expressions(
                    &rename_axes(terminal, &mapping),
                    &[Name::from("__self__"), Name::from("__other__")],
                    true,
                )?;
                let source_arity = focus.axis.source_axis().map_or(1, |source| {
                    source_counts.get(&source.name).copied().unwrap_or(1)
                });
                // A coordinate carried by a consistent output position has a fixed row-major role; an unresolved one
                // stays outside the known output suffix, then its structural role breaks ties.
                let storage_order = match depth {
                    None => Key::tuple([Key::Int(0), Key::Int(0)]),
                    Some(d) => Key::tuple([Key::Int(1), Key::Int(-(*d as i64))]),
                };
                let role = Key::tuple([
                    storage_order,
                    Key::tuple([
                        metadata[&focus.axis.name].clone(),
                        Key::Int(source_arity as i64),
                        content_key(&focused),
                    ]),
                ]);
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
            let candidate = |order: &[Loop]| -> Key {
                let mut result = terminal.clone();
                for l in order.iter().rev() {
                    result = loop_over(l.axis.clone(), result, l);
                }
                content_key(&result)
            };
            let per_group: Vec<Vec<Vec<Loop>>> = groups
                .values()
                .map(|group| orders_modulo_transpositions(group, &interchangeable))
                .collect();
            let mut best: Option<(Key, Vec<Loop>)> = None;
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
                let key = candidate(order);
                if best.as_ref().is_none_or(|(best_key, _)| key < *best_key) {
                    best = Some((key, order.to_vec()));
                }
            });
            best.map_or_else(Vec::new, |(_, order)| order)
        },
    )
}

/// Whether the nest reads its own store back along `axis`: it stores a buffer at the axis and loads that buffer at
/// another position of it. The loop is the steps of a state the nest carries, and only the order that runs it
/// outside the other loops is sure to compute every step after the one it reads.
fn reads_back(stmts: &Body, axis: &Name) -> bool {
    stmts.writes().iter().any(|write| {
        let Statement::Write(w) = &**write.stmt() else {
            return false;
        };
        w.index.iter().enumerate().any(|(position, cell)| {
            cell.as_var() == Some(axis)
                && stmts.loads().iter().any(|load| {
                    matches!(&**load.stmt(), Statement::Load(l) if l.input == w.output
                        && l.index.get(position).is_some_and(|at| at != cell && at.reads(*axis)))
                })
        })
    })
}

/// [`canonicalize_free_axis_order`] of a body of one statement. The nest is its free loops one inside the other,
/// through what placement holds between them: a value of the outer loop alone stands ahead of the inner one, and a
/// nest that arrives so is the nest that arrives with every statement in its innermost loop.
fn ordered_nest(body: &Body) -> Result<Body> {
    let ordered_within = |stmt: &Arc<Statement>| -> Result<Arc<Statement>> {
        let nested = stmt.nested();
        let bodies = nested
            .iter()
            .map(canonicalize_free_axis_order)
            .collect::<Result<Vec<_>>>()?;
        Ok(
            match bodies.iter().zip(&nested).all(|(new, old)| new.ptr_eq(old)) {
                true => stmt.clone(),
                false => with_bodies(stmt, bodies),
            },
        )
    };
    let mut chain: Vec<Loop> = Vec::new();
    // The scope that holds each loop of the chain, and what stands ahead of the loop in it.
    let mut scopes: Vec<(Body, Vec<Arc<Statement>>)> = Vec::new();
    let mut current = body.clone();
    while let Some((last, before)) = current.stmts().split_last()
        && let Statement::Loop(l) = &**last
        && !l.is_reduce()
        && before.iter().all(free_to_move)
    {
        let before = before.iter().map(ordered_within).collect::<Result<_>>()?;
        chain.push(l.clone());
        scopes.push((current.clone(), before));
        current = l.body.clone();
    }
    let innermost = current
        .stmts()
        .iter()
        .map(ordered_within)
        .collect::<Result<Vec<_>>>()?;
    // The nest with every statement in its innermost loop: what its order is read off.
    let terminal = Body::new(
        scopes
            .iter()
            .flat_map(|(_, before)| before)
            .chain(&innermost)
            .cloned()
            .collect(),
    );
    // The steps run in order: a loop the nest reads its own store back along stands outside the loops it does not.
    let (stepped, free): (Vec<Loop>, Vec<Loop>) = chain
        .iter()
        .cloned()
        .partition(|l| reads_back(&terminal, &l.axis.name));
    let mut sorted = ordered_chain(&terminal, &stepped)?;
    sorted.extend(ordered_chain(&terminal, &free)?);
    // A nest that stands in its order keeps what placement holds between its loops where it is.
    if sorted.iter().zip(&chain).all(|(a, b)| a.same(b)) {
        let mut result = current.rebuilt(innermost);
        for (l, (scope, before)) in chain.iter().zip(&scopes).rev() {
            let looped = match result.ptr_eq(&l.body) {
                true => scope.stmts()[before.len()].clone(),
                false => loop_over(l.axis.clone(), result, l).stmts()[0].clone(),
            };
            result = scope.rebuilt(before.iter().cloned().chain([looped]).collect());
        }
        return Ok(result);
    }
    let mut result = terminal;
    for l in sorted.iter().rev() {
        result = loop_over(l.axis.clone(), result, l);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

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
        assert_eq!(text(&normalize_body(&body(&first)).unwrap()), first);
    }

    /// A kernel that stores a state step first beside an output that keeps the step last: the two stores do not
    /// agree on where the step stands, and it stands outermost, the loop the nest reads its own store back along.
    /// The other loops take the order the two stores agree on.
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
