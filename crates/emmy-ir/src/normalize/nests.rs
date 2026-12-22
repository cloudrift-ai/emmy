//! Sibling nests: what each store of a kernel computes is a nest of free loops ([`gather`]), each with its loops in
//! storage order ([`storage_order`]). The one join of loop nests ([`super::join`]) joins them over the loops they share.
//! The digits of an extent ([`digits`]) are the cut a coordinate read by a quotient and its parts is compared by.

use std::collections::BTreeSet;
use std::sync::Arc;

use super::axes::{nest_over, storage_order};
use super::operations;
use super::ranges::{canonical_directions, reductions_to_turn};
use super::SHARED_FORMS;
use super::siblings::{folds, reductions_apart};
use crate::body::{Body, exposed_defines, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression};
use crate::numbering::{Chains, Number, digest};
use crate::statement::*;
use crate::{Error, Name, Result};

/// The normal form of `body`'s operations over the loops its nests share ([`super::join::shared`]).
pub(crate) fn operations_over_shared_loops(body: &Body) -> Result<Body> {
    SHARED_FORMS.of(body, |body| {
        let mut out = operations(body)?;
        for _ in 0..super::ROUNDS {
            let merged = super::join::shared(&out)?;
            if merged.ptr_eq(&out) {
                return Ok(out);
            }
            // A join that rebuilds the body it was given (its folds paired again) changes nothing.
            let next = operations(&merged)?;
            if next == out {
                return Ok(next);
            }
            out = next;
        }
        Err(Error::Value(format!(
            "the join of sibling nests did not settle in {} rounds",
            super::ROUNDS
        )))
    })
}

// --- a nest alone ------------------------------------------------------------------------------------------

/// One free loop around a store: the loop, and which loop of the body it is.
#[derive(Clone)]
pub(super) struct Around {
    pub(super) held: Loop,
    pub(super) node: usize,
}

/// What one store reads: the free loops around it and, flat, every statement it needs, the store last. `at` is where
/// each statement stands in the body.
#[derive(Clone)]
pub(super) struct Nest {
    pub(super) loops: Vec<Around>,
    pub(super) stmts: Vec<(usize, Arc<Statement>)>,
}

/// The free loop `stmt` is: one whose rounds store apart cells, over its whole axis.
fn free_loop(stmt: &Statement) -> Option<&Loop> {
    match stmt {
        Statement::Loop(l)
            if !folds(l) && l.range.is_none() && l.step.is_none() && l.body.has_side_effects() =>
        {
            Some(l)
        }
        _ => None,
    }
}

/// `body` with every loop that folds while it stores in its parts ([`reductions_apart`]): a total the store does not read
/// is a value beside the store's loop, whichever way the two are given.
fn in_parts(body: &Body) -> Result<Body> {
    let mut parts = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        match stmt.has_side_effects() {
            true => parts.extend(reductions_apart(stmt)?),
            false => parts.push(stmt.clone()),
        }
    }
    Ok(Body::new(parts))
}

/// The nest of every store of `body`, a body in dependency order, which stands under `loops` and, flat, behind the
/// statements `above`. `count` is how many statements stand ahead.
pub(super) fn gather(
    body: &Body,
    loops: &mut Vec<Around>,
    above: &mut Vec<(usize, Arc<Statement>)>,
    count: &mut usize,
    out: &mut Vec<Nest>,
) -> Result<()> {
    let height = above.len();
    for stmt in in_parts(body)?.stmts() {
        let at = *count;
        *count += 1;
        if let Some(held) = free_loop(stmt) {
            loops.push(Around {
                held: held.clone(),
                node: at,
            });
            gather(&held.body, loops, above, count, out)?;
            loops.pop();
        } else if stmt.has_side_effects() {
            out.push(Nest {
                loops: loops.clone(),
                stmts: needed(above, (at, stmt.clone()))?,
            });
            // What a loop folds while it stores is a value to the nests behind it.
            if !exposed_defines(stmt).is_empty() {
                let value = Body::new(vec![stmt.clone()]).map_stmts(&mut |inner| match &**inner {
                    Statement::Write(_) => None,
                    _ => Some(inner.clone()),
                });
                above.extend(value.stmts().iter().map(|value| (at, value.clone())));
            }
        } else {
            above.push((at, stmt.clone()));
        }
    }
    above.truncate(height);
    Ok(())
}

/// What `store` needs of the statements `above`, then `store`. A reduce loop is cut to the reductions it needs, each a
/// loop of its own: which ones stand in one loop, and the way that loop walks, is what the loops around them let, and
/// those are what the nests are asked for.
fn needed(
    above: &[(usize, Arc<Statement>)],
    store: (usize, Arc<Statement>),
) -> Result<Vec<(usize, Arc<Statement>)>> {
    let mut wanted = free_names(&store.1);
    let mut kept = vec![store];
    for (at, stmt) in above.iter().rev() {
        if exposed_defines(stmt)
            .iter()
            .any(|name| wanted.contains(name))
        {
            let mut read = Vec::new();
            for part in reductions_apart(stmt)? {
                for stmt in Body::new(vec![part]).cone(&wanted)?.stmts() {
                    read.extend(free_names(stmt));
                    kept.push((*at, stmt.clone()));
                }
            }
            wanted.extend(read);
        }
    }
    kept.reverse();
    Ok(kept)
}

impl Nest {
    pub(super) fn flat(&self) -> Body {
        Body::new(self.stmts.iter().map(|(_, stmt)| stmt.clone()).collect())
    }

    /// The nest with its loops in storage order, and what it computes: the key the nests are ordered by. Two nests
    /// that compute alike are told apart by the buffers they store. Its reductions walk
    /// the way their own reads go from here on: the loop they stand in holds other nests' too, and walks the way theirs go.
    pub(super) fn in_storage_order(mut self) -> Result<((Number, Vec<Name>), Nest)> {
        let given = self.flat();
        let mut flat = canonical_directions(&given)?;
        if flat != given {
            // The direction step takes a loop's reductions apart, so each part stands at the place of its loop.
            let mut parts = Vec::with_capacity(self.stmts.len());
            for (at, stmt) in &self.stmts {
                let apart = reductions_to_turn(&Body::new(vec![stmt.clone()]))?;
                parts.extend(apart.stmts().iter().map(|part| (*at, part.clone())));
            }
            self.stmts = parts;
            flat = canonical_directions(&self.flat())?;
            if flat.len() != self.stmts.len() {
                return Err(Error::Value(format!(
                    "the direction step gave {} statements for a nest of {}",
                    flat.len(),
                    self.stmts.len()
                )));
            }
            for ((_, held), turned) in self.stmts.iter_mut().zip(flat.stmts()) {
                *held = turned.clone();
            }
        }
        let chain: Vec<Loop> = self
            .loops
            .iter()
            .map(|around| around.held.clone())
            .collect();
        let order = storage_order(&flat, &chain)?;
        self.loops.sort_by_key(|around| {
            let name = around.held.axis.name;
            order.iter().position(|held| held.axis.name == name)
        });
        let alone = nest_over(&flat, &order)?;
        let stored = flat.buffers().1.clone();
        Ok(((digest(&alone, None, Chains::Flat).0, stored), self))
    }
}

// --- the digits of a coordinate ----------------------------------------------------------------------------

/// The digits of a coordinate, the highest first: the multiple of each and its extent.
type Digits = Vec<(i64, i64)>;

/// The digits a coordinate of `extent` has by `divisors`, or `None` where they cut it into no whole digits.
pub(crate) fn digits(extent: i64, divisors: &BTreeSet<i64>) -> Option<Digits> {
    let mut out = Vec::with_capacity(divisors.len() + 1);
    let mut below = 1;
    for end in divisors.iter().copied().chain([extent]) {
        if end <= below || end % below != 0 {
            return None;
        }
        out.push((below, end / below));
        below = end;
    }
    out.reverse();
    (out.len() > 1).then_some(out)
}

/// The coordinate its `digits` spell, each under its name.
pub(crate) fn spelled(digits: &[(i64, i64)], names: &[Name]) -> Expression {
    let terms = digits.iter().zip(names).map(|((multiple, _), name)| {
        let digit = Expression::var(name);
        match *multiple {
            1 => digit,
            multiple => Expression::binary(Operation::Multiply, Expression::int(multiple), digit),
        }
    });
    terms
        .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))
        .unwrap_or_else(|| Expression::int(0))
}

/// The digits a coordinate of `extent` is cut into to meet loops of the extents `theirs`, which stand in their order,
/// the highest first, and which of those loops each digit meets: the largest loops whose extents multiply to a divisor
/// of `extent`, the ones that stand further out the higher digits. What the extent has beyond them is one more digit,
/// the highest, which meets none. `None` where no loop divides the extent, or one is all of it.
pub(super) fn digits_meeting(
    extent: i64,
    theirs: &[i64],
) -> Option<Vec<(i64, i64, Option<usize>)>> {
    let mut largest: Vec<usize> = (0..theirs.len()).collect();
    largest.sort_by_key(|at| (std::cmp::Reverse(theirs[*at]), *at));
    let (mut rest, mut met) = (extent, Vec::new());
    for at in largest {
        if theirs[at] >= 2 && rest % theirs[at] == 0 {
            rest /= theirs[at];
            met.push(at);
        }
    }
    met.sort_unstable();
    let mut digits = Vec::with_capacity(met.len() + 1);
    let mut below = 1;
    for at in met.into_iter().rev() {
        digits.push((below, theirs[at], Some(at)));
        below *= theirs[at];
    }
    if rest > 1 {
        digits.push((below, rest, None));
    }
    digits.reverse();
    (digits.len() > 1).then_some(digits)
}

/// Whether `body` reads the coordinate `var` by a quotient or a remainder: its digits are the ones those reads need, not
/// the ones a loop beside it has.
pub(super) fn by_quotient(body: &Body, var: Name) -> bool {
    use Operation::{Divide, FloorDivide, Remainder};
    let mut found = false;
    body.walk(&mut |here| {
        for expression in here.stmt().own_expressions() {
            found |= expression.subterms().iter().any(|term| {
                matches!(term.as_binary(), Some((Divide | FloorDivide | Remainder, left, _))
                    if left.free_vars().contains(&var))
            });
        }
    });
    found
}

// --- what a nest touches -----------------------------------------------------------------------------------

/// `entry` as a sum of multiples of names and a constant, where it reads a name.
pub(super) fn affine(entry: &Expression) -> Option<Affine> {
    Affine::of(entry, &|_| true).filter(|sum| !sum.terms.is_empty())
}

// --- the nests over their loops ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::{body, text};

    /// The normal form of the operations of `source`, its nests over the loops they share.
    fn merged(source: &str) -> String {
        text(&operations_over_shared_loops(&body(source)).unwrap())
    }

    /// Three nests have the batch and one the steps, so the batch is outermost: each cell of it runs its own steps, and
    /// the kernel is as many independent blocks. Steps outermost would leave it none. The copy's loop of 16 is cut into
    /// two of 8, and the one of 8 is the steps' loop.
    #[test]
    fn a_batch_the_state_is_apart_along_stands_outside_its_steps() {
        let kernel = "for t in 0..8:
  for b in 0..4:
    old = load s[1 <= t ? t - 1 : 0, b]
    new = load x[b, t]
    sum = old + new
    s[t, b] = sum
for c in 0..4:
  last = load s[7, c]
  out[c] = last
for d in 0..4:
  for i in 0..16:
    v = load y[d, i]
    copy[d, i] = v";
        let shared = "for a0 in 0..4:
  for a1 in 0..8:
    in0 = load s[0 == a1 ? 0 : a1 - 1, a0]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    for a2 in 0..2:
      in2 = load y[a0, a1 + 8 * a2]
      copy[a0, a1 + 8 * a2] = in2
    s[a1, a0] = v0
  in3 = load s[7, a0]
  out[a0] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// Every nest walks the tokens, which are the steps of the state, so they are the one loop all share.
    #[test]
    fn the_steps_every_nest_has_stand_outermost() {
        let kernel = "for t in 0..3:
  for b in 0..4:
    old = load s[1 <= t ? t - 1 : 0, b]
    new = load x[t, b]
    sum = old + new
    s[t, b] = sum
for u in 0..3:
  for c in 0..4:
    now = load s[u, c]
    out[u, c] = now
for w in 0..3:
  v = load y[w]
  gate[w] = v";
        let shared = "for a0 in 0..3:
  in0 = load y[a0]
  for a1 in 0..4:
    in1 = load s[0 == a0 ? 0 : a0 - 1, a1]
    in2 = load x[a0, a1]
    v0 = in1 + in2
    s[a0, a1] = v0
    in3 = load s[a0, a1]
    out[a0, a1] = in3
  gate[a0] = in0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step reads its state at every cell, so no cell runs its steps alone: the steps stay outside, though two
    /// other nests have the cell.
    #[test]
    fn a_cell_the_step_mixes_stands_inside_the_steps() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    for j in 0..4:
      old = load s[1 <= t ? t - 1 : 0, j]
      k = load m[i, j]
      p = old * k
      acc <- add(acc, p) over j
    s[t, i] = acc
for c in 0..4:
  last = load s[7, c]
  out[c] = last
for d in 0..4:
  v = load y[d]
  copy[d] = v";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    for a2 in 0..4:
      in0 = load s[0 == a0 ? 0 : a0 - 1, a2]
      in1 = load m[a1, a2]
      v0 = in0 * in1
      acc0 <- add(acc0, v0) over a2
    s[a0, a1] = acc0
for a3 in 0..4:
  in2 = load s[7, a3]
  in3 = load y[a3]
  out[a3] = in2
  copy[a3] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The output reads every cell of the state the step before stored. All of them are stored once the step loop is at
    /// this step, so the output stands in the loop over the cells beside the step.
    #[test]
    fn a_load_of_an_earlier_step_shares_the_steps_whatever_its_cell() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[t, i]
    new = load x[t, i]
    sum = old + new
    s[t + 1, i] = sum
for u in 0..8:
  for c in 0..4:
    for j in 0..4:
      past = load s[u, j]
      acc <- add(acc, past) over j
    v = load x[u, c]
    r = v * acc
    out[u, c] = r";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    for a2 in 0..4:
      in0 = load s[a0, a2]
      acc0 <- add(acc0, in0) over a2
    in1 = load s[a0, a1]
    in2 = load x[a0, a1]
    v0 = in1 + in2
    v1 = acc0 * in2
    s[a0 + 1, a1] = v0
    out[a0, a1] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// As above, but at the first step the output reads what that step stores: the cells are stored in a loop ahead of
    /// it.
    #[test]
    fn a_load_of_this_step_waits_for_every_cell_it_reads() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for u in 0..8:
  for c in 0..4:
    for j in 0..4:
      past = load s[1 <= u ? u - 1 : 0, j]
      acc <- add(acc, past) over j
    v = load x[u, c]
    r = v * acc
    out[u, c] = r";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load x[a0, a1]
    in1 = load s[0 == a0 ? 0 : a0 - 1, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..4:
    in2 = load s[0 == a0 ? 0 : a0 - 1, a2]
    acc0 <- add(acc0, in2) over a2
  for a3 in 0..4:
    in3 = load x[a0, a3]
    v1 = acc0 * in3
    out[a0, a3] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A size hint guides tuning and is no part of what a loop is, so which nest stands first does not decide it.
    #[test]
    fn a_merged_loop_keeps_the_size_hint_whichever_nest_states_it() {
        let nest = |extent: &str, buffer: &str, operation: &str| {
            format!(
                "for i in 0..{extent}:\n  for j in 0..4:\n    x = load {buffer}[i, j]\n    y = {operation}(x)\n    \
                 O{buffer}[i, j] = y\n"
            )
        };
        for (first, second) in [("n~8", "n"), ("n", "n~8")] {
            for (one, other) in [("exp", "sqrt"), ("sqrt", "exp"), ("exp", "exp")] {
                let kernel = nest(first, "A", one) + &nest(second, "B", other);
                let shared = merged(&kernel);
                assert!(
                    shared.starts_with("for a0 in 0..n~8:"),
                    "{kernel}\n{shared}"
                );
                assert_eq!(shared.matches("\nfor ").count(), 0, "{shared}");
            }
        }
    }

    /// One nest reads `h / 3`, the other walks `g` and `j` of `3 * g + j`.
    #[test]
    fn a_quotient_is_read_by_the_digits_another_nest_walks() {
        let kernel = "for h in 0..12:
  for v in 0..5:
    a = load x[h / 3, v]
    b = load y[h, v]
    c = a * b
    o[h, v] = c
for g in 0..4:
  for j in 0..3:
    for w in 0..5:
      d = load y[3 * g + j, w]
      p[g, j, w] = d";
        let shared = "for a0 in 0..4:
  for a1 in 0..3:
    for a2 in 0..5:
      in0 = load x[a0, a2]
      in1 = load y[3 * a0 + a1, a2]
      v0 = in0 * in1
      o[3 * a0 + a1, a2] = v0
      p[a0, a1, a2] = in1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The last nest reads the sum of every cell the first stores, so it shares no loop with it.
    #[test]
    fn a_nest_that_waits_on_a_statement_between_stands_behind_it() {
        let kernel = "for i in 0..8:
  v = load x[i]
  w = exp(v)
  a[i] = w
for j in 0..8:
  e = load a[j]
  acc <- add(acc, e) over j
total[0] = acc
for k in 0..8:
  t = load total[0]
  f = load a[k]
  r = f * t
  out[k] = r";
        let shared = "for a0 in 0..8:
  in0 = load x[a0]
  v0 = exp(in0)
  a[a0] = v0
for a1 in 0..8:
  in1 = load a[a1]
  acc0 <- add(acc0, in1) over a1
total[0] = acc0
in2 = load total[0]
for a2 in 0..8:
  in3 = load a[a2]
  v1 = in2 * in3
  out[a2] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A kernel stores each cell once. Stores of one buffer in other cells, a state's seed and its steps, are no two
    /// of one.
    #[test]
    fn two_stores_not_provably_of_other_cells_are_an_error() {
        let kernel = |second: &str| {
            format!(
                "for i in 0..4:
  x = load X[i]
  s[i] = x
for j in 0..4:
  y = load Y[j]
  s[{second}] = y"
            )
        };
        let error = |second: &str| match operations_over_shared_loops(&body(&kernel(second))) {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        for same in ["j", "j + 3", "3 - j"] {
            assert!(error(same).contains("two statements store s"), "{same}");
        }
        assert_eq!(error("j + 4"), "");
    }

    /// A call of a recurrence loads what its steps load, up to the step it names: a value kept once a step, which reads
    /// the state a step back while the state's step loads it, is stored no later than it is loaded. At the step of the
    /// store itself the value would be defined by itself.
    #[test]
    fn a_call_of_a_recurrence_loads_no_step_past_the_one_it_names() {
        let kernel = |step: &str| {
            format!(
                "sub state(p0 in 0..8, p1 in 0..4) -> new seed 0.0:
  old = recur(p0 - 1, p1)
  k = load kept[p0, p1]
  new = old + k
for t in 0..8:
  for i in 0..4:
    before = call state[kept]({step}, i)
    x = load X[t, i]
    v = before * x
    kept[t, i] = v"
            )
        };
        // The lift runs a round past the last step, which loads what the last one does.
        let source = kernel("t - 1");
        for source in [
            &source,
            &source.replace("kept[p0,", "kept[p0 < 7 ? p0 : 6,"),
        ] {
            let form = merged(source);
            assert_eq!(form.matches("for ").count(), 2, "{form}");
            assert_eq!(merged(&form), form);
        }
        let error = operations_over_shared_loops(&body(&kernel("t"))).unwrap_err();
        assert!(error.to_string().contains("every cell of kept ahead"));
    }

    /// The round past the last step loads what the last one does, which is stored ahead of it.
    #[test]
    fn an_index_held_at_its_last_value_loads_what_is_stored_no_later() {
        let kernel = "for t in 0..4:
  for i in 0..4:
    old = load s[t - 1, i]
    x = load X[t, i]
    v = old * x
    kept[t, i] = v
    k = load kept[t < 3 ? t : 2, i]
    y = load Y[i]
    new = k + y
    s[t, i] = new";
        let form = merged(kernel);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(&form), form);
    }

    /// A value that reads the cell it is stored in is defined by itself.
    #[test]
    fn a_nest_that_loads_the_cell_it_stores_is_an_error() {
        let kernel = "for i in 0..4:
  old = load s[i]
  x = load X[i]
  new = old + x
  s[i] = new";
        let error = operations_over_shared_loops(&body(kernel))
            .unwrap_err()
            .to_string();
        assert!(error.contains("every cell of s ahead"), "{error}");
    }

    /// Another nest reads `u / 4` and runs the steps beside the state.
    #[test]
    fn a_loop_over_steps_is_not_cut_into_digits() {
        let kernel = "for t in 0..8:
  old = load s[1 <= t ? t - 1 : 0]
  new = load x[t]
  sum = old + new
  s[t] = sum
for u in 0..8:
  v = load y[u / 4]
  w = load s[u]
  r = v * w
  out[u] = r";
        let shared = "for a0 in 0..8:
  in0 = load s[0 == a0 ? 0 : a0 - 1]
  in1 = load y[a0 / 4]
  in2 = load x[a0]
  v0 = in0 + in2
  s[a0] = v0
  in3 = load s[a0]
  v1 = in3 * in1
  out[a0] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The reader's loops are the digits of the state's steps: both nests stand in them, the high digit outside, and a
    /// step reads the one before across the end of a round of it.
    #[test]
    fn a_reader_over_the_digits_of_the_steps_shares_them() {
        let kernel = "for t in 0..8:
  old = load s[1 <= t ? t - 1 : 0]
  new = load x[t]
  sum = old + new
  s[t] = sum
for a in 0..2:
  for b in 0..4:
    v = load y[a]
    w = load s[4 * a + b]
    r = v * w
    out[a, b] = r";
        let shared = "for a0 in 0..2:
  in0 = load y[a0]
  for a1 in 0..4:
    in1 = load s[0 == 4 * a0 + a1 ? 0 : 4 * a0 + a1 - 1]
    in2 = load x[4 * a0 + a1]
    v0 = in1 + in2
    s[4 * a0 + a1] = v0
    in3 = load s[4 * a0 + a1]
    v1 = in3 * in0
    out[a0, a1] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// Two more nests have the low digit of the steps, so the count would put it outside: a step would then read one no
    /// round has stored.
    #[test]
    fn the_digits_of_the_steps_keep_their_order() {
        let kernel = "for a in 0..2:
  for b in 0..4:
    old = load s[4 * a + b]
    new = load x[4 * a + b]
    sum = old + new
    s[4 * a + b + 1] = sum
for c in 0..4:
  v = load y[c]
  e = exp(v)
  out[c] = e
for d in 0..4:
  w = load z[d]
  f = neg(w)
  other[d] = f";
        let form = merged(kernel);
        assert!(form.contains("s[4 * a0 + a1 + 1] ="), "{form}");
        assert_eq!(form.matches("for ").count(), 3, "{form}");
    }

    /// The step reads cell `2 * (i % 4) + 1`, which is past `i` at some cells and behind it at others.
    #[test]
    fn a_cell_read_at_another_value_of_itself_is_mixed_not_a_step() {
        let kernel = "for t in 0..8:
  for i in 0..8:
    old = load s[1 <= t ? t - 1 : 0, 2 * (i % 4) + 1]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for c in 0..8:
  last = load s[7, c]
  out[c] = last";
        let shared = "for a0 in 0..8:
  for a1 in 0..8:
    in0 = load s[0 == a0 ? 0 : a0 - 1, 2 * (a1 % 4) + 1]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..8:
  in2 = load s[7, a2]
  out[a2] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step loads a value that another nest computes from the step before: the two run in one loop over the steps.
    #[test]
    fn a_state_is_read_back_through_another_nest() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, i]
    g = exp(old)
    kept[t, i] = g
  for i2 in 0..4:
    k = load kept[t, i2]
    new = load x[t, i2]
    sum = k + new
    s[t, i2] = sum
for c in 0..4:
  last = load s[7, c]
  out[c] = last";
        let shared = "for a0 in 0..4:
  for a1 in 0..8:
    in0 = load s[0 == a1 ? 0 : a1 - 1, a0]
    v0 = exp(in0)
    in1 = load x[a1, a0]
    kept[a1, a0] = v0
    in2 = load kept[a1, a0]
    v1 = in1 + in2
    s[a1, a0] = v1
  in3 = load s[7, a0]
  out[a0] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The call reads `kept` in every step, so its nest stands behind the one that stores every step of it.
    #[test]
    fn a_recurrence_stands_behind_the_stores_its_body_reads() {
        let kernel = "sub first(p0 in 0..4) -> v:
  v = load start[p0]
sub steps(p0 in 0..8, p1 in 0..4) -> r seed first[start]:
  q = recur(p0 - 1, p1)
  w = load kept[p0, p1]
  r = q + w
for t in 0..8:
  for i in 0..4:
    a = load x[t, i]
    g = exp(a)
    kept[t, i] = g
for c in 0..4:
  e = call steps[kept, start](7, c)
  out[c] = e";
        let shared = "sub s_d76331f7a3a6(p0 in 0..4) -> in0:
  in0 = load start[p0]
sub s_686e31e34535(p0 in 0..8, p1 in 0..4) -> v1 seed s_d76331f7a3a6[start]:
  in0 = load kept[p0, p1]
  v0 = recur(p0 - 1, p1)
  v1 = in0 + v0
for a0 in 0..4:
  for a1 in 0..8:
    in0 = load x[a1, a0]
    v0 = exp(in0)
    kept[a1, a0] = v0
  v1 = call s_686e31e34535[kept, start](7, a0)
  out[a0] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The cells the first state mixes are the steps of the second: the first keeps its own steps outside them.
    #[test]
    fn a_cell_one_nest_mixes_is_the_step_of_another() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, 3 - i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for u in 0..4:
  before = load r[1 <= u ? u - 1 : 0]
  last = load s[7, u]
  next = before * last
  r[u] = next
for c in 0..4:
  y0 = load r[c]
  out[c] = y0";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[0 == a0 ? 0 : a0 - 1, -a1 + 3]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..4:
  in2 = load s[7, a2]
  in3 = load r[0 == a2 ? 0 : a2 - 1]
  v1 = in2 * in3
  r[a2] = v1
  in4 = load r[a2]
  out[a2] = in4";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The second state sums the first over its cells, so the two share their steps alone: those stand outside the
    /// cells, however many nests have them.
    #[test]
    fn two_states_that_read_each_other_run_their_shared_steps_outermost() {
        let kernel = "for t in 0..5:
  for i in 0..8:
    old = load s[1 <= t ? t - 1 : 0, i]
    other = load r[1 <= t ? t - 1 : 0, i]
    sum = old + other
    s[t, i] = sum
  for j in 0..8:
    for k in 0..8:
      one = load s[t, k]
      w = load w[j, k]
      q = one * w
      acc <- add(acc, q) over k
    mine = load r[1 <= t ? t - 1 : 0, j]
    both = acc + mine
    r[t, j] = both
for c in 0..8:
  last = load r[4, c]
  out[c] = last
for d in 0..8:
  v = load x[d]
  p[d] = v";
        let shared = "for a0 in 0..5:
  for a1 in 0..8:
    in0 = load s[0 == a0 ? 0 : a0 - 1, a1]
    in1 = load r[0 == a0 ? 0 : a0 - 1, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..8:
    for a3 in 0..8:
      in2 = load s[a0, a3]
      in3 = load w[a2, a3]
      v1 = in2 * in3
      acc0 <- add(acc0, v1) over a3
    in4 = load r[0 == a0 ? 0 : a0 - 1, a2]
    v2 = acc0 + in4
    r[a0, a2] = v2
for a4 in 0..8:
  in5 = load r[4, a4]
  in6 = load x[a4]
  out[a4] = in5
  p[a4] = in6";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A load of a buffer the kernel stores reads what the kernel stores there, wherever the text has it: among the
    /// loops of the store and in a loop of its own.
    #[test]
    fn where_a_load_stands_beside_the_store_it_reads_says_nothing() {
        let store = "for k in 0..8:
  v = load y[k]
  b[k] = v";
        let load = "for c in 0..8:
  w = load b[c]
  p[c] = w";
        let shared = "for a0 in 0..8:
  in0 = load y[a0]
  b[a0] = in0
  in1 = load b[a0]
  p[a0] = in1";
        let one_loop = "for c in 0..8:
  w = load b[c]
  p[c] = w
  v = load y[c]
  b[c] = v";
        for kernel in [
            format!("{store}\n{load}"),
            format!("{load}\n{store}"),
            one_loop.into(),
        ] {
            assert_eq!(merged(&kernel), shared, "{kernel}");
        }
        assert_eq!(merged(shared), shared);
    }

    /// The one earlier step of a state of two is at a constant, which the nest still reads as an earlier step.
    #[test]
    fn a_state_of_two_steps_merges() {
        let kernel = "for t in 0..2:
  for i in 0..4:
    old = load s[0, 3 - i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for c in 0..4:
  last = load s[1, c]
  out[c] = last
for d in 0..4:
  v = load y[d]
  p[d] = v";
        let shared = "for a0 in 0..2:
  for a1 in 0..4:
    in0 = load s[0, -a1 + 3]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..4:
  in2 = load s[1, a2]
  in3 = load y[a2]
  out[a2] = in2
  p[a2] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// In storage order, each takes the first free loop of its extent.
    #[test]
    fn loops_no_buffer_speaks_of_are_one_by_their_extent() {
        let kernel = "for a in 0..4:
  for b in 0..8:
    v = load x[b, a]
    o[a, b] = v
for c in 0..8:
  for d in 0..4:
    w = load y[c, d]
    p[c, d] = w";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load y[a0, a1]
    in1 = load x[a0, a1]
    p[a0, a1] = in0
    o[a1, a0] = in1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A whole loop meets the loops of another nest by extent: the loop of six of `t16` is cut into the digits of three
    /// and two, which `t12`'s loops are, whether `t8` is stored in those loops or in a loop of its own.
    #[test]
    fn a_whole_loop_meets_the_loops_of_its_digits_by_extent() {
        let head = "for i in 0..6:
  a = load y[i]
  b = tanh(a)
  t16[i] = b
  t3[i] = a
";
        let own = "for i in 0..6:
  c = load y[5 - i]
  d = load x[i]
  e = c - d
  t8[i] = e
for p in 0..2:
  for q in 0..3:
    c = load y[5 - 3 * p - q]
    d = load x[3 * p + q]
    e = c - d
    t12[p, q] = e";
        let digits = "for p in 0..2:
  for q in 0..3:
    c = load y[5 - 3 * p - q]
    d = load x[3 * p + q]
    e = c - d
    t8[3 * p + q] = e
    t12[p, q] = e";
        let shared = "for a0 in 0..2:
  for a1 in 0..3:
    in0 = load y[-(3 * a0) - a1 + 5]
    in1 = load y[3 * a0 + a1]
    v0 = tanh(in1)
    in2 = load x[3 * a0 + a1]
    v1 = in0 - in2
    t16[3 * a0 + a1] = v0
    t8[3 * a0 + a1] = v1
    t3[3 * a0 + a1] = in1
    t12[a0, a1] = v1";
        assert_eq!(merged(&format!("{head}{own}")), shared);
        assert_eq!(merged(&format!("{head}{digits}")), shared);
        assert_eq!(merged(shared), shared);
    }

    /// What one nest stores and the other loads says which loop is which, though all have one extent.
    #[test]
    fn a_buffer_stored_and_loaded_the_other_way_round_swaps_the_loops() {
        let kernel = "for a in 0..8:
  for b in 0..8:
    v = load x[a, b]
    o[a, b] = v
for c in 0..8:
  for d in 0..8:
    w = load o[d, c]
    u = exp(w)
    p[c, d] = u";
        let shared = "for a0 in 0..8:
  for a1 in 0..8:
    in0 = load x[a1, a0]
    o[a1, a0] = in0
    in1 = load o[a1, a0]
    v0 = exp(in1)
    p[a0, a1] = v0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The nests are ordered by what they compute, so no order of the text decides the loops.
    #[test]
    fn the_order_the_nests_are_given_in_decides_nothing() {
        let nests = [
            "for a in 0..4:\n  for b in 0..8:\n    v = load x[b, a]\n    o[a, b] = v",
            "for c in 0..8:\n  for d in 0..4:\n    w = load y[c, d]\n    p[c, d] = w",
            "for e in 0..8:\n  u = load z[e]\n  r = exp(u)\n  q[e] = r",
        ];
        let first = merged(&nests.join("\n"));
        for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            assert_eq!(merged(&order.map(|at| nests[at]).join("\n")), first);
        }
    }

    /// The digits three nests read of one another through a clamp have one order: the merge and the normal form of the
    /// operations come to an end.
    #[test]
    fn digits_read_through_a_clamp_settle() {
        let form = merged(
            "for i in 0..2:
  for j in 0..2:
    for k in 0..4:
      a = load w[i, j, k]
      b[i, k, j] = a
for i in 0..4:
  for j in 0..4:
    c = load b[i / 2, 1 <= j ? j - 1 : 0, j % 2]
    d[j, i] = c
for t in 0..4:
  for i in 0..8:
    e = load b[i % 2, t, 0]
    old = load s[1 <= t ? t - 1 : 0, i]
    f = e + old
    g = 0.5 * f
    s[t, i] = g
for i in 0..4:
  for j in 0..2:
    for k in 0..8:
      m = load b[i / 2, 1 <= i ? i - 1 : 0, k % 2]
      n = load s[k % 4, 2 * i + j]
      o = m * n
      out[k, i, j] = o",
        );
        assert_eq!(form, merged(&form));
    }

    /// Two nests touch one cell of a buffer at an offset only where the offset is one value: at two values each runs
    /// its own loop, or the load would stand ahead of the store of its cell.
    #[test]
    fn two_loaded_offsets_are_one_place_only_where_they_are_one_value() {
        let kernel = |offset: &str| {
            merged(&format!(
                "i32 k = load K[0]
i32 m = load K[1]
for i in 0..8:
  x = load X[i]
  e = exp(x)
  b[k + i] = e
for j in 0..8:
  y = load b[{offset} + j]
  z = load Y[m, j]
  w = y * z
  out[j] = w"
            ))
        };
        assert_eq!(kernel("k").matches("for ").count(), 1, "{}", kernel("k"));
        assert_eq!(kernel("m").matches("for ").count(), 2, "{}", kernel("m"));
    }

    /// The order the nests are taken in follows what each computes. The loops the body had around a nest spelled its
    /// indices, so a key that read the spelling would let two nests change places from round to round.
    #[test]
    fn a_nest_is_one_key_whatever_its_indices_are_written_like() {
        let key = |stored: &str| {
            let source = body(&format!(
                "k = load K[0]
for i in 0..4:
  for j in 0..2:
    x = load X[i, j]
    b[{stored}] = x"
            ));
            let (mut loops, mut above, mut nests) = (Vec::new(), Vec::new(), Vec::new());
            gather(&source, &mut loops, &mut above, &mut 0, &mut nests).unwrap();
            nests.remove(0).in_storage_order().unwrap().0
        };
        assert_eq!(key("k + i + 4 * j"), key("k + 4 * j + i"));
        assert_eq!(key("k < i ? i + 4 * j : 0"), key("k < i ? 4 * j + i : 0"));
        assert_ne!(key("k + i + 4 * j"), key("k + 2 * i + j"));
    }

    #[test]
    fn a_nests_reductions_are_read_the_way_its_own_reads_go() {
        // Two sums of four rows share a loop, and the second reads both ways: the first is the same nest either way.
        let shared = "for i in 0..6:
  for j in 0..2:
    for k in 0..4:
      x = load X[j + k, 5 - i]
      w = load W[k]
      p = x * w
      s <- add(s, p) over k
    O[i, j] = s
for i in 0..6:
  for j in 0..2:
    for k in 0..2:
      u = load X[j + k, j / 2]
      t <- add(t, u) over k
    for k in 0..4:
      y = load Y[2 * k, 1 <= i ? i - 1 : 0]
      z = load Y[5 - k, 1]
      q = y * z
      m <- maximum(m, q) over k
    v = t + m
    P[i, j] = v";
        // Of one nest too: whether its two reductions share a loop is what the loops around them let.
        let parted = "w0 = load W[0]
for i in 0..6:
  for j in 0..2:
    for k in 0..3:
      a = load X[j + k, i]
      b = a * w0
      s <- add(s, b) over k
    for l in 0..3:
      for m in 0..3:
        c = load X[i % 2, i]
        d = load Y[5 - m, 2 * m + 2]
        e = c * d
        t <- maximum(t, e) over m
      u <- maximum(u, t) over l
    v = s - u
    O[i, j] = v
for i in 0..2:
  for j in 0..4:
    for l in 0..3:
      for k in 0..2:
        f = load X[i + k, 1]
        x <- add(x, f) over k
      z <- add(z, x) over l
    P[i, j] = z";
        for given in [shared, parted] {
            let one = operations_over_shared_loops(&body(given)).unwrap();
            assert_eq!(operations_over_shared_loops(&one).unwrap(), one);
        }
    }

    /// What a loop folds while it stores is a value to the nests behind it.
    #[test]
    fn a_nest_reads_a_total_stored_while_it_ran() {
        let form = merged(
            "for j in 0..2:
  for i in 0..4:
    for k in 0..3:
      x = load X[i, k]
      s <- add(s, x) over k
      O[i, j, k] = s
    y = load Y[j]
    p = s * y
    P[i, j] = p",
        );
        // The total is one value of a row, folded ahead of the columns that read it.
        let (rows, columns) = form.split_once("  for a2 in 0..2:").unwrap();
        assert!(rows.contains("acc0 <- add(acc0, in0) over a1"), "{form}");
        assert!(columns.contains("v0 = acc0 * in1"), "{form}");
    }

    /// A fold beside a store over the same loop shares it, whichever is written first.
    #[test]
    fn a_fold_shares_its_loop_with_a_store_beside_it() {
        let store = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    w = x * 2.0
    W[i, k] = w";
        let fold = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    m <- add(m, x) over k
  Y[i] = m";
        let form = merged(&format!("{store}\n{fold}"));
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(&format!("{fold}\n{store}")), form);
        assert_eq!(merged(&form), form);
    }

    /// A store that reads a fold's total waits for the last round of the fold: the two keep loops of their own. Two
    /// folds of one walk share it.
    #[test]
    fn a_store_that_reads_the_total_of_a_fold_stands_behind_it() {
        let kernel = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    m <- add(m, x) over k
    y = load T[i, k]
    n <- maximum(n, y) over k
  for j in 0..16:
    z = load S[i, j]
    w = z * m
    W[i, j] = w
  Y[i] = n";
        let form = merged(kernel);
        assert_eq!(form.matches("for ").count(), 3, "{form}");
        assert_eq!(merged(&form), form);
    }

    /// A reader of each step written inside the loop of steps or behind it is one kernel.
    #[test]
    fn a_reader_of_a_step_is_one_form_inside_the_steps_or_behind_them() {
        let inside = "for t in 0..4:
  for i in 0..4:
    old = load s[t, i]
    x = load X[t, i]
    new = old + x
    s[t + 1, i] = new
  for j in 0..4:
    now = load s[t + 1, j]
    e = exp(now)
    out[t, j] = e";
        let behind = "for t in 0..4:
  for i in 0..4:
    old = load s[t, i]
    x = load X[t, i]
    new = old + x
    s[t + 1, i] = new
for u in 0..4:
  for j in 0..4:
    now = load s[u + 1, j]
    e = exp(now)
    out[u, j] = e";
        let form = merged(inside);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(behind), form);
        assert_eq!(merged(&form), form);
    }

    /// Two states that each read the other's step before are one kernel, written in one loop of steps or in two.
    #[test]
    fn two_states_that_read_each_other_are_one_form_in_one_loop_of_steps_or_two() {
        let one = "for t in 0..4:
  for i in 0..4:
    p0 = load p[t, i]
    q0 = load q[t, i]
    sum = p0 + q0
    p[t + 1, i] = sum
    p1 = load p[t, i]
    q1 = load q[t, i]
    product = p1 * q1
    q[t + 1, i] = product";
        let two = "for t in 0..4:
  for i in 0..4:
    p0 = load p[t, i]
    q0 = load q[t, i]
    sum = p0 + q0
    p[t + 1, i] = sum
for u in 0..4:
  for j in 0..4:
    p1 = load p[u, j]
    q1 = load q[u, j]
    product = p1 * q1
    q[u + 1, j] = product";
        let form = merged(one);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(two), form);
        assert_eq!(merged(&form), form);
    }
    /// The step sums a column of its state, so the rows stand inside the steps; the column it repeats over stands
    /// outside them, with the seed and the reader of each step.
    #[test]
    fn a_cell_the_step_repeats_over_stands_outside_the_steps_though_the_step_mixes_another() {
        let kernel = "for a0 in 0..4:
  for a1 in 0..4:
    in0 = load seed[a0, a1]
    s[0, a0, a1] = in0
for t in 0..3:
  for r in 0..4:
    for c in 0..4:
      for k in 0..4:
        x = load s[t, k, c]
        acc <- add(acc, x) over k
      y = load s[t, r, c]
      v = y / acc
      s[t + 1, r, c] = v
for u in 0..3:
  for i in 0..4:
    for j in 0..4:
      z = load s[u + 1, i, j]
      out[u, i, j] = z";
        let shared = "for a0 in 0..4:
  for a1 in 0..4:
    in0 = load `seed`[a1, a0]
    s[0, a1, a0] = in0
  for a2 in 0..3:
    for a3 in 0..4:
      for a4 in 0..4:
        in1 = load s[a2, a4, a0]
        acc0 <- add(acc0, in1) over a4
      in2 = load s[a2, a3, a0]
      v0 = in2 / acc0
      s[a2 + 1, a3, a0] = v0
      in3 = load s[a2 + 1, a3, a0]
      out[a2, a3, a0] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A loop that is a window of its parent stays one where it joins a loop of the same extent that is none.
    #[test]
    fn a_joined_loop_keeps_the_window_either_nest_states() {
        let kernel = "for t in 0..4:
  for i in 0..4:
    x = load s[t - 1, i]
    y = load X[t, i]
    v = x + y
    s[t, i] = v
for u in 0..4 window(parent=u in 0..8, partition=true):
  for j in 0..4:
    z = load s[u, j]
    out[u, j] = z";
        let form = merged(kernel);
        assert!(
            form.starts_with("for a0 in 0..4 window(parent=a0 in 0..8, partition=true):"),
            "{form}"
        );
    }

    /// Two stores whose indices name no loop and stand a constant apart store other cells.
    #[test]
    fn stores_a_constant_apart_are_other_cells() {
        let kernel = "f16 v = load x[lane]
w = exp(v)
a[lane] = w
f16 u = load x[lane + 16]
y = exp(u)
a[lane + 16] = y";
        let form = merged(kernel);
        assert_eq!(form.matches("] = ").count(), 2, "{form}");
        let same = kernel.replace("a[lane + 16]", "a[lane]");
        assert!(operations_over_shared_loops(&body(&same)).is_err());
    }

    /// A guarded load of the cell the next round stores reads it once it is stored, as an unguarded one does: the
    /// loops stay two.
    #[test]
    fn a_guarded_load_of_a_later_round_keeps_its_loop() {
        let kernel = "for i in 0..4:
  v = load x[i]
  t[i] = v
for j in 0..4:
  if j < 3:
    u = load t[j + 1]
    y[j] = u";
        assert_eq!(
            merged(kernel).matches("for ").count(),
            2,
            "{}",
            merged(kernel)
        );
    }

    /// Two guarded stores of one cell are two stores of it.
    #[test]
    fn guarded_stores_of_one_cell_are_refused() {
        let kernel = "for i in 0..4:
  v = load x[i]
  t[i] = v
for j in 0..4:
  if j < 3:
    w = load y[j]
    t[3 - j] = w";
        assert!(operations_over_shared_loops(&body(kernel)).is_err());
    }

    /// A loop whose extent is a multiple of a loop of another nest that nothing pairs is cut so that its lowest digit
    /// is that loop; where the two may not share, nothing is cut.
    #[test]
    fn a_loop_a_multiple_of_a_lone_loop_is_cut_to_meet_it() {
        let kernel = "for i in 0..4:
  for j in 0..8:
    x = load x[i, j]
    a[i, j] = x
for m in 0..24:
  y = load y[m]
  b[m] = y";
        let form = merged(kernel);
        assert!(
            form.contains("b[a0 + 8 * a1]") && form.matches("for ").count() == 3,
            "{form}"
        );
        let apart = "for m in 0..24:
  y = load y[m]
  b[m] = y
for i in 0..4:
  for j in 0..8:
    x = load b[8 * i + j + 1]
    a[i, j] = x";
        let form = merged(apart);
        assert!(form.contains("b[a0]"), "{form}");
    }

    /// A store in each branch of one conditional is one store of the cell in a round.
    #[test]
    fn stores_in_the_two_branches_of_a_conditional_are_one_store() {
        let kernel = "for m in 0..4:
  c = load flag[m]
  x = load a[m]
  y = load b[m]
  if c > 0:
    out[m] = x
  else:
    out[m] = y";
        assert!(operations_over_shared_loops(&body(kernel)).is_ok());
    }

    /// A load outside the loop its own store stands in reads the cell once, before that loop stores it: no loop holds
    /// the two, so there is no order of the loops to give them.
    #[test]
    fn a_load_outside_the_loop_of_its_own_store_is_refused() {
        let kernel = "for i in 0..4:
  v = load s[i]
  for k in 0..3:
    x = load y[i, k]
    p = v + x
    s[i] = p";
        assert!(operations_over_shared_loops(&body(kernel)).is_err());
        let held = "for i in 0..4:
  for k in 0..3:
    v = load s[i]
    x = load y[i, k]
    p = v + x
    s[i] = p";
        assert_eq!(merged(held).matches("for ").count(), 2, "{}", merged(held));
    }

    /// A read of the other sibling's buffer at a transposed cell beside a plain read of another settles on one join.
    #[test]
    fn a_transposed_read_beside_a_plain_one_settles() {
        let kernel = "for i in 0..2:
  for j in 0..2:
    x = load a[i, j]
    y = load b[i, j]
    t = x * y
    c[i, j] = t
for i in 0..2:
  for j in 0..2:
    x = load a[j, i]
    y = load b[i, j]
    u = x + y
    d[i, j] = u";
        let form = merged(kernel);
        assert_eq!(merged(&form), form);
    }
}
