//! Where a recurrence is read at its seed: before its first step, and at a cell no earlier step defined. Both reads are
//! calls of the seed.
//!
//! A call that names a step before the first one is a read of the seed wherever it stands ([`read_before_first`]).
//!
//! A state holds its seed until a step defines a cell, and a step that keeps the state as it stands wherever a test
//! fails defines exactly the cells the test holds for. Where the test pins one coordinate of the cell to the step
//! (`s + 2 == i`: step `s` defines row `s + 2`), a read at a coordinate no earlier step reached is what the seed
//! holds there, and it is spelled so: a call of the seed.
//!
//! A forward substitution reads its coefficients from the row it is about to define. That row is still the seed, so
//! the step's coefficients are no part of its state, and the step is affine in what is.
//!
//! Which copy of the value a kernel reads is where its bytes come from, and that is a lowering's to say, not this
//! form's: a kernel that keeps its state in shared memory serves such a read from the state it holds, which still
//! is the seed there (`lowering/kernel/035_shared_carry`).

use std::sync::Arc;

use super::subroutines::RETURN;
use super::{inner_ctx, with_bodies};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, IntegerPolyhedron, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::statement::*;
use crate::{Name, Result};

/// Where a recurrence's step defines one coordinate past the step and keeps every other cell: its result is a
/// choice between the new cells and its value at the same cell a step back.
struct Ahead {
    step: Name,
    position: usize,
    ahead: i64,
}

/// `stored`, the kernel that stores a recurrence (`normalize::subroutines`), with every read of the recurrence at a
/// coordinate no earlier step reached a call of its `seed`.
pub(crate) fn read_recurrence_seeds(stored: &Body, seed: &Arc<Subroutine>) -> Result<Body> {
    match ahead(stored) {
        Some(found) => seeded_calls(stored, &found, seed, &SimplifyCtx::empty()),
        None => Ok(stored.clone()),
    }
}

/// `call`, where it calls a recurrence at a step before its first, as the call of the seed at the same cell.
pub(crate) fn read_before_first(call: &Call) -> Option<Call> {
    let seed = call.target.seed.as_ref()?;
    let step = call
        .args
        .first()
        .filter(|step| step.free_vars().is_empty())?;
    let step = step.simplify(&SimplifyCtx::empty()).ok()?;
    step.int_literal().filter(|step| *step < 0)?;
    Some(Call {
        name: call.name,
        target: SubroutineRef(seed.clone()),
        args: call.args[1..].to_vec().into(),
        recur: None,
    })
}

fn ahead(body: &Body) -> Option<Ahead> {
    let definitions = body.definitions();
    for stmt in body.stmts() {
        if let Statement::Loop(l) = &**stmt
            && let Some(found) = ahead(&l.body)
        {
            return Some(found);
        }
        let Statement::Write(write) = &**stmt else {
            continue;
        };
        if write.output != Name::from(RETURN) {
            continue;
        }
        let step = *write.index.first()?.as_var()?;
        let Some(Statement::Select(select)) = definitions
            .get(&write.values[0])
            .map(|found| &**found.stmt())
        else {
            return None;
        };
        let [new, kept] = &select.branches[..] else {
            return None;
        };
        let Some(Statement::Recur(old)) = definitions.get(&kept.value).map(|found| &**found.stmt())
        else {
            return None;
        };
        let back = Expression::binary(
            Operation::Subtract,
            Expression::var(&step),
            Expression::int(1),
        );
        // An index is an integer whatever it reads.
        let same = Affine::difference(&old.args[0], &back, &|_| true)
            .is_some_and(|gap| gap.constant == 0 && gap.terms.is_empty())
            && old.args[1..] == write.index[1..];
        if !kept.select.is_truthy() || !same {
            return None;
        }
        // The first coordinate of the cell the test pins a constant ahead of the step. The step and the cells are
        // the coordinates.
        let (held, _) = IntegerPolyhedron::of(&new.select, &|name| {
            name == step || write.index.iter().any(|cell| cell.as_var() == Some(&name))
        });
        return held.pinned_to(step).into_iter().find_map(|(name, ahead)| {
            let position = write
                .index
                .iter()
                .skip(1)
                .position(|cell| cell.as_var() == Some(&name))?;
            Some(Ahead {
                step,
                position,
                ahead,
            })
        });
    }
    None
}

fn seeded_calls(
    body: &Body,
    found: &Ahead,
    seed: &Arc<Subroutine>,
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
                .map(|child| seeded_calls(child, found, seed, &inner))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        if let Statement::Recur(recur) = &*stmt
            && recur.args.len() > found.position + 1
        {
            // Steps before this one reached the coordinates below `step + ahead`: a read at or past it finds the seed.
            let reached = Expression::binary(
                Operation::Add,
                Expression::var(&found.step),
                Expression::int(found.ahead),
            );
            let past = Expression::binary(
                Operation::Subtract,
                recur.args[found.position + 1].clone(),
                reached,
            )
            .simplify(ctx)?;
            if past.range(ctx).is_some_and(|range| range.lo >= 0) {
                stmt = Arc::new(Statement::Call(Call {
                    name: recur.name,
                    target: SubroutineRef(seed.clone()),
                    args: recur.args[1..].to_vec().into(),
                    recur: None,
                }));
            }
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A row a step: row `s + 2` is what it holds plus its own cells times the rows above, read from the state.
    const WALK: &str = "
sub seeded(i in 0..8, j in 0..8) -> x:
  x = load T[i, j]
sub S(s in 0..5, i in 0..8, j in 0..8) -> v seed seeded[T]:
  for k in 0..s + 2 of 8:
    c = recur(s - 1, s + 2, k)
    x = recur(s - 1, k, j)
    p = c * x
    acc <- add(acc, p) over k
  own = recur(s - 1, s + 2, j)
  new = acc + own
  old = recur(s - 1, i, j)
  v = select:
    new when s + 2 == i && j < s + 2
    old when true
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      v = call S[T](s, i, j)
      out[s, i, j] = v
";

    /// The reads of the recurrence its normal form keeps, and its text.
    fn recurs(given: &str) -> (usize, String) {
        let seen = text(&normalize_body(&body(given)).unwrap());
        (seen.matches("recur(").count(), seen)
    }

    #[test]
    fn a_read_of_the_row_a_step_is_about_to_define_is_a_call_of_the_seed() {
        // The rows above may have been defined, and the cell a step keeps is any cell: both stay reads of the state.
        let (kept, seen) = recurs(WALK);
        assert_eq!(kept, 2, "{seen}");
    }

    #[test]
    fn a_read_of_a_row_an_earlier_step_defined_stays() {
        let (kept, seen) =
            recurs(&WALK.replace("c = recur(s - 1, s + 2, k)", "c = recur(s - 1, s + 1, k)"));
        assert_eq!(kept, 3, "{seen}");
    }

    #[test]
    fn a_recurrence_whose_step_keeps_no_cell_as_it_stands_is_left_alone() {
        // The read of the cell as it stood is read by nothing now, and is gone: the three others stay.
        let (kept, seen) = recurs(&WALK.replace("old when true", "new when true"));
        assert_eq!(kept, 3, "{seen}");
    }

    #[test]
    fn a_call_at_the_step_before_the_first_is_the_seed_at_the_cell() {
        let at = |step: &str| {
            let call = format!("v = call S[T]({step}, i, j)");
            text(&normalize_body(&body(&WALK.replace("v = call S[T](s, i, j)", &call))).unwrap())
        };
        assert!(!at("0 - 1").contains("call"), "{}", at("0 - 1"));
        assert!(at("0").contains("seed"), "{}", at("0"));
    }
}
