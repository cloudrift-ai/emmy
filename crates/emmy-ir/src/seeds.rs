//! The seed reading: a read of a carried state at a cell no earlier step defined is a read of the seed.
//!
//! A state holds its seed until a step defines a cell, and a step that keeps the state as it stands wherever a test
//! fails defines exactly the cells the test holds for. Where the test pins one coordinate of the cell to the step
//! (`s + 2 == i`: step `s` defines row `s + 2`), a read at a coordinate no earlier step reached is what the seed
//! holds there. [`read_seeds`] spells it so: a load of the seed buffer, or the seed's number.
//!
//! A forward substitution reads its coefficients from the row it is about to define. That row is still the seed, so
//! the step's coefficients are no part of its state, and the step is affine in what is.
//!
//! This is a reading a pass asks for, not a step of the normal form: which copy of a value a kernel reads is where
//! its bytes come from. A kernel that keeps its state in shared memory reads the row from there, and spelled as a
//! read of the seed buffer the same row comes from global memory once a cell (measured on a 64-row forward
//! substitution: 42 us against 516). It enters the normal form when a lowering serves a seed read from the state
//! it has resident.

use std::sync::Arc;

use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx};
use crate::field::NumOr;
use crate::normalize::selects::affine;
use crate::normalize::{inner_ctx, with_bodies};
use crate::statement::*;
use crate::{Name, Result};

/// A state whose step defines the cells at one coordinate past the step: `cell[position] == step + ahead`.
struct Reached {
    state: Name,
    seed: NumOr<Name>,
    step: Name,
    position: usize,
    ahead: i64,
}

/// `body` with every read of a carried state at a cell no earlier step defined read from the seed.
pub fn read_seeds(body: &Body) -> Result<Body> {
    within(body, &SimplifyCtx::empty())
}

fn within(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let mut bodies: Vec<Body> = Vec::with_capacity(nested.len());
            for child in &nested {
                let mut child = within(child, &inner)?;
                if let Statement::Loop(l) = &*stmt {
                    let mut states = Vec::new();
                    reached(&child, l.axis.name, &mut states);
                    for state in &states {
                        child = seeded(&child, state, &inner)?;
                    }
                }
                bodies.push(child);
            }
            stmt = with_bodies(&stmt, bodies);
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

/// The states the loop over `step` carries whose step defines one coordinate past the step and keeps every other
/// cell: the carry's value is a choice between the new cells and a read of the same cell a step back.
fn reached(body: &Body, step: Name, out: &mut Vec<Reached>) {
    let definitions = body.definitions();
    for stmt in body.stmts() {
        if let Statement::Loop(l) = &**stmt
            && !l
                .body
                .stmts()
                .iter()
                .any(|inner| matches!(&**inner, Statement::Accum(_)))
        {
            reached(&l.body, step, out);
        }
        let Statement::Carry(carry) = &**stmt else {
            continue;
        };
        if carry.index.first().and_then(|first| first.as_var()) != Some(&step) {
            continue;
        }
        let Some(Statement::Select(select)) =
            definitions.get(&carry.value).map(|found| &**found.stmt())
        else {
            continue;
        };
        let [new, kept] = &select.branches[..] else {
            continue;
        };
        let Some(Statement::Load(old)) = definitions.get(&kept.value).map(|found| &**found.stmt())
        else {
            continue;
        };
        let back = Expression::binary(
            Operation::Subtract,
            Expression::var(&step),
            Expression::int(1),
        );
        let same = old.input == carry.name
            && old.index.len() == carry.index.len()
            && affine(&Expression::binary(
                Operation::Subtract,
                old.index[0].clone(),
                back,
            ))
            .is_some_and(|(anchor, coefficients)| anchor == 0 && coefficients.is_empty())
            && old.index[1..] == carry.index[1..];
        if !kept.select.is_truthy() || !same {
            continue;
        }
        for conjunct in new.select.chain(Operation::LogicalAnd) {
            let Some((Operation::Equal, left, right)) = conjunct.as_binary() else {
                continue;
            };
            let difference = Expression::binary(Operation::Subtract, left.clone(), right.clone());
            let Some((anchor, coefficients)) = affine(&difference) else {
                continue;
            };
            let [a, b] = &coefficients[..] else {
                continue;
            };
            // `sign * (step - cell) + anchor == 0`: the cell is the step plus `sign * anchor`.
            let (of_step, of_cell) = if a.0 == step { (a, b) } else { (b, a) };
            let position = carry
                .index
                .iter()
                .skip(1)
                .position(|cell| cell.as_var() == Some(&of_cell.0));
            if of_step.0 != step || of_step.1.abs() != 1 || of_cell.1 != -of_step.1 {
                continue;
            }
            if let Some(position) = position {
                out.push(Reached {
                    state: carry.name,
                    seed: carry.seed.clone(),
                    step,
                    position,
                    ahead: anchor * of_step.1,
                });
                break;
            }
        }
    }
}

/// `body`, the body of the loop that carries `state`, with every read of it at a coordinate no earlier step reached
/// read from the seed.
fn seeded(body: &Body, state: &Reached, ctx: &SimplifyCtx) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| seeded(child, state, &inner))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        if let Statement::Load(load) = &*stmt
            && load.input == state.state
            && load.names.len() == 1
            && load.index.len() > state.position + 1
        {
            // Steps before this one reached the coordinates below `step + ahead`: a read at or past it finds the seed.
            let reached = Expression::binary(
                Operation::Add,
                Expression::var(&state.step),
                Expression::int(state.ahead),
            );
            let past = Expression::binary(
                Operation::Subtract,
                load.index[state.position + 1].clone(),
                reached,
            )
            .simplify(ctx)?;
            if past.range(ctx).is_some_and(|range| range.lo >= 0) {
                stmt = Arc::new(match &state.seed {
                    NumOr::Value(seed) => Statement::Load(Load {
                        input: *seed,
                        index: load.index[1..].to_vec().into(),
                        ..load.clone()
                    }),
                    NumOr::Num(number) => Statement::Let(Let {
                        name: load.names[0],
                        value: Expression::float(number.as_f64()),
                        dtype: load.dtype,
                    }),
                });
            }
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

#[cfg(test)]
mod tests {
    use super::read_seeds;
    use crate::normalize::testing::*;

    /// A row a step: row `s + 2` is what it holds plus its own cells times the rows above, read from the state.
    const WALK: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      for k in 0..s + 2 of 8:
        c = load S[s - 1, s + 2, k]
        x = load S[s - 1, k, j]
        p = c * x
        acc <- add(acc, p) over k
      own = load S[s - 1, s + 2, j]
      new = acc + own
      old = load S[s - 1, i, j]
      v = select:
        new when s + 2 == i && j < s + 2
        old when true
      S[s, i, j] <- v seed seeded
      out[i, j] = v
";

    #[test]
    fn a_read_of_the_row_a_step_is_about_to_define_is_a_read_of_the_seed() {
        let seen = text(&read_seeds(&body(WALK)).unwrap());
        assert!(seen.contains("c = load seeded[s + 2, k]"), "{seen}");
        assert!(seen.contains("own = load seeded[s + 2, j]"), "{seen}");
        // The rows above may have been defined, and the cell a step keeps is any cell: both stay reads of the state.
        assert!(
            seen.contains("x = load S[s - 1, k, j]") && seen.contains("old = load S[s - 1, i, j]"),
            "{seen}"
        );
    }

    #[test]
    fn a_seed_that_is_a_number_is_that_number() {
        let seen = text(&read_seeds(&body(&WALK.replace("seed seeded", "seed 0.0"))).unwrap());
        assert!(!seen.contains("load S[s - 1, s + 2"), "{seen}");
    }

    #[test]
    fn a_read_of_a_row_an_earlier_step_defined_stays() {
        let seen = text(
            &read_seeds(&body(&WALK.replace(
                "c = load S[s - 1, s + 2, k]",
                "c = load S[s - 1, s + 1, k]",
            )))
            .unwrap(),
        );
        assert!(seen.contains("c = load S[s - 1, s + 1, k]"), "{seen}");
    }

    #[test]
    fn a_state_whose_step_keeps_no_cell_as_it_stands_is_left_alone() {
        let given = WALK.replace("old when true", "new when true");
        let seen = text(&read_seeds(&body(&given)).unwrap());
        assert!(seen.contains("c = load S[s - 1, s + 2, k]"), "{seen}");
    }
}
