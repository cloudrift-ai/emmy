//! The roll: a chain of values that are one step taken again and again is one recurrence.
//!
//! A Python loop leaves the tracer unrolled: the value step `j` computes reads the value step `j - 1` computed.
//! Joined, each such value is a subroutine that calls the one before it, and written out the chain doubles at every
//! link a step reads at more than one cell. So the roll runs ahead of the writing out, on the body as it is given,
//! and again once the rule for what is a subroutine has named the values of a body given without them
//! ([`normalize_uncached`](super::normalize_uncached)).
//!
//! The roll itself is the roll by skeleton ([`super::skeleton`]): it reads the subroutines a body reaches, and a
//! chain among the statements of a kernel written out is none it reads.

use std::sync::Arc;

use super::skeleton::roll_skeletons;
use super::subroutines::{RETURN, is_store, unnest};
use crate::axis::Axis;
use crate::body::Body;
use crate::statement::{Statement, Write};
use crate::{Error, Name, Result};

/// `body` with every chain of values that is a recurrence rolled into one ([`roll_skeletons`]).
pub(crate) fn roll_chains(body: &Body) -> Result<Body> {
    roll_skeletons(body, false)
}

/// [`roll_chains`] of the chains that are walks alone: what the roll takes of a chain among the statements, which
/// stays the statements it is where it is none.
pub(crate) fn roll_walks(body: &Body) -> Result<Body> {
    roll_skeletons(body, true)
}

/// What a step's kernel stores to one buffer ([`stored`]): the statements, the axis of each index entry, the value.
pub(super) type Stored = (Body, Vec<Option<Arc<Axis>>>, Name);

/// What `walked`, the kernel of a step, stores to `output`: the statements it is computed with, the loops around
/// its store taken off, the axis of each entry of the store's index and the name of the value. An entry of one
/// position has no loop left, and so no axis.
pub(super) fn stored(walked: &Body, output: Name) -> Result<Stored> {
    // The kernel with that store alone, as the kernel that stores a subroutine is.
    let alone = walked
        .map_stmts(&mut |stmt| match &**stmt {
            Statement::Write(write) if write.output == output => {
                Some(Arc::new(Statement::Write(Write {
                    output: Name::from(RETURN),
                    ..write.clone()
                })))
            }
            Statement::Write(_) => None,
            _ => Some(stmt.clone()),
        })
        .pruned(&[])?;
    let (flat, around, store) = unnest(&alone, &is_store)?;
    let mut axes = Vec::with_capacity(store.index.len());
    for cell in store.index.iter() {
        axes.push(match cell.as_var() {
            Some(bound) => Some(
                around
                    .iter()
                    .find(|axis| axis.name == *bound)
                    .cloned()
                    .ok_or_else(|| Error::Value("a step stores at a name no loop binds".into()))?,
            ),
            None => None,
        });
    }
    Ok((Body::new(flat), axes, store.values[0]))
}

#[cfg(test)]
mod tests {
    use super::roll_chains;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A state held in a buffer makes `b`, `b + u` and `b + 2 * u` a chain. The kernel written out is what the lift
    /// made of it, so only its normal form rolls one.
    #[test]
    fn a_body_written_out_gains_no_recurrence() {
        let held = body(
            "for t in 1..3:
  for i in 0..4:
    back = load state[t - 1, i]
    x = load a[t, i]
    u = x * back
    b = load b[t, i]
    s = u + b
    o = s + u
    state[t, i] = s
    out[t, i] = o",
        );
        let seen = text(&crate::normalize::written_out(&held).unwrap());
        assert!(!seen.contains("call "), "{seen}");
    }

    /// A state over four by four cells, each step a product of the state before with a matrix of the step: the
    /// state is read at other cells than the one a step stores, so written out every step derives the one before.
    fn products(steps: usize, seed: &str) -> String {
        let mut text = format!("sub start(i in 0..4, j in 0..4) -> z:\n  {seed}\n");
        let mut before = "start".to_string();
        let mut buffers = if seed.contains("load") { "S" } else { "" }.to_string();
        for step in 0..steps {
            text.push_str(&format!(
                "sub s{step}(i in 0..4, j in 0..4) -> v:
  for k in 0..4:
    x = call {before}[{buffers}](i, k)
    w = load W[{step}, k, j]
    y = x * w
    acc <- add(acc, y) over k
  u = load U[{step}, i, j]
  v = acc + u
"
            ));
            before = format!("s{step}");
            buffers = if seed.contains("load") {
                "S, W, U"
            } else {
                "W, U"
            }
            .to_string();
        }
        text.push_str(&format!(
            "for a in 0..4:
  for b in 0..4:
    p = call {before}[{buffers}](a, b)
    out[a, b] = p"
        ));
        text
    }

    #[test]
    fn a_chain_of_steps_that_read_the_state_at_other_cells_is_one_recurrence() {
        for (seed, steps) in [
            ("let f32 z = 0.0", 3),
            ("z = load S[i, j]", 3),
            ("let f32 z = 0.0", 2),
        ] {
            let given = body(&products(steps, seed));
            let rolled = roll_chains(&given).unwrap();
            let spelled = text(&rolled);
            assert_eq!(spelled.matches(" seed ").count(), 1, "{spelled}");
            assert!(
                spelled.contains(&format!("_step in 0..{steps}")),
                "{spelled}"
            );
            assert!(spelled.contains("recur(_step - 1, "), "{spelled}");
            // The body reads the recurrence at its last step, and the form is final.
            assert!(
                spelled.contains(&format!("({}, a, b)", steps - 1)),
                "{spelled}"
            );
            let normal = normalize_body(&given).unwrap();
            assert_eq!(
                text(&normal).matches(" seed ").count(),
                1,
                "{}",
                text(&normal)
            );
            let again = written_out_afresh(&text(&normal));
            assert!(again == normal, "{}\n{}", text(&normal), text(&again));
        }
    }

    fn normal(given: &str) -> String {
        let once = normalize_body(&body(given)).unwrap();
        assert_eq!(afresh(&text(&once)), once, "{}", text(&once));
        text(&once)
    }

    #[test]
    fn a_step_that_would_read_one_row_twice_is_no_step_ahead() {
        // `s3` is `x7 - x5 + s1`, and `s1` is the start. `x0 - x0` added to the start is the start too, of a row the
        // kernel does not read.
        let mut source = "for j in 0..5:\n  s = load S[j]\n".to_string();
        for (at, row) in [3, 3, 5, 7].iter().enumerate() {
            let before = match at {
                0 => "s".to_string(),
                _ => format!("s{}", at - 1),
            };
            source.push_str(&format!(
                "  x{at} = load X[{row}, j]\n  s{at} = x{at} - {before}\n  out[{at}, j] = s{at}\n"
            ));
        }
        let seen = normal(&source);
        assert!(!seen.contains("* p0, p1]"), "{seen}");
    }
}
