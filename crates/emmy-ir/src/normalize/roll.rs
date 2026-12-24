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
}
