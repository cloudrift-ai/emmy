//! The roll: a chain of values that are one step taken again and again is one recurrence.
//!
//! A Python loop leaves the tracer unrolled: the value step `j` computes reads the value step `j - 1` computed.
//! Joined, each such value is a subroutine that calls the one before it, and written out the chain doubles at every
//! link a step reads at more than one cell. So the roll runs ahead of the writing out, on the body as it is given,
//! and again once the rule for what is a subroutine has named the values of a body given without them
//! ([`normalize_uncached`](super::normalize_uncached)).
//!
//! The roll itself is the roll by skeleton ([`super::skeleton`]), which reads the subroutines a body reaches. A chain
//! among the statements of a kernel written out is made subroutines first
//! ([`super::repeated::chain_among_the_statements`]).

use std::collections::HashMap;
use std::sync::Arc;

use super::outline::stored_subroutine;
use super::skeleton::roll_skeletons;
use super::subroutines::{is_store, unnest};
use crate::axis::Axis;
use crate::body::Body;
use crate::statement::{Call, Statement, Write};
use crate::{Error, Name, Result};

/// `body` with every chain of values that is a recurrence rolled into one ([`roll_skeletons`]). A chain may end in a
/// store, so what the body stores is read as a value like the others ([`stores_named`]).
pub(crate) fn roll_chains(body: &Body) -> Result<Body> {
    let named = stores_named(body)?;
    let rolled = roll_skeletons(&named, false)?;
    Ok(match rolled.ptr_eq(&named) {
        true => body.clone(),
        false => rolled,
    })
}

/// `body` with each value it stores that calls a value over cells like its own a call of a subroutine too
/// ([`stored_subroutine`]): such a value may be the next state of the chain the other is in.
fn stores_named(body: &Body) -> Result<Body> {
    let mut named: HashMap<Name, Arc<Statement>> = HashMap::new();
    for here in body.writes() {
        let Statement::Write(write) = &**here.stmt() else {
            continue;
        };
        let Some((sub, others)) = stored_subroutine(body, write.output)? else {
            continue;
        };
        let alike = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Call(call) => {
                let axes = &call.target.axes;
                !call.target.is_recurrence()
                    && !call.target.is_open()
                    && axes.len() == sub.axes.len()
                    && axes
                        .iter()
                        .zip(sub.axes.iter())
                        .all(|(a, b)| a.extent == b.extent)
            }
            _ => false,
        };
        if others.is_empty() && sub.body.iter_stmts().iter().any(alike) {
            let name = Name::new(&format!("{}__stored", write.values[0]));
            named.insert(write.output, Call::of(name, &sub, write.index.clone()));
        }
    }
    if named.is_empty() {
        return Ok(body.clone());
    }
    let called = body.map(&mut |stmt| {
        let Statement::Write(write) = &**stmt else {
            return Some(vec![stmt.clone()]);
        };
        let Some(call) = named.get(&write.output) else {
            return Some(vec![stmt.clone()]);
        };
        let stored = Write {
            values: call.defines().into_iter().collect(),
            ..write.clone()
        };
        Some(vec![call.clone(), Arc::new(Statement::Write(stored))])
    });
    called.pruned(&[])
}

/// [`roll_chains`] for a chain among the statements: the partial products or sums of one associative operation that
/// nothing else reads stay the statements they are.
pub(crate) fn roll_walks(body: &Body) -> Result<Body> {
    roll_skeletons(body, true)
}

/// What a step's kernel stores ([`stored`]): the statements, the axis of each index entry, the value.
pub(super) type Stored = (Body, Vec<Option<Arc<Axis>>>, Name);

/// What `walked`, the kernel of a step, stores: the statements it is computed with, the loops around its store taken
/// off, the axis of each entry of the store's index and the name of the value. An entry of one position has no loop
/// left, and so no axis.
pub(super) fn stored(walked: &Body) -> Result<Stored> {
    let (flat, around, store) = unnest(&walked.pruned(&[])?, &is_store)?;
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

    /// The steps of the one recurrence `given` is written out with, and what it starts from.
    fn walk(given: &str) -> (usize, String) {
        let seen = text(&crate::normalize::written_out(&body(given)).unwrap());
        let walks: Vec<&str> = seen
            .lines()
            .filter(|line| line.contains(" seed "))
            .collect();
        let [only] = walks[..] else {
            panic!("{} recurrences in\n{seen}", walks.len());
        };
        let count = only.split("in 0..").nth(1).unwrap();
        let count = count.split([',', ')']).next().unwrap();
        let seed = only.split(" seed ").nth(1).unwrap().trim_end_matches(':');
        (count.parse().unwrap(), seed.to_string())
    }

    /// A join leaves the last state of a chain where the kernel stores it, a statement among the others. It is a step
    /// like the ones before it, and so is each state another store holds.
    #[test]
    fn a_state_the_kernel_stores_is_a_step_of_the_walk() {
        let state = |step: usize, from: &str| {
            format!(
                "  x = load X[{step}, i]\n  y = call {from}(i)\n  z = call {from}(3 - i)\n  a = y + x\n  v = a * z\n"
            )
        };
        let sub = |step: usize, from: &str| {
            format!("sub s{step}(i in 0..4) -> v:\n{}", state(step, from))
        };
        let given = format!(
            "sub start(i in 0..4) -> v:\n  v = load S[i]\n{}{}for i in 0..4:\n{}  out[i] = v",
            sub(0, "start[S]"),
            sub(1, "s0[X, S]"),
            state(2, "s1[X, S]"),
        );
        assert_eq!(walk(&given).0, 3);
    }

    /// The first state takes the fill through a product: the fill is what the walk starts from all the same, and the
    /// two states are two steps.
    #[test]
    fn a_walk_starts_from_the_fill_its_first_state_reaches() {
        let step = |step: usize, from: &str| {
            format!(
                "sub p{step}(i in 0..4) -> v:
  g = load G[{step}]
  s = call {from}(i)
  v = g * s
sub s{step}(i in 0..4) -> v:
  x = load X[{step}, i]
  p = call p{step}[G{}](i)
  v = x + p
",
                if step == 0 { "" } else { ", X" }
            )
        };
        let given = format!(
            "sub fill(i in 0..4) -> v:\n  let f32 v = 0.5\n{}{}for i in 0..4:\n  s = call s1[X, G](i)\n  t = exp(s)\n  out[i] = t",
            step(0, "fill[]"),
            step(1, "s0[X, G]"),
        );
        assert_eq!(walk(&given), (2, "0.5".to_string()));
    }

    /// A step that takes the state through a value of its own beside the state is told from the third state on. The
    /// two ahead of it are steps too, one after the other: the walk starts from what the first of them loads.
    #[test]
    fn every_state_ahead_of_the_proved_steps_is_asked_for_what_it_starts_from() {
        let mut given = String::new();
        for step in 0..4 {
            let read = |at: &str| match step {
                0 => format!("load S[{at}]"),
                _ => format!("call s{}[S, X]({at})", step - 1),
            };
            given += &format!(
                "sub d{step}(i in 0..4) -> v:
  a = {}
  x = load X[{step}, i]
  v = a * x
sub s{step}(i in 0..4) -> v:
  a = {}
  d = call d{step}[S, X](i)
  v = a + d
",
                read("3 - i"),
                read("i"),
            );
        }
        given += "for i in 0..4:\n  s = call s3[S, X](i)\n  t = exp(s)\n  out[i] = t";
        assert_eq!(walk(&given).0, 4);
    }

    /// A row sum and a column sum by turns: three rounds are enough to tell that the steps are two states long, and
    /// what reads the last state is no step of the walk.
    #[test]
    fn steps_two_states_long_are_told_by_three_rounds() {
        let mut given = String::from("sub s0(i in 0..3, j in 0..3) -> v:\n  v = load S[i, j]\n");
        for state in 1..=6 {
            let read = if state % 2 == 1 { "i, m" } else { "m, j" };
            let from = state - 1;
            given += &format!(
                "sub s{state}(i in 0..3, j in 0..3) -> v:
  for m in 0..3:
    x = call s{from}[S]({read})
    t <- add(t, x) over m
  y = call s{from}[S](i, j)
  v = y / t
"
            );
        }
        given += "for i in 0..3:\n  for j in 0..3:\n    s = call s6[S](i, j)\n    e = tanh(s)\n    out[i, j] = e";
        assert_eq!(walk(&given).0, 3);
    }
}
