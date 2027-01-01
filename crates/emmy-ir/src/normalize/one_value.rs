//! Subroutines of one kernel that are one value over the same cells.
//!
//! A value computed inside a recurrence's step and again behind the recurrence is spelled in two ways: in the step it is a
//! chain of subroutines, and behind it statements. Kept apart, they are two cuts of one value, and a kernel that takes both
//! computes it twice.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::outline::{Key, as_read, key};
use super::{canonical_subroutine, extend_simplify_ctx, simplify_in};
use crate::body::{Body, Seed, Subroutine};
use crate::expr::{Expression, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::statement::*;
use crate::text::body_text;
use crate::{Name, Result};

/// What stands for a subroutine: another one, and for each of that one's parameters the place of the one of this.
type Stands = HashMap<Key, (Arc<Subroutine>, Option<Vec<usize>>)>;

/// `body` with one subroutine for the plain values that are one value over the same cells. No value goes that has no other in
/// its place: where only one that would go calls it, both stay.
pub(super) fn one_value_called(body: &Body) -> Result<Body> {
    // Every subroutine, each behind the ones it calls.
    let mut all: Vec<Arc<Subroutine>> = Vec::new();
    let mut reaches: HashMap<Key, HashSet<Key>> = HashMap::new();
    body.map_reached(&mut |sub| {
        let mut reached = HashSet::new();
        for of in called(&sub) {
            reached.extend(reaches[&of].iter().cloned());
            reached.insert(of);
        }
        if reaches.insert(key(&sub), reached).is_none() {
            all.push(sub.clone());
        }
        Ok::<_, crate::Error>(sub)
    })?;
    // Only values that read the same buffers may be one.
    let buffers = |sub: &Subroutine| {
        let mut names: Vec<Name> = sub.buffers.to_vec();
        names.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        names
    };
    let plain = |sub: &&Arc<Subroutine>| sub.seed.is_none() && !sub.is_open();
    let mut reading: HashMap<Vec<Name>, usize> = HashMap::new();
    for sub in all.iter().filter(plain) {
        *reading.entry(buffers(sub)).or_default() += 1;
    }
    // The first of each value, which calls none of the others, stands for them.
    let mut first: HashMap<String, (Key, Vec<usize>)> = HashMap::new();
    let mut stood_for: HashMap<Key, (Key, Vec<usize>)> = HashMap::new();
    for sub in all.iter().filter(plain) {
        if reading[&buffers(sub)] < 2 {
            continue;
        }
        let Some((value, order)) = value_of(sub)? else {
            continue;
        };
        match first.get(&value) {
            Some((of, places)) => {
                let mut at = vec![0; places.len()];
                for (its, mine) in places.iter().zip(order) {
                    at[*its] = mine;
                }
                stood_for.insert(key(sub), (of.clone(), at));
            }
            None => {
                first.insert(value, (key(sub), order));
            }
        }
    }
    loop {
        let gone = no_longer_called(body, &all, &stood_for);
        let before = stood_for.len();
        stood_for.retain(|sub, _| reaches[sub].is_disjoint(&gone));
        if stood_for.len() == before {
            break;
        }
    }
    if stood_for.is_empty() {
        return Ok(body.clone());
    }
    let mut now = Stands::new();
    for sub in &all {
        let stands = match stood_for.get(&key(sub)) {
            Some((of, at)) => (now[of].0.clone(), Some(at.clone())),
            None => (calling(sub, &now)?, None),
        };
        now.insert(key(sub), stands);
    }
    Ok(at_other(body, &now))
}

/// What tells the value of `sub`, and its parameters in the order the value reads them: the text of its body written out,
/// each value in it computed once, with each parameter named by its place in that order, and how many cells it has along
/// each. `None` where it is too long to write out, and where it calls a recurrence, which is not compared.
fn value_of(sub: &Arc<Subroutine>) -> Result<Option<(String, Vec<usize>)>> {
    let Ok(whole) = super::plain::expand_calls_but(&sub.body, HashSet::new()) else {
        return Ok(None);
    };
    if !whole.of_types(&[StatementType::Call]).is_empty() {
        return Ok(None);
    }
    let once = as_read(&super::once::each_value_once(&whole), &[sub.result]);
    let ordered = Subroutine::new(sub.name, sub.axes.clone(), once, sub.result, None)?;
    let ordered = canonical_subroutine(&ordered)?;
    let ranges = (sub.axes.iter()).fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    let body = simplify_in(&ordered.body, &ranges)?;
    let params = sub.params();
    let mut order: Vec<usize> = Vec::new();
    let mut read = |of: &Expression| {
        for name in of.free_vars() {
            if let Some(place) = params.iter().position(|param| *param == name)
                && !order.contains(&place)
            {
                order.push(place);
            }
        }
    };
    each_expression(&body, &mut read);
    // One that the value does not read is over more cells than the value has.
    order.extend(
        (0..params.len())
            .filter(|place| !order.contains(place))
            .collect::<Vec<_>>(),
    );
    let named =
        |(at, place): (usize, &usize)| (params[*place], Expression::var(&format!("cell{at}")));
    let named = body.substitute(&order.iter().enumerate().map(named).collect());
    let along: Vec<String> = (order.iter())
        .map(|place| sub.axes[*place].extent.expression.text().to_string())
        .collect();
    let value = format!(
        "{} over {}\n{}",
        ordered.result,
        along.join(", "),
        body_text(&named)?
    );
    Ok(Some((value, order)))
}

/// Hands `read` every expression of `body`, each statement's own ahead of those of the statements inside it.
fn each_expression(body: &Body, read: &mut dyn FnMut(&Expression)) {
    for stmt in body.stmts() {
        stmt.own_expressions().iter().for_each(&mut *read);
        for inner in stmt.nested() {
            each_expression(&inner, read);
        }
    }
}

/// Those of `all` that nothing `body` reaches calls once each of `stood_for` is another one, and that nothing stands for.
fn no_longer_called(
    body: &Body,
    all: &[Arc<Subroutine>],
    stood_for: &HashMap<Key, (Key, Vec<usize>)>,
) -> HashSet<Key> {
    let of = |sub: Key| stood_for.get(&sub).map_or(sub, |(other, _)| other.clone());
    let calls: HashMap<Key, Vec<Key>> = all.iter().map(|sub| (key(sub), called(sub))).collect();
    let mut left: HashSet<Key> = (calls.keys().filter(|sub| !stood_for.contains_key(sub)))
        .cloned()
        .collect();
    let mut open: Vec<Key> = calls_in(body).into_iter().map(of).collect();
    while let Some(sub) = open.pop() {
        if left.remove(&sub) {
            open.extend(calls[&sub].iter().cloned().map(of));
        }
    }
    left
}

/// The subroutines `sub` calls or starts from.
fn called(sub: &Subroutine) -> Vec<Key> {
    let seed = sub.seed.as_ref().and_then(Seed::value);
    let mut out = calls_in(&sub.body);
    out.extend(seed.map(|seed| key(seed)));
    out
}

/// The subroutines the calls of `body` name, the recurrence a value of a step reads among them.
fn calls_in(body: &Body) -> Vec<Key> {
    let of = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Call(call) => {
            let recurrence = call.recur.iter().map(|sub| key(&sub.0));
            recurrence.chain([key(&call.target.0)]).collect()
        }
        _ => Vec::new(),
    };
    body.iter_stmts().iter().flat_map(of).collect()
}

/// `sub` with its calls those of what stands for their targets.
fn calling(sub: &Arc<Subroutine>, stands: &Stands) -> Result<Arc<Subroutine>> {
    let seed = sub.seed.as_ref().map(|seed| match seed {
        Seed::Value(seed) => Seed::Value(stands[&key(seed)].0.clone()),
        number => number.clone(),
    });
    canonical_subroutine(&sub.with_parts(sub.axes.clone(), at_other(&sub.body, stands), seed)?)
}

/// `body` with each call one of what stands for its target; itself where nothing else stands for any.
fn at_other(body: &Body, stands: &Stands) -> Body {
    body.map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Some(stmt.clone());
        };
        let (target, at) = &stands[&key(&call.target.0)];
        let recur = (call.recur.as_ref()).map(|sub| stands[&key(&sub.0)].0.clone());
        let same = |held: &SubroutineRef, now: &Arc<Subroutine>| Arc::ptr_eq(&held.0, now);
        if same(&call.target, target)
            && call
                .recur
                .iter()
                .zip(&recur)
                .all(|(held, now)| same(held, now))
        {
            return Some(stmt.clone());
        }
        let args = match at {
            Some(at) => at.iter().map(|place| call.args[*place].clone()).collect(),
            None => call.args.clone(),
        };
        Some(Arc::new(Statement::Call(Call {
            name: call.name,
            target: SubroutineRef(target.clone()),
            args,
            recur: recur.map(SubroutineRef),
        })))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::reductions_outlined;
    use crate::text::parse_body;

    /// The kernel a cut reads.
    fn outlined(given: &str) -> Body {
        reductions_outlined(&parse_body(given).unwrap()).unwrap()
    }

    /// The boxes of the subroutines `body` reaches, each beside the text of its value.
    fn values(body: &Body) -> Vec<(String, String)> {
        let mut out = Vec::new();
        body.map_reached(&mut |sub| {
            if sub.seed.is_none() && !sub.is_open() {
                let along: Vec<String> = (sub.axes.iter())
                    .map(|axis| axis.extent.expression.text().to_string())
                    .collect();
                out.push((
                    value_of(&sub).unwrap().expect("a value").0,
                    along.join(" by "),
                ));
            }
            Ok::<_, crate::Error>(sub)
        })
        .unwrap();
        out
    }

    /// `x` coded and decoded in a step, by a chain of subroutines, and behind the steps, by statements that load the
    /// element `read`: a kernel of `rows` rows.
    fn kernel(rows: usize, read: &str) -> String {
        format!(
            "sub zero(i in 0..8) -> z:\n  z = 0.0\n\
             sub scaled(r in 0..16, c in 0..32) -> v:\n  bf16 a = load x[r, c]\n  f32 s = load scale[0]\n  v = a / s\n\
             sub code(r in 0..16, c in 0..32) -> w:\n  v = call scaled[x, scale](r, c)\n  f8e4m3 w = to_f8e4m3(v)\n\
             sub walk(t in 0..16, i in 0..8) -> n seed zero[]:\n  p = recur(t - 1, i)\n  for k in 0..32:\n    \
             w = call code[x, scale](t, k)\n    bf16 d = from_f8e4m3(w)\n    f32 q = load Q[i, k]\n    y = d * q\n    \
             m <- add(m, y) over k\n  n = p + m\n\
             for t in 0..{rows}:\n  for i in 0..8:\n    n = call walk[x, scale, Q](t, i)\n    for k in 0..32:\n      \
             bf16 a = load x[{read}]\n      f32 s = load scale[0]\n      v = a / s\n      f8e4m3 w = to_f8e4m3(v)\n      \
             bf16 d = from_f8e4m3(w)\n      f32 z = load Z[i, k]\n      y = d * z\n      e <- add(e, y) over k\n    \
             o = n * e\n    O[t, i] = o\n"
        )
    }

    /// The boxes of the values whose last operation decodes `x`.
    fn decoded(body: &Body) -> Vec<String> {
        let gives = |value: &str| value.lines().last().unwrap().contains("= from_f8e4m3(");
        let found = values(body).into_iter().filter(|(value, _)| gives(value));
        found.map(|(_, along)| along).collect()
    }

    #[test]
    fn a_value_in_a_step_and_behind_the_steps_is_one_value() {
        assert_eq!(decoded(&outlined(&kernel(16, "t, k"))), ["16 by 32"]);
        // The same cells, read from the last row back.
        assert_eq!(decoded(&outlined(&kernel(16, "15 - t, k"))), ["16 by 32"]);
    }

    /// A value over some of the cells of another one is a cut of its own: a kernel may take either alone.
    #[test]
    fn a_value_over_fewer_cells_stays_a_value() {
        assert_eq!(
            decoded(&outlined(&kernel(4, "t, k"))),
            ["16 by 32", "4 by 32"]
        );
    }

    /// Every value of the kernel that is offered as a cut without this step is offered with it, over the same cells.
    #[test]
    fn a_cut_that_goes_leaves_one_with_the_same_cells() {
        for given in [
            kernel(16, "t, k"),
            kernel(4, "t, k"),
            kernel(16, "15 - t, k"),
        ] {
            let before =
                crate::normalize::outline::values_apart(&parse_body(&given).unwrap()).unwrap();
            let after = values(&one_value_called(&before).unwrap());
            for value in values(&before) {
                assert!(after.contains(&value), "{} by {}", value.0, value.1);
            }
        }
    }
}
