//! A cell of one value is no cell of a recurrence.
//!
//! A value the join stores is a subroutine over the cells of its buffer, a dimension of size one among them: a call
//! names the cell it reads as an index of the buffer does ([`super::stored_subroutine`]). Written out, the
//! parameter goes with the call. A recurrence is not written out. One the lowering wrote kept the parameter and one
//! the roll formed never had it, so a recurrence had two spellings by who wrote it. The parameter takes one value and
//! tells no cell from another: it goes, with its argument in every call of the recurrence and in every read of it a
//! step back, and with the cell of its seed.

use std::collections::HashMap;
use std::sync::Arc;

use super::calls::object;
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::SubroutineRef;
use crate::statement::{Call, Recur, Statement};
use crate::{Name, Result};

/// The subroutines read so far, each by its object, the parameters it loses and the cells its `Recur`s lose.
type Done = HashMap<(usize, Vec<usize>, Vec<usize>), Arc<Subroutine>>;

/// `body` with every recurrence it reaches over the cells that take more than one value.
pub(crate) fn drop_single_cells(body: &Body) -> Result<Body> {
    over(body, &[], &mut Done::new())
}

/// The parameters of `sub` that are cells of one value, where it is a recurrence: never its step.
fn single(sub: &Subroutine) -> Vec<usize> {
    let one = |position: &usize| sub.axes[*position].extent.as_static() == Some(1);
    match sub.is_recurrence() {
        true => (1..sub.axes.len()).filter(one).collect(),
        false => Vec::new(),
    }
}

/// `held` without the positions `gone`.
fn without<T: Clone>(held: &[T], gone: &[usize]) -> Vec<T> {
    let kept = held.iter().enumerate();
    kept.filter(|(position, _)| !gone.contains(position))
        .map(|(_, item)| item.clone())
        .collect()
}

/// `body` with its calls read so, and its reads of a recurrence a step back without the cells `read`.
fn over(body: &Body, read: &[usize], done: &mut Done) -> Result<Body> {
    body.try_map_stmts(&mut |stmt| {
        Ok(Some(match &**stmt {
            Statement::Recur(recur) if !read.is_empty() => Arc::new(Statement::Recur(Recur {
                args: without(&recur.args, read).into(),
                ..recur.clone()
            })),
            Statement::Call(call) => {
                let target = &call.target.0;
                let own = single(target);
                // A value of a step reads the recurrence its call names, or the one whose step holds the call.
                let named = call.recur.as_ref().map(|named| single(&named.0));
                let reads = match (target.is_recurrence(), target.is_open()) {
                    (true, _) => own.clone(),
                    (false, true) => named.clone().unwrap_or_else(|| read.to_vec()),
                    (false, false) => Vec::new(),
                };
                let found = subroutine(target, &own, &reads, done)?;
                let recur = (call.recur.as_ref().zip(named))
                    .map(|(held, gone)| subroutine(&held.0, &gone, &gone, done))
                    .transpose()?;
                let same = Arc::ptr_eq(&found, target)
                    && (call.recur.iter().zip(&recur)).all(|(held, new)| Arc::ptr_eq(&held.0, new));
                match same {
                    true => stmt.clone(),
                    false => Arc::new(Statement::Call(Call {
                        target: SubroutineRef(found),
                        recur: recur.map(SubroutineRef),
                        args: without(&call.args, &own).into(),
                        ..call.clone()
                    })),
                }
            }
            _ => stmt.clone(),
        }))
    })
}

/// `sub` without its parameters `own`, each read as the one value it takes, and with its body read so: its reads of
/// a recurrence a step back lose the cells `read`. The seed of a recurrence loses the same cells.
fn subroutine(
    sub: &Arc<Subroutine>,
    own: &[usize],
    read: &[usize],
    done: &mut Done,
) -> Result<Arc<Subroutine>> {
    let key = (object(sub), own.to_vec(), read.to_vec());
    if let Some(found) = done.get(&key) {
        return Ok(found.clone());
    }
    let zero: HashMap<Name, Expression> = own
        .iter()
        .map(|position| (sub.axes[*position].name, Expression::int(0)))
        .collect();
    let body = sub
        .body
        .map_each(&mut |stmt| Statement::substitute(stmt, &zero));
    let body = over(&body, read, done)?;
    // A recurrence's cells stand after its step, and its seed is over the cells alone.
    let seed = (sub.seed.as_ref())
        .map(|seed| {
            let cells: Vec<usize> = own.iter().map(|position| position - 1).collect();
            subroutine(seed, &cells, &[], done)
        })
        .transpose()?;
    let same = own.is_empty()
        && body.ptr_eq(&sub.body)
        && (sub.seed.iter().zip(&seed)).all(|(held, new)| Arc::ptr_eq(held, new));
    let found = match same {
        true => sub.clone(),
        false => {
            let axes = without(&sub.axes, own);
            Subroutine::new(sub.name, axes.into(), body, sub.result, seed)?
        }
    };
    done.insert(key, found.clone());
    Ok(found)
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A running sum over the places of a chunk, read at two places by a product. The buffers hold a dimension of
    /// size one. The recurrence is over it too (`batch`), as the lowering stores it, or over the cells that tell
    /// one value from another.
    fn sums(batch: bool) -> String {
        let (cell, at, zero) = match batch {
            true => ("b in 0..1, ", "0, ", "b in 0..1, "),
            false => ("", "", ""),
        };
        format!(
            "sub start({zero}h in 0..2) -> z:
  let f32 z = 0.0
sub G(i in 0..8, {cell}h in 0..2) -> s seed start[]:
  x = load g[0, i, h]
  back = recur(i - 1, {at}h)
  s = x + back
for a in 0..8:
  for c in 0..2:
    for d in 0..8:
      p = call G[g](a, {at}c)
      q = call G[g](d, {at}c)
      r = p * q
      acc <- add(acc, r) over d
    out[0, a, c] = acc"
        )
    }

    #[test]
    fn a_recurrence_has_one_spelling_with_a_cell_of_one_value_or_without() {
        let stored = normalize_body(&body(&sums(true))).unwrap();
        let spelled = text(&stored);
        assert!(!spelled.contains("0..1"), "{spelled}");
        assert_eq!(spelled, text(&normalize_body(&body(&sums(false))).unwrap()));
    }
}
