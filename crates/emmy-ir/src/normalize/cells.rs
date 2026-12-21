//! The cells of a recurrence: which it has, and the order they stand in.
//!
//! A value the join stores is a subroutine over the cells of its buffer, a dimension of size one among them: a call
//! names the cell it reads as an index of the buffer does ([`super::stored_subroutine`]). Written out, the
//! parameter goes with the call. A recurrence is not written out. One the lowering wrote kept the parameter and one
//! the roll formed never had it, so a recurrence had two spellings by who wrote it. The parameter takes one value and
//! tells no cell from another: it goes, with its argument in every call of the recurrence and in every read of it a
//! step back, and with the cell of its seed ([`drop_single_cells`]).
//!
//! The cells that stay stand in the order of their content, as the parameters of a made subroutine do
//! ([`order_cells`]). Whoever writes a recurrence, the lowering or the roll, writes its cells in the order of its
//! buffer's dimensions, which is the model's: one recurrence written with its cells in two orders was two kernels.
//! What a cell is to the recurrence is its role: the number of the step's value where that cell is one coordinate
//! and one other stands for every other cell. A recurrence reads itself by position, so a read of it a step back is
//! numbered by its step and by the argument of the cell alone: numbered whole, it would hold the order the cells
//! were given in. Two cells the step does not tell apart stand by their roles in the seed, and two the seed does not
//! tell apart either stand as they were written. The roles are read off the step written out, which is one text
//! whatever subroutines the body was given: read off a kept form too, a kernel could take one order from the text
//! its join wrote and another from its own form.

use std::collections::HashMap;
use std::sync::Arc;

use super::calls::object;
use super::subroutines::canonical_calls;
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::SubroutineRef;
use crate::numbering::{Value, role};
use crate::statement::{Call, Recur, Statement};
use crate::{Name, Result};

/// The parameters a subroutine keeps, by their places and in their new order, and the arguments its reads of a
/// recurrence a step back keep, where it reads one.
type Kept = (Vec<usize>, Option<Vec<usize>>);

/// One reading of the recurrences a body reaches: the parameters each keeps and their order (`kept`), the
/// subroutines read so far, each by its object and what it keeps, and the orders found so far.
struct Reading {
    kept: fn(&mut Reading, &Arc<Subroutine>) -> Result<Vec<usize>>,
    done: HashMap<(usize, Kept), Arc<Subroutine>>,
    orders: HashMap<usize, Vec<usize>>,
}

/// `body` with every recurrence it reaches over the cells that take more than one value.
pub(crate) fn drop_single_cells(body: &Body) -> Result<Body> {
    Reading::of(several).over(body, None)
}

/// `body`, written out, with the cells of every recurrence it reaches in the order of their content.
pub(crate) fn order_cells(body: &Body) -> Result<Body> {
    Reading::of(by_content).over(body, None)
}

/// The parameters of `sub` that take more than one value, where it is a recurrence, and its step: every parameter
/// of any other subroutine.
fn several(_: &mut Reading, sub: &Arc<Subroutine>) -> Result<Vec<usize>> {
    let one = |position: &usize| sub.axes[*position].extent.as_static() == Some(1);
    let kept = |position: &usize| *position == 0 || !sub.is_recurrence() || !one(position);
    Ok((0..sub.axes.len()).filter(kept).collect())
}

/// The parameters of `sub` in the order of their content, where it is a recurrence: its step, then its cells by
/// their roles in the step, then in the seed, then as they stand.
fn by_content(reading: &mut Reading, sub: &Arc<Subroutine>) -> Result<Vec<usize>> {
    let places: Vec<usize> = (0..sub.axes.len()).collect();
    let Some(seed) = sub.seed.as_ref().filter(|_| places.len() > 2) else {
        return Ok(places);
    };
    if let Some(found) = reading.orders.get(&object(sub)) {
        return Ok(found.clone());
    }
    // The recurrences the step and the seed call take their order first, and their canonical form with it: a call
    // of a recurrence is numbered by the text of what it calls.
    let step = canonical_calls(&reading.over(&sub.body, None)?)?;
    // A number tells no cell from another.
    let start = match seed.value() {
        Some(seed) => Some((canonical_calls(&reading.over(&seed.body, None)?)?, seed)),
        None => None,
    };
    let role = |body: &Body, sub: &Subroutine, place: usize, kept: &[Name]| {
        role(body, Some(sub.result), &sub.params(), place, kept)
    };
    let roles: Vec<(Option<Value>, Option<Value>)> = places[1..]
        .iter()
        .map(|place| {
            let alone = read_at(&step, &[0, *place]);
            let walked = [sub.axes[0].name];
            Ok((
                role(&alone, sub, *place, &walked)?,
                match &start {
                    Some((start, seed)) => role(start, seed, *place - 1, &[])?,
                    None => None,
                },
            ))
        })
        .collect::<Result<_>>()?;
    let mut order = places;
    order[1..].sort_by(|left, right| roles[*left - 1].cmp(&roles[*right - 1]));
    reading.orders.insert(object(sub), order.clone());
    Ok(order)
}

/// `body` with each read of a recurrence a step back at the arguments `kept` alone, in that order.
fn read_at(body: &Body, kept: &[usize]) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Recur(recur) if !whole(kept, recur.args.len()) => {
                Arc::new(Statement::Recur(Recur {
                    args: picked(&recur.args, kept).into(),
                    ..recur.clone()
                }))
            }
            _ => stmt.clone(),
        })
    })
}

/// The items of `held` at the places `kept`, in that order.
fn picked<T: Clone>(held: &[T], kept: &[usize]) -> Vec<T> {
    kept.iter().map(|place| held[*place].clone()).collect()
}

/// Whether `kept` is every one of `count` places, as they stand.
fn whole(kept: &[usize], count: usize) -> bool {
    kept.len() == count && kept.iter().enumerate().all(|(place, held)| place == *held)
}

impl Reading {
    fn of(kept: fn(&mut Reading, &Arc<Subroutine>) -> Result<Vec<usize>>) -> Reading {
        Reading {
            kept,
            done: HashMap::new(),
            orders: HashMap::new(),
        }
    }

    /// `body` with its calls read so, and its reads of a recurrence a step back at the arguments `read`.
    fn over(&mut self, body: &Body, read: Option<&[usize]>) -> Result<Body> {
        let body = match read {
            Some(read) => read_at(body, read),
            None => body.clone(),
        };
        body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            let target = &call.target.0;
            let own = (self.kept)(self, target)?;
            // A value of a step reads the recurrence its call names, or the one whose step holds the call.
            let named = (call.recur.as_ref())
                .map(|named| (self.kept)(self, &named.0))
                .transpose()?;
            let reads = match (target.is_recurrence(), target.is_open()) {
                (true, _) => Some(own.clone()),
                (false, true) => named.clone().or_else(|| read.map(<[usize]>::to_vec)),
                (false, false) => None,
            };
            let found = self.subroutine(target, &own, reads.as_deref())?;
            let recur = (call.recur.as_ref().zip(named))
                .map(|(held, kept)| self.subroutine(&held.0, &kept, Some(&kept)))
                .transpose()?;
            let same = Arc::ptr_eq(&found, target)
                && (call.recur.iter().zip(&recur)).all(|(held, new)| Arc::ptr_eq(&held.0, new));
            Ok(Some(match same {
                true => stmt.clone(),
                false => Arc::new(Statement::Call(Call {
                    target: SubroutineRef(found),
                    recur: recur.map(SubroutineRef),
                    args: picked(&call.args, &own).into(),
                    ..call.clone()
                })),
            }))
        })
    }

    /// `sub` over its parameters `own`, each one that goes read as the one value it takes, and with its body read
    /// so: its reads of a recurrence a step back keep the arguments `read`. The seed of a recurrence keeps the same
    /// cells.
    fn subroutine(
        &mut self,
        sub: &Arc<Subroutine>,
        own: &[usize],
        read: Option<&[usize]>,
    ) -> Result<Arc<Subroutine>> {
        let key = (object(sub), (own.to_vec(), read.map(<[usize]>::to_vec)));
        if let Some(found) = self.done.get(&key) {
            return Ok(found.clone());
        }
        let zero: HashMap<Name, Expression> = (0..sub.axes.len())
            .filter(|position| !own.contains(position))
            .map(|position| (sub.axes[position].name, Expression::int(0)))
            .collect();
        let body = match zero.is_empty() {
            true => sub.body.clone(),
            false => (sub.body).map_each(&mut |stmt| Statement::substitute(stmt, &zero)),
        };
        let body = self.over(&body, read)?;
        // A recurrence's cells stand after its step, and its seed is over the cells alone.
        let seed = (sub.seed.as_ref())
            .map(|seed| {
                let cells: Vec<usize> = own[1..].iter().map(|position| position - 1).collect();
                seed.map(|seed| self.subroutine(seed, &cells, None))
            })
            .transpose()?;
        let axes = match whole(own, sub.axes.len()) {
            true => sub.axes.clone(),
            false => picked(&sub.axes, own).into(),
        };
        let found = sub.with_parts(axes, body, seed)?;
        self.done.insert(key, found.clone());
        Ok(found)
    }
}
