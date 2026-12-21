//! The cells of a recurrence: which it has, and the order they stand in.
//!
//! The cells of a recurrence are a coordinate, as a nest of loops is ([`cells_as_coordinates`]): one coordinate over
//! every cell of a literal extent, cut into the cells of its digits where the step or the seed reads it alone, by a
//! quotient or a remainder, and one cell where they read the cells only together. A cell of one value tells no cell
//! from another and goes. The step is read written out, and again over the digits the cut gives, since it reads
//! itself at them. The parameters change with their arguments in every call of the recurrence, in every read of it a
//! step back and in its seed. A recurrence is not written out, so one the lowering wrote over a dimension of size one
//! and one the roll formed without it are one recurrence this way, and so are a flat cell and the cells it spells.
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

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::axes::{as_coordinate, digit_values, digits, divisors, radix};
use super::calls::object;
use super::definitions::fresh;
use super::outline::sum_of;
use super::subroutines::canonical_calls;
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::expr::{ExprClass, Expression};
use crate::field::SubroutineRef;
use crate::normalize::affine_terms;
use crate::numbering::{Value, role};
use crate::statement::{Call, Recur, Statement};
use crate::{Name, Result};

/// One parameter of the new ones, or several cut from one coordinate: the old parameters the coordinate joins, by
/// their places and their multiples in it, the highest first, and the digits it is cut into, each by its multiple and
/// extent, the highest first. A parameter that stands as it is has one old place and no digits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Group {
    old: Vec<(usize, i64)>,
    new: Vec<(i64, i64)>,
}

impl Group {
    fn kept(place: usize) -> Group {
        Group {
            old: vec![(place, 1)],
            new: Vec::new(),
        }
    }
}

/// The parameters a subroutine keeps, by their groups and in their new order, and the arguments its reads of a
/// recurrence a step back keep, where it reads one.
type Kept = (Vec<Group>, Option<Vec<Group>>);

/// One reading of the recurrences a body reaches: the parameters each keeps and their order (`kept`), the
/// subroutines read so far, each by its object and what it keeps, and the groups found so far.
struct Reading {
    kept: fn(&mut Reading, &Arc<Subroutine>) -> Result<Vec<Group>>,
    done: HashMap<(usize, Kept), Arc<Subroutine>>,
    found: HashMap<usize, Vec<Group>>,
}

/// `body` with the cells of every recurrence it reaches as coordinates: the cells of whole extents are one
/// coordinate, cut into a cell for each digit its step reads it by, as a loop is; cells no read tells apart are one
/// cell, and a cell of one value is none.
pub(crate) fn cells_as_coordinates(body: &Body) -> Result<Body> {
    Reading::of(coordinates).over(body, None)
}

/// `body`, written out, with the cells of every recurrence it reaches in the order of their content.
pub(crate) fn order_cells(body: &Body) -> Result<Body> {
    Reading::of(by_content).over(body, None)
}

/// The parameters of `sub` as coordinates, where it is a recurrence: its step, then its cells of static extents as
/// one coordinate cut where the step reads it by a quotient or a remainder, then its other cells as they stand. The
/// cells join in the order of their multiples in the step's sums (`4 * a + b` reads `a` above `b`), and stay as they
/// stand where the cut gives the cells back. Every parameter of any other subroutine stands as it is.
fn coordinates(reading: &mut Reading, sub: &Arc<Subroutine>) -> Result<Vec<Group>> {
    let kept: Vec<Group> = (0..sub.axes.len()).map(Group::kept).collect();
    if !sub.is_recurrence() {
        return Ok(kept);
    }
    if let Some(found) = reading.found.get(&object(sub)) {
        return Ok(found.clone());
    }
    let extent = |place: usize| sub.axes[place].extent.as_static();
    let (cells, others): (Vec<usize>, Vec<usize>) =
        (1..sub.axes.len()).partition(|place| extent(*place).is_some_and(|n| n > 0));
    // The multiple each cell is read at, the greatest.
    let mut multiples: HashMap<Name, i64> = HashMap::new();
    sub.body.walk(&mut |here| {
        for expression in here.stmt().own_expressions() {
            for (k, atom) in affine_terms(&expression, ExprClass::Index).terms {
                if let Some(name) = atom.as_var() {
                    let held = multiples.entry(*name).or_default();
                    *held = (*held).max(k.abs() as i64);
                }
            }
        }
    });
    let mut ordered = cells.clone();
    ordered.sort_by_key(|place| {
        std::cmp::Reverse(multiples.get(&sub.axes[*place].name).copied().unwrap_or(0))
    });
    let extents: Vec<i64> = ordered
        .iter()
        .map(|place| extent(*place).unwrap_or(1))
        .collect();
    let below: i64 = extents.iter().product();
    let old: Vec<(usize, i64)> = ordered
        .iter()
        .copied()
        .zip(radix(&extents).into_iter().map(|(multiple, _)| multiple))
        .collect();
    let mut taken: HashSet<Name> = sub.params().into_iter().collect();
    let name = fresh(&Name::from("c"), &mut taken);
    // The step with its cells as the one coordinate, and the seed, which is read at the same cells, say what reads cut
    // it. The step reads itself at the digits the cut gives, so it is read again over them until it needs no more.
    let at = Expression::var(&name);
    let radix = radix(&extents);
    let names = |sub: &Subroutine, shift: usize| -> Vec<Name> {
        ordered
            .iter()
            .map(|place| sub.axes[place - shift].name)
            .collect()
    };
    let mut cut: std::collections::BTreeSet<i64> =
        match sub.seed.as_ref().and_then(|seed| seed.value()) {
            Some(seed) => {
                let seed = as_coordinate(&seed.body, &names(seed, 1), &radix, &at);
                let (stored, read) = divisors(&seed, name, below);
                stored.union(&read).copied().collect()
            }
            None => Default::default(),
        };
    let digits = loop {
        let digits = digits(below, cut.iter().copied()).unwrap_or_else(|| vec![(1, below)]);
        let probe: Vec<Group> = [
            Group::kept(0),
            Group {
                old: old.clone(),
                new: digits.clone(),
            },
        ]
        .into_iter()
        .chain(others.iter().copied().map(Group::kept))
        .collect();
        let read = as_coordinate(&read_at(&sub.body, &probe), &names(sub, 0), &radix, &at);
        let (stored, more) = divisors(&read, name, below);
        let more: std::collections::BTreeSet<i64> = stored.union(&more).copied().collect();
        if more.is_subset(&cut) {
            break digits;
        }
        cut.extend(more);
    };
    let found = if digits
        .iter()
        .map(|(_, n)| *n)
        .eq(cells.iter().map(|place| extent(*place).unwrap_or(1)))
    {
        kept
    } else {
        let mut groups = vec![Group::kept(0)];
        if below > 1 {
            groups.push(Group { old, new: digits });
        }
        groups.extend(others.iter().copied().map(Group::kept));
        groups
    };
    reading.found.insert(object(sub), found.clone());
    Ok(found)
}

/// Each old parameter of `sub` at `old` as its digit of the coordinate the new parameters `new` spell, each a
/// multiple and a value.
fn joined_cells(
    sub: &Subroutine,
    old: &[(usize, i64)],
    new: &[(i64, Expression)],
) -> HashMap<Name, Expression> {
    let extent = |place: usize| sub.axes[place].extent.as_static().unwrap_or(1);
    let digits: Vec<(i64, i64)> = old
        .iter()
        .map(|(place, multiple)| (*multiple, extent(*place)))
        .collect();
    let coordinate = sum_of(new.iter().cloned(), 0);
    let names = old.iter().map(|(place, _)| sub.axes[*place].name);
    names.zip(digit_values(&coordinate, &digits)).collect()
}

/// The parameters of `sub` in the order of their content, where it is a recurrence: its step, then its cells by
/// their roles in the step, then in the seed, then as they stand.
fn by_content(reading: &mut Reading, sub: &Arc<Subroutine>) -> Result<Vec<Group>> {
    let places: Vec<usize> = (0..sub.axes.len()).collect();
    let Some(seed) = sub.seed.as_ref().filter(|_| places.len() > 2) else {
        return Ok(places.into_iter().map(Group::kept).collect());
    };
    if let Some(found) = reading.found.get(&object(sub)) {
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
            let alone = read_at(&step, &[Group::kept(0), Group::kept(*place)]);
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
    let order: Vec<Group> = order.into_iter().map(Group::kept).collect();
    reading.found.insert(object(sub), order.clone());
    Ok(order)
}

/// `body` with each read of a recurrence a step back at the arguments `kept` make, in that order.
fn read_at(body: &Body, kept: &[Group]) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Recur(recur) if !whole(kept, recur.args.len()) => {
                Arc::new(Statement::Recur(Recur {
                    args: regrouped(&recur.args, kept).into(),
                    ..recur.clone()
                }))
            }
            _ => stmt.clone(),
        })
    })
}

/// The arguments `kept` make of the arguments `held`: one that stands as it is, or each digit of the sum of those it
/// joins.
fn regrouped(held: &[Expression], kept: &[Group]) -> Vec<Expression> {
    let mut out = Vec::new();
    for group in kept {
        match group.new.is_empty() {
            true => out.push(held[group.old[0].0].clone()),
            false => {
                let coordinate = sum_of(
                    group
                        .old
                        .iter()
                        .map(|(place, multiple)| (*multiple, held[*place].clone())),
                    0,
                );
                out.extend(digit_values(&coordinate, &group.new));
            }
        }
    }
    out
}

/// Whether `kept` is every one of `count` places, as they stand.
fn whole(kept: &[Group], count: usize) -> bool {
    kept.len() == count
        && kept
            .iter()
            .enumerate()
            .all(|(place, held)| *held == Group::kept(place))
}

impl Reading {
    fn of(kept: fn(&mut Reading, &Arc<Subroutine>) -> Result<Vec<Group>>) -> Reading {
        Reading {
            kept,
            done: HashMap::new(),
            found: HashMap::new(),
        }
    }

    /// `body` with its calls read so, and its reads of a recurrence a step back at the arguments `read`.
    fn over(&mut self, body: &Body, read: Option<&[Group]>) -> Result<Body> {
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
                (false, true) => named.clone().or_else(|| read.map(<[Group]>::to_vec)),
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
                    args: regrouped(&call.args, &own).into(),
                    ..call.clone()
                })),
            }))
        })
    }

    /// `sub` over its parameters `own`, each one that goes read as the one value it takes, each one joined into a
    /// coordinate as its digit of the coordinate the new ones spell, and with its body read so: its reads of a
    /// recurrence a step back keep the arguments `read`. The seed of a recurrence keeps the same cells.
    fn subroutine(
        &mut self,
        sub: &Arc<Subroutine>,
        own: &[Group],
        read: Option<&[Group]>,
    ) -> Result<Arc<Subroutine>> {
        let key = (object(sub), (own.to_vec(), read.map(<[Group]>::to_vec)));
        if let Some(found) = self.done.get(&key) {
            return Ok(found.clone());
        }
        let stays: HashSet<usize> = own
            .iter()
            .flat_map(|group| group.old.iter().map(|(place, _)| *place))
            .collect();
        let mut sigma: HashMap<Name, Expression> = (0..sub.axes.len())
            .filter(|position| !stays.contains(position))
            .map(|position| (sub.axes[position].name, Expression::int(0)))
            .collect();
        let mut taken: HashSet<Name> = sub.params().into_iter().collect();
        let mut axes = Vec::with_capacity(own.len());
        for group in own {
            if group.new.is_empty() {
                axes.push(sub.axes[group.old[0].0].clone());
                continue;
            }
            let mut digits = Vec::with_capacity(group.new.len());
            for (multiple, extent) in &group.new {
                let name = fresh(&sub.axes[group.old[0].0].name, &mut taken);
                axes.push(Axis::new(&name, Dim::static_(*extent), None).into());
                digits.push((*multiple, Expression::var(&name)));
            }
            sigma.extend(joined_cells(sub, &group.old, &digits));
        }
        let body = match sigma.is_empty() {
            true => sub.body.clone(),
            false => (sub.body).map_each(&mut |stmt| Statement::substitute(stmt, &sigma)),
        };
        let body = self.over(&body, read)?;
        // A recurrence's cells stand after its step, and its seed is over the cells alone.
        let seed = (sub.seed.as_ref())
            .map(|seed| {
                let cells: Vec<Group> = (own.iter())
                    .filter(|group| group.old.iter().all(|(place, _)| *place > 0))
                    .map(|group| Group {
                        old: group
                            .old
                            .iter()
                            .map(|(place, multiple)| (place - 1, *multiple))
                            .collect(),
                        new: group.new.clone(),
                    })
                    .collect();
                seed.map(|seed| self.subroutine(seed, &cells, None))
            })
            .transpose()?;
        let axes = match whole(own, sub.axes.len()) {
            true => sub.axes.clone(),
            false => axes.into(),
        };
        let found = sub.with_parts(axes, body, seed)?;
        self.done.insert(key, found.clone());
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// A recurrence walked over one cell of sixteen, and over two of four that its step reads only as one sum: one
    /// recurrence over one cell. A cell is a coordinate, cut where a read of the step or the seed needs it, one cell
    /// otherwise.
    #[test]
    fn cells_read_only_together_are_one_cell() {
        let one = "sub walk(t in 0..4, c in 0..16) -> v seed 0.0:
  old = recur(t - 1, c)
  f32 x = load X[t, c]
  v = old + x
for t in 0..4:
  for c in 0..16:
    v = call walk[X](t, c)
    acc <- add(acc, v) over c
  O[t] = acc";
        let two = "sub walk(t in 0..4, a in 0..4, b in 0..4) -> v seed 0.0:
  old = recur(t - 1, a, b)
  f32 x = load X[t, 4 * a + b]
  v = old + x
for t in 0..4:
  for a in 0..4:
    for b in 0..4 seed=false:
      v = call walk[X](t, a, b)
      acc <- add(acc, v) over a, b
  O[t] = acc";
        let normal = text(&normalize_body(&body(one)).unwrap());
        assert_eq!(text(&normalize_body(&body(two)).unwrap()), normal);
        crate::memo::clear_all();
        assert_eq!(text(&afresh(&normal)), normal);
        // Read alone, the two cells stay, and one cell read by its digits is the two.
        let apart = two.replace("load X[t, 4 * a + b]", "load X[t, a, b]");
        let cut = one.replace("load X[t, c]", "load X[t, c / 4, c % 4]");
        let normal = text(&normalize_body(&body(&apart)).unwrap());
        assert!(normal.contains("p2 in 0..4"), "{normal}");
        assert_eq!(text(&normalize_body(&body(&cut)).unwrap()), normal);
    }

    /// The step reads the cell `c` as `(4 * c + k) / 4 / 2`, which is `c / 2` once it is simplified: the cell is cut in
    /// the first pass, so the form is final.
    #[test]
    fn a_cell_is_cut_by_the_quotient_its_step_simplifies_to() {
        let kernel = "sub walk(t in 0..2, c in 0..4) -> s seed 0.0:
  for k in 0..4:
    f32 x = load A[(4 * c + k) / 4 / 2, k]
    acc <- add(acc, x) over k
  back = recur(t - 1, c)
  f32 w = load W[t, c]
  u = w * back
  s = acc + u
for c in 0..4:
  s = call walk[A, W](1, c)
  O[c] = s";
        let normal = text(&normalize_body(&body(kernel)).unwrap());
        assert!(normal.contains("recur(p0 - 1, p1, p2)"), "{normal}");
        crate::memo::clear_all();
        assert_eq!(text(&afresh(&normal)), normal);
    }
}
