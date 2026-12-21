//! Where one value is another, read off their accesses alone: which access of the one goes with which of the other,
//! the buffers with them, and so the value each parameter of the one takes there.
//!
//! An entry of an index of the one set equal to the entry of the other is an equation over the integers: an affine
//! entry must hold, and `8 * b + i == 19` with `i` below 8 has one answer. An entry that is not affine gives the
//! equations of its parts where the two are spelled alike, a test as the difference it holds against zero
//! ([`levelled`]), and those are left out where they contradict the rest. Whether the two compute one thing at the
//! answer is not read here: the caller proves it, and a wrong answer only fails the proof.

use std::collections::{BTreeMap, HashMap};

use super::arguments::levelled;
use super::{affine_terms, summed};
use crate::axis::Dim;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::polyhedron::{Affine, Equalities};
use crate::expr::{ExprClass, Expression, SimplifyCtx};
use crate::numbering::{Touch, touches};
use crate::statement::Statement;
use crate::{Name, Result};

/// A parameter of the value a mapping is sought for: its name and the least and the greatest value it takes there.
pub(super) type Unknown = (Name, i64, i64);

/// What a value touches, in order, its loops called by their place, outermost and earliest first: two values whose
/// loops have one extent at each place spell them alike.
pub(super) struct Accesses {
    touches: Vec<Touch>,
    loops: Vec<Dim>,
}

/// The name of the loop at `place`.
fn looped(place: usize) -> Name {
    Name::new(&format!("_l{place}"))
}

impl Accesses {
    /// The accesses of `body`, which reads the coordinates `ctx` holds the ranges of.
    pub(super) fn of(body: &Body, ctx: &SimplifyCtx) -> Accesses {
        let loops = body
            .iter_stmts()
            .into_iter()
            .filter_map(|stmt| match &*stmt {
                Statement::Loop(l) => Some((l.axis.name, l.axis.extent.clone())),
                _ => None,
            });
        let (names, loops): (Vec<Name>, Vec<Dim>) = loops.unzip();
        let spelled: HashMap<Name, Name> = (names.into_iter().enumerate())
            .map(|(place, name)| (name, looped(place)))
            .collect();
        let body = body.map_each(&mut |stmt| Statement::rename(stmt, &spelled));
        Accesses {
            touches: touches(&body, ctx),
            loops,
        }
    }
}

/// What the accesses of two values say of the parameters of the first, while the pairs are taken.
struct Mapping<'a> {
    unknowns: &'a [Unknown],
    loops: usize,
    /// The parts of the second's entries that are no sum, each as a name of its own `_t<n>`.
    atoms: Vec<Expression>,
}

impl Mapping<'_> {
    fn unknown(&self, name: Name) -> bool {
        self.unknowns.iter().any(|(held, ..)| *held == name)
    }

    fn inner(&self, name: Name) -> bool {
        (0..self.loops).any(|place| looped(place) == name)
    }

    /// The name of the part `atom` of an entry of the second value.
    fn atom(&mut self, atom: &Expression) -> Name {
        let at = self.atoms.iter().position(|held| held == atom);
        let at = at.unwrap_or_else(|| {
            self.atoms.push(atom.clone());
            self.atoms.len() - 1
        });
        Name::new(&format!("_t{at}"))
    }

    /// `sum` as an expression of the second value's coordinates.
    fn spelled(&self, sum: &Affine) -> Expression {
        let atoms = self.atoms.iter().enumerate();
        let atoms = atoms.map(|(at, atom)| (Name::new(&format!("_t{at}")), atom.clone()));
        sum.expression().substitute(&atoms.collect())
    }

    /// `mine - theirs` as a sum, every part of the second's entry that is no sum a name of its own. `None` where a part
    /// that is no sum reads a parameter or a loop; `Some(None)` where the loops do not cancel, so no value of the
    /// parameters makes the two one.
    fn difference(&mut self, mine: &Expression, theirs: &Expression) -> Option<Option<Affine>> {
        let whole = Expression::binary(Operation::Subtract, mine.clone(), theirs.clone());
        let form = affine_terms(&whole, ExprClass::Index);
        let integer = |value: f64| (value.fract() == 0.0).then_some(value as i64);
        let mut sum = Affine {
            terms: BTreeMap::new(),
            constant: integer(form.offset)?,
        };
        for (by, part) in &form.terms {
            let name = match part.as_var() {
                Some(name) => *name,
                None if (part.free_vars().into_iter())
                    .any(|name| self.unknown(name) || self.inner(name)) =>
                {
                    return None;
                }
                None => self.atom(part),
            };
            *sum.terms.entry(name).or_insert(0) += integer(*by)?;
        }
        sum.terms.retain(|_, by| *by != 0);
        let loops = sum.terms.keys().any(|name| self.inner(*name));
        Some((!loops).then_some(sum))
    }

    /// `held` with what `mine` and `theirs` say; `false` where an affine entry must hold and contradicts the rest. The
    /// parts of an entry that is not affine say what they say where they contradict nothing.
    fn equations(
        &mut self,
        (mine, here): (&Expression, &SimplifyCtx),
        (theirs, there): (&Expression, &SimplifyCtx),
        must: bool,
        held: &mut Equalities,
    ) -> bool {
        let unknowns = self.unknowns;
        let unknown = |name: Name| unknowns.iter().any(|(held, ..)| *held == name);
        match self.difference(mine, theirs) {
            Some(Some(sum)) => return held.hold(sum, &unknown) || !must,
            Some(None) => return !must,
            None => {}
        }
        let pairs: Vec<(Expression, Expression)> = match (mine.choice(), theirs.choice()) {
            (Some((test, [one, other])), Some((their_test, [their_one, their_other]))) => {
                let pairs = [(test, their_test), (one, their_one), (other, their_other)];
                pairs.map(|(a, b)| (a.clone(), b.clone())).to_vec()
            }
            _ => match (mine.operation(), theirs.operation()) {
                (Some((op, [left, right])), Some((their_op, [their_left, their_right])))
                    if op.is_comparison() && their_op.is_comparison() =>
                {
                    let (op, difference) = levelled(op, left, right, here);
                    let (their_op, their_difference) =
                        levelled(their_op, their_left, their_right, there);
                    match op == their_op {
                        true => vec![(difference, their_difference)],
                        false => Vec::new(),
                    }
                }
                (Some((op, args)), Some((their_op, their_args)))
                    if op == their_op && args.len() == their_args.len() =>
                {
                    args.iter()
                        .cloned()
                        .zip(their_args.iter().cloned())
                        .collect()
                }
                _ => Vec::new(),
            },
        };
        for (mine, theirs) in pairs {
            self.equations((&mine, here), (&theirs, there), false, held);
        }
        true
    }

    /// Each parameter's value where `held` pins it, the ones it leaves free pinned by the range of a parameter that
    /// moves with them: a parameter `i` below 8 that is `19 - 8 * b` leaves `b` one value. `None` where a parameter is
    /// left free.
    fn values(
        &mut self,
        held: &Equalities,
        ctx: &SimplifyCtx,
    ) -> Option<HashMap<Name, Expression>> {
        let mut held = held.clone();
        let unknowns = self.unknowns;
        let unknown = |name: Name| unknowns.iter().any(|(held, ..)| *held == name);
        loop {
            if held.pinned.len() == unknowns.len() && held.left.is_empty() {
                let values = held.pinned.iter().map(|(name, sum)| {
                    let value = self.spelled(sum);
                    (*name, summed(&value, ctx))
                });
                return Some(values.collect());
            }
            // A free parameter `x` and one it moves, `y == rest + by * x` with `y` between its ends: where `by` is as
            // wide as the ends are apart, one `x` holds.
            let free = |name: &Name| unknown(*name) && !held.pinned.contains_key(name);
            let (x, rest, by, ends) = held.pinned.iter().find_map(|(y, sum)| {
                let mut moved = sum.terms.iter().filter(|(name, _)| free(name));
                let ((x, by), None) = (moved.next()?, moved.next()) else {
                    return None;
                };
                let (_, least, most) = unknowns.iter().find(|(name, ..)| name == y)?;
                let mut rest = sum.clone();
                rest.terms.remove(x);
                (by.abs() > most - least).then_some((*x, rest, *by, (*least, *most)))
            })?;
            let rest = self.spelled(&rest);
            let (side, over) = match by > 0 {
                true => (
                    Expression::binary(Operation::Subtract, Expression::int(ends.1), rest),
                    by,
                ),
                false => (
                    Expression::binary(Operation::Subtract, rest, Expression::int(ends.0)),
                    -by,
                ),
            };
            let value = Expression::binary(Operation::Divide, side, Expression::int(over));
            let atom = self.atom(&value);
            let terms = BTreeMap::from([(x, 1), (atom, -1)]);
            if !held.hold(Affine { terms, constant: 0 }, &unknown) {
                return None;
            }
        }
    }
}

/// Calls `found` with each value of the parameters `unknowns` of `mine` at which every access of `mine` is one of
/// `theirs`, until it says to stop, and says whether it did. `mine` reads its parameters by name, with their ranges
/// in `unknowns`, and `theirs` reads the coordinates `ctx` holds the ranges of; a value is over those. The two hold
/// loops of one extent at each place. Each access of `mine` goes with an access of `theirs` to the same buffer, or
/// with none where no access of that buffer agrees with the rest: an access of a value at one place may be folded
/// away. Where several agree and leave one answer, the first is taken.
pub(super) fn mappings(
    mine: &Accesses,
    unknowns: &[Unknown],
    theirs: &Accesses,
    ctx: &SimplifyCtx,
    found: &mut dyn FnMut(&HashMap<Name, Expression>) -> Result<bool>,
) -> Result<bool> {
    if mine.loops != theirs.loops {
        return Ok(false);
    }
    let mut mapping = Mapping {
        unknowns,
        loops: mine.loops.len(),
        atoms: Vec::new(),
    };
    let mut tried: Vec<HashMap<Name, Expression>> = Vec::new();
    let mut leaf = |mapping: &mut Mapping, held: &Equalities| -> Result<bool> {
        let Some(values) = mapping.values(held, ctx) else {
            return Ok(false);
        };
        if tried.contains(&values) {
            return Ok(false);
        }
        tried.push(values.clone());
        found(&values)
    };
    let held = Equalities::default();
    search(
        &mut mapping,
        &mine.touches,
        &theirs.touches,
        &held,
        &mut leaf,
    )
}

/// [`mappings`] from the access `mine[0]` on, with what the pairs taken say.
fn search(
    mapping: &mut Mapping,
    mine: &[Touch],
    theirs: &[Touch],
    held: &Equalities,
    leaf: &mut dyn FnMut(&mut Mapping, &Equalities) -> Result<bool>,
) -> Result<bool> {
    let Some((first, rest)) = mine.split_first() else {
        return leaf(mapping, held);
    };
    let alike = |other: &&Touch| {
        other.of == first.of
            && other.stores == first.stores
            && other.index.len() == first.index.len()
    };
    let mut taken: Vec<Equalities> = Vec::new();
    for other in theirs.iter().filter(alike) {
        let mut next = held.clone();
        let entries = first.index.iter().zip(other.index.iter());
        let fits = entries.into_iter().all(|(mine, theirs)| {
            mapping.equations((mine, &first.ctx), (theirs, &other.ctx), true, &mut next)
        });
        if fits && !taken.contains(&next) {
            taken.push(next);
        }
    }
    if taken.is_empty() {
        return search(mapping, rest, theirs, held, leaf);
    }
    for next in taken {
        if search(mapping, rest, theirs, &next, leaf)? {
            return Ok(true);
        }
    }
    Ok(false)
}
