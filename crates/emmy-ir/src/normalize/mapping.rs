//! Where one value is another, read off their accesses alone: each access of the one goes with an access of the buffer
//! of the other its buffer goes with, and an affine entry of its index set equal to the other's is an equation over the
//! integers, solved for the parameters of the one. An entry that is not affine gives no equation, and every parameter
//! must be pinned by one at a coefficient of one. A buffer both read goes with itself, and those only one reads go with one another in
//! the order the two first read them. Whether the two compute one thing at an answer is the caller's to prove.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{affine_terms, summed};
use crate::axis::Dim;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::polyhedron::Affine;
use crate::expr::{ExprClass, Expression, SimplifyCtx, gcd};
use crate::numbering::{Touch, touches};
use crate::statement::Statement;
use crate::{Name, Result};

/// A parameter of the value a mapping is sought for: its name and the least and the greatest value it takes there.
pub(super) type Unknown = (Name, i64, i64);

/// What the pairs taken say: each parameter an equality holds at a coefficient of one, as a sum of the other names.
type Pinned = BTreeMap<Name, Affine>;

/// Which buffer of the other value each buffer of the one goes with.
pub(super) type Bound = BTreeMap<Name, Name>;

/// What is told each answer: the values of the parameters and the buffers; it says whether to stop.
type Found<'a> = dyn FnMut(&HashMap<Name, Expression>, &Bound) -> Result<bool> + 'a;

/// Calls `found` with each value of the parameters `unknowns` of `mine` at which every access of `mine` is one of
/// `theirs`, and the buffers they go with, until it says to stop. `mine` reads its parameters by name, and `theirs` the
/// coordinates `ctx` holds the ranges of, which a value is over. The loops of the two go with one another in order, of
/// one extent each. A buffer goes with another only where they `rename`.
pub(super) fn mappings(
    mine: &Body,
    unknowns: &[Unknown],
    theirs: &Body,
    ctx: &SimplifyCtx,
    rename: bool,
    found: &mut Found<'_>,
) -> Result<bool> {
    let (own, other) = (loops(mine), loops(theirs));
    if own.len() != other.len() || own.iter().zip(&other).any(|(a, b)| a.1 != b.1) {
        return Ok(false);
    }
    let spelled: HashMap<Name, Name> = other.iter().zip(&own).map(|(b, a)| (b.0, a.0)).collect();
    let theirs = theirs.map_each(&mut |stmt| Statement::rename(stmt, &spelled));
    let inner: Vec<Name> = own.into_iter().map(|(name, _)| name).collect();
    let empty = SimplifyCtx::empty();
    let (mine, theirs) = (touches(mine, &empty), touches(&theirs, &empty));
    let read = |touches: &[Touch], other: &[Touch]| {
        let mut read: Vec<Name> = Vec::new();
        for touch in touches {
            if !read.contains(&touch.of) && other.iter().all(|held| held.of != touch.of) {
                read.push(touch.of);
            }
        }
        read
    };
    let (own, others) = (read(&mine, &theirs), read(&theirs, &mine));
    if own.len() != others.len() || !rename && !own.is_empty() {
        return Ok(false);
    }
    let mut bound: Bound = (mine.iter()).map(|touch| (touch.of, touch.of)).collect();
    bound.extend(own.into_iter().zip(others));
    let solving = Solving {
        unknowns,
        inner: &inner,
        ctx,
        bound: &bound,
    };
    let held = Pinned::new();
    solving.search(&mine, &theirs, &held, &mut HashSet::new(), &mut |at| {
        found(at, &bound)
    })
}

/// The loops of `body` in order, each with its extent.
fn loops(body: &Body) -> Vec<(Name, Dim)> {
    let stmts = body.iter_stmts().into_iter();
    let loops = stmts.filter_map(|stmt| match &*stmt {
        Statement::Loop(l) => Some((l.axis.name, l.axis.extent.clone())),
        _ => None,
    });
    loops.collect()
}

/// What a mapping is sought over: the parameters, and the loops of the first value, which the second's are spelled as.
struct Solving<'a> {
    unknowns: &'a [Unknown],
    inner: &'a [Name],
    ctx: &'a SimplifyCtx,
    bound: &'a Bound,
}

impl Solving<'_> {
    fn unknown(&self, name: Name) -> bool {
        self.unknowns.iter().any(|(held, ..)| *held == name)
    }

    /// `mine - theirs` as a sum of names; `None` where it is no sum, `Some(None)` where the loops do not cancel, so no
    /// value of the parameters makes the two one.
    fn difference(&self, mine: &Expression, theirs: &Expression) -> Option<Option<Affine>> {
        let whole = Expression::binary(Operation::Subtract, mine.clone(), theirs.clone());
        let form = affine_terms(&whole, ExprClass::Index);
        let integer = |value: f64| (value.fract() == 0.0).then_some(value as i64);
        let mut terms: BTreeMap<Name, i64> = BTreeMap::new();
        for (by, part) in &form.terms {
            *terms.entry(*part.as_var()?).or_insert(0) += integer(*by)?;
        }
        terms.retain(|_, by| *by != 0);
        let loops = terms.keys().any(|name| self.inner.contains(name));
        let constant = integer(form.offset)?;
        Some((!loops).then_some(Affine { terms, constant }))
    }

    /// `held` with `sum == 0` too: a parameter it holds at a coefficient of one is that sum of the other names. `false`
    /// where it contradicts what is held, or holds its parameters at larger coefficients only.
    fn hold(&self, held: &mut Pinned, mut sum: Affine) -> bool {
        for (name, value) in held.iter() {
            if let Some(by) = sum.terms.remove(name) {
                sum = sum.plus(&value.scaled(by));
            }
        }
        // `16 * x == 16 * y` is `x == y`.
        let shared = (sum.terms.values())
            .fold(sum.constant, |held, by| gcd(held, *by))
            .abs();
        if shared > 1 {
            sum.terms.values_mut().for_each(|by| *by /= shared);
            sum.constant /= shared;
        }
        let pivot = sum
            .terms
            .iter()
            .find(|(name, by)| self.unknown(**name) && by.abs() == 1);
        let Some((name, by)) = pivot.map(|(name, by)| (*name, *by)) else {
            return sum.terms.is_empty() && sum.constant == 0;
        };
        // `by * name + rest == 0` with `by` of one: the name is `-by * rest`.
        let mut value = sum.scaled(-by);
        value.terms.remove(&name);
        for pinned in held.values_mut() {
            if let Some(times) = pinned.terms.remove(&name) {
                *pinned = pinned.plus(&value.scaled(times));
            }
        }
        held.insert(name, value);
        true
    }

    /// `held` with what `mine == theirs` says; `false` where an affine entry contradicts it. An entry that is not
    /// affine says nothing.
    fn equate(&self, mine: &Expression, theirs: &Expression, held: &mut Pinned) -> bool {
        match self.difference(mine, theirs) {
            Some(Some(sum)) => self.hold(held, sum),
            Some(None) => false,
            None => true,
        }
    }

    /// [`mappings`] from the access `mine[0]` on, with what the pairs taken say. A way on that says what one taken
    /// before said at this access leads where that one led.
    fn search(
        &self,
        mine: &[Touch],
        theirs: &[Touch],
        held: &Pinned,
        seen: &mut HashSet<(usize, Pinned)>,
        found: &mut dyn FnMut(&HashMap<Name, Expression>) -> Result<bool>,
    ) -> Result<bool> {
        if !seen.insert((mine.len(), held.clone())) {
            return Ok(false);
        }
        let Some((first, rest)) = mine.split_first() else {
            return match self.values(held) {
                Some(values) => found(&values),
                None => Ok(false),
            };
        };
        let alike = |other: &&Touch| {
            other.of == self.bound[&first.of] && other.index.len() == first.index.len()
        };
        for other in theirs.iter().filter(alike) {
            let mut next = held.clone();
            let mut entries = first.index.iter().zip(other.index.iter());
            let fits = entries.all(|(mine, theirs)| self.equate(mine, theirs, &mut next));
            if fits && self.search(rest, theirs, &next, seen, found)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Each parameter's value where `held` pins it; `None` where one is left free.
    fn values(&self, held: &Pinned) -> Option<HashMap<Name, Expression>> {
        let value = |(name, ..): &Unknown| {
            let sum = held.get(name)?.expression();
            Some((*name, summed(&sum, self.ctx)))
        };
        self.unknowns.iter().map(value).collect()
    }
}
