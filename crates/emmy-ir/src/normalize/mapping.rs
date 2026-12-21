//! Where one value is another, read off their accesses alone: each access of the one goes with an access of the buffer
//! of the other its buffer goes with, and an entry of its index set equal to the other's is an equation over the
//! integers, solved for the parameters of the one. A buffer both read goes with itself, and those only one reads go
//! with one another in the order the two first read them. Whether the two compute one thing at an answer is the
//! caller's to prove.
//!
//! An entry is a sum of names ([`Sums`]). Every sum an entry divides by a constant gets a quotient `q` and a remainder
//! `r` of its own, with the one equation `sum == c * q + r`: a name of the sum is `c * q + r` less the rest, wherever
//! it is read. So a flat index `m` read beside its row `m / 8` is `8 * q + r` beside `q`, a pair another pair gives is
//! a sum of that pair, and a remainder divided again is cut again. The same pair reads an equation the other way: in
//! `8 * b + i == m` with `i` below 8, `b` and `i` are the quotient and the remainder of `m`. A part of an entry that
//! is no sum (a choice, a product of two coordinates) is a name too, and an equation that still reads one says
//! nothing. Two entries that hold a choice say what their values say, each of the one against the same of the other,
//! where that contradicts nothing: a window clamps the row it reads.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{affine_terms, summed};
use crate::axis::Dim;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::polyhedron::Affine;
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx, gcd};
use crate::numbering::{Touch, touches};
use crate::statement::Statement;
use crate::{Name, Result};

/// What the equations taken say: each name one gives at a coefficient of one, as a sum of the other names.
type Pinned = BTreeMap<Name, Affine>;

/// Which buffer of the other value each buffer of the one goes with.
pub(super) type Bound = BTreeMap<Name, Name>;

/// What is told each answer: the values of the parameters and the buffers; it says whether to stop.
type Found<'a> = dyn FnMut(&HashMap<Name, Expression>, &Bound) -> Result<bool> + 'a;

/// One access: its buffer and the entries of its index. An entry is the sum of names it is, and after that, where it
/// holds a choice, the sums it is at each value of the choices.
type Access = (Name, Vec<Vec<Affine>>);

/// Calls `found` with each value of the parameters `unknowns` of `mine` at which every access of `mine` is one of
/// `theirs`, and the buffers they go with, until it says to stop. `mine` reads its parameters by name, each between
/// the ends given with it, and `theirs` the coordinates `ctx` holds the ranges of, which a value is over. The loops of
/// the two go with one another in order, of one extent each. A buffer goes with another only where `renames` takes
/// both.
pub(super) fn mappings(
    mine: &Body,
    unknowns: &[(Name, Interval)],
    theirs: &Body,
    ctx: &SimplifyCtx,
    renames: &dyn Fn(Name) -> bool,
    found: &mut Found<'_>,
) -> Result<bool> {
    let (own, other) = (loops(mine), loops(theirs));
    if own.len() != other.len() || own.iter().zip(&other).any(|(a, b)| a.1 != b.1) {
        return Ok(false);
    }
    let spelled: HashMap<Name, Name> = other.iter().zip(&own).map(|(b, a)| (b.0, a.0)).collect();
    let theirs = theirs.map_each(&mut |stmt| Statement::rename(stmt, &spelled));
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
    let (own_read, others) = (read(&mine, &theirs), read(&theirs, &mine));
    if own_read.len() != others.len() || !own_read.iter().chain(&others).all(|name| renames(*name))
    {
        return Ok(false);
    }
    let mut bound: Bound = (mine.iter()).map(|touch| (touch.of, touch.of)).collect();
    bound.extend(own_read.into_iter().zip(others));
    let mut solving = Solving {
        unknowns: unknowns.iter().map(|held| held.0).collect(),
        loops: own.iter().map(|held| held.0).collect(),
        sought: unknowns.iter().map(|held| held.0).collect(),
        pairs: HashMap::new(),
        parts: HashMap::new(),
        stands: HashMap::new(),
        ranges: (ctx.ranges.clone().into_iter())
            .chain(unknowns.iter().copied())
            .collect(),
        ctx,
        bound: &bound,
    };
    let mut held = Pinned::new();
    let mut accesses = |touches: &[Touch]| -> Vec<Access> {
        let mut entries = |touch: &Touch| {
            let entries = touch.index.iter();
            entries
                .map(|entry| solving.entry(entry, &mut held))
                .collect()
        };
        (touches.iter())
            .map(|touch| (touch.of, entries(touch)))
            .collect()
    };
    let (mine, theirs) = (accesses(&mine), accesses(&theirs));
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

/// `expression` as a quotient or a remainder by an integer above one: what is divided, by what, and whether it is
/// the quotient.
pub(super) fn divided(expression: &Expression) -> Option<(&Expression, i64, bool)> {
    let (op, left, by) = expression.as_binary()?;
    let by = by.int_literal().filter(|by| *by > 1)?;
    (op.is_division() || op == Operation::Remainder).then_some((left, by, op.is_division()))
}

/// The one name `name` as a sum.
fn one(name: Name) -> Affine {
    Affine {
        terms: BTreeMap::from([(name, 1)]),
        constant: 0,
    }
}

/// `sum` with each name `held` gives the sum it is.
fn stated(held: &Pinned, mut sum: Affine) -> Affine {
    for (name, value) in held.iter() {
        if let Some(by) = sum.terms.remove(name) {
            sum = sum.plus(&value.scaled(by));
        }
    }
    sum
}

/// `held` with `name` given as `value`, a sum of names none of which `held` gives.
fn give(held: &mut Pinned, name: Name, value: Affine) {
    for given in held.values_mut() {
        if let Some(times) = given.terms.remove(&name) {
            *given = given.plus(&value.scaled(times));
        }
    }
    held.insert(name, value);
}

/// What a mapping is sought over: the parameters, the entries of the two values' indices as sums of names with the
/// names made for them, and the buffers of the second each of the first's goes with.
struct Solving<'a> {
    unknowns: Vec<Name>,
    /// The loops of the two values: an equation holds at every trip of them, and gives none.
    loops: Vec<Name>,
    /// The names a value is sought for: the parameters, and the quotients and remainders of the sums that read them.
    sought: Vec<Name>,
    /// The quotient and the remainder of each sum divided, by what is left of the sum under its divisor.
    pairs: HashMap<(Affine, i64), [Name; 2]>,
    /// Each part that is no sum, by its text.
    parts: HashMap<String, Name>,
    /// What each name made is of the names the entries read, where it reads no name sought.
    stands: HashMap<Name, Expression>,
    /// The least and the greatest value of each name that has them.
    ranges: HashMap<Name, Interval>,
    ctx: &'a SimplifyCtx,
    bound: &'a Bound,
}

impl Solving<'_> {
    /// `expression` as a sum of names, with what `held` gives; the divisions it holds give `held` more.
    fn sum(&mut self, expression: &Expression, held: &mut Pinned) -> Affine {
        let form = affine_terms(expression, ExprClass::Index);
        let mut sum = Affine {
            terms: BTreeMap::new(),
            constant: form.offset as i64,
        };
        for (by, part) in &form.terms {
            sum = sum.plus(&self.term(part, held).scaled(*by as i64));
        }
        stated(held, sum)
    }

    /// One term of a sum: a name, the quotient or the remainder of a sum, or a part that is no sum.
    fn term(&mut self, part: &Expression, held: &mut Pinned) -> Affine {
        match (part.as_var(), divided(part)) {
            (Some(name), _) => one(*name),
            (None, Some((whole, by, quotient))) => {
                let whole = self.sum(whole, held);
                let [above, rest] = self.pair(&whole, by, held);
                if quotient { above } else { rest }
            }
            _ => one(self.part(part)),
        }
    }

    /// `expression` as a sum of names ([`Solving::sum`]), and after it the sums it is where each choice among its
    /// terms is one of its values: at every trip a choice is one of the two.
    fn entry(&mut self, expression: &Expression, held: &mut Pinned) -> Vec<Affine> {
        let form = affine_terms(expression, ExprClass::Index);
        let mut sums = vec![self.sum(expression, held)];
        if form.terms.iter().any(|(_, part)| part.choice().is_some()) {
            let mut chosen = vec![Affine {
                terms: BTreeMap::new(),
                constant: form.offset as i64,
            }];
            for (by, part) in &form.terms {
                let values = match part.choice() {
                    Some((_, values)) => values.map(|value| self.sum(value, held)).to_vec(),
                    None => vec![self.term(part, held)],
                };
                let longer = |sum: &Affine| {
                    let values = values.iter();
                    values
                        .map(|value| sum.plus(&value.scaled(*by as i64)))
                        .collect::<Vec<_>>()
                };
                chosen = chosen.iter().flat_map(longer).collect();
            }
            sums.extend(chosen);
        }
        sums
    }

    /// The name of `part`, which is no sum.
    fn part(&mut self, part: &Expression) -> Name {
        let made = Name::new(&format!("_e{}", self.parts.len()));
        let name = *self.parts.entry(part.text()).or_insert(made);
        let reads = part.free_vars();
        if !reads.iter().any(|read| self.sought.contains(read)) {
            self.stands.insert(name, part.clone());
        }
        name
    }

    /// The quotient and the remainder of `sum` by `by`, each a sum of names. What `by` divides of the sum leaves it,
    /// and the rest, where it is not below `by` already, gets a quotient and a remainder of its own: `held` then
    /// gives one of its names as `by * q + r` less the others.
    fn pair(&mut self, sum: &Affine, by: i64, held: &mut Pinned) -> [Affine; 2] {
        let parts = |of: &dyn Fn(i64) -> i64| {
            let terms = sum.terms.iter().map(|(name, at)| (*name, of(*at)));
            let mut terms: BTreeMap<Name, i64> = terms.collect();
            terms.retain(|_, at| *at != 0);
            let constant = of(sum.constant);
            Affine { terms, constant }
        };
        let above = parts(&|at| at.div_euclid(by));
        let rest = parts(&|at| at.rem_euclid(by));
        let ends = |end: &dyn Fn(&Interval) -> i128| {
            let terms = rest.terms.iter();
            let ends = terms.map(|(name, at)| Some(i128::from(*at) * end(self.ranges.get(name)?)));
            Some(ends.sum::<Option<i128>>()? + i128::from(rest.constant))
        };
        let range = ends(&|range| range.lo).zip(ends(&|range| range.hi));
        if range.is_some_and(|(lo, hi)| 0 <= lo && hi < i128::from(by)) {
            return [above, rest];
        }
        let made = self.pairs.len();
        let made = [format!("_q{made}"), format!("_r{made}")].map(|name| Name::new(&name));
        let [q, r] = *self.pairs.entry((rest.clone(), by)).or_insert(made);
        if q == made[0] {
            self.ranges.insert(r, Interval::new(0, i128::from(by) - 1));
            if let Some((lo, hi)) = range {
                let by = i128::from(by);
                let ends = Interval::new(lo.div_euclid(by), hi.div_euclid(by));
                self.ranges.insert(q, ends);
            }
            if rest.terms.keys().any(|name| self.sought.contains(name)) {
                self.sought.extend([q, r]);
            } else {
                let whole = sum.expression();
                let over = |op| Expression::binary(op, whole.clone(), Expression::int(by));
                let above = above.expression();
                let less = Expression::binary(Operation::Subtract, over(Operation::Divide), above);
                self.stands.insert(q, less.substitute(&self.stands));
                let rest = over(Operation::Remainder).substitute(&self.stands);
                self.stands.insert(r, rest);
            }
        }
        // `at * name + others == by * q + r`, with `at` of one.
        let paired = one(q).scaled(by).plus(&one(r));
        let gives = |(name, at): (&Name, &i64)| {
            let made = self.loops.contains(name) || self.parts.values().any(|part| part == name);
            (at.abs() == 1 && !made).then_some((*name, *at))
        };
        match rest.terms.iter().find_map(gives) {
            Some((name, at)) => {
                let mut others = rest.clone();
                others.terms.remove(&name);
                give(held, name, paired.plus(&others.scaled(-1)).scaled(at));
                [above.plus(&one(q)), one(r)]
            }
            None => {
                let rest = rest.plus(&one(q).scaled(-by));
                give(held, r, rest.clone());
                [above.plus(&one(q)), rest]
            }
        }
    }

    /// `held` with `sum == 0` too: a name sought that it holds at a coefficient of one is that sum of the other names.
    /// Where the other names sought go by a multiple the name's ends are less than apart, the name and they are the
    /// remainder and the quotient of the rest by that multiple. `false` where it contradicts what is held, or holds
    /// the names sought at larger coefficients only. A sum that reads a part that is no sum says nothing.
    fn hold(&mut self, held: &mut Pinned, sum: Affine) -> bool {
        let mut sum = stated(held, sum);
        if (self.parts.values()).any(|part| sum.terms.contains_key(part)) {
            return true;
        }
        // `16 * x == 16 * y` is `x == y`.
        let shared = (sum.terms.values())
            .fold(sum.constant, |held, by| gcd(held, *by))
            .abs();
        if shared > 1 {
            sum.terms.values_mut().for_each(|by| *by /= shared);
            sum.constant /= shared;
        }
        let sought = |name: &Name| self.sought.contains(name);
        let pivot = (sum.terms.iter()).find(|(name, by)| sought(name) && by.abs() == 1);
        let Some((name, by)) = pivot.map(|(name, by)| (*name, *by)) else {
            return sum.terms.is_empty() && sum.constant == 0;
        };
        // `by * name + rest == 0` with `by` of one: the name is `-by * rest`.
        let mut rest = sum.scaled(-by);
        rest.terms.remove(&name);
        let terms = rest.terms.iter().map(|(name, at)| (*name, *at));
        let (others, value): (BTreeMap<Name, i64>, BTreeMap<Name, i64>) =
            terms.partition(|(name, _)| sought(name));
        let multiple = others.values().fold(0, |held, at| gcd(held, *at)).abs();
        let ends = self.ranges.get(&name).copied();
        let Some(ends) = ends.filter(|ends| ends.hi - ends.lo < i128::from(multiple)) else {
            // A parameter that reads a loop of the values, and no name still sought, is a value of none.
            let turns = self.unknowns.contains(&name)
                && others.is_empty()
                && rest.terms.keys().any(|read| self.loops.contains(read));
            give(held, name, rest);
            return !turns;
        };
        // `name == value + multiple * x`, the name within one multiple of its least: less its least, it is the
        // remainder of the value by the multiple, and `-x` the quotient.
        let least = ends.lo as i64;
        let value = Affine {
            terms: value,
            constant: rest.constant - least,
        };
        let [above, mut below] = self.pair(&value, multiple, held);
        below.constant += least;
        give(held, name, stated(held, below));
        let others = Affine {
            terms: (others.into_iter())
                .map(|(name, at)| (name, at / multiple))
                .collect(),
            constant: 0,
        };
        self.hold(held, others.plus(&above))
    }

    /// [`mappings`] from the access `mine[0]` on, with what the pairs taken say. A way on that says what one taken
    /// before said at this access leads where that one led.
    fn search(
        &mut self,
        mine: &[Access],
        theirs: &[Access],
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
        let to = self.bound[&first.0];
        let alike = |other: &&Access| other.0 == to && other.1.len() == first.1.len();
        for other in theirs.iter().filter(alike) {
            // What the entries say together. Two entries that hold a choice say what their values say, each of the
            // one against the same of the other, where that contradicts nothing held.
            let mut next = held.clone();
            let fits = first.1.iter().zip(&other.1).all(|(mine, theirs)| {
                if mine.len() == 1 || mine.len() != theirs.len() {
                    return self.hold(&mut next, mine[0].plus(&theirs[0].scaled(-1)));
                }
                for (mine, theirs) in mine[1..].iter().zip(&theirs[1..]) {
                    let mut with = next.clone();
                    if self.hold(&mut with, mine.plus(&theirs.scaled(-1))) {
                        next = with;
                    }
                }
                true
            });
            if fits && self.search(rest, theirs, &next, seen, found)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Each parameter's value where `held` pins it to names of the other value; `None` where one is left free.
    fn values(&self, held: &Pinned) -> Option<HashMap<Name, Expression>> {
        let value = |name: &Name| {
            let sum = held.get(name)?;
            let stands = |name: &Name| self.stands.contains_key(name);
            let part = |name: &Name| self.parts.values().any(|part| part == name);
            let free = |name: &Name| self.sought.contains(name) || part(name) && !stands(name);
            let stated = sum.expression().substitute(&self.stands);
            let turns = (stated.free_vars().iter()).any(|read| self.loops.contains(read));
            (!turns && !sum.terms.keys().any(free)).then(|| (*name, summed(&stated, self.ctx)))
        };
        self.unknowns.iter().map(value).collect()
    }
}
