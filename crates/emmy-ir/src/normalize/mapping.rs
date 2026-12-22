//! Where one value is another, read off their accesses alone: each access of the one goes with an access of the buffer
//! of the other its buffer goes with, and an entry of its index set equal to the other's is an equation over the
//! integers, solved for the parameters of the one. A buffer both read goes with itself, and those only one reads go
//! with one another in the order the two first read them. Whether the two compute one thing at an answer is the
//! caller's to prove.
//!
//! An entry is a sum of names ([`Sums`]). Every sum an entry divides by a constant gets a quotient `q` and a remainder
//! `r` of its own, with the one equation `sum == c * q + r` ([`pair`]): a name of the sum is `c * q + r` less the
//! rest, wherever it is read. So a flat index `m` read beside its row `m / 8` is `8 * q + r` beside `q`, a pair another
//! pair gives is a sum of that pair, and a remainder divided again is cut again. The same pair reads an equation the
//! other way: in `8 * b + i == m` with `i` below 8, `b` and `i` are the quotient and the remainder of `m`. A part of an
//! entry that is no sum (a choice, a product of two coordinates) is a name too, and an equation that still reads one
//! says nothing. Two entries that hold a choice say what their values say, each of the one against the same of the
//! other, where that contradicts nothing: a window clamps the row it reads.
//!
//! The pair is written here once. A value's own parameters are the names [`Sums`] makes of its arguments, and the box
//! of a parameter is the pair of what its calls pass ([`super::arguments`]).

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
    let read = |touches: &[Touch]| -> Vec<Name> { touches.iter().map(|touch| touch.of).collect() };
    let Some(bound) = bound(&read(&mine), &read(&theirs), renames) else {
        return Ok(false);
    };
    let loops = own.iter().map(|held| held.0).collect();
    let mut solving = Solving::of(unknowns, loops, ctx);
    let mut held = Pinned::new();
    let mut accesses = |touches: &[Touch]| -> Vec<Access> {
        let read = |touch: &Touch| (touch.of, solving.sums.entries(&touch.index, &mut held));
        touches.iter().map(read).collect()
    };
    let (mine, theirs) = (accesses(&mine), accesses(&theirs));
    let seen = &mut HashSet::new();
    solving.search(&mine, &theirs, &bound, &held, seen, &mut |at| {
        found(at, &bound)
    })
}

/// Which buffer of the other value each buffer of the one goes with, `mine` and `theirs` what the two read, in order:
/// one both read with itself, and those only one reads with one another in the order the two first read them. `None`
/// where they are not as many, or `renames` does not take them all.
pub(super) fn bound(
    mine: &[Name],
    theirs: &[Name],
    renames: &dyn Fn(Name) -> bool,
) -> Option<Bound> {
    let only = |read: &[Name], others: &[Name]| {
        let mut only: Vec<Name> = Vec::new();
        for name in read.iter().filter(|name| !others.contains(name)) {
            if !only.contains(name) {
                only.push(*name);
            }
        }
        only
    };
    let (own, others) = (only(mine, theirs), only(theirs, mine));
    let fits = own.len() == others.len() && own.iter().chain(&others).all(|name| renames(*name));
    let own = own.into_iter().zip(others);
    fits.then(|| mine.iter().map(|name| (*name, *name)).chain(own).collect())
}

/// The values of the parameters `unknowns` at which each of `mine` is the one of `theirs` at its place, as
/// [`mappings`] reads two entries of one access: `mine` read their parameters by name, each between the ends given
/// with it, and `theirs` the coordinates `ctx` holds the ranges of. `None` where there is none, or one is left free.
pub(super) fn solved(
    mine: &[Expression],
    unknowns: &[(Name, Interval)],
    theirs: &[Expression],
    ctx: &SimplifyCtx,
) -> Option<HashMap<Name, Expression>> {
    let mut solving = Solving::of(unknowns, Vec::new(), ctx);
    let mut held = Pinned::new();
    let mine = solving.sums.entries(mine, &mut held);
    let theirs = solving.sums.entries(theirs, &mut held);
    solving
        .agree(&mut held, &mine, &theirs)
        .then(|| solving.values(&held))?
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

/// The least and the greatest value of `sum`, where `of` says those of each name it reads.
pub(super) fn ends(sum: &Affine, of: &dyn Fn(&Name) -> Option<Interval>) -> Option<(i128, i128)> {
    let constant = i128::from(sum.constant);
    sum.terms
        .iter()
        .try_fold((constant, constant), |held, (name, at)| {
            let range = of(name)?;
            let (lo, hi) = (i128::from(*at) * range.lo, i128::from(*at) * range.hi);
            Some((held.0 + lo.min(hi), held.1 + lo.max(hi)))
        })
}

/// `sum` as a multiple of `by` and a rest, `sum == by * above + rest`: each name goes into the multiple as often as
/// `by` goes into what it is taken by, and the constant so that the rest starts within one `by` of `start`. Whether
/// the rest ends there too: then the two are the quotient and the remainder of the sum by `by`, the remainder from
/// `start`, and no name stands for either.
pub(super) fn pair(
    sum: &Affine,
    by: i64,
    start: i128,
    of: &dyn Fn(&Name) -> Option<Interval>,
) -> ([Affine; 2], bool) {
    let part = |of: &dyn Fn(i64) -> i64| {
        let terms = sum.terms.iter().map(|(name, at)| (*name, of(*at)));
        let mut terms: BTreeMap<Name, i64> = terms.collect();
        terms.retain(|_, at| *at != 0);
        let constant = 0;
        Affine { terms, constant }
    };
    let (mut above, mut rest) = (part(&|at| at / by), part(&|at| at % by));
    rest.constant = sum.constant;
    let range = ends(&rest, of);
    let (lo, hi) = range.unwrap_or((sum.constant.into(), sum.constant.into()));
    let turns = (lo - start).div_euclid(by.into());
    above.constant = turns as i64;
    rest.constant -= by * turns as i64;
    let within = range.is_some() && hi - i128::from(by) * turns < start + i128::from(by);
    ([above, rest], within)
}

/// Where the remainders by `by` of values that lie in the runs `read` start: right after the widest gap the runs
/// leave between them on the circle of `by`, so that the remainders are the shortest run that holds them. Of gaps
/// of one width, the start that is the least remainder.
pub(super) fn start(read: &[(i128, i128)], by: i64) -> i128 {
    let by = i128::from(by);
    // Each run by the remainder it starts at, with its start and its length.
    let runs = read
        .iter()
        .map(|(lo, hi)| (lo.rem_euclid(by), *lo, hi - lo));
    let mut runs: Vec<(i128, i128, i128)> = runs.collect();
    runs.sort();
    // How far the runs before one reach on the circle, from those that run past its end at first.
    let mut reach = runs
        .iter()
        .map(|(at, _, long)| at + long)
        .max()
        .unwrap_or(0)
        - by;
    let mut first = (-1, 0);
    for (at, lo, long) in runs {
        if (at - reach - 1).max(0) > first.0 {
            first = ((at - reach - 1).max(0), lo);
        }
        reach = reach.max(at + long);
    }
    first.1
}

/// The names the sums of some index entries are of, and the quotients and remainders made for the sums they divide.
#[derive(Default)]
pub(super) struct Sums {
    /// The loops of the two values: an equation holds at every trip of them, and gives none.
    loops: Vec<Name>,
    /// The names a value is sought for: the parameters, and the quotients and remainders of the sums that read them.
    sought: Vec<Name>,
    /// The quotient and the remainder of each sum divided, by what is left of the sum under its divisor, in the order
    /// they were made.
    pub(super) pairs: Vec<(Affine, i64, [Name; 2])>,
    /// Each part that is no sum.
    parts: HashMap<Expression, Name>,
    /// What each name made is of the names the entries read, where it reads no name sought.
    pub(super) stands: HashMap<Name, Expression>,
    /// The least and the greatest value of each name that has them.
    pub(super) ranges: HashMap<Name, Interval>,
    /// The sums that get no quotient and remainder, each with its divisor: such a division is a part that is no sum.
    pub(super) refused: Vec<(Affine, i64)>,
    /// Whether one sum alone gets a quotient and a remainder, the first that is not refused.
    pub(super) alone: bool,
    /// How many pairs stood before these: a pair is named by its number.
    pub(super) before: usize,
}

impl Sums {
    /// `expression` as a sum of names, with what `held` gives; the divisions it holds give `held` more. Each choice
    /// among its terms is the name of a part that is no sum, or with `side` its value on that side, and past the
    /// values what its test compares ([`Sums::compared`]).
    fn sum(&mut self, expression: &Expression, side: Option<usize>, held: &mut Pinned) -> Affine {
        let form = affine_terms(expression, ExprClass::Index);
        let mut sum = Affine {
            terms: BTreeMap::new(),
            constant: form.offset as i64,
        };
        for (by, part) in &form.terms {
            let term = match (side, part.choice(), part.as_var(), divided(part)) {
                (Some(side), Some((test, values)), ..) => match values.get(side) {
                    Some(value) => self.sum(value, None, held),
                    None => self.compared(test, held),
                },
                (_, _, Some(name), _) => one(*name),
                (_, _, None, Some((whole, by, quotient))) => {
                    let whole = self.sum(whole, None, held);
                    match self.pair(&whole, by, 0, held) {
                        Some([above, rest]) => [rest, above][usize::from(quotient)].clone(),
                        None => one(self.part(part)),
                    }
                }
                _ => one(self.part(part)),
            };
            sum = sum.plus(&term.scaled(*by as i64));
        }
        stated(held, sum)
    }

    /// What the test `test` compares: the one side less the other, and the name of the comparison, so that two tests
    /// say something of one another only where they compare alike. A test that is no comparison is a part that is
    /// no sum.
    fn compared(&mut self, test: &Expression, held: &mut Pinned) -> Affine {
        match test.as_binary().filter(|(op, ..)| op.is_comparison()) {
            Some((op, left, right)) => {
                let less = self.sum(right, None, held).scaled(-1);
                let named = self.part(&Expression::var(&Name::new(op.text())));
                self.sum(left, None, held).plus(&less).plus(&one(named))
            }
            None => one(self.part(test)),
        }
    }

    /// `expression` as a sum of names ([`Sums::sum`]), and after it, where a term of it is a choice, the sums it is
    /// with each choice its first value and with each its second, and what the tests of its choices compare.
    fn entry(&mut self, expression: &Expression, held: &mut Pinned) -> Vec<Affine> {
        let terms = affine_terms(expression, ExprClass::Index).terms;
        let chooses = terms.iter().any(|(_, part)| part.choice().is_some());
        let sides = chooses.then_some([Some(0), Some(1), Some(2)]);
        let sides = [None].into_iter().chain(sides.into_iter().flatten());
        sides.map(|side| self.sum(expression, side, held)).collect()
    }

    /// The entries of one index, each as [`Sums::entry`] reads it.
    fn entries(&mut self, index: &[Expression], held: &mut Pinned) -> Vec<Vec<Affine>> {
        index.iter().map(|entry| self.entry(entry, held)).collect()
    }

    /// `expressions` with each division they hold the quotient or the remainder it is, a sum of names, and each
    /// name a division gives the sum it is given as; a division that gets no pair ([`Sums::refused`]) stays.
    pub(super) fn spelled(&mut self, expressions: &[Expression]) -> Vec<Expression> {
        let mut held = Pinned::new();
        let mut paired = |expression: &Expression| self.paired(expression, &mut held);
        let paired: Vec<Expression> = expressions.iter().map(&mut paired).collect();
        let given = held.iter().map(|(name, sum)| (*name, self.said(sum)));
        let given: HashMap<Name, Expression> = given.collect();
        paired.iter().map(|held| held.substitute(&given)).collect()
    }

    /// `expression` with each division it holds the quotient or the remainder it is.
    fn paired(&mut self, expression: &Expression, held: &mut Pinned) -> Expression {
        let inner = expression.map_children(&mut |child| self.paired(child, held));
        let Some((whole, by, quotient)) = divided(&inner) else {
            return inner;
        };
        let whole = self.sum(whole, None, held);
        match self.pair(&whole, by, 0, held) {
            Some([above, rest]) => self.said(&[rest, above][usize::from(quotient)]),
            None => inner,
        }
    }

    /// `sum` as an expression of the names the entries read: each part that is no sum is the expression it is.
    fn said(&self, sum: &Affine) -> Expression {
        let parts = self.parts.values();
        let parts = parts.filter_map(|name| Some((*name, self.stands.get(name)?.clone())));
        sum.expression().substitute(&parts.collect())
    }

    /// The name of `part`, which is no sum.
    fn part(&mut self, part: &Expression) -> Name {
        let made = Name::new(&format!("_e{}", self.parts.len()));
        let name = *self.parts.entry(part.clone()).or_insert(made);
        let reads = part.free_vars();
        if !reads.iter().any(|read| self.sought.contains(read)) {
            self.stands.insert(name, part.clone());
        }
        name
    }

    /// The quotient and the remainder of `sum` by `by`, the remainder from `start`, each a sum of names ([`pair`]).
    /// Where the rest does not stay within one `by` of `start`, it gets a quotient and a remainder of its own, and
    /// `held` then gives one of its names as `by * q + r` less the others. `None` where the rest gets none.
    fn pair(
        &mut self,
        sum: &Affine,
        by: i64,
        start: i128,
        held: &mut Pinned,
    ) -> Option<[Affine; 2]> {
        let of = |name: &Name| self.ranges.get(name).copied();
        let ([above, rest], within) = pair(sum, by, start, &of);
        if within {
            return Some([above, rest]);
        }
        let made = |held: &&(Affine, i64, [Name; 2])| held.0 == rest && held.1 == by;
        let [q, r] = match self.pairs.iter().find(made) {
            Some(held) => held.2,
            None if self.refused.contains(&(rest.clone(), by)) => return None,
            None if self.alone && !self.pairs.is_empty() => return None,
            None => {
                let at = self.before + self.pairs.len();
                let [q, r] = [format!("_dq{at}"), format!("_dr{at}")].map(|name| Name::new(&name));
                self.pairs.push((rest.clone(), by, [q, r]));
                let wide = i128::from(by);
                let range = ends(&rest, &of);
                self.ranges
                    .insert(r, Interval::new(start, start + wide - 1));
                if let Some((_, hi)) = range {
                    let ends = Interval::new(0, (hi - start).div_euclid(wide));
                    self.ranges.insert(q, ends);
                }
                // A part that reads a name sought is what no name stands for: its quotient is sought with it.
                let part = |name: &Name| self.parts.values().any(|part| part == name);
                let open = |name: &Name| part(name) && !self.stands.contains_key(name);
                if (rest.terms.keys()).any(|name| self.sought.contains(name) || open(name)) {
                    self.sought.extend([q, r]);
                } else {
                    // `(sum - start) / by` less the multiple, and `(sum - start) % by + start`.
                    let from = Expression::int(start as i64);
                    let less = |left, right| Expression::binary(Operation::Subtract, left, right);
                    let whole = less(sum.expression(), from.clone());
                    let over = |op| Expression::binary(op, whole.clone(), Expression::int(by));
                    let quotient = less(over(Operation::Divide), above.expression());
                    let rest = Expression::binary(Operation::Add, over(Operation::Remainder), from);
                    self.stands.insert(q, quotient.substitute(&self.stands));
                    self.stands.insert(r, rest.substitute(&self.stands));
                }
                [q, r]
            }
        };
        // `at * name + others == by * q + r`, with `at` of one.
        let paired = one(q).scaled(by).plus(&one(r));
        let gives = |(name, at): (&Name, &i64)| {
            let made = self.loops.contains(name) || self.parts.values().any(|part| part == name);
            (at.abs() == 1 && !made).then_some((*name, *at))
        };
        Some(match rest.terms.iter().find_map(gives) {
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
        })
    }
}

/// What a mapping is sought over: the parameters, and the entries of the two values' indices as sums of names.
struct Solving<'a> {
    unknowns: Vec<Name>,
    sums: Sums,
    ctx: &'a SimplifyCtx,
}

impl<'a> Solving<'a> {
    /// What a mapping of `unknowns` is sought over, the two values under `loops`.
    fn of(unknowns: &[(Name, Interval)], loops: Vec<Name>, ctx: &'a SimplifyCtx) -> Solving<'a> {
        Solving {
            unknowns: unknowns.iter().map(|held| held.0).collect(),
            sums: Sums {
                loops,
                sought: unknowns.iter().map(|held| held.0).collect(),
                ranges: (ctx.ranges.clone().into_iter())
                    .chain(unknowns.iter().copied())
                    .collect(),
                ..Sums::default()
            },
            ctx,
        }
    }

    /// `held` with what the entries `mine` and `theirs` of two indices say together, each of the one against the
    /// one of the other at its place; `false` where they contradict it. Two entries that hold a choice say what
    /// their values say, each of the one against the same of the other, where that contradicts nothing held.
    fn agree(&mut self, held: &mut Pinned, mine: &[Vec<Affine>], theirs: &[Vec<Affine>]) -> bool {
        mine.iter().zip(theirs).all(|(mine, theirs)| {
            if mine.len() == 1 || mine.len() != theirs.len() {
                return self.hold(held, mine[0].plus(&theirs[0].scaled(-1)));
            }
            for (mine, theirs) in mine[1..].iter().zip(&theirs[1..]) {
                let mut with = held.clone();
                if self.hold(&mut with, mine.plus(&theirs.scaled(-1))) {
                    *held = with;
                }
            }
            true
        })
    }

    /// `held` with `sum == 0` too: a name sought that it holds at a coefficient of one is that sum of the other names.
    /// Where the other names sought go by a multiple the name's ends are less than apart, the name and they are the
    /// remainder and the quotient of the rest by that multiple, the remainder from the name's least. `false` where
    /// it contradicts what is held, or holds the names sought at larger coefficients only. A sum that reads a part
    /// that is no sum says nothing.
    fn hold(&mut self, held: &mut Pinned, sum: Affine) -> bool {
        let mut sum = stated(held, sum);
        if (self.sums.parts.values()).any(|part| sum.terms.contains_key(part)) {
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
        let sought = |name: &Name| self.sums.sought.contains(name);
        let pivot = (sum.terms.iter()).find(|(name, by)| sought(name) && by.abs() == 1);
        let Some((name, by)) = pivot.map(|(name, by)| (*name, *by)) else {
            return sum.terms.is_empty() && sum.constant == 0;
        };
        // `by * name + rest == 0` with `by` of one: the name is `-by * rest`.
        let mut rest = sum.scaled(-by);
        rest.terms.remove(&name);
        let others = || rest.terms.iter().filter(|(name, _)| sought(name));
        let multiple = others().fold(0, |held, (_, at)| gcd(held, *at)).abs();
        let ends = self.sums.ranges.get(&name).copied();
        // A remainder is by a multiple above zero: with no other name sought there is none to be one of.
        let within = |ends: &Interval| multiple > 0 && ends.hi - ends.lo < i128::from(multiple);
        let Some(ends) = ends.filter(within) else {
            // A parameter that reads a loop of the values, and no name still sought, is a value of none.
            let turns = self.unknowns.contains(&name)
                && multiple == 0
                && rest.terms.keys().any(|read| self.sums.loops.contains(read));
            give(held, name, rest);
            return !turns;
        };
        // `name == value + multiple * x`, the name within one multiple of its least: it is the remainder of the
        // value by the multiple from that least, and `-x` the quotient.
        let others: BTreeMap<Name, i64> =
            others().map(|(name, at)| (*name, at / multiple)).collect();
        let mut value = rest.clone();
        value.terms.retain(|name, _| !others.contains_key(name));
        let Some([above, below]) = self.sums.pair(&value, multiple, ends.lo, held) else {
            return false;
        };
        give(held, name, stated(held, below));
        let (terms, constant) = (others, 0);
        self.hold(held, Affine { terms, constant }.plus(&above))
    }

    /// [`mappings`] from the access `mine[0]` on, with what the pairs taken say, each buffer with the one `bound`
    /// gives it. A way on that says what one taken before said at this access leads where that one led.
    fn search(
        &mut self,
        mine: &[Access],
        theirs: &[Access],
        bound: &Bound,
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
        let to = bound[&first.0];
        let alike = |other: &&Access| other.0 == to && other.1.len() == first.1.len();
        for other in theirs.iter().filter(alike) {
            let mut next = held.clone();
            let fits = self.agree(&mut next, &first.1, &other.1);
            if fits && self.search(rest, theirs, bound, &next, seen, found)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Each parameter's value where `held` pins it to names of the other value; `None` where one is left free.
    fn values(&self, held: &Pinned) -> Option<HashMap<Name, Expression>> {
        let sums = &self.sums;
        let value = |name: &Name| {
            let sum = held.get(name)?;
            let stands = |name: &Name| sums.stands.contains_key(name);
            let part = |name: &Name| sums.parts.values().any(|part| part == name);
            let free = |name: &Name| sums.sought.contains(name) || part(name) && !stands(name);
            let stated = sum.expression().substitute(&sums.stands);
            let turns = (stated.free_vars().iter()).any(|read| sums.loops.contains(read));
            (!turns && !sum.terms.keys().any(free)).then(|| (*name, summed(&stated, self.ctx)))
        };
        self.unknowns.iter().map(value).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A parameter over a loop of no trip has no values: it is no remainder, which is by a multiple above zero, and
    /// is what the other value's entry says, as any parameter is.
    #[test]
    fn a_parameter_of_no_value_is_no_remainder() {
        let (sought, row) = (Name::from("_d0"), Name::from("i"));
        let ctx = SimplifyCtx::empty().extend(&row, Interval::new(0, 3), None);
        let at = solved(
            &[Expression::var(&sought)],
            &[(sought, Interval::new(0, -1))],
            &[Expression::var(&row)],
            &ctx,
        );
        assert_eq!(at.map(|at| at[&sought].text()), Some("i".to_string()));
    }
}
