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

/// One access: its buffer and the entries of its index. `soft` where it is no access but the bounds of a loop or a
/// test of a select: it says what it can, and a value with no such bound or test to go with is one all the same.
struct Access {
    of: Name,
    entries: Vec<Entry>,
    soft: bool,
}

/// One entry of an index, or one bound of a loop: the sum of names it is. Where it holds a choice, the sums it is with
/// each choice at its first value and at its second, and where it holds one choice alone, the test of that choice. A
/// test of a select is an entry with a test and no sum.
#[derive(Clone)]
struct Entry {
    whole: Option<Affine>,
    sides: Option<[Affine; 2]>,
    test: Option<Test>,
}

/// A test of integers as a sum against zero: `sum < 0`, or `sum == 0` where `equal`.
#[derive(Clone)]
struct Test {
    equal: bool,
    sum: Affine,
}

/// What two tests say where they are one test: their sums are equal, or, of two orders, each is the other turned
/// round (`s < 0` is not `-s - 1 < 0`), which swaps the values chosen; of two equalities, each may be the other
/// negated. Each as a sum that is zero, with whether the values are swapped.
fn one_test(mine: &Option<Test>, theirs: &Option<Test>) -> Vec<(bool, Affine)> {
    match (mine, theirs) {
        (Some(mine), Some(theirs)) if mine.equal == theirs.equal => {
            let same = mine.sum.plus(&theirs.sum.scaled(-1));
            let mut turned = mine.sum.plus(&theirs.sum);
            turned.constant += i64::from(!mine.equal);
            vec![(false, same), (!mine.equal, turned)]
        }
        _ => Vec::new(),
    }
}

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
    // A loop that states its range is as long as the range says, and the ranges are compared.
    let ranged = |a: &Ranged, b: &Ranged| a.2.is_some() && b.2.is_some();
    if own.len() != other.len()
        || (own.iter().zip(&other)).any(|(a, b)| a.1 != b.1 && !ranged(a, b))
    {
        return Ok(false);
    }
    let spelled: HashMap<Name, Name> = other.iter().zip(&own).map(|(b, a)| (b.0, a.0)).collect();
    let theirs = theirs.map_each(&mut |stmt| Statement::rename(stmt, &spelled));
    let (bounds, tests) = (
        [loops(mine), loops(&theirs)],
        [tests_of(mine), tests_of(&theirs)],
    );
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
    let (tested, looped) = (Name::new("_test"), |at: usize| {
        Name::new(&format!("_loop{at}"))
    });
    bound.insert(tested, tested);
    bound.extend((0..own.len()).map(|at| (looped(at), looped(at))));
    let mut solving = Solving {
        unknowns: unknowns.iter().map(|held| held.0).collect(),
        sums: Sums {
            loops: own.iter().map(|held| held.0).collect(),
            sought: unknowns.iter().map(|held| held.0).collect(),
            ranges: (ctx.ranges.clone().into_iter())
                .chain(unknowns.iter().copied())
                .collect(),
            ..Sums::default()
        },
        ctx,
        bound: &bound,
    };
    let mut held = Pinned::new();
    // The names a test may read: the parameters, the coordinates of the other value and the loops of the two.
    let coordinate = |name: &Name| {
        solving.sums.sought.contains(name)
            || solving.sums.loops.contains(name)
            || ctx.ranges.contains_key(name)
    };
    let index_test = |test: &Expression| {
        test.operation().is_some_and(|(op, _)| op.is_comparison())
            && test.free_vars().iter().all(|name| coordinate(name))
    };
    let tests = tests.map(|held| -> Vec<Expression> {
        held.into_iter().filter(|test| index_test(test)).collect()
    });
    let mut accesses = |side: usize, touches: &[Touch]| -> Vec<Access> {
        let sums = &mut solving.sums;
        let mut out: Vec<Access> = Vec::new();
        for touch in touches {
            let entries = touch.index.iter();
            out.push(Access {
                of: touch.of,
                entries: entries.map(|entry| sums.entry(entry, &mut held)).collect(),
                soft: false,
            });
        }
        // The bounds of each loop both values give a range, and each test of a select over coordinates alone.
        for (at, ((_, _, mine), (_, _, theirs))) in bounds[0].iter().zip(&bounds[1]).enumerate() {
            let own = [mine, theirs][side];
            if let (Some((start, end)), true) = (own, mine.is_some() && theirs.is_some()) {
                out.push(Access {
                    of: looped(at),
                    entries: vec![sums.entry(start, &mut held), sums.entry(end, &mut held)],
                    soft: true,
                });
            }
        }
        for test in &tests[side] {
            if let Some((test, _)) = sums.test(test, &mut held) {
                out.push(Access {
                    of: tested,
                    entries: vec![Entry {
                        whole: None,
                        sides: None,
                        test: Some(test),
                    }],
                    soft: true,
                });
            }
        }
        out
    };
    let (mine, theirs) = (accesses(0, &mine), accesses(1, &theirs));
    solving.search(&mine, &theirs, &held, &mut HashSet::new(), &mut |at| {
        found(at, &bound)
    })
}

/// A loop: its name, its extent, and the range it states.
type Ranged = (Name, Dim, Option<(Expression, Expression)>);

/// The loops of `body` in order, each with its extent and the range it states.
fn loops(body: &Body) -> Vec<Ranged> {
    let stmts = body.iter_stmts().into_iter();
    let loops = stmts.filter_map(|stmt| match &*stmt {
        Statement::Loop(l) => Some((l.axis.name, l.axis.extent.clone(), l.range.clone())),
        _ => None,
    });
    loops.collect()
}

/// The tests of the selects of `body`, in order.
fn tests_of(body: &Body) -> Vec<Expression> {
    let mut out = Vec::new();
    for stmt in body.iter_stmts() {
        if let Statement::Select(select) = &*stmt {
            out.extend(select.branches.iter().map(|branch| branch.select.clone()));
        }
    }
    out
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
    /// among its terms is the name of a part that is no sum, or with `side` its value on that side.
    fn sum(&mut self, expression: &Expression, side: Option<usize>, held: &mut Pinned) -> Affine {
        let form = affine_terms(expression, ExprClass::Index);
        let mut sum = Affine {
            terms: BTreeMap::new(),
            constant: form.offset as i64,
        };
        for (by, part) in &form.terms {
            let term = match (side, part.choice(), part.as_var(), divided(part)) {
                (Some(side), Some((_, values)), ..) => self.sum(values[side], None, held),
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

    /// `expression` as a sum of names ([`Sums::sum`]). Where a term of it is a choice, also the sums it is with each
    /// choice at its first value and with each at its second, and where it holds one choice alone, the test of that
    /// one, the value it chooses where the test holds first.
    fn entry(&mut self, expression: &Expression, held: &mut Pinned) -> Entry {
        let terms = affine_terms(expression, ExprClass::Index).terms;
        let tests: Vec<&Expression> = (terms.iter())
            .filter_map(|(_, part)| part.choice().map(|(test, _)| test))
            .collect();
        let whole = Some(self.sum(expression, None, held));
        if tests.is_empty() {
            let (sides, test) = (None, None);
            return Entry { whole, sides, test };
        }
        let mut sides = [0, 1].map(|side| self.sum(expression, Some(side), held));
        let test = match tests[..] {
            [test] => self.test(test, held),
            _ => None,
        };
        if test.as_ref().is_some_and(|(_, swapped)| *swapped) {
            sides.swap(0, 1);
        }
        Entry {
            whole,
            sides: Some(sides),
            test: test.map(|(test, _)| test),
        }
    }

    /// The comparison `test` of two integers as a sum against zero ([`Test`]), and whether it is that test denied
    /// (`a != b` is `a - b == 0` denied); `None` where it is no such comparison.
    fn test(&mut self, test: &Expression, held: &mut Pinned) -> Option<(Test, bool)> {
        use Operation::{Equal, Greater, GreaterEqual, Less, LessEqual, NotEqual};
        let (op, left, right) = test.as_binary()?;
        if !op.is_comparison()
            || [left, right]
                .iter()
                .any(|side| ExprClass::Index.check(side).is_err())
        {
            return None;
        }
        let (left, right) = (self.sum(left, None, held), self.sum(right, None, held));
        let (mut sum, less, equal) = match op {
            Less => (left.plus(&right.scaled(-1)), 0, false),
            LessEqual => (left.plus(&right.scaled(-1)), 1, false),
            Greater => (right.plus(&left.scaled(-1)), 0, false),
            GreaterEqual => (right.plus(&left.scaled(-1)), 1, false),
            Equal | NotEqual => (left.plus(&right.scaled(-1)), 0, true),
            _ => return None,
        };
        sum.constant -= less;
        Some((Test { equal, sum }, op == NotEqual))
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
                if rest.terms.keys().any(|name| self.sought.contains(name)) {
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

/// What a mapping is sought over: the parameters, the entries of the two values' indices as sums of names, and the
/// buffers of the second each of the first's goes with.
struct Solving<'a> {
    unknowns: Vec<Name>,
    sums: Sums,
    ctx: &'a SimplifyCtx,
    bound: &'a Bound,
}

impl Solving<'_> {
    /// `held` with `sum == 0` too: a name sought that it holds at a coefficient of one is that sum of the other names.
    /// Where the other names sought go by a multiple the name's ends are less than apart, the name and they are the
    /// remainder and the quotient of the rest by that multiple, the remainder from the name's least. `false` where
    /// it contradicts what is held, or holds the names sought at larger coefficients only. A part that is no sum is a
    /// name of the other value where it reads no name sought; a sum that reads one that does says nothing.
    fn hold(&mut self, held: &mut Pinned, sum: Affine) -> bool {
        let mut sum = stated(held, sum);
        // A part that is no sum is a value of the other where it reads none of the names sought, and a name sought may
        // be a sum that holds it; one that reads a name sought says nothing.
        let mut parts = (self.sums.parts.values()).filter(|part| sum.terms.contains_key(part));
        let reads_part = parts.clone().next().is_some();
        if parts.any(|part| !self.sums.stands.contains_key(part)) {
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
            return reads_part || (sum.terms.is_empty() && sum.constant == 0);
        };
        // `by * name + rest == 0` with `by` of one: the name is `-by * rest`.
        let mut rest = sum.scaled(-by);
        rest.terms.remove(&name);
        let others = || rest.terms.iter().filter(|(name, _)| sought(name));
        let multiple = others().fold(0, |held, (_, at)| gcd(held, *at)).abs();
        let ends = self.sums.ranges.get(&name).copied();
        // A remainder is by a multiple above zero: a name of no value (a loop of no trip) is within none.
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
        let to = self.bound[&first.of];
        let alike = |other: &&Access| other.of == to && other.entries.len() == first.entries.len();
        for other in theirs.iter().filter(alike) {
            // What the entries say together, each way they may be read ([`Solving::ways`]).
            let mut ways = vec![held.clone()];
            for (mine, theirs) in first.entries.iter().zip(&other.entries) {
                let mut next = Vec::new();
                for held in &ways {
                    for way in self.ways(held, mine, theirs) {
                        if !next.contains(&way) {
                            next.push(way);
                        }
                    }
                }
                ways = next;
            }
            for next in ways {
                if self.search(rest, theirs, &next, seen, found)? {
                    return Ok(true);
                }
            }
        }
        // A bound or a test with none to go with says nothing.
        Ok(first.soft && self.search(rest, theirs, held, seen, found)?)
    }

    /// `held` with what the entries `mine` and `theirs` say where they are one, each way they may be read. Two plain
    /// entries are equal. Two entries that hold a choice say what their values say, each of the one against the same
    /// of the other, where that contradicts nothing held; first with their tests one test too ([`one_test`]), then
    /// without. Two tests are one test or say nothing.
    fn ways(&mut self, held: &Pinned, mine: &Entry, theirs: &Entry) -> Vec<Pinned> {
        let mut out = Vec::new();
        let tests = one_test(&mine.test, &theirs.test);
        match (&mine.whole, &theirs.whole) {
            (Some(mine_whole), Some(theirs_whole)) => {
                let (Some(mine_sides), Some(theirs_sides)) = (&mine.sides, &theirs.sides) else {
                    let mut next = held.clone();
                    if self.hold(&mut next, mine_whole.plus(&theirs_whole.scaled(-1))) {
                        out.push(next);
                    }
                    return out;
                };
                let values = |solving: &mut Self, mut next: Pinned, swapped: bool| {
                    for side in 0..2 {
                        let other = &theirs_sides[if swapped { 1 - side } else { side }];
                        let mut with = next.clone();
                        if solving.hold(&mut with, mine_sides[side].plus(&other.scaled(-1))) {
                            next = with;
                        }
                    }
                    next
                };
                for (swapped, zero) in tests {
                    let mut next = held.clone();
                    if self.hold(&mut next, zero) {
                        out.push(values(self, next, swapped));
                    }
                }
                out.push(values(self, held.clone(), false));
            }
            (None, None) => {
                for (_, zero) in tests {
                    let mut next = held.clone();
                    if self.hold(&mut next, zero) {
                        out.push(next);
                    }
                }
                out.push(held.clone());
            }
            _ => {}
        }
        out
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
