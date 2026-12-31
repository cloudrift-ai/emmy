//! Whether a test of whole numbers holds everywhere, nowhere, or at some points and not at others.
//!
//! A test is comparisons joined by `&&` and `||`. A side of a comparison is a sum of whole multiples of coordinates,
//! of quotients and remainders by a number, of leasts, greatests and choices of such sums. That is Presburger
//! arithmetic with no quantifier, and it is decidable: the test is read as constraints, each a sum that is nought or
//! at least nought, and the Omega test (Pugh, 1991) says whether whole numbers satisfy them. A quotient is a number
//! of its own held between two bounds, and a least, a greatest or a choice is one held to a side by a case.
//!
//! So the answer is exact: a test the ranges do not decide one comparison at a time (`1 == c % 2 || 1 != c`, which
//! holds at every `c`) is decided all the same, at a cost the ranges of the coordinates do not grow. It answers
//! nothing of what is no such test: a name with no range, which may be a float, a product of two coordinates, a
//! quotient by a coordinate.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use super::{Affine, Expr, Expression, LitType, SimplifyCtx};
use crate::Name;
use crate::elementwise::Operation;
use crate::memo::Memo;

/// How many steps one question may take: a step is one call of the Omega test or one constraint taken up by the
/// search of the cases. Past it nothing is told of the test, as where a number outgrows the arithmetic, and never
/// that it fails.
///
/// The number is a hundred times the most a question took in a run of the whole suite, among the tests that ended:
/// 1,021 steps. The questions of the tests that did not end took over two million each, on the indices of a traced
/// loop of steps written out step in step. The budget follows how a test is written, not what it computes: two
/// spellings of one test may be told and not told.
const BUDGET: u64 = 102_100;

thread_local! {
    /// The steps the question in hand has taken.
    static STEPS: Cell<u64> = const { Cell::new(0) };
}

/// One more step of the question in hand, or nothing where it is past its budget.
fn step() -> Option<()> {
    STEPS.with(|steps| {
        steps.set(steps.get() + 1);
        (steps.get() <= BUDGET).then_some(())
    })
}

/// A sum of whole multiples of numbered unknowns, and a number.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
struct Sum {
    by: BTreeMap<usize, i128>,
    add: i128,
}

impl Sum {
    fn number(add: i128) -> Sum {
        Sum {
            by: BTreeMap::new(),
            add,
        }
    }

    fn unknown(at: usize) -> Sum {
        Sum {
            by: BTreeMap::from([(at, 1)]),
            add: 0,
        }
    }

    /// This sum and `times` the `other`; `None` where a number outgrows the arithmetic.
    fn plus(&self, other: &Sum, times: i128) -> Option<Sum> {
        let mut out = self.clone();
        out.add = out.add.checked_add(other.add.checked_mul(times)?)?;
        for (at, by) in &other.by {
            let held = out.by.entry(*at).or_insert(0);
            *held = held.checked_add(by.checked_mul(times)?)?;
            if *held == 0 {
                out.by.remove(at);
            }
        }
        Some(out)
    }

    fn less(&self, other: &Sum) -> Option<Sum> {
        self.plus(other, -1)
    }

    /// This sum with the unknown `at` what `held` is.
    fn with(&self, at: usize, held: &Sum) -> Option<Sum> {
        let mut out = self.clone();
        match out.by.remove(&at) {
            Some(by) => out.plus(held, by),
            None => Some(out),
        }
    }

    /// The greatest number that divides every multiple, nought where there is none.
    fn divisor(&self) -> i128 {
        self.by.values().fold(0, |held, by| gcd(held, *by))
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    match b {
        0 => a.abs(),
        _ => gcd(b, a % b),
    }
}

/// A test read as constraints.
#[derive(Clone, Debug)]
enum Formula {
    Holds(bool),
    /// The sum is at least nought.
    AtLeast(Sum),
    /// The sum is nought.
    Nought(Sum),
    All(Vec<Formula>),
    Any(Vec<Formula>),
}

impl Formula {
    /// Where this fails.
    fn not(&self) -> Option<Formula> {
        let past = |sum: &Sum, times: i128| Sum::number(-1).plus(sum, times).map(Formula::AtLeast);
        Some(match self {
            Formula::Holds(held) => Formula::Holds(!held),
            Formula::AtLeast(sum) => past(sum, -1)?,
            Formula::Nought(sum) => Formula::Any(vec![past(sum, 1)?, past(sum, -1)?]),
            Formula::All(held) => {
                Formula::Any(held.iter().map(Formula::not).collect::<Option<_>>()?)
            }
            Formula::Any(held) => {
                Formula::All(held.iter().map(Formula::not).collect::<Option<_>>()?)
            }
        })
    }
}

/// A test being read: the coordinates it has met, each an unknown, and what holds of every unknown: the range and
/// the bound of a coordinate, and what a quotient, a least, a greatest or a choice is held to.
struct Read<'a> {
    ctx: &'a SimplifyCtx,
    met: HashMap<Name, usize>,
    /// The quotients met, each sum by each number one unknown however often the test writes it.
    quotients: HashMap<(Sum, i128), usize>,
    /// The choices, the leasts and the greatests met, each one unknown however often the test writes it.
    choices: HashMap<(Expression, bool), Sum>,
    unknowns: usize,
    held: Vec<Formula>,
}

impl Read<'_> {
    fn fresh(&mut self) -> usize {
        self.unknowns += 1;
        self.unknowns - 1
    }

    /// The coordinate `name` as an unknown, inside its range and under its bound. A size that only bounds a
    /// coordinate has no range and is any whole number. `None` where the bound is no such sum.
    fn coordinate(&mut self, name: Name) -> Option<Sum> {
        if let Some(at) = self.met.get(&name) {
            return Some(Sum::unknown(*at));
        }
        let at = self.fresh();
        self.met.insert(name, at);
        let own = Sum::unknown(at);
        if let Some(range) = self.ctx.ranges.get(&name).copied() {
            let low = own.less(&Sum::number(range.lo))?;
            let high = Sum::number(range.hi).less(&own)?;
            self.held
                .extend([Formula::AtLeast(low), Formula::AtLeast(high)]);
        }
        if let Some(bound) = self.ctx.bounds.get(&name).cloned() {
            let below = self.sum(&bound, true)?.less(&own)?.less(&Sum::number(1))?;
            self.held.push(Formula::AtLeast(below));
        }
        Some(own)
    }

    /// `e` as a sum. A name with no range is a number only where it is a `size`, read in a bound. A choice, a least
    /// or a greatest is one unknown however often the test writes it, so its cases are tried once.
    fn sum(&mut self, e: &Expression, size: bool) -> Option<Sum> {
        let chosen = matches!(&**e, Expr::Ternary(..))
            || matches!(
                e.operation(),
                Some((Operation::Minimum | Operation::Maximum, _))
            );
        if !chosen {
            return self.read(e, size);
        }
        if let Some(known) = self.choices.get(&(e.clone(), size)) {
            return Some(known.clone());
        }
        let own = self.read(e, size)?;
        self.choices.insert((e.clone(), size), own.clone());
        Some(own)
    }

    /// [`Read::sum`] of `e` as it is written, whatever was met before.
    fn read(&mut self, e: &Expression, size: bool) -> Option<Sum> {
        match &**e {
            Expr::Literal(lit) if lit.dtype == LitType::Int => {
                Some(Sum::number(lit.value.int()?.into()))
            }
            Expr::Var(name) if size || self.ctx.ranges.contains_key(name) => self.coordinate(*name),
            Expr::Ternary(test, one, other) => {
                let mut whole = true;
                let test = self.test(test, true, &mut whole)?;
                if !whole {
                    return None;
                }
                let (one, other) = (self.sum(one, size)?, self.sum(other, size)?);
                let own = Sum::unknown(self.fresh());
                let (holds, fails) = (
                    Formula::Nought(own.less(&one)?),
                    Formula::Nought(own.less(&other)?),
                );
                let cases = vec![
                    Formula::All(vec![test.not()?, fails]),
                    Formula::All(vec![test, holds]),
                ];
                self.held.push(Formula::Any(cases));
                Some(own)
            }
            _ => {
                let (op, operands) = e.operation()?;
                let read: Option<Vec<Sum>> =
                    operands.iter().map(|side| self.sum(side, size)).collect();
                self.operation(op, &read?)
            }
        }
    }

    /// `op` of sums as a sum; `None` where it is none: a product or a quotient of two that read coordinates.
    fn operation(&mut self, op: Operation, operands: &[Sum]) -> Option<Sum> {
        let number = |sum: &Sum| sum.by.is_empty().then_some(sum.add);
        match (op, operands) {
            (Operation::Negative, [one]) => Sum::default().less(one),
            (Operation::Add, [one, other]) => one.plus(other, 1),
            (Operation::Subtract, [one, other]) => one.less(other),
            (Operation::Multiply, [one, other]) => match (number(one), number(other)) {
                (Some(times), _) => Sum::default().plus(other, times),
                (_, Some(times)) => Sum::default().plus(one, times),
                _ => None,
            },
            // A quotient by a number floors: the number of whole times. A quotient of a quotient is the quotient by
            // the product, so the quotients of one sum are of that sum, however the test nests them.
            (Operation::Divide | Operation::FloorDivide | Operation::Remainder, [one, other]) => {
                let by = number(other).filter(|by| *by > 0)?;
                let inner = (self.quotients.iter())
                    .find(|(_, at)| Sum::unknown(**at) == *one)
                    .map(|((of, inner), _)| (of.clone(), *inner));
                let (of, whole) = match inner {
                    Some((of, inner)) => (of, inner.checked_mul(by)?),
                    None => (one.clone(), by),
                };
                let known = self.quotients.get(&(of.clone(), whole)).copied();
                let times = Sum::unknown(known.unwrap_or_else(|| self.fresh()));
                if known.is_none() {
                    self.quotients.insert((of, whole), self.unknowns - 1);
                }
                Some(if op == Operation::Remainder {
                    one.plus(&times, -by)?
                } else {
                    times
                })
            }
            (Operation::Minimum | Operation::Maximum, [one, other]) => {
                let own = Sum::unknown(self.fresh());
                let (low, high) = match op {
                    Operation::Minimum => (one, other),
                    _ => (other, one),
                };
                let first = Formula::All(vec![
                    Formula::Nought(own.less(one)?),
                    Formula::AtLeast(high.less(low)?),
                ]);
                let second = Formula::All(vec![
                    Formula::Nought(own.less(other)?),
                    Formula::AtLeast(low.less(high)?.less(&Sum::number(1))?),
                ]);
                self.held.push(Formula::Any(vec![first, second]));
                Some(own)
            }
            _ => None,
        }
    }

    /// What every quotient met is held to: what is left of its sum is below the divisor. A quotient by a number that
    /// a smaller divisor of the same sum divides is held to the quotient by the greatest such, as the quotient of
    /// that quotient, so that each is held to the next and not each to the sum.
    fn quotients_held(&self) -> Option<Vec<Formula>> {
        let mut met: Vec<(&(Sum, i128), usize)> =
            self.quotients.iter().map(|(of, at)| (of, *at)).collect();
        met.sort_by_key(|(_, at)| *at);
        let mut held = Vec::new();
        for ((sum, by), at) in &met {
            let through = (met.iter())
                .filter(|((other, less), _)| other == sum && less < by && by % less == 0)
                .max_by_key(|((_, less), _)| *less);
            let (of, by) = match through {
                Some(((_, less), through)) => (Sum::unknown(*through), by / less),
                None => (sum.clone(), *by),
            };
            let left = of.plus(&Sum::unknown(*at), -by)?;
            let below = Sum::number(by - 1).less(&left)?;
            held.extend([Formula::AtLeast(left), Formula::AtLeast(below)]);
        }
        Some(held)
    }

    /// The test `e` as constraints. A part of it that is no test of sums, a comparison of loaded values, may hold or
    /// fail anywhere: it is read as holding where `over`, so that what is read holds wherever the test does, and as
    /// failing otherwise, so that the test holds wherever what is read does. `whole` is cleared where there is such
    /// a part. `None` where a number outgrows the arithmetic.
    fn test(&mut self, e: &Expression, over: bool, whole: &mut bool) -> Option<Formula> {
        if let Expr::Literal(_) = &**e {
            return Some(Formula::Holds(e.is_truthy()));
        }
        if let Expr::Ternary(test, one, other) = &**e {
            let mut told = true;
            let holds = self.test(test, true, &mut told)?;
            let (one, other) = (self.test(one, over, whole)?, self.test(other, over, whole)?);
            // Where the test of a choice does not tell, either side may be the one taken.
            if !told {
                *whole = false;
                return Some(match over {
                    true => Formula::Any(vec![one, other]),
                    false => Formula::All(vec![one, other]),
                });
            }
            let fails = holds.not()?;
            return Some(Formula::Any(vec![
                Formula::All(vec![holds, one]),
                Formula::All(vec![fails, other]),
            ]));
        }
        let mut unread = || {
            *whole = false;
            Some(Formula::Holds(over))
        };
        let Some((op, [left, right])) = e.operation() else {
            return unread();
        };
        if matches!(op, Operation::LogicalAnd | Operation::LogicalOr) {
            let sides = vec![
                self.test(left, over, whole)?,
                self.test(right, over, whole)?,
            ];
            return Some(match op {
                Operation::LogicalAnd => Formula::All(sides),
                _ => Formula::Any(sides),
            });
        }
        if !op.is_comparison() {
            return unread();
        }
        let (Some(left), Some(right)) = (self.sum(left, false), self.sum(right, false)) else {
            return unread();
        };
        let one = Sum::number(1);
        Some(match op {
            Operation::Less => Formula::AtLeast(right.less(&left)?.less(&one)?),
            Operation::LessEqual => Formula::AtLeast(right.less(&left)?),
            Operation::Greater => Formula::AtLeast(left.less(&right)?.less(&one)?),
            Operation::GreaterEqual => Formula::AtLeast(left.less(&right)?),
            Operation::Equal => Formula::Nought(left.less(&right)?),
            Operation::NotEqual => Formula::Nought(left.less(&right)?).not()?,
            _ => return unread(),
        })
    }
}

/// Whether whole numbers make `nought` each nought and `least` each at least nought: the Omega test. `fresh` is the
/// next unknown to name. `None` where a number outgrows the arithmetic.
fn feasible(mut nought: Vec<Sum>, mut least: Vec<Sum>, fresh: &mut usize) -> Option<bool> {
    step()?;
    // A sum that is nought says what one of its unknowns is, which then stands for it everywhere. Where no unknown
    // is taken once, a new one stands for the sum less its remainders, and the multiples grow smaller.
    while let Some(sum) = nought.pop() {
        let divisor = sum.divisor();
        if divisor == 0 || sum.add % divisor != 0 {
            match divisor == 0 && sum.add == 0 {
                true => continue,
                false => return Some(false),
            }
        }
        let (at, by) = sum
            .by
            .iter()
            .min_by_key(|(_, by)| by.abs())
            .map(|(at, by)| (*at, by / divisor))?;
        let mut rest = Sum::number(sum.add / divisor);
        for (other, times) in sum.by.iter().filter(|(other, _)| **other != at) {
            rest.by.insert(*other, times / divisor);
        }
        let held = match by.abs() {
            1 => Sum::default().plus(&rest, -by)?,
            _ => {
                let over = by.abs() + 1;
                let near = |times: i128| times - over * (2 * times + over).div_euclid(2 * over);
                let mut held = Sum::number(near(rest.add) * by.signum());
                for (other, times) in &rest.by {
                    held.by.insert(*other, near(*times) * by.signum());
                }
                held.by.retain(|_, times| *times != 0);
                *fresh += 1;
                held.by.insert(*fresh - 1, -by.signum() * over);
                let mut whole = rest.clone();
                whole.by.insert(at, by);
                nought.push(whole.with(at, &held)?);
                held
            }
        };
        nought = nought
            .iter()
            .map(|sum| sum.with(at, &held))
            .collect::<Option<_>>()?;
        least = least
            .iter()
            .map(|sum| sum.with(at, &held))
            .collect::<Option<_>>()?;
    }
    loop {
        // Each bound in its lowest terms, and of the bounds on one sum the tightest.
        let mut tight: BTreeMap<BTreeMap<usize, i128>, i128> = BTreeMap::new();
        for sum in least.drain(..) {
            let divisor = sum.divisor();
            if divisor == 0 {
                match sum.add < 0 {
                    true => return Some(false),
                    false => continue,
                }
            }
            let by = sum.by.iter().map(|(at, by)| (*at, by / divisor)).collect();
            let add = sum.add.div_euclid(divisor);
            let held = tight.entry(by).or_insert(add);
            *held = (*held).min(add);
        }
        // A sum bounded from both sides with no room between them is nowhere, and with no room to move is a number.
        let mut pinned = Vec::new();
        for (by, add) in &tight {
            let back: BTreeMap<usize, i128> = by.iter().map(|(at, by)| (*at, -by)).collect();
            if let Some(other) = tight.get(&back) {
                match add.checked_add(*other)? {
                    room if room < 0 => return Some(false),
                    0 if *by < back => pinned.push(by.clone()),
                    _ => {}
                }
            }
        }
        let sum = |(by, add): (&BTreeMap<usize, i128>, &i128)| Sum {
            by: by.clone(),
            add: *add,
        };
        if !pinned.is_empty() {
            let equal = pinned.iter().map(|by| sum((by, &tight[by]))).collect();
            return feasible(equal, tight.iter().map(sum).collect(), fresh);
        }
        // An unknown bounded from one side only takes a value past every bound, and its bounds say nothing.
        let sides = |at: usize| {
            let signs = tight
                .keys()
                .filter_map(move |by| by.get(&at).map(|by| by.signum()));
            signs.fold((0usize, 0usize), |(low, high), sign| match sign {
                1 => (low + 1, high),
                _ => (low, high + 1),
            })
        };
        let unknowns: Vec<usize> = (tight.keys().flat_map(|by| by.keys().copied())).collect();
        let Some(first) = unknowns.first() else {
            return Some(true);
        };
        if let Some(free) = unknowns
            .iter()
            .find(|at| matches!(sides(**at), (0, _) | (_, 0)))
        {
            least = (tight
                .iter()
                .filter(|(by, _)| !by.contains_key(free))
                .map(sum))
            .collect();
            continue;
        }
        // The unknown to leave out: one every bound from below, or every bound from above, takes once, so that what
        // is left is exact; then the one with the fewest pairs of bounds.
        let once = |at: usize| {
            let taken = |sign: i128| {
                let bounds = tight.keys().filter_map(move |by| by.get(&at).copied());
                bounds
                    .filter(move |by| by.signum() == sign)
                    .all(|by| by.abs() == 1)
            };
            taken(1) || taken(-1)
        };
        let pairs = |at: &usize| {
            let (low, high) = sides(*at);
            (!once(*at), low * high)
        };
        let out = unknowns.iter().copied().min_by_key(pairs).unwrap_or(*first);
        let exact = once(out);
        let (around, rest): (Vec<Sum>, Vec<Sum>) = tight
            .iter()
            .map(sum)
            .partition(|sum| sum.by.contains_key(&out));
        let (lows, highs): (Vec<&Sum>, Vec<&Sum>) = around.iter().partition(|sum| sum.by[&out] > 0);
        let (mut real, mut dark) = (rest.clone(), rest);
        for low in &lows {
            for high in &highs {
                let (from, to) = (low.by[&out], -high.by[&out]);
                let mut pair = Sum::default().plus(low, to)?.plus(high, from)?;
                pair.by.remove(&out);
                dark.push(pair.less(&Sum::number((from - 1) * (to - 1)))?);
                real.push(pair);
            }
        }
        if exact {
            least = real;
            continue;
        }
        // Between the two shadows: a number where the dark one has one, none where the real one has none, and
        // otherwise only close above a bound from below.
        if feasible(Vec::new(), dark, fresh)? {
            return Some(true);
        }
        if !feasible(Vec::new(), real, fresh)? {
            return Some(false);
        }
        let most = highs.iter().map(|high| -high.by[&out]).max()?;
        for low in &lows {
            let from = low.by[&out];
            for past in 0..=(most * from - most - from) / most {
                let at = low.less(&Sum::number(past))?;
                if feasible(vec![at], tight.iter().map(sum).collect(), fresh)? {
                    return Some(true);
                }
            }
        }
        return Some(false);
    }
}

/// Whether whole numbers make `formula` hold, `fresh` the next unknown to name.
fn satisfiable(formula: Formula, fresh: &mut usize) -> Option<bool> {
    fn search(
        mut pending: Vec<Formula>,
        mut nought: Vec<Sum>,
        mut least: Vec<Sum>,
        fresh: &mut usize,
    ) -> Option<bool> {
        while let Some(formula) = pending.pop() {
            step()?;
            match formula {
                Formula::Holds(true) => {}
                Formula::Holds(false) => return Some(false),
                Formula::AtLeast(sum) => least.push(sum),
                Formula::Nought(sum) => nought.push(sum),
                Formula::All(held) => pending.extend(held),
                Formula::Any(cases) => {
                    // No case is tried where what is held so far is nowhere already.
                    if !feasible(nought.clone(), least.clone(), fresh)? {
                        return Some(false);
                    }
                    for case in cases {
                        let mut pending = pending.clone();
                        pending.push(case);
                        if search(pending, nought.clone(), least.clone(), fresh)? {
                            return Some(true);
                        }
                    }
                    return Some(false);
                }
            }
        }
        feasible(nought, least, fresh)
    }
    search(vec![formula], Vec::new(), Vec::new(), fresh)
}

type Asked = (
    Vec<Expression>,
    Vec<(Name, Option<super::Interval>, Option<Expression>)>,
);

/// What is told of a test: whether it holds at some point, where that is known, and whether it holds at every one.
#[derive(Clone, Copy, Default)]
pub(crate) struct Told {
    somewhere: Option<bool>,
    everywhere: bool,
}

/// The tests decided in this process, each with the tests that fail beside it and what the ranges say of the names
/// they read.
pub(crate) fn decisions() -> &'static Memo<Asked, Told> {
    static DECISIONS: OnceLock<Memo<Asked, Told>> = OnceLock::new();
    DECISIONS.get_or_init(|| Memo::weighted(1024, 2_000_000, |key, _| 1 + key.1.len() as u64))
}

/// Whether every comparison of `test` reads names and none of them has a range: none is a test of sums
/// ([`Read::test`]), so nothing is told, and a long chain of them is not read as constraints at each of its links.
fn unread(test: &Expression, ctx: &SimplifyCtx) -> bool {
    match test.operation() {
        Some((Operation::LogicalAnd | Operation::LogicalOr, [one, other])) => {
            unread(one, ctx) && unread(other, ctx)
        }
        Some((op, _)) if op.is_comparison() => {
            let names = test.free_vars();
            !names.is_empty() && !names.iter().any(|name| ctx.ranges.contains_key(name))
        }
        _ => false,
    }
}

/// What is told of `test` at the points `ctx` allows where every test of `failed` fails. Nothing where a number
/// outgrows the arithmetic.
fn told(test: &Expression, failed: &[Expression], ctx: &SimplifyCtx) -> Told {
    if std::iter::once(test)
        .chain(failed)
        .all(|test| unread(test, ctx))
    {
        return Told::default();
    }
    let tests: Vec<Expression> = std::iter::once(test).chain(failed).cloned().collect();
    let names: Vec<Name> = tests.iter().flat_map(Expression::free_vars).collect();
    let key = (tests, ctx.of(&names));
    let found = decisions().get_or_try_insert(&key, || {
        let mut read = Read {
            ctx,
            met: HashMap::new(),
            quotients: HashMap::new(),
            choices: HashMap::new(),
            unknowns: 0,
            held: Vec::new(),
        };
        STEPS.set(0);
        let told = (|| {
            let mut whole = true;
            let mut given = Vec::new();
            for ahead in failed {
                given.push(read.test(ahead, false, &mut whole)?.not()?);
            }
            let over = read.test(test, true, &mut whole)?;
            let under = match whole {
                true => over.clone(),
                false => read.test(test, false, &mut whole)?,
            };
            given.extend(read.held.iter().cloned());
            given.extend(read.quotients_held()?);
            let (held, mut fresh) = (Formula::All(given), read.unknowns);
            let mut any =
                |test: Formula| satisfiable(Formula::All(vec![held.clone(), test]), &mut fresh);
            if !any(over)? {
                return Some(Told {
                    somewhere: Some(false),
                    everywhere: false,
                });
            }
            // What is read holds wherever the test does: a point of it is a point of the test only where all of the
            // test was read, or what was left out is read as failing.
            let somewhere = (whole || any(under.clone())?).then_some(true);
            let everywhere = !any(under.not()?)?;
            Some(Told {
                somewhere,
                everywhere,
            })
        })();
        Ok::<_, std::convert::Infallible>(told.unwrap_or_default())
    });
    found.unwrap_or_else(|never| match never {})
}

/// Whether `test` holds at every point `ctx` allows (`Some(true)`) or at none (`Some(false)`). `None` where it holds
/// at some and fails at others, and where what it reads of whole-number sums does not tell.
pub fn decided(test: &Expression, ctx: &SimplifyCtx) -> Option<bool> {
    decided_where(test, &[], ctx)
}

/// [`decided`] at the points where every test of `failed` fails: a branch of a choice is read where the tests
/// ahead of it failed. `Some(false)` where there is no such point.
pub fn decided_where(test: &Expression, failed: &[Expression], ctx: &SimplifyCtx) -> Option<bool> {
    match told(test, failed, ctx) {
        Told {
            somewhere: Some(false),
            ..
        } => Some(false),
        Told {
            everywhere: true, ..
        } => Some(true),
        _ => None,
    }
}

/// Whether `test` holds at some point `ctx` allows where every test of `failed` fails: `Some(false)` where it holds at
/// none, `Some(true)` where a point is known, and `None` where what it reads of whole-number sums does not tell.
pub fn somewhere(test: &Expression, failed: &[Expression], ctx: &SimplifyCtx) -> Option<bool> {
    told(test, failed, ctx).somewhere
}

/// Whether no whole numbers make every sum of `nought` nought and every sum of `least` at least nought: the points
/// of an integer polyhedron. `false` also where a number outgrows the arithmetic.
pub fn nowhere(nought: &[&Affine], least: &[&Affine]) -> bool {
    let mut met: HashMap<Name, usize> = HashMap::new();
    let mut sum = |given: &&Affine| Sum {
        by: (given.terms.iter())
            .map(|(name, by)| {
                let next = met.len();
                (*met.entry(*name).or_insert(next), i128::from(*by))
            })
            .collect(),
        add: given.constant.into(),
    };
    let (nought, least) = (
        nought.iter().map(&mut sum).collect(),
        least.iter().map(&mut sum).collect(),
    );
    let mut fresh = met.len();
    STEPS.set(0);
    feasible(nought, least, &mut fresh) == Some(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{Interval, parse};

    /// Each test with what is decided of it, under `c` in 0..4, `i` and `j` in 0..65536, `k` in 0..3 and `t` up to
    /// `i`.
    #[test]
    fn a_test_of_whole_numbers_is_decided() {
        let ctx = SimplifyCtx::empty()
            .extend("c", Interval::new(0, 3), None)
            .extend("i", Interval::new(0, 65535), None)
            .extend("j", Interval::new(0, 65535), None)
            .extend("k", Interval::new(0, 2), None)
            .extend("t", Interval::new(0, 65535), Some(parse("i + 1").unwrap()));
        let rows: &[(&str, Option<bool>)] = &[
            ("1 == c % 2 || 1 != c", Some(true)),
            ("c < 2 || c >= 2", Some(true)),
            ("c < 2 && c >= 2", Some(false)),
            ("c != 1 || c == 1", Some(true)),
            ("0 == c % 2 && 1 == c % 2", Some(false)),
            ("c / 2 < 2", Some(true)),
            ("c / 2 < 1", None),
            ("i < j", None),
            ("i < j || j <= i", Some(true)),
            ("i < j && j < i + 1", Some(false)),
            ("i / 512 == j / 512 || i != j", Some(true)),
            ("(i < j ? i : j) <= i", Some(true)),
            ("minimum(i, j) <= j && j <= maximum(i, j)", Some(true)),
            ("i % 7 < 3 || i % 7 > 2", Some(true)),
            ("2 * i == 2 * j + 1", Some(false)),
            ("3 * i == 2 * j + 1", None),
            ("6 * (i / 6) + i % 6 == i", Some(true)),
            ("i / 6 == i / 2 / 3", Some(true)),
            ("2 * ((1 <= c ? c : 0) / 2) + c % 2 == c", Some(true)),
            ("i % 2 == 0 || i % 4 == 1 || i % 4 == 3", Some(true)),
            ("t <= i", Some(true)),
            ("t < i", None),
            ("i * j < 5", None),
            // A part that is no test of sums may hold or fail anywhere, and the rest may decide all the same.
            ("c < 2 && c >= 2 && x < y", Some(false)),
            ("c < 2 || c >= 2 || x < y", Some(true)),
            ("c < 2 && x < y", None),
            ("x < y && y < z", None),
            ("x < y && 3 < 2", Some(false)),
            ("(x < y ? c < 2 : c < 3) || c == 3", None),
            ("(x < y ? c < 4 : c < 5) || c == 9", Some(true)),
        ];
        for (test, told) in rows {
            assert_eq!(decided(&parse(test).unwrap(), &ctx), *told, "{test}");
        }
        // A test holds somewhere where a point of it is known, whatever a part that is no test of sums comes to.
        let rows: &[(&str, Option<bool>)] = &[
            ("c < 2", Some(true)),
            ("c < 2 && c >= 2", Some(false)),
            ("i != j && i / 2 == j / 2", Some(true)),
            ("i != j && 2 * i == 2 * j", Some(false)),
            ("c < 2 && x < y", None),
            ("c < 2 || x < y", Some(true)),
            ("t != i && t == i + 1", Some(false)),
        ];
        for (test, told) in rows {
            assert_eq!(somewhere(&parse(test).unwrap(), &[], &ctx), *told, "{test}");
        }
        // A branch is read where the tests ahead of it failed.
        let rows: &[(&str, &[&str], Option<bool>)] = &[
            ("c < 3", &["c < 2"], None),
            ("c >= 2", &["c < 2"], Some(true)),
            ("c == 1", &["c < 2"], Some(false)),
            ("c == 3", &["c < 2", "c == 2"], Some(true)),
            ("c == 0", &["c % 2 == 0 && x < y"], None),
            ("c == 0", &["c % 2 == 0 || x < y"], Some(false)),
            ("c < 9", &["c < 9"], Some(false)),
        ];
        for (test, failed, told) in rows {
            let failed: Vec<Expression> = failed.iter().map(|test| parse(test).unwrap()).collect();
            assert_eq!(
                decided_where(&parse(test).unwrap(), &failed, &ctx),
                *told,
                "{test} {failed:?}"
            );
        }
    }

    /// Two trips of a loop over many cells that pass the same quotients and remainders by large numbers, and a
    /// choice in the test of a choice written several times: each is decided at once. Read with every quotient held
    /// to the coordinate, or every writing of a choice an unknown of its own, the last of each does not end.
    #[test]
    fn two_trips_that_agree_in_quotients_by_large_numbers_are_found() {
        let bound = |of: &str| Some(parse(&format!("16 * ({of} / 6144) + 16")).unwrap());
        let ctx = SimplifyCtx::empty()
            .extend("a", Interval::new(0, 12287), None)
            .extend("b", Interval::new(0, 12287), None)
            .extend("c", Interval::new(0, 31), bound("a"))
            .extend("d", Interval::new(0, 31), bound("b"));
        let rows: &[(&str, Option<bool>)] = &[
            ("a != b && a % 32 == b % 32", Some(true)),
            (
                "(((a % 8 < 7 ? a % 8 : 0) < 5 ? (a % 8 < 7 ? a % 8 : 0) : 0) < 3 ? ((a % 8 < 7 ? a % 8 : 0) < 5 ? \
                 (a % 8 < 7 ? a % 8 : 0) : 0) : 0) == ((a % 8 < 3) ? a % 8 : 0)",
                Some(true),
            ),
            (
                "a != b && a / 1024 % 2 == b / 1024 % 2 && a % 32 == b % 32",
                Some(true),
            ),
            (
                "a != b && a / 1024 % 2 == b / 1024 % 2 && a / 2048 % 3 == b / 2048 % 3 && a % 32 == b % 32",
                Some(true),
            ),
            (
                "(a != b || c != d) && a / 1024 % 2 == b / 1024 % 2 && a / 2048 % 3 == b / 2048 % 3 && c == d \
                 && a % 32 == b % 32",
                Some(true),
            ),
        ];
        for (test, told) in rows {
            assert_eq!(somewhere(&parse(test).unwrap(), &[], &ctx), *told, "{test}");
        }
    }

    #[test]
    fn the_points_of_a_polyhedron_are_none_where_no_whole_number_fits() {
        use crate::expr::Constraint;
        let sums = |tests: &[&str]| -> Vec<Affine> {
            let constraint = |test: &&str| {
                Constraint::of(&parse(test).unwrap(), &|_| true)
                    .unwrap()
                    .sum
            };
            tests.iter().map(constraint).collect()
        };
        let nowhere = |least: &[&str]| nowhere(&[], &sums(least).iter().collect::<Vec<_>>());
        assert!(nowhere(&["i < j", "j < k", "k <= i"]));
        assert!(!nowhere(&["i < j", "j < k", "k <= i + 2"]));
        assert!(nowhere(&["3 <= 2 * i - 2 * j", "2 * i - 2 * j <= 3"]));
        assert!(nowhere(&[
            "2 * i <= 3 * j + 1",
            "3 * j <= 2 * i - 1",
            "1 <= 3 * j - 2 * i + 1"
        ]));
    }

    /// What `e` comes to at a point, a test as 1 or 0, by the reading the module states: a quotient by a number
    /// floors, and a remainder is what the quotient leaves. It shares nothing with the decision.
    fn value(e: &Expression, at: &HashMap<Name, i64>) -> i64 {
        match &**e {
            Expr::Var(name) => at[name],
            Expr::Literal(lit) => lit.value.int().unwrap_or(lit.value.truthy() as i64),
            Expr::Ternary(test, one, other) => match value(test, at) != 0 {
                true => value(one, at),
                false => value(other, at),
            },
            _ => {
                let (op, sides) = e.operation().expect("an operation");
                let of: Vec<i64> = sides.iter().map(|side| value(side, at)).collect();
                match op {
                    Operation::Negative => -of[0],
                    Operation::Add => of[0] + of[1],
                    Operation::Subtract => of[0] - of[1],
                    Operation::Multiply => of[0] * of[1],
                    Operation::Divide | Operation::FloorDivide => of[0].div_euclid(of[1]),
                    Operation::Remainder => of[0].rem_euclid(of[1]),
                    Operation::Minimum => of[0].min(of[1]),
                    Operation::Maximum => of[0].max(of[1]),
                    Operation::Less => (of[0] < of[1]) as i64,
                    Operation::LessEqual => (of[0] <= of[1]) as i64,
                    Operation::Greater => (of[0] > of[1]) as i64,
                    Operation::GreaterEqual => (of[0] >= of[1]) as i64,
                    Operation::Equal => (of[0] == of[1]) as i64,
                    Operation::NotEqual => (of[0] != of[1]) as i64,
                    Operation::LogicalAnd => (of[0] != 0 && of[1] != 0) as i64,
                    Operation::LogicalOr => (of[0] != 0 || of[1] != 0) as i64,
                    other => panic!("no value of {other:?}"),
                }
            }
        }
    }

    /// A run of numbers a seed decides.
    struct Random(u64);

    impl Random {
        fn below(&mut self, count: usize) -> usize {
            self.0 = (self.0)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % count
        }

        /// A sum of the kinds the decision reads, over `a`, `b` and `c`.
        fn sum(&mut self, depth: usize) -> String {
            let pick = match depth {
                0 => self.below(2),
                _ => self.below(10),
            };
            let side = |random: &mut Random| random.sum(depth.saturating_sub(1));
            match pick {
                0 => ["a", "b", "c"][self.below(3)].to_string(),
                1 => self.below(7).to_string(),
                2 => format!("({} + {})", side(self), side(self)),
                3 => format!("({} - {})", side(self), side(self)),
                4 => format!("({} * {})", 2 + self.below(3), side(self)),
                5 => format!("({} / {})", side(self), 2 + self.below(4)),
                6 => format!("({} % {})", side(self), 2 + self.below(4)),
                7 => format!("minimum({}, {})", side(self), side(self)),
                8 => format!("maximum({}, {})", side(self), side(self)),
                _ => format!(
                    "({} ? {} : {})",
                    self.test(depth - 1),
                    side(self),
                    side(self)
                ),
            }
        }

        /// A test of such sums.
        fn test(&mut self, depth: usize) -> String {
            let joined = match depth {
                0 => 0,
                _ => self.below(4),
            };
            match joined {
                1 => format!("({} && {})", self.test(depth - 1), self.test(depth - 1)),
                2 => format!("({} || {})", self.test(depth - 1), self.test(depth - 1)),
                _ => {
                    let op = ["<", "<=", ">", ">=", "==", "!="][self.below(6)];
                    format!("{} {op} {}", self.sum(depth), self.sum(depth))
                }
            }
        }
    }

    /// The decision is held to a listing. Under `a` in 0..5, `b` in -2..4 and `c` in 0..4 below `a + 1` there are
    /// 108 points, and a test is asked at each of them: what the decision tells of the test is what the list of its
    /// values tells, whether it holds everywhere, somewhere, or where the tests ahead of it failed. A test here is
    /// whole, so the decision answers nothing only where the test holds at some points and fails at others. The
    /// rows written above are asked again at these sizes, and the points of a polyhedron are held to the same list.
    #[test]
    fn the_decision_tells_what_a_listing_of_values_tells() {
        let ctx = SimplifyCtx::empty()
            .extend("a", Interval::new(0, 4), None)
            .extend("b", Interval::new(-2, 3), None)
            .extend("c", Interval::new(0, 3), Some(parse("a + 1").unwrap()));
        let mut points: Vec<HashMap<Name, i64>> = Vec::new();
        for (a, b, c) in
            (0..5).flat_map(|a| (-2..4).flat_map(move |b| (0..4).map(move |c| (a, b, c))))
        {
            if c < a + 1 {
                points.push(HashMap::from([
                    ("a".into(), a),
                    ("b".into(), b),
                    ("c".into(), c),
                ]));
            }
        }
        // What a list of truths tells: all, none, or neither.
        let listed =
            |held: &[bool]| match (held.iter().all(|held| *held), held.iter().any(|held| *held)) {
                (true, true) => Some(true),
                (_, false) => Some(false),
                _ => None,
            };
        let mut random = Random(20261227);
        let written = [
            "1 == c % 2 || 1 != c",
            "c / 2 < 2",
            "a < b || b <= a",
            "a < b && b < a + 1",
            "a / 2 == b / 2 || a != b",
            "minimum(a, b) <= b && b <= maximum(a, b)",
            "2 * a == 2 * b + 1",
            "3 * a == 2 * b + 1",
            "6 * (b / 6) + b % 6 == b",
            "b / 6 == b / 2 / 3",
            "2 * ((1 <= c ? c : 0) / 2) + c % 2 == c",
            "b % 2 == 0 || b % 4 == 1 || b % 4 == 3",
            "c <= a",
            "c < a",
            "a != b && a / 2 == b / 2",
        ];
        let mut asked: Vec<String> = written.iter().map(|test| test.to_string()).collect();
        asked.extend((0..3000).map(|at| random.test(1 + at % 3)));
        for (at, text) in asked.iter().enumerate() {
            let test = parse(text).unwrap();
            let held: Vec<bool> = points
                .iter()
                .map(|point| value(&test, point) != 0)
                .collect();
            assert_eq!(decided(&test, &ctx), listed(&held), "{text}");
            assert_eq!(
                somewhere(&test, &[], &ctx),
                Some(held.contains(&true)),
                "somewhere {text}"
            );
            // Where the tests ahead failed: the two tests asked before this one.
            let ahead: Vec<Expression> = (asked[at.saturating_sub(at % 3)..at].iter())
                .map(|text| parse(text).unwrap())
                .collect();
            let left: Vec<bool> = (points.iter().zip(&held))
                .filter(|(point, _)| ahead.iter().all(|test| value(test, point) == 0))
                .map(|(_, held)| *held)
                .collect();
            assert_eq!(
                decided_where(&test, &ahead, &ctx),
                listed(&left),
                "{text} where {ahead:?} failed"
            );
        }
        // The points of a polyhedron: sums that are nought or at least nought, inside the box of the points.
        use crate::expr::Constraint;
        let sides = [
            "0 <= a",
            "a <= 4",
            "0 - 2 <= b",
            "b <= 3",
            "0 <= c",
            "c <= 3",
        ];
        for _ in 0..3000 {
            let mut tests: Vec<String> = sides.iter().map(|side| side.to_string()).collect();
            for _ in 0..1 + random.below(3) {
                let by: Vec<usize> = (0..3).map(|_| random.below(7)).collect();
                let op = ["<=", "==", "<"][random.below(3)];
                let (left, right) = (
                    format!("{} * a + {} * b + {}", by[0], by[1], random.below(9)),
                    format!("{} * c + {}", by[2], random.below(9)),
                );
                match random.below(2) {
                    0 => tests.push(format!("{left} {op} {right}")),
                    _ => tests.push(format!("{right} {op} {left}")),
                }
            }
            let read: Vec<Option<Constraint>> = (tests.iter())
                .map(|test| Constraint::of(&parse(test).unwrap(), &|_| true))
                .collect();
            // A comparison that names no coordinate is no constraint, and is left to the listing of the others.
            let (read, tests): (Vec<Constraint>, Vec<&String>) = (read.into_iter().zip(&tests))
                .filter_map(|(read, test)| Some((read?, test)))
                .unzip();
            let nought: Vec<&Affine> = read
                .iter()
                .filter(|held| held.equality)
                .map(|held| &held.sum)
                .collect();
            let least: Vec<&Affine> = read
                .iter()
                .filter(|held| !held.equality)
                .map(|held| &held.sum)
                .collect();
            let box_points =
                (0..5).flat_map(|a| (-2..4).flat_map(move |b| (0..4).map(move |c| (a, b, c))));
            let any = box_points.into_iter().any(|(a, b, c)| {
                let point = HashMap::from([("a".into(), a), ("b".into(), b), ("c".into(), c)]);
                tests
                    .iter()
                    .all(|test| value(&parse(test).unwrap(), &point) != 0)
            });
            assert_eq!(nowhere(&nought, &least), !any, "{tests:?}");
        }
    }
}
