//! One form for what a loop makes of its terms, however the loop is written.
//!
//! The term of a fold is a value that reads the trip of the loop, so it can be read at another trip: [`put`] puts a value
//! in the place of the trip and applies the laws again. Three rules follow, each a law about values. No body is written by
//! one.
//!
//! - *Shifted and turned.* The trip is counted so that some place of the term reads it bare and forward ([`counted`]).
//!   That settles where a loop starts and which way it runs.
//! - *Cut.* A sum from `a` to `b` is `S(b) - S(a)`, with `S(n)` the sum of the first `n` trips ([`running`]). So the
//!   parts of a loop add up by the laws of a sum. The parts of a maximum are joined where they meet ([`most`]), and a
//!   carried fold goes on where the state before it stopped ([`carried`]).
//!
//! A sum over a range of numbers is also cut where a test of its own trip turns ([`in_pieces`]), so a choice by the trip is
//! the loops of its answers.
//!
//! Two loops changed over with each other are not brought together: a match lost, and never two kernels joined.
//!
//! While a loop is being read its trip has the number [`OPEN`] and how many loops are open around it, so no two trips
//! are one symbol. A fold gives the loop its last number, one more than the largest of the loops in its term that read
//! the trip: that follows the value, and no loop around it.

use super::model::{Value, Word};
use super::ratio::Q;
use super::symbol::{
    self, ANSWERS, BELOW, Factors, Fold, Free, NOUGHT, Node, OPEN, Table, at, bit, folded, reads,
    table,
};
use crate::Name;
use crate::hash::{WordMap, WordSet};
use std::collections::{BTreeMap, BTreeSet};

/// The low digit of a whole number to a base: with the tests, what is asked again where a value is put in it.
const DIGIT: &str = "low digit";

fn trip(level: u64) -> Value {
    symbol::free(Free::Trip(level))
}

fn one() -> Value {
    Value::whole(1)
}

fn applied(name: &str, of: &[Value]) -> Value {
    symbol::applied(Name::new(name), of)
}

fn literal(of: &Value) -> Q {
    table(|t| t.of(of).literal.clone())
}

fn hash(value: &Value) -> [u64; 2] {
    [value.word[0], value.word[1]]
}

fn moves(value: &Value, level: u64) -> bool {
    reads(value) & bit(level) != 0
}

/// The terms of `value`, each with how often it is taken, and its literal.
fn terms(value: &Value) -> (Q, Vec<(Q, Value)>) {
    table(|t| {
        let held = t.of(value).clone();
        let terms = held.terms.into_iter();
        let terms = terms.map(|(term, by)| (by, t.one_term(term)));
        (held.literal, terms.collect())
    })
}

/// A sum that is still taking terms.
#[derive(Default)]
struct Adding(Vec<(u32, Q)>, Option<Q>);

impl Adding {
    /// Takes in `value`, `by` times.
    fn take(&mut self, value: &Value, by: &Q) {
        table(|t| {
            let held = t.of(value);
            let lone = &held.literal * by;
            self.1 = Some(self.1.as_ref().map_or(lone.clone(), |held| held + &lone));
            self.0
                .extend(held.terms.iter().map(|(term, of)| (*term, of * by)));
        });
    }

    fn whole(self) -> Value {
        table(|t| t.collected(self.1.unwrap_or(Q::ZERO), self.0))
    }
}

/// The number of the loop and the operands of the fold `value` is, where it is one of the kind `of`.
fn fold_of(value: &Value, of: impl Fn(Fold) -> bool) -> Option<(Fold, u64, Vec<Value>)> {
    table(|t| match &t.node_of(t.single(value)?).0 {
        Node::Fold(fold, level, operands) if of(*fold) => {
            let operands = operands.iter().map(|of| t.value(*of)).collect();
            Some((*fold, *level, operands))
        }
        _ => None,
    })
}

/// `work`, done once for `key` in a run.
fn once(key: [u64; 5], work: impl FnOnce() -> Value) -> Value {
    if let Some(held) = table(|t| t.done.get(&key).copied()) {
        return held;
    }
    let found = work();
    table(|t| t.done.insert(key, found));
    found
}

/// The sums that the factors of `term` are made of, those of a low digit in the second list.
fn under(t: &Table, term: u32, out: &mut [Vec<u32>; 2]) {
    for (node, _) in &t.term_of(term).0 {
        match &t.node_of(*node).0 {
            Node::Free(_) => {}
            Node::Op(name, of) if name.as_str() == DIGIT => out[1].extend(of),
            Node::Load(_, of) | Node::Op(_, of) | Node::Most(of, _) | Node::Fold(_, _, of) => {
                out[0].extend(of);
            }
            Node::Sum(sum) => out[0].push(*sum),
            Node::Whole(factors) => {
                for (term, _) in factors {
                    under(t, *term, out);
                }
            }
        }
    }
}

/// The sums in `value`, itself with them, that read the trip or the state of the loop `level`, but for those `known` holds
/// and what they are made of. A sum stands behind those it is made of.
fn moving(t: &Table, value: &Value, level: u64, known: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut seen = WordSet::default();
    let mut open = [vec![at(value)], Vec::new()];
    while let Some(sum) = open[0].pop().or_else(|| open[1].pop()) {
        if t.sum_of(sum).1.reads & bit(level) == 0 || known(sum) || !seen.insert(sum) {
            continue;
        }
        for (term, _) in &t.sum_of(sum).0.terms {
            under(t, *term, &mut open);
        }
    }
    let mut found: Vec<u32> = seen.into_iter().collect();
    found.sort_unstable();
    found
}

/// A value put in the place of the trip of one loop.
struct Put {
    level: u64,
    by: Value,
    /// The number the states of the loop take.
    own: u64,
    done: Done,
    /// The tests that are settled where the value is put.
    settled: Vec<(u32, bool)>,
}

/// What a value put in the place of a trip made of the sums and the atoms of a run so far.
#[derive(Default)]
pub(super) struct Done {
    sums: WordMap<u32, Value>,
    nodes: WordMap<u32, Value>,
}

/// `value` with `by` for the trip of the loop `level`, whose states become those of the loop `own`.
fn put(value: &Value, level: u64, by: &Value, own: u64) -> Value {
    if !moves(value, level) || (own == level && by.word == trip(level).word) {
        return *value;
    }
    let (key, held) = table(|t| {
        let key = (level, at(by), own);
        (key, t.put.remove(&key))
    });
    let mut put = Put {
        level,
        by: *by,
        own,
        done: held.unwrap_or_default(),
        settled: Vec::new(),
    };
    let found = put.whole(value);
    table(|t| t.put.insert(key, put.done));
    found
}

impl Put {
    /// `value` with it. From the parts up, so that a long value is no deep one.
    fn whole(&mut self, value: &Value) -> Value {
        for sum in table(|t| {
            moving(t, value, self.level, |sum| {
                self.done.sums.contains_key(&sum)
            })
        }) {
            self.sum(sum);
        }
        self.sum(at(value))
    }

    fn sum(&mut self, sum: u32) -> Value {
        if let Some(held) = self.done.sums.get(&sum) {
            return *held;
        }
        let (held, known) = table(|t| t.sum_of(sum).clone());
        if known.reads & bit(self.level) == 0 {
            return table(|t| t.value(sum));
        }
        let mut out = Adding(Vec::new(), Some(held.literal));
        for (term, by) in &held.terms {
            out.take(&self.term(*term), by);
        }
        let out = out.whole();
        self.done.sums.insert(sum, out);
        out
    }

    fn all(&mut self, of: &[u32]) -> Vec<Value> {
        of.iter().map(|of| self.sum(*of)).collect()
    }

    fn term(&mut self, term: u32) -> Value {
        let (factors, known) = table(|t| t.term_of(term).clone());
        if known.reads & bit(self.level) == 0 {
            return table(|t| t.one_term(term));
        }
        let mut out = one();
        for (node, times) in factors {
            let value = self.node(node);
            for _ in 0..times {
                out = symbol::times(&out, &value);
            }
        }
        out
    }

    fn node(&mut self, node: u32) -> Value {
        if let Some(held) = self.done.nodes.get(&node) {
            return *held;
        }
        if let Some((_, holds)) = self.settled.iter().find(|(test, _)| *test == node) {
            return Value::whole((*holds).into());
        }
        let (held, known) = table(|t| t.node_of(node).clone());
        if known.reads & bit(self.level) == 0 {
            return table(|t| t.of_atom(node));
        }
        let out = match held {
            Node::Free(Free::Trip(_) | Free::Cell(_)) => self.by,
            Node::Free(Free::State(_, at)) => symbol::free(Free::State(self.own, at)),
            Node::Free(_) => table(|t| t.of_atom(node)),
            Node::Load(label, place) => symbol::load(label, &self.all(&place)),
            Node::Sum(sum) => self.sum(sum),
            Node::Whole(factors) => (factors.iter()).fold(one(), |out, (term, times)| {
                let value = self.term(*term);
                (0..*times).fold(out, |out, _| out.by_place(&value))
            }),
            Node::Most(of, literal) => {
                let of: Vec<u32> = of.into_iter().chain(literal).collect();
                most(self.all(&of))
            }
            Node::Op(name, of) => {
                let of = self.all(&of);
                match name.as_str() {
                    DIGIT => low_digit(&of[0], &of[1]),
                    BELOW => below(&of[0]),
                    NOUGHT => is_nought(&of[0]),
                    _ => symbol::applied(name, &of),
                }
            }
            Node::Fold(fold, level, of) => {
                if moves(&self.by, level) {
                    // What is put would be read as the trip of this loop.
                    symbol::passed();
                }
                let of = self.all(&of);
                match fold {
                    Fold::Sum => summed_from(&of[0], level, &Value::whole(0), &of[1], true, false),
                    Fold::Terms => summed(&of[0], level, &of[1], &of[2], false),
                    Fold::Product => multiplied(&of[0], level, &of[1], &of[2]),
                    Fold::Most(sure) => most(most_over(&of[0], level, &of[1], &of[2], sure)),
                    Fold::Carried(at, sure) => {
                        let (starts, steps) = in_turn(&of[2..]);
                        carried(&starts, &steps, level, (&of[1], &of[0]), sure)[at as usize]
                    }
                }
            }
        };
        if symbol::is_doubted(node) {
            symbol::doubted(&out);
        }
        self.done.nodes.insert(node, out);
        out
    }
}

/// What stands at the even places of `of`, and what at the odd ones.
fn in_turn(of: &[Value]) -> (Vec<Value>, Vec<Value>) {
    of.chunks(2).map(|pair| (pair[0], pair[1])).unzip()
}

/// Whether a term is a whole number for sure: made of trips, sizes, coordinates, digits and tests.
fn whole_term(t: &Table, term: u32) -> bool {
    (t.term_of(term).0.iter()).all(|(node, _)| match &t.node_of(*node).0 {
        Node::Free(free) => matches!(free, Free::Trip(_) | Free::Cell(_) | Free::Size(_)),
        Node::Op(name, _) => name.as_str() == DIGIT || symbol::is_test(*name),
        Node::Whole(factors) => factors.iter().all(|(term, _)| whole_term(t, *term)),
        _ => false,
    })
}

/// The low digit of the whole number `value` to the base `by`: what `by` goes into says nothing of it.
pub(super) fn low_digit(value: &Value, by: &Value) -> Value {
    let base = literal(by);
    let kept = table(|t| {
        let held = t.of(value).clone();
        let gone = |q: &Q| (q / &base).is_whole();
        let terms = (held.terms.into_iter()).filter(|(term, q)| !(gone(q) && whole_term(t, *term)));
        let terms = terms.collect();
        let literal = &held.literal - &(&(&held.literal / &base).floor() * &base);
        let sum = t.sum(literal, terms);
        t.value(sum)
    });
    match kept.is_literal() {
        true => kept,
        false => applied(DIGIT, &[kept, *by]),
    }
}

/// Whether the whole number `value` is below nought: one or nought. `x < 0` is one less `-x - 1 < 0`, and `4 * a - 5 < 0`
/// is `a - 2 < 0`: what goes into every number but the literal is divided out, and the literal rounded down.
pub(super) fn below(value: &Value) -> Value {
    if value.is_literal() {
        return Value::whole(literal(value).is_negative().into());
    }
    if let Some(found) = asked_of_each(value, below) {
        return found;
    }
    let value = table(|t| {
        let held = t.of(value).clone();
        let whole = |(term, by): &(u32, Q)| by.is_whole() && whole_term(t, *term);
        if !held.literal.is_whole() || !held.terms.iter().all(whole) {
            return *value;
        }
        let common = (held.terms.iter()).fold(Q::ZERO, |held, (_, by)| held.common(by));
        let terms = held.terms.iter().map(|(term, by)| (*term, by / &common));
        let sum = t.sum((&held.literal / &common).floor(), terms.collect());
        t.value(sum)
    });
    // The side is told by what moves, so that tests of one line are asked from one side: of two then one says the other.
    let (turned, doubt) = symbol::leads_below(&value);
    let test = match turned {
        true => one().minus(&applied(BELOW, &[value.negated().minus(&one())])),
        false => applied(BELOW, &[value]),
    };
    if doubt {
        symbol::doubted(&test);
    }
    test
}

/// Whether `value` is nought: one or nought. So is every multiple of it then.
pub(super) fn is_nought(value: &Value) -> Value {
    if value.is_literal() {
        return Value::whole(value.is_zero().into());
    }
    if let Some(found) = asked_of_each(value, is_nought) {
        return found;
    }
    applied(NOUGHT, &[table(|t| t.unscaled(value))])
}

/// The trip that has one number wherever `value` is nought, and that number: `value` is the trip, or that turned, and a rest
/// that reads no trip.
pub(super) fn pinned(value: &Value) -> Option<(u64, Value)> {
    let (_, terms) = terms(value);
    let mut moving = terms.iter().filter(|(_, of)| symbol::reads(of) != 0);
    let (by, of) = moving.next()?;
    if moving.next().is_some() {
        return None;
    }
    let level = table(|t| {
        let [(term, _)] = t.of(of).terms[..] else {
            return None;
        };
        match &t.term_of(term).clone().0[..] {
            [(node, 1)] => match t.node_of(*node).0 {
                Node::Free(Free::Trip(level)) => Some(level),
                Node::Free(Free::Cell(at)) => Some(symbol::CELLS + at),
                _ => None,
            },
            _ => None,
        }
    })?;
    let back = match by {
        by if *by == Q::whole(1) => false,
        by if *by == Q::whole(-1) => true,
        _ => return None,
    };
    let rest = match back {
        true => value.plus(of),
        false => value.minus(of),
    };
    Some((level, if back { rest } else { rest.negated() }))
}

/// `value` with what is taken a test times read where the test holds: a test that a coordinate is a number settles that
/// coordinate in all it is multiplied with.
pub(super) fn read_at_pins(value: &Value) -> Value {
    Pins::default().sum(at(value))
}

#[derive(Default)]
struct Pins {
    sums: WordMap<u32, Value>,
    nodes: WordMap<u32, Value>,
}

impl Pins {
    fn sum(&mut self, sum: u32) -> Value {
        if let Some(held) = self.sums.get(&sum) {
            return *held;
        }
        let (held, known) = table(|t| t.sum_of(sum).clone());
        if known.reads >> symbol::CELLS == 0 {
            return table(|t| t.value(sum));
        }
        let mut out = Adding(Vec::new(), Some(held.literal));
        for (term, by) in &held.terms {
            let factors = table(|t| t.term_of(*term).0.clone());
            let held = self.product(&factors, |out, by| symbol::times(out, by));
            out.take(&held, by);
        }
        let out = out.whole();
        self.sums.insert(sum, out);
        out
    }

    fn product(&mut self, factors: &Factors, times: impl Fn(&Value, &Value) -> Value) -> Value {
        let (mut tests, mut rest) = (Vec::new(), one());
        for (node, count) in factors {
            let value = self.node(*node);
            let asked = table(|t| match t.node_of(*node).0.clone() {
                Node::Op(name, of) if name.as_str() == NOUGHT => Some(t.value(of[0])),
                _ => None,
            });
            match asked.and_then(|of| pinned(&of)) {
                Some(pin) if pin.0 >= symbol::CELLS => tests.push((value, pin)),
                _ => rest = (0..*count).fold(rest, |out, _| times(&out, &value)),
            }
        }
        for (_, (level, at)) in &tests {
            rest = put(&rest, *level, at, *level);
        }
        tests.iter().fold(rest, |out, (test, _)| times(&out, test))
    }

    fn node(&mut self, node: u32) -> Value {
        if let Some(held) = self.nodes.get(&node) {
            return *held;
        }
        let (held, known) = table(|t| t.node_of(node).clone());
        if known.reads >> symbol::CELLS == 0 {
            return table(|t| t.of_atom(node));
        }
        let mut all = |of: &[u32]| of.iter().map(|of| self.sum(*of)).collect::<Vec<Value>>();
        let out = match held {
            Node::Free(_) => table(|t| t.of_atom(node)),
            Node::Load(label, place) => symbol::load(label, &all(&place)),
            Node::Sum(sum) => self.sum(sum),
            Node::Whole(factors) => {
                let mut out = one();
                for (term, times) in factors {
                    let inner = table(|t| t.term_of(term).0.clone());
                    let value = self.product(&inner, |out, by| out.by_place(by));
                    out = (0..times).fold(out, |out, _| out.by_place(&value));
                }
                out
            }
            Node::Most(of, literal) => {
                most(all(&of.into_iter().chain(literal).collect::<Vec<_>>()))
            }
            Node::Op(name, of) => {
                let of = all(&of);
                match name.as_str() {
                    DIGIT => low_digit(&of[0], &of[1]),
                    BELOW => below(&of[0]),
                    NOUGHT => is_nought(&of[0]),
                    _ => symbol::applied(name, &of),
                }
            }
            Node::Fold(fold, level, of) => {
                let of = all(&of);
                match fold {
                    Fold::Sum => summed_from(&of[0], level, &Value::whole(0), &of[1], true, false),
                    Fold::Terms => summed(&of[0], level, &of[1], &of[2], false),
                    Fold::Product => multiplied(&of[0], level, &of[1], &of[2]),
                    Fold::Most(sure) => most(most_over(&of[0], level, &of[1], &of[2], sure)),
                    Fold::Carried(at, sure) => {
                        let (starts, steps) = in_turn(&of[2..]);
                        carried(&starts, &steps, level, (&of[1], &of[0]), sure)[at as usize]
                    }
                }
            }
        };
        if symbol::is_doubted(node) {
            symbol::doubted(&out);
        }
        self.nodes.insert(node, out);
        out
    }
}

/// A way to count the trips of a loop: the trip is `bare - from`, or that turned.
#[derive(Clone, Copy)]
struct Way {
    back: bool,
    from: Value,
}

impl Way {
    /// The trip where the new one is `bare`.
    fn trip(&self, bare: &Value) -> Value {
        let trip = bare.minus(&self.from);
        if self.back { trip.negated() } else { trip }
    }

    /// The first of the new trips where the old ones are `count` from `first` on.
    fn first(&self, first: &Value, count: &Value) -> Value {
        match self.back {
            true => self.from.minus(first).minus(count).plus(&one()),
            false => self.from.plus(first),
        }
    }
}

/// How the parts of a value read the trip of one loop.
#[derive(Clone, Default)]
pub(super) struct Reading {
    /// One more than the largest number of the loops within that read it.
    height: u64,
    /// The ways that some place reads it bare: one for each sum with the trip in it, from its other terms. Those of a place
    /// inside a digit stand apart. Of those that differ by a number the least is held: a window of cells is counted from its
    /// first.
    ways: [Vec<Way>; 2],
}

impl Reading {
    fn add(t: &mut Table, ways: &mut Vec<Way>, way: Way) {
        let rest = |t: &mut Table, way: &Way| {
            let held = t.of(&way.from).terms.clone();
            t.sum(Q::ZERO, held)
        };
        let own = rest(t, &way);
        for held in ways.iter_mut() {
            if held.back == way.back && rest(t, held) == own {
                if t.of(&way.from).literal < t.of(&held.from).literal {
                    *held = way;
                }
                return;
            }
        }
        ways.push(way);
    }

    fn join(&mut self, t: &mut Table, other: &Reading, digit: bool) {
        self.height = self.height.max(other.height);
        for (at, ways) in other.ways.iter().enumerate() {
            let at = if digit { 1 } else { at };
            for way in ways {
                Reading::add(t, &mut self.ways[at], *way);
            }
        }
    }
}

/// One more than the largest number of the loops bound in `term` that read the trip of `level`.
fn bound(t: &Table, term: u32, level: u64) -> u64 {
    let factors = t.term_of(term).0.iter().map(|(node, _)| t.node_of(*node));
    let factors = factors.filter(|(_, known)| known.reads & bit(level) != 0);
    let bound = factors.map(|(node, _)| match node {
        Node::Fold(_, own, _) => own + 1,
        Node::Whole(of) => {
            let of = of.iter().map(|(term, _)| bound(t, *term, level));
            of.max().unwrap_or(0)
        }
        _ => 0,
    });
    bound.max().unwrap_or(0)
}

/// What the tests in the product `term` ask, from the side they are not held from. Which side a test is held from follows a
/// hash, and says nothing of the kernel, so a test offers a way to count from both.
fn asked_otherwise(t: &mut Table, term: u32) -> Vec<u32> {
    let factors = t.whole_factors(term);
    let nodes = factors.iter().flat_map(|(term, _)| &t.term_of(*term).0);
    let asked = nodes.filter_map(|(node, _)| match &t.node_of(*node).0 {
        Node::Op(name, of) if name.as_str() == BELOW => Some((of[0], Q::ONE)),
        Node::Op(name, of) if name.as_str() == NOUGHT => Some((of[0], Q::ZERO)),
        _ => None,
    });
    let asked: Vec<(u32, Q)> = asked.collect();
    let turned = asked.into_iter().map(|(sum, less)| {
        let held = t.sum_of(sum).0.clone();
        let terms = held.terms.iter().map(|(term, by)| (*term, -by));
        t.sum(&-&held.literal - &less, terms.collect())
    });
    turned.collect()
}

/// How the values `of` read the trip of the loop `level`. What is read off a sum is held for the run.
fn reading(of: &[Value], level: u64) -> Reading {
    table(|t| {
        for value in of {
            for sum in moving(t, value, level, |sum| {
                t.readings.contains_key(&(sum, level))
            }) {
                let mut held = Reading::default();
                for answer in answers(t, sum, level) {
                    if let Some(way) = way_of(t, answer, level) {
                        Reading::add(t, &mut held.ways[0], way);
                    }
                }
                let mut parts = [Vec::new(), Vec::new()];
                for (term, _) in t.sum_of(sum).0.terms.clone() {
                    held.height = held.height.max(bound(t, term, level));
                    under(t, term, &mut parts);
                    for other in asked_otherwise(t, term) {
                        for answer in answers(t, other, level) {
                            if let Some(way) = way_of(t, answer, level) {
                                Reading::add(t, &mut held.ways[0], way);
                            }
                        }
                    }
                }
                for (digit, parts) in parts.iter_mut().enumerate() {
                    parts.sort_unstable();
                    parts.dedup();
                    for part in parts {
                        if let Some(part) = t.readings.get(&(*part, level)).cloned() {
                            held.join(t, &part, digit == 1);
                        }
                    }
                }
                t.readings.insert((sum, level), held);
            }
        }
        let mut found = Reading::default();
        for value in of {
            if let Some(held) = t.readings.get(&(at(value), level)).cloned() {
                found.join(t, &held, false);
            }
        }
        found
    })
}

/// The ways to count the trips of the loop `level` that `of` reads.
fn ways(of: &[Value], level: u64) -> Vec<Way> {
    let [plain, digits] = reading(of, level).ways;
    // Inside a digit a start is known only up to the divisor, so it says where to count from only where no other place
    // does.
    let mut found = if plain.is_empty() { digits } else { plain };
    // One that reads no trip around the loop is ahead of all that do.
    let still = |way: &Way| reads(&way.from) == 0;
    if found.iter().any(still) {
        found.retain(still);
    }
    found
}

/// The tests that are multiplied in the terms of `sum` that `asks` picks, each by its atom.
fn tests_in(t: &mut Table, sum: u32, asks: impl Fn(&Table, &Factors) -> bool) -> Vec<u32> {
    let terms = t.sum_of(sum).0.terms.clone();
    let mut tests: Vec<u32> = Vec::new();
    for (term, _) in terms {
        let factors = t.whole_factors(term);
        if asks(t, &factors) {
            tests.extend(factors.iter().filter_map(|(term, _)| t.flag_of(*term)));
        }
    }
    tests.sort_unstable();
    tests.dedup();
    tests
}

/// What `sum` is for each answer to `tests`: a bit of its place says of each whether it holds.
fn answered(t: &mut Table, sum: u32, tests: &[u32]) -> Vec<Value> {
    let held = t.sum_of(sum).0.clone();
    let terms: Vec<(Factors, Q)> = (held.terms.iter())
        .map(|(term, by)| (t.whole_factors(*term), by.clone()))
        .collect();
    let answered = (0..1usize << tests.len()).map(|answer| {
        let mut literal = held.literal.clone();
        let mut parts = Vec::new();
        for (factors, by) in &terms {
            let said = |term: u32| {
                let at = tests
                    .iter()
                    .position(|test| Some(*test) == t.flag_of(term))?;
                Some(answer >> at & 1 == 1)
            };
            if factors.iter().any(|(term, _)| said(*term) == Some(false)) {
                continue;
            }
            let left = factors.iter().filter(|(term, _)| said(*term).is_none());
            let left: Factors = left.copied().collect();
            match left.is_empty() {
                true => literal += by,
                false => parts.push((t.whole_product(left), by.clone())),
            }
        }
        t.collected(literal, parts)
    });
    answered.collect()
}

/// What `sum` is for each answer to the tests that multiply the trip of `level` in it. A choice that is multiplied out reads
/// the trip in more than one term, and in one term for each answer.
fn answers(t: &mut Table, sum: u32, level: u64) -> Vec<u32> {
    let bare = |t: &Table, factors: &Factors| {
        let mut factors = factors.iter();
        factors.any(|(term, _)| is_trip(t, *term, level))
    };
    let tests = tests_in(t, sum, bare);
    if tests.is_empty() || tests.len() > ANSWERS {
        return vec![sum];
    }
    answered(t, sum, &tests).iter().map(at).collect()
}

/// What `ask` says of a whole number that is a choice: what it says of each answer.
fn asked_of_each(value: &Value, ask: fn(&Value) -> Value) -> Option<Value> {
    let (tests, each) = table(|t| {
        let tests = tests_in(t, at(value), |_, _| true);
        let few = !tests.is_empty() && tests.len() <= ANSWERS;
        few.then(|| (answered(t, at(value), &tests), tests))
            .map(|(each, tests)| (tests, each))
    })?;
    let each: Vec<Value> = each.iter().map(ask).collect();
    table(|t| t.told(&tests, &each))
}

/// Whether `term` is the trip of the loop `level` alone.
fn is_trip(t: &Table, term: u32, level: u64) -> bool {
    matches!(t.term_of(term).0[..], [(node, 1)]
        if t.node_of(node).0 == Node::Free(Free::Trip(level)))
}

/// The way that the sum `sum` reads the trip of `level`, where one term alone holds it. That term may be the trip times
/// other numbers, and the start is then what the other terms are times those. A term that reads a loop within `level` is no
/// part of it: such a loop has a number below that of `level`, and is bound where that is still open.
fn way_of(t: &mut Table, sum: u32, level: u64) -> Option<Way> {
    let inner = bit(level) | (bit(level.min(OPEN)) - 1);
    let held = t.sum_of(sum).0.clone();
    let mut bare: Option<(Q, Factors)> = None;
    let mut others = Vec::with_capacity(held.terms.len());
    for (term, by) in &held.terms {
        let factors = t.whole_factors(*term);
        let own = |(term, times): &(u32, u64)| *times == 1 && is_trip(t, *term, level);
        match factors.iter().position(own) {
            Some(_) if bare.is_some() => return None,
            Some(place) => {
                let mut rest = factors;
                rest.remove(place);
                bare = Some((by.clone(), rest));
            }
            None => others.push((*term, by, factors)),
        }
    }
    let (by, rest) = bare?;
    let size = by.abs();
    let mut lone = match rest.is_empty() {
        true => (&held.literal / &size).floor(),
        false => Q::ZERO,
    };
    let mut parts: Vec<(u32, Q)> = Vec::new();
    for (term, by, factors) in others {
        let count = (by / &size).floor();
        let Some(left) = without(&factors, &rest) else {
            continue;
        };
        if count.is_zero() || t.term_of(term).1.reads & inner != 0 {
            continue;
        }
        match left.is_empty() {
            true => lone += &count,
            false if left.iter().all(|(term, _)| whole_term(t, *term)) => {
                parts.push((t.whole_product(left), count));
            }
            false => {}
        }
    }
    Some(Way {
        back: by.is_negative(),
        from: t.collected(lone, parts),
    })
}

/// `of` with the factors `gone` taken out, where it holds them.
fn without(of: &Factors, gone: &Factors) -> Option<Factors> {
    let mut left = of.clone();
    for (term, times) in gone {
        let held = left.iter_mut().find(|(held, _)| held == term)?;
        held.1 = held.1.checked_sub(*times)?;
    }
    left.retain(|(_, times)| *times > 0);
    Some(left)
}

/// The last number of the loop `level` around `of`: one more than those of the loops within that read it. What `taken`
/// says is read besides is left out.
pub(super) fn last_number(of: &[Value], level: u64) -> u64 {
    let within = reading(of, level).height;
    let taken = of.iter().fold(0, |held, of| held | reads(of)) & !bit(level);
    let own = (within..OPEN).find(|own| taken & bit(*own) == 0);
    own.unwrap_or_else(|| {
        symbol::passed();
        0
    })
}

/// `of` with the loop `level` under the number `own`.
pub(super) fn renumbered(of: &Value, level: u64, own: u64) -> Value {
    put(of, level, &trip(own), own)
}

/// `of` counted in the one way that follows neither where the loop starts nor, where it may be `turned`, which way it
/// runs; the number its loop takes; and the first of its `count` trips, which was `first`.
fn counted(
    of: &[Value],
    level: u64,
    (first, count): (&Value, &Value),
    turned: bool,
) -> (Vec<Value>, u64, Value) {
    let own = last_number(of, level);
    let bare = trip(own);
    let mut ways = ways(of, level);
    if !turned {
        // It has one direction: a place that reads the trip backward says where it starts alone.
        for way in &mut ways {
            if way.back {
                (way.back, way.from) = (false, way.from.negated());
            }
        }
    }
    if ways.is_empty() {
        let from = Value::whole(0);
        ways.push(Way { back: false, from });
    }
    let mut best: Option<(Vec<[u64; 2]>, Vec<Value>, Value)> = None;
    let mut doubt = false;
    for way in ways {
        let (by, start) = (way.trip(&bare), way.first(first, count));
        let found: Vec<Value> = of.iter().map(|of| put(of, level, &by, own)).collect();
        // How often the whole of a term is taken says nothing of which way is first: it stands ahead of the sum.
        let once = |of: &Value| match tested(of, own) {
            of if of.is_literal() => hash(&of),
            of => hash(&table(|t| t.unscaled(&of))),
        };
        let hashes = found.iter().map(once).chain(found.iter().map(hash));
        let hashes: Vec<[u64; 2]> = hashes.collect();
        if let Some((least, held, held_start)) = &best {
            match hashes.cmp(least) {
                std::cmp::Ordering::Less => doubt = false,
                std::cmp::Ordering::Greater => continue,
                std::cmp::Ordering::Equal => {
                    doubt |= held.iter().zip(&found).any(|(a, b)| a.word != b.word);
                    // Terms that are one in both ways, as `X[k] * X[9 - k]` is, start at the lower of the two: so do the
                    // parts of a loop that is cut.
                    let (lower, unsure) = symbol::leads_below(&start.minus(held_start));
                    doubt |= unsure;
                    if !lower {
                        continue;
                    }
                }
            }
        }
        best = Some((hashes, found, start));
    }
    let (_, found, start) = best.expect("a way to count");
    if doubt {
        found.iter().for_each(symbol::doubted);
    }
    (found, own, start)
}

/// Whether `term` multiplies a test of the trip of `level`.
fn tests_trip(t: &Table, term: u32, level: u64) -> bool {
    let mut nodes = t.term_of(term).0.iter().map(|(node, _)| *node);
    nodes.any(|node| t.is_flag(node) && t.node_of(node).1.reads & bit(level) != 0)
}

fn asks(of: &Value, level: u64) -> bool {
    table(|t| {
        let mut terms = t.of(of).terms.iter();
        terms.any(|(term, _)| tests_trip(t, *term, level))
    })
}

/// What says which way to count `of` is first: the part of it that multiplies a test of the trip of `level`, where there is
/// one. A test and its opposite are held as one, so `f * x` turned is `x - f * x`, and either may stand for both.
fn tested(of: &Value, level: u64) -> Value {
    table(|t| {
        let held = t.of(of).clone();
        let parts = held
            .terms
            .iter()
            .filter(|(term, _)| tests_trip(t, *term, level));
        match parts.cloned().collect::<Vec<_>>() {
            parts if parts.is_empty() => *of,
            parts => t.collected(Q::ZERO, parts),
        }
    })
}

/// The sum of `term` over `count` trips of the loop `level` from `first` on. `sure` says that there are no fewer than
/// none. It goes to each part of the term by itself, and a part that the trip does not move is taken `count` times.
pub(super) fn summed(term: &Value, level: u64, first: &Value, count: &Value, sure: bool) -> Value {
    summed_from(term, level, first, count, sure, true)
}

/// [`summed`], over the trips of a loop, where `written` says so, or as one end of a sum that is two of them.
fn summed_from(
    term: &Value,
    level: u64,
    first: &Value,
    count: &Value,
    sure: bool,
    written: bool,
) -> Value {
    let [term_at, first_at, count_at] = [term, first, count].map(|of| u64::from(at(of)));
    let how = u64::from(sure) + 2 * u64::from(written);
    once([term_at, level, first_at, count_at, how], || {
        if let Some(found) = in_pieces(term, level, (first, count), sure, written) {
            return found;
        }
        let (lone, parts) = terms(term);
        let mut out = Adding::default();
        out.take(&still(&one(), count, sure), &lone);
        for (by, part) in parts {
            let part = match moves(&part, level) {
                false => still(&part, count, sure),
                true => moved(&part, level, first, count, sure),
            };
            out.take(&part, &by);
        }
        out.whole()
    })
}

/// The most tests of its own trip that a loop is cut at.
const TURNS: usize = 16;

/// A test of the trip of `level` and numbers alone: its atom, and where it turns. It holds, or does not, from each of those
/// trips to the next.
fn turning(t: &Table, node: u32, level: u64) -> Option<Vec<Q>> {
    let Node::Op(name, of) = &t.node_of(node).0 else {
        return None;
    };
    let below = name.as_str() == BELOW;
    if !below && name.as_str() != NOUGHT {
        return None;
    }
    let held = &t.sum_of(of[0]).0;
    let [(term, by)] = &held.terms[..] else {
        return None;
    };
    if !is_trip(t, *term, level) {
        return None;
    }
    let turn = &-&held.literal / by;
    let next = &turn.floor() + &Q::ONE;
    Some(match (turn.is_whole(), below) {
        (true, true) if !by.is_negative() => vec![turn],
        (_, true) => vec![next],
        (true, false) => vec![turn, next],
        (false, false) => Vec::new(),
    })
}

/// The sum of `term` over a range of numbers, cut where a test of its own trip turns: between two cuts each test is settled.
/// How often a product is taken is then a number for each piece, and pieces where it is one number are one, so a product that
/// no test multiplies is not cut. A piece of as few trips as a loop that is written out is `written` out too. Nothing where
/// no test turns on numbers.
fn in_pieces(
    term: &Value,
    level: u64,
    (first, count): (&Value, &Value),
    sure: bool,
    written: bool,
) -> Option<Value> {
    let asked = table(|t| t.sum_of(at(term)).1.asked & bit(level) != 0);
    if !asked || !first.is_literal() || !count.is_literal() {
        return None;
    }
    let (start, count) = (literal(first), literal(count));
    if count.is_zero() || (count.is_negative() && !sure) {
        return None;
    }
    let end = &start + &count;
    let (low, high) = (start.clone().min(end.clone()), start.max(end));
    let tests: Vec<(u32, Vec<Q>)> = table(|t| {
        let mut found = BTreeMap::new();
        for sum in moving(t, term, level, |sum| {
            t.sum_of(sum).1.asked & bit(level) == 0
        }) {
            let mut open: Vec<u32> = t
                .sum_of(sum)
                .0
                .terms
                .iter()
                .map(|(term, _)| *term)
                .collect();
            while let Some(term) = open.pop() {
                for (node, _) in &t.term_of(term).0 {
                    if let Node::Whole(factors) = &t.node_of(*node).0 {
                        open.extend(factors.iter().map(|(term, _)| *term));
                    } else if let Some(turns) = turning(t, *node, level) {
                        found.insert(*node, turns);
                    }
                }
            }
        }
        found.into_iter().collect()
    });
    if tests.is_empty() || tests.len() > TURNS {
        return None;
    }
    let turns = tests.iter().flat_map(|(_, turns)| turns.iter().cloned());
    let within = turns.filter(|turn| low < *turn && *turn < high);
    let cuts: BTreeSet<Q> = within.chain([low.clone(), high.clone()]).collect();
    let cuts: Vec<Q> = cuts.into_iter().collect();
    // How often each product is taken from one cut to the next, and the numbers beside them.
    let pieces = cuts.len() - 1;
    let mut taken: BTreeMap<u32, Vec<Q>> = BTreeMap::new();
    let mut out = Adding::default();
    for at in 0..pieces {
        let from = table(|t| t.literal(cuts[at].clone()));
        let settled = tests.iter().map(|(node, _)| {
            let asked = table(|t| t.of_atom(*node));
            (
                *node,
                put(&asked, level, &from, level).as_whole() == Some(1),
            )
        });
        let mut put = Put {
            level,
            by: trip(level),
            own: level,
            done: Done::default(),
            settled: settled.collect(),
        };
        let piece = put.whole(term);
        let held = table(|t| t.of(&piece).clone());
        out.take(&one(), &(&held.literal * &(&cuts[at + 1] - &cuts[at])));
        for (term, by) in held.terms {
            taken.entry(term).or_insert_with(|| vec![Q::ZERO; pieces])[at] = by;
        }
    }
    for (term, often) in taken {
        let product = table(|t| t.one_term(term));
        let mut at = 0;
        while at < pieces {
            let until = (at..pieces)
                .find(|next| often[*next] != often[at])
                .unwrap_or(pieces);
            if !often[at].is_zero() {
                let (from, trips) = (cuts[at].clone(), &cuts[until] - &cuts[at]);
                let (from, trips) = table(|t| (t.literal(from), t.literal(trips)));
                let short = trips
                    .as_whole()
                    .filter(|trips| *trips <= table(|t| t.whole));
                match short.filter(|_| written) {
                    Some(trips) => (0..trips).for_each(|trip| {
                        let trip = from.plus(&Value::whole(trip));
                        out.take(&put(&product, level, &trip, level), &often[at]);
                    }),
                    None => out.take(
                        &summed_from(&product, level, &from, &trips, true, written),
                        &often[at],
                    ),
                }
            }
            at = until;
        }
    }
    let out = out.whole();
    Some(if count.is_negative() {
        out.negated()
    } else {
        out
    })
}

/// The sum of a part that no trip moves.
fn still(part: &Value, count: &Value, sure: bool) -> Value {
    match sure {
        true => symbol::times(count, part),
        false => folded(Fold::Terms, 0, &[*part, Value::whole(0), *count]),
    }
}

/// The sum of a part that the trip moves.
fn moved(part: &Value, level: u64, first: &Value, count: &Value, sure: bool) -> Value {
    let (found, own, first) = counted(&[*part], level, (first, count), true);
    let (lone, parts) = terms(&found[0]);
    let tested = asks(part, level);
    let mut out = Adding::default();
    out.take(&still(&one(), count, sure), &lone);
    for (by, part) in parts {
        // The new trip may make several parts of one, as of a product with a test that it turned. A part with no test is
        // counted in its own way.
        let part = match moves(&part, own) {
            false => still(&part, count, sure),
            true if tested && !asks(&part, own) => summed(&part, own, &first, count, sure),
            true if sure => {
                let upto = |upto: &Value| running(&part, own, upto);
                upto(&first.plus(count)).minus(&upto(&first))
            }
            true => folded(Fold::Terms, own, &[part, first, *count]),
        };
        out.take(&part, &by);
    }
    out.whole()
}

/// The sum of a counted part over the trips from nought to `upto`, less the trips from `upto` to nought where that is
/// below.
fn running(part: &Value, level: u64, upto: &Value) -> Value {
    if upto.is_zero() {
        return *upto;
    }
    folded(Fold::Sum, level, &[*part, *upto])
}

/// The product of `term` over `count` trips of the loop `level` from `first` on.
pub(super) fn multiplied(term: &Value, level: u64, first: &Value, count: &Value) -> Value {
    if !moves(term, level) {
        return folded(Fold::Product, 0, &[*term, Value::whole(0), *count]);
    }
    let (found, own, first) = counted(&[*term], level, (first, count), true);
    folded(Fold::Product, own, &[found[0], first, *count])
}

/// A loop around a fold: its number, its first trip and how many there are.
type Around = (u64, Value, Value);

/// The loops of the maximum `value` that stand straight in each other, from the outermost in, and the term of the innermost:
/// no trip of one moves the ends of another. Nothing where it is no maximum over trips there are never fewer of than none.
fn straight(value: &Value) -> Option<(Vec<Around>, Value)> {
    let (mut loops, mut term, mut around): (Vec<Around>, _, _) = (Vec::new(), *value, 0);
    while let Some((_, own, of)) = fold_of(&term, |fold| fold == Fold::Most(true)) {
        if (reads(&of[1]) | reads(&of[2]) | bit(own)) & around != 0 {
            break;
        }
        around |= bit(own);
        loops.push((own, of[1], of[2]));
        term = of[0];
    }
    (!loops.is_empty()).then_some((loops, term))
}

/// The maximum of `term` over `count` trips of the loop `level` from `first` on, as the operands of it. It goes to each
/// operand of the term by itself. `sure` says that there are no fewer trips than none.
pub(super) fn most_over(
    term: &Value,
    level: u64,
    first: &Value,
    count: &Value,
    sure: bool,
) -> Vec<Value> {
    let over = |term: &Value| -> Vec<Value> {
        if !moves(term, level) {
            return vec![folded(
                Fold::Most(sure),
                0,
                &[*term, Value::whole(0), *count],
            )];
        }
        let (found, own, first) = counted(&[*term], level, (first, count), true);
        let term = &found[0];
        if symbol::operands(term).len() > 1 {
            // The new trip made a maximum of it.
            return most_over(term, own, &first, count, sure);
        }
        vec![folded(Fold::Most(sure), own, &[*term, first, *count])]
    };
    symbol::operands(term).iter().flat_map(over).collect()
}

/// The maximum of `of`: what is one stands once, the largest literal alone, and folds over ranges that meet are one.
pub(super) fn most(of: Vec<Value>) -> Value {
    let (mut set, mut lone): (Vec<Value>, Option<Value>) = (Vec::new(), None);
    let mut take = |set: &mut Vec<Value>, value: Value| match value.is_literal() {
        true => {
            let larger = lone.is_none_or(|held| symbol::more(&value, &held));
            lone = if larger { Some(value) } else { lone };
        }
        false if set.iter().any(|held| held.word == value.word) => {}
        false => set.push(value),
    };
    for value in of.iter().flat_map(symbol::operands) {
        take(&mut set, value);
    }
    while let Some((gone, whole)) = met(&set) {
        set.retain(|value| !gone.contains(&value.word));
        for value in whole {
            take(&mut set, value);
        }
    }
    match (&set[..], lone) {
        ([], Some(lone)) => lone,
        ([one], None) => *one,
        _ => symbol::most(&set, lone),
    }
}

/// Two maxima of `set` that are one, over ranges that meet or overlap along one loop: the two, and what the whole is.
fn met(set: &[Value]) -> Option<([Word; 2], Vec<Value>)> {
    let boxes: Vec<(Value, Vec<Around>, Value)> = (set.iter())
        .filter_map(|value| straight(value).map(|(loops, term)| (*value, loops, term)))
        .collect();
    for (one, loops, term) in &boxes {
        for (other, others, other_term) in &boxes {
            if one.word == other.word || term.word != other_term.word || loops.len() != others.len()
            {
                continue;
            }
            let same = |a: &Around, b: &Around| a.1.word == b.1.word && a.2.word == b.2.word;
            let differ: Vec<usize> = (0..loops.len())
                .filter(|at| !same(&loops[*at], &others[*at]))
                .collect();
            let [along] = differ[..] else { continue };
            let ((_, first, count), (_, second, more)) = (&loops[along], &others[along]);
            // The second starts in the first or right behind it. A cell that both hold is the maximum of one value.
            let ends = [first.plus(count), second.plus(more)];
            let behind = second.minus(first).as_whole().is_some_and(|by| by >= 0);
            let count = match (
                ends[0].minus(second).as_whole(),
                ends[1].minus(&ends[0]).as_whole(),
            ) {
                (Some(0), _) => count.plus(more),
                (Some(left), Some(past)) if behind && left > 0 => match past <= 0 {
                    true => *count,
                    false => ends[1].minus(first),
                },
                _ => continue,
            };
            let mut loops = loops.clone();
            loops[along].2 = count;
            let whole = loops
                .iter()
                .rev()
                .fold(vec![*term], |held, (level, first, count)| {
                    let of = held.iter();
                    of.flat_map(|term| most_over(term, *level, first, count, true))
                        .collect()
                });
            return Some(([one.word, other.word], whole));
        }
    }
    None
}

/// What the folds of a loop hold behind `count` trips from `first` on, from what each starts from and what a trip makes of
/// it. Where each starts from what the same steps left behind the trips ahead, the two are one. `sure` says that there are
/// no fewer trips than none.
pub(super) fn carried(
    starts: &[Value],
    steps: &[Value],
    level: u64,
    ends: (&Value, &Value),
    sure: bool,
) -> Vec<Value> {
    carried_on(starts, steps, level, ends, sure).0
}

/// [`carried`], and whether the folds went on from where the same steps had left them.
pub(super) fn carried_on(
    starts: &[Value],
    steps: &[Value],
    level: u64,
    (first, count): (&Value, &Value),
    sure: bool,
) -> (Vec<Value>, bool) {
    let (steps, own, mut first) = counted(steps, level, (first, count), false);
    let (mut count, mut starts) = (*count, starts.to_vec());
    let mut on = false;
    // A step that does not read the trip is the same from any trip on.
    let next = trip(own).plus(&one());
    let still = steps
        .iter()
        .all(|step| put(step, own, &next, own).word == step.word);
    if still {
        first = Value::whole(0);
    }
    let made = |starts: &[Value], first: &Value, count: &Value, at: usize| {
        let turns = starts
            .iter()
            .zip(&steps)
            .flat_map(|(start, step)| [*start, *step]);
        let of: Vec<Value> = [*count, *first].into_iter().chain(turns).collect();
        folded(Fold::Carried(at as u64, sure), own, &of)
    };
    while let Some((_, _, of)) = fold_of(&starts[0], |fold| fold == Fold::Carried(0, true)) {
        let (ahead, from) = (of[0], of[1]);
        let old = in_turn(&of[2..]).0;
        let whole = sure
            && (starts.iter().enumerate())
                .all(|(at, start)| start.word == made(&old, &from, &ahead, at).word);
        if old.len() != starts.len() || !whole || !(still || from.plus(&ahead).word == first.word) {
            break;
        }
        (first, count, starts) = (from, ahead.plus(&count), old);
        on = true;
    }
    let folds = 0..starts.len();
    (
        folds.map(|at| made(&starts, &first, &count, at)).collect(),
        on,
    )
}

#[cfg(test)]
mod tests {
    use crate::fingerprint::{Buffers, Cells, Kernel, labelled};
    use crate::text::parse_body;

    /// The key of `text`, as its text, with a loop of at most `whole` trips run whole.
    fn text(of: &str, whole: i64) -> String {
        let body = parse_body(of).unwrap_or_else(|why| panic!("{why}:\n{of}"));
        let none = Buffers::new();
        let kernel = Kernel {
            whole,
            ..Kernel::of(&body, &none, 1_000_000, Cells::Free)
        };
        labelled(kernel)
            .unwrap_or_else(|why| panic!("{why}:\n{of}"))
            .text
    }

    fn key(of: &str) -> String {
        text(of, 8)
    }

    fn part(op: &str, s: &str, (from, to): (&str, &str), at: &str) -> String {
        format!(
            "for k in {from}..{to}:\n  a = load A[{at}]\n  b = load B[{at}]\n  p = a * b\n  {s} <- {op}({s}, p) over k\n"
        )
    }

    /// One fold in the ways that a loop can be written: shifted, turned, cut and both. A cut that leaves a trip out is
    /// another kernel, and so is one that takes a trip twice, but for a maximum.
    #[test]
    fn a_fold_is_one_however_its_loop_is_written() {
        for op in ["add", "maximum", "minimum"] {
            let one =
                |range: (&str, &str), at: &str| key(&(part(op, "s", range, at) + "O[0] = s\n"));
            let sized = one(("0", "N"), "k");
            assert_eq!(sized, one(("3", "N + 3"), "k - 3"));
            assert_eq!(sized, one(("0", "N"), "N - 1 - k"));
            assert_eq!(sized, one(("M", "N + M"), "k - M"));
            assert_ne!(sized, one(("0", "N"), "k + 1"));
            assert_ne!(sized, one(("0", "N + 1"), "k"));
            let whole = one(("0", "40"), "k");
            let cut = |one: (&str, &str), other: (&str, &str), at: &str| {
                let parts = part(op, "s", one, "k") + &part(op, "t", other, at);
                key(&(parts + &format!("z = {op}(s, t)\nO[0] = z\n")))
            };
            assert_eq!(whole, cut(("0", "13"), ("13", "40"), "k"));
            assert_eq!(whole, cut(("0", "13"), ("0", "27"), "k + 13"));
            assert_eq!(whole, cut(("0", "13"), ("0", "27"), "39 - k"));
            assert_ne!(whole, cut(("0", "13"), ("14", "40"), "k"));
            assert_ne!(whole, cut(("0", "13"), ("13", "40"), "39 - k"));
            assert_eq!(op != "add", whole == cut(("0", "14"), ("13", "40"), "k"));
            // At a size, where each part has trips at every size.
            let sizes = one(("0", "N + M"), "k");
            assert_eq!(sizes, cut(("0", "N"), ("N", "N + M"), "k"));
            assert_ne!(sizes, cut(("0", "N"), ("M", "N + M"), "k"));
        }
    }

    /// A term that is one with its trip turned has two ways to count it, and the parts of a loop take the same one.
    #[test]
    fn a_term_that_is_one_both_ways_is_counted_from_its_lower_end() {
        let sum = |(s, from, to): (&str, usize, usize), one: &str, other: &str| {
            format!(
                "for k in {from}..{to}:\n  a = load A[{one}]\n  b = load A[{other}]\n  p = a * b\n  {s} <- add({s}, p) over k\n"
            )
        };
        let whole = key(&(sum(("s", 0, 20), "k", "111 - k") + "O[0] = s\n"));
        assert_eq!(
            whole,
            key(&(sum(("s", 0, 20), "19 - k", "92 + k") + "O[0] = s\n"))
        );
        let parts = sum(("s", 0, 9), "k", "111 - k") + &sum(("t", 9, 20), "k", "111 - k");
        assert_eq!(whole, key(&(parts + "z = s + t\nO[0] = z\n")));
    }

    /// Where a loop may have no trip at some size, two of them are no one loop: `0..N` and `N..9` take more than `0..9`
    /// where `N` is ten.
    #[test]
    fn a_loop_that_may_have_no_trip_is_not_joined() {
        for op in ["add", "maximum"] {
            let parts = part(op, "s", ("0", "N"), "k") + &part(op, "t", ("N", "9"), "k");
            let cut = key(&(parts + &format!("z = {op}(s, t)\nO[0] = z\n")));
            assert_ne!(cut, key(&(part(op, "s", ("0", "9"), "k") + "O[0] = s\n")));
        }
        let state = |range: &str, seed: &str| {
            format!(
                "for k in {range}{seed}:\n  x = load X[k]\n  p = s * x\n  q = p + x\n  s <- add(s, q) over k\n"
            )
        };
        for (one, other, whole) in [("0..N", "N..9", "0..9"), ("N..9", "9..12", "N..12")] {
            let cut = state(one, "") + &state(other, " seed=false") + "O[0] = s\n";
            assert_ne!(key(&cut), key(&(state(whole, "") + "O[0] = s\n")));
        }
    }

    /// A place that reads the trip inside a quotient knows its start only up to the divisor, so another place says where
    /// the loop starts. The nest of the digits, and the loop turned, are one kernel with the loop.
    #[test]
    fn a_start_is_not_read_inside_a_digit() {
        for op in ["add", "maximum"] {
            let one = |at: &str| {
                let place = format!("({at}) // 16, ({at}) % 16");
                key(&(part(op, "s", ("0", "16 * N"), &place) + "O[0] = s\n"))
            };
            assert_eq!(one("k"), one("16 * N - 1 - k"));
            assert_ne!(one("k"), one("k + 1"));
        }
        let beside = |at: &str| {
            key(&format!(
                "for k in 0..40:\n  a = load A[({at}) % 7]\n  b = load B[{at}]\n  p = a * b\n  s <- add(s, p) over k\nO[0] = s\n"
            ))
        };
        assert_eq!(beside("k"), beside("39 - k"));
    }

    /// Two loops changed over are one kernel that the key tells apart: no rule brings them together. Where the two places are
    /// changed over too it is another kernel.
    #[test]
    fn two_loops_changed_over_are_a_match_lost() {
        let nest = |outer: &str, inner: &str| {
            key(&format!(
                "for {outer}:\n  for {inner}:\n    x = load X[i, j]\n    s <- add(s, x) over {}\n  t <- add(t, s) over {}\nO[0] = t\n",
                &inner[..1],
                &outer[..1]
            ))
        };
        assert_ne!(
            nest("i in 0..30", "j in 0..20"),
            nest("j in 0..20", "i in 0..30")
        );
        assert_ne!(
            nest("i in 0..30", "j in 0..20"),
            nest("i in 0..20", "j in 0..30")
        );
    }

    /// No two loops of one nest share a number: a sum over a nest of three says which trip stands at which place.
    #[test]
    fn the_loops_of_a_nest_share_no_number() {
        let of = |place: &str| {
            key(&format!(
                "for a in 0..12:\n  y = load Y[a]\n  for b in 0..12:\n    for c in 0..12:\n      x = load X[{place}]\n      v = x * x\n      s <- add(s, v) over c\n    t <- add(t, s) over b\n  u = t * y\n  r <- add(r, u) over a\nO[0] = r\n"
            ))
        };
        let keys = [
            "a, b, c", "b, a, c", "b, c, a", "a, a, c", "a, b, b", "b, b, c",
        ]
        .map(of);
        for (at, key) in keys.iter().enumerate() {
            assert!(!keys[..at].contains(key), "{at}");
        }
    }

    /// A kernel written out may hold a sum in a sum many times over: forty have a key, and say which trip stands where.
    #[test]
    fn loops_far_inside_each_other_have_a_key() {
        let of = |place: &str| {
            let mut text = String::new();
            for at in 0..40 {
                text += &format!("{}for i{at} in 0..12:\n", "  ".repeat(at));
            }
            text += &format!("{}s40 = load X[{place}]\n", "  ".repeat(40));
            for at in (0..40).rev() {
                let (tab, from) = ("  ".repeat(at + 1), at + 1);
                text += &format!("{tab}y{at} = load Y[i{at}]\n{tab}v{at} = y{at} * s{from}\n");
                text += &format!("{tab}s{at} <- add(s{at}, v{at}) over i{at}\n");
            }
            key(&(text + "O[0] = s0\n"))
        };
        assert_ne!(of("i0, i39"), of("i39, i0"));
    }

    /// A fold that its own loop reads goes on where the state before it stopped, in order only.
    #[test]
    fn a_state_goes_on_where_it_stopped() {
        let state = |(from, to): (&str, &str), at: &str, seed: &str| {
            format!(
                "for k in {from}..{to}{seed}:\n  x = load X[{at}]\n  y = load Y[{at}]\n  p = s * x\n  q = p + y\n  s <- add(s, q) over k\n"
            )
        };
        let whole = key(&(state(("0", "100"), "k", "") + "O[0] = s\n"));
        let cut = |from: &str, at: &str| {
            let on = state((from, "100"), at, " seed=false");
            key(&(state(("0", "40"), "k", "") + &on + "O[0] = s\n"))
        };
        assert_eq!(whole, cut("40", "k"));
        assert_ne!(whole, cut("41", "k"));
        assert_ne!(whole, cut("40", "139 - k"));
        assert_eq!(
            whole,
            key(&(state(("7", "107"), "k - 7", "") + "O[0] = s\n"))
        );
        assert_ne!(
            whole,
            key(&(state(("0", "100"), "99 - k", "") + "O[0] = s\n"))
        );
    }

    /// What a loop does with its folds, where it is easily lost: which loop a sum is over, an update that names another loop,
    /// a fold that takes in itself, a second operation, and a start in every trip.
    #[test]
    fn a_loop_says_all_it_does_with_its_folds() {
        let map = |of: &str| {
            format!(
                "for k in 0..40:\n  for d in 0..20 seed=false:\n    v = load V[k, d]\n    w = {of}(v)\n    s <- add(s, w) over k\nO[0] = s\n"
            )
        };
        let start = "s = load X[0]\n";
        let itself =
            format!("{start}for a in 0..12 seed=false:\n  s <- add(s, s) over a\nO[0] = s\n");
        let twice = |one: &str, two: &str| {
            format!(
                "for a in 0..12:\n  x = load X[a]\n  y = load Y[a]\n  s <- {one}(s, x) over a\n  s <- {two}(s, y) over a\nO[0] = s\n"
            )
        };
        let inner = |seed: &str| {
            format!(
                "w = load W[0]\nfor a in 0..12:\n  for b in 0..10{seed}:\n    x = load X[b]\n    s <- add(s, x) over b\n  s <- add(s, w) over a\nO[0] = s\n"
            )
        };
        let sum = |inner: &str, outer: &str| {
            format!(
                "for b in 0..12:\n  for c in 0..12:\n    h = load H[b, c]\n    s <- add(s, h) over c\n  k = load K[b]\n  for a in 0..12:\n    f = load F[a]\n    g = load K[a]\n    v = f + {inner}\n    t <- add(t, v) over a\n  w = t + {outer}\n  z <- add(z, w) over b\nO[0] = z\n"
            )
        };
        for (one, two) in [
            (map("exp"), map("sin")),
            (itself, format!("{start}O[0] = s\n")),
            (twice("add", "maximum"), twice("add", "add")),
            (twice("add", "maximum"), twice("maximum", "add")),
            (inner(""), inner(" seed=false")),
            (sum("s", "k"), sum("g", "s")),
        ] {
            for whole in [1, 8] {
                assert_ne!(text(&one, whole), text(&two, whole), "{one}and\n{two}");
            }
        }
    }

    /// A term that the trip does not move comes out of a sum, though another beside it moves.
    #[test]
    fn a_still_term_comes_out_of_a_sum() {
        let fold = |term: &str, last: &str| {
            key(&format!(
                "c = load C[0]\nfor i in 0..12:\n  x = load X[i]\n  v = {term}\n  t <- add(t, v) over i\nz = {last}\nO[0] = z\n"
            ))
        };
        assert_eq!(fold("x + c", "t * 1.0"), fold("x * 1.0", "12.0 * c + t"));
        assert_ne!(fold("x * c", "t * 1.0"), fold("x * 1.0", "t * c"));
    }

    /// The number that each term of a sum of whole numbers has beside it comes out of the sum, since a type of 32 bits or
    /// more does not round. A sum of 8 bits is wrapped, and what is added to it in a wider type stands behind the wrap.
    #[test]
    fn a_number_comes_out_of_a_sum_of_whole_numbers() {
        let of = |dtype: &str, wide: &str, term: &str, last: &str| {
            key(&format!(
                "for i in 0..4:\n  for k in 0..256:\n    {dtype} x = load X[i, k]\n    {dtype} v = {term}\n    {dtype} s <- add(s, v) over k\n  {wide} s2 = copy(s)\n  {wide} w = {last}\n  O[i] = w\n"
            ))
        };
        for dtype in ["i64", "i32"] {
            let within = of(dtype, dtype, "x + 8", "copy(s2)");
            assert_eq!(within, of(dtype, dtype, "copy(x)", "s2 + 2048"), "{dtype}");
            assert_ne!(within, of(dtype, dtype, "copy(x)", "s2 + 2047"), "{dtype}");
        }
        assert_ne!(
            of("u8", "i32", "x + 1", "copy(s2)"),
            of("u8", "i32", "copy(x)", "s2 + 256")
        );
    }

    /// Which side a test is asked from says nothing, so a loop turned is one kernel though an index has a test of its trip.
    #[test]
    fn a_loop_with_a_test_in_an_index_is_one_when_it_is_turned() {
        for op in ["add", "maximum"] {
            let of = |one: &str, other: &str| {
                key(&format!(
                    "for i in 0..16:\n  for k in 0..64:\n    x = load X[{one}]\n    y = load Y[{other}]\n    v = x * y\n    s <- {op}(s, v) over k\n  O[i] = s\n"
                ))
            };
            let first = of("k", "k < 32 ? 31 - k : 0");
            assert_eq!(first, of("63 - k", "k < 32 ? 0 : k - 32"), "{op}");
            // The test turns at another trip, the arms change places, and one of the two loads is not turned.
            for (one, other) in [
                ("63 - k", "k < 33 ? 0 : k - 32"),
                ("63 - k", "k < 32 ? k - 32 : 0"),
                ("k", "k < 32 ? 0 : k - 32"),
                ("62 - k", "k < 32 ? 0 : k - 32"),
            ] {
                assert_ne!(first, of(one, other), "{op} {one} {other}");
            }
            let equal = of("k", "k == 5 ? 1 : 0");
            assert_eq!(equal, of("63 - k", "k == 58 ? 1 : 0"), "{op}");
            assert_ne!(equal, of("63 - k", "k == 57 ? 1 : 0"), "{op}");
        }
    }

    /// A choice between whole numbers of trips is multiplied out, so a choice in a choice is one whichever is asked first, and
    /// a choice asked twice is asked once.
    #[test]
    fn a_choice_in_a_choice_of_whole_numbers_has_no_order() {
        let of = |place: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    x = load X[{place}]\n    O[a, b] = x\n"
            ))
        };
        let same = |one: &str, other: &str| assert_eq!(of(one), of(other), "{one}, {other}");
        let apart = |one: &str, other: &str| assert_ne!(of(one), of(other), "{one}, {other}");
        let one = "b < 24 ? (b < 8 ? 0 : b) : 0";
        same(one, "b < 8 ? 0 : (b < 24 ? b : 0)");
        apart(one, "b < 8 ? 0 : (b < 25 ? b : 0)");
        apart(one, "b < 8 ? b : (b < 24 ? 0 : b)");
        apart(one, "b < 24 ? (b < 8 ? 1 : b) : 0");
        same("2 * (b < 8 ? a : 3)", "b < 8 ? 2 * a : 6");
        apart("2 * (b < 8 ? a : 3)", "b < 8 ? 2 * a : 3");
        same("(b < 8 ? a : 0) + (b < 8 ? 0 : b)", "b < 8 ? a : b");
        same("b < 8 ? (b < 8 ? a : b) : 1", "b < 8 ? a : 1");
        // A choice by a loaded number is multiplied out too, and one between loaded numbers is no such number.
        let loaded = |value: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    i32 k = load K[b]\n    x = load X[{value}]\n    O[a, b] = x\n"
            ))
        };
        assert_eq!(
            loaded("k < 9 ? (b < 8 ? 0 : b) : 0"),
            loaded("b < 8 ? 0 : (k < 9 ? b : 0)")
        );
        assert_ne!(
            loaded("k < 9 ? (b < 8 ? 0 : b) : 0"),
            loaded("b < 8 ? 0 : (k <= 9 ? b : 0)")
        );
        // The loop turned.
        let sum = |place: &str| {
            key(&format!(
                "for k in 0..64:\n  x = load X[{place}]\n  s <- add(s, x) over k\nO[0] = s\n"
            ))
        };
        assert_eq!(sum("k < 32 ? 31 - k : k"), sum("k < 32 ? 63 - k : k - 32"));
        assert_ne!(sum("k < 32 ? 31 - k : k"), sum("k < 32 ? 63 - k : k - 31"));
    }

    /// A choice between two values is told by its answers: so it is one with the opposite choice, one with a choice that is
    /// asked first, and goes through a product. The arms are as they are: a rounding, or a sum in one, is not taken apart.
    #[test]
    fn a_choice_between_values_is_told_by_its_answers() {
        let of = |value: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    x = load X[a, b]\n    y = load Y[a, b]\n    z = load Z[a, b]\n    v = {value}\n    O[a, b] = v\n"
            ))
        };
        let same = |one: &str, other: &str| assert_eq!(of(one), of(other), "{one}, {other}");
        let apart = |one: &str, other: &str| assert_ne!(of(one), of(other), "{one}, {other}");
        for test in ["b < 32", "z < x", "x == z"] {
            let one = format!("({test} ? x : y) * z");
            same(&one, &format!("{test} ? x * z : y * z"));
            apart(&one, &format!("{test} ? x * z : y"));
            same(
                &format!("({test} ? x : 0.0) + ({test} ? 0.0 : y)"),
                &format!("{test} ? x : y"),
            );
            // A product of sums is one still, in an arm and beside a choice.
            let sum = format!("({test} ? x : 0.0) * (y + z)");
            same(&sum, &format!("{test} ? x * (y + z) : 0.0"));
            apart(&sum, &format!("{test} ? x * y + x * z : 0.0"));
            apart(
                &format!("exp({test} ? x : y)"),
                &format!("{test} ? exp(x) : y"),
            );
            same(
                &format!("a < 9 ? ({test} ? x : y) : z"),
                &format!("{test} ? (a < 9 ? x : z) : (a < 9 ? y : z)"),
            );
        }
        // The loop turned.
        let sum = |place: &str, one: &str, other: &str| {
            key(&format!(
                "p = load P[0]\nq = load Q[0]\nfor k in 0..64:\n  x = load X[{place}]\n  w = k < 32 ? {one} : {other}\n  v = x * w\n  s <- add(s, v) over k\nO[0] = s\n"
            ))
        };
        assert_eq!(sum("k", "p", "q"), sum("63 - k", "q", "p"));
        assert_ne!(sum("k", "p + q", "q"), sum("63 - k", "p + q", "q"));
        assert_eq!(sum("k", "p + q", "q"), sum("63 - k", "q", "p + q"));
        // The two buffers are alike but for the side, and each is told from the other by the places it is read at.
        assert_ne!(sum("k", "p", "0.0"), sum("k + 32", "p", "0.0"));
    }

    /// A sum over numbers is cut where a test of its own trip turns, so a choice by the trip is the loops of its answers. A
    /// test that turns outside the range is settled, and a product that no test multiplies is not cut.
    #[test]
    fn a_sum_is_cut_where_a_test_of_its_trip_turns() {
        let sum = |(s, from, to): (&str, i64, i64), term: &str| {
            format!(
                "  for k in {from}..{to}:\n    x = load X[i, k]\n    y = load Y[i, k]\n    z = load Z[i]\n    v{s} = {term}\n    {s} <- add({s}, v{s}) over k\n"
            )
        };
        let of = |loops: &str, last: &str| {
            key(&format!(
                "for i in 0..16:\n{loops}  w = {last}\n  O[i] = w\n"
            ))
        };
        let one = |ends: (i64, i64), term: &str| of(&sum(("s", ends.0, ends.1), term), "copy(s)");
        let two = |cut: i64, first: &str, second: &str| {
            let loops = sum(("s", 0, cut), first) + &sum(("t", cut, 80), second);
            of(&loops, "s + t")
        };
        assert_eq!(one((0, 80), "k < 73 ? x : 0.0"), one((0, 73), "copy(x)"));
        assert_ne!(one((0, 80), "k < 73 ? x : 0.0"), one((0, 74), "copy(x)"));
        assert_ne!(one((0, 80), "k < 73 ? x : 0.0"), one((0, 80), "copy(x)"));
        for cut in [3, 8, 9, 40, 73, 79] {
            let (test, other) = (format!("k < {cut} ? x : y"), format!("k >= {cut} ? y : x"));
            let either = one((0, 80), &test);
            assert_eq!(either, two(cut, "copy(x)", "copy(y)"), "{cut}");
            assert_eq!(either, one((0, 80), &other), "{cut}");
            assert_ne!(either, two(cut, "x * z", "copy(y)"), "{cut}");
            assert_ne!(either, two(cut + 1, "copy(x)", "copy(y)"), "{cut}");
            // Inside an operation, and beside what no test asks.
            assert_eq!(
                one((0, 80), &format!("exp({test}) * z")),
                two(cut, "exp(x) * z", "exp(y) * z"),
                "{cut}"
            );
            assert_eq!(
                one((0, 80), &format!("(k < {cut} ? x : 0.0) + y")),
                of(
                    &(sum(("s", 0, cut), "copy(x)") + &sum(("t", 0, 80), "copy(y)")),
                    "s + t"
                ),
                "{cut}"
            );
        }
        // A test of one trip, and tests that turn at the ends and behind them.
        let at = |test: &str| one((0, 80), &format!("{test} ? x : 0.0"));
        assert_eq!(at("k == 5"), at("k == 5"));
        assert_ne!(at("k == 5"), at("k == 6"));
        assert_ne!(at("k == 5"), at("k < 6"));
        assert_eq!(at("k < 80"), one((0, 80), "copy(x)"));
        assert_ne!(at("k < 79"), one((0, 80), "copy(x)"));
        assert_eq!(at("k < 90"), one((0, 80), "copy(x)"));
        assert_eq!(at("2 * k < 61"), at("k < 31"));
        assert_ne!(at("2 * k < 61"), at("k < 30"));
        // A range that starts elsewhere, and a test of the trip around as well.
        assert_eq!(one((20, 80), "k < 40 ? x : 0.0"), one((20, 40), "copy(x)"));
        assert_ne!(one((20, 80), "k < 40 ? x : 0.0"), one((0, 40), "copy(x)"));
        assert_ne!(at("k < i + 20"), at("k < 20"));
        assert_ne!(at("k < i + 20"), at("k < i + 21"));
    }

    /// A test of a choice of whole numbers is the choice of the tests, so one that stands under the test of the choice reads
    /// the one arm.
    #[test]
    fn a_test_of_a_choice_is_the_choice_of_the_tests() {
        let of = |test: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    x = load X[a]\n    y = load Y[a, b]\n    z = load Z[b]\n    v = {test} ? x : y\n    w = b < 32 ? v : z\n    O[a, b] = w\n"
            ))
        };
        assert_eq!(of("(b < 32 ? b : 0) < 16"), of("b < 16"));
        assert_ne!(of("(b < 32 ? b : 0) < 16"), of("b < 17"));
        assert_ne!(of("(b < 31 ? b : 0) < 16"), of("b < 16"));
        assert_ne!(of("(b < 32 ? 0 : b) < 16"), of("b < 16"));
        assert_eq!(of("(b < 32 ? b : 0) == 7"), of("b == 7"));
        assert_ne!(of("(b < 32 ? b : 0) == 0"), of("b == 7"));
        assert_eq!(of("(b < 9 ? b : a) < 16"), of("(b >= 9 ? a : b) < 16"));
        assert_ne!(of("(b < 9 ? b : a) < 16"), of("(b < 9 ? a : b) < 16"));
    }

    /// A test and one less a test are one or nought, which every type holds: nothing is rounded.
    #[test]
    fn one_less_a_test_is_the_opposite_test_at_every_type() {
        let of = |lines: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    x = load X[a, b]\n    y = load Y[a, b]\n{lines}    O[a, b] = w\n"
            ))
        };
        let taken = |from: &str, dtype: &str, test: &str| {
            of(&format!(
                "    let i32 c = {from}\n    bool t = {test}\n    {dtype} u = c - t\n    f32 w = u\n"
            ))
        };
        let plain = |test: &str| of(&format!("    bool t = {test}\n    f32 w = t\n"));
        for dtype in ["bool", "i32", "f16", "f32"] {
            assert_eq!(taken("1", dtype, "x == y"), plain("x != y"), "{dtype}");
            assert_ne!(taken("1", dtype, "x == y"), plain("x == y"), "{dtype}");
            assert_ne!(taken("1", dtype, "x < y"), plain("x != y"), "{dtype}");
        }
        // Two less a test is no test: a bool of it is one.
        assert_ne!(taken("2", "bool", "x == y"), plain("x != y"));
        assert_ne!(taken("2", "i32", "x == y"), plain("x != y"));
    }

    /// Of two tests of one line one says the other, or that it does not hold.
    #[test]
    fn a_test_that_another_one_settles_is_not_asked() {
        let of = |first: &str, second: &str| {
            key(&format!(
                "for a in 0..64:\n  for b in 0..64:\n    x = load X[a, b]\n    y = load Y[a, b]\n    v = {first} ? x : y\n    w = {second} ? v : y\n    O[a, b] = w\n"
            ))
        };
        let never = of("a < 0", "a < b");
        for (first, second) in [
            ("b < a", "a < b"),
            ("b <= a", "a < b"),
            ("b < 9", "b >= 9"),
            ("b < a", "a + 3 < b"),
            ("a == b", "a < b"),
            ("2 * a == 2 * b + 4", "a < b + 2"),
            ("b == 5", "b == 6"),
        ] {
            assert_eq!(of(first, second), never, "{first} {second}");
        }
        assert_eq!(of("b < 9", "b < 7"), of("b < 7", "b < 8"));
        assert_ne!(of("b < 9", "b < 7"), of("b < 8", "b < 8"));
        assert_eq!(of("a < b + 2", "a < b"), of("a < b", "a <= b"));
        assert_eq!(of("a == b", "a <= b"), of("a == b", "b < a + 3"));
        assert_ne!(of("a == b", "a <= b"), of("a == b + 1", "a <= b + 1"));
        for (first, second) in [
            ("b <= a", "a <= b"),
            ("b < 10", "b >= 9"),
            ("b < a", "a < b + 2"),
            ("b < 2 * a", "a < b"),
            ("a == b", "a <= b"),
            ("a == b + 1", "b < a"),
        ] {
            assert_ne!(of(first, second), never, "{first} {second}");
        }
    }

    /// "And" and "or" ask of each side whether it is nought, so of a loaded value they read that and not the value.
    #[test]
    fn a_value_read_as_a_truth_value_is_one_or_nought() {
        let of = |lines: &str| {
            key(&format!(
                "for a in 0..64:\n  f32 x = load X[a]\n  f32 y = load Y[a]\n  bool c = x < y\n{lines}  O[a] = w\n"
            ))
        };
        let read = |test: &str| of(&format!("  bool t = {test}\n  f32 w = where(t, y, 0.0)\n"));
        assert_ne!(
            read("c && x"),
            of("  f32 p = x * y\n  f32 w = where(c, p, 0.0)\n")
        );
        assert_ne!(read("x && y"), of("  f32 p = x * y\n  f32 w = p * y\n"));
        assert_ne!(
            read("c || x"),
            of("  f32 p = x * y\n  f32 w = where(c, y, p)\n")
        );
        let truth = |of: &str| of.replace('d', "(x != 0.0)");
        for test in ["c && d", "c || d", "d && d"] {
            assert_eq!(read(&test.replace('d', "x")), read(&truth(test)), "{test}");
        }
        assert_eq!(read("x && x"), read("x != 0.0"));
        assert_ne!(read("c && x"), read("c || x"));
    }
}
