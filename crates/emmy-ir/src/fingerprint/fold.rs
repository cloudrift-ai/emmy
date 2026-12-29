//! PROTOTYPE for an experiment, not for a merge: one form for the atoms that a loop of a fold makes.
//!
//! A body is a value that reads the trip of its loop, so it can be read at another trip: [`Put`] puts a value in the
//! place of the trip and applies the laws again. With that a sum over a range is two running sums from nought,
//! `S(upto) - S(from)`, and the cut of a loop falls out of the sum by itself. The trip is counted so that one place
//! of the body reads it bare, forward, which settles where a loop starts and which way it runs.

use std::cell::Cell;
use std::collections::HashMap;

use num_traits::{One, Signed, ToPrimitive, Zero};

use super::model::{Code, Model, Value};
use super::symbol::{self, CELL, CELLS, Node, Q, SIZE, TRIP, at, table};

/// The most trips that are written out.
const SHORT: i64 = 8;
/// The trips of loops that are changed over take numbers from here on for as long as that takes.
const TURN: u64 = 32;

thread_local! {
    static RULES: Cell<Rules> = const { Cell::new(Rules::NONE) };
    static CHANGING: Cell<bool> = const { Cell::new(false) };
    static SETTLING: Cell<bool> = const { Cell::new(false) };
    /// How many loops around this one are being read in digits.
    static DIGITS: Cell<u64> = const { Cell::new(0) };
}

/// Which rules there are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// A sum over a range is a difference of two from nought, a maximum over two that meet is one, and so is a
    /// recurrence.
    pub cut: bool,
    /// The trip is counted from where some place of the body reads it bare.
    pub shift: bool,
    /// And runs the way that place reads it.
    pub turn: bool,
    /// A few trips at the end of a range are terms by themselves.
    pub short: bool,
    /// Two loops, one straight in the other, stand in one order.
    pub change: bool,
    /// A loop whose body reads its trip in digits is a loop for each digit.
    pub digits: bool,
}

impl Rules {
    pub const NONE: Rules = Rules {
        cut: false,
        shift: false,
        turn: false,
        short: false,
        change: false,
        digits: false,
    };

    pub fn any(&self) -> bool {
        *self != Rules::NONE
    }
}

pub(super) fn set(rules: Rules) {
    RULES.set(rules);
}

pub(super) fn on() -> bool {
    symbol::on() && RULES.get().any()
}

/// How many numbers a loop leaves to the digits of the one inside it.
pub(super) fn spared() -> u64 {
    if RULES.get().digits { 2 } else { 0 }
}

fn code() -> u64 {
    Code::of("sum over trips").0
}

fn most_code() -> u64 {
    Code::of("most over trips").0
}

fn trip(level: u64) -> Value {
    Value::free(TRIP, &[level])
}

fn one() -> Value {
    Value::whole(1)
}

fn times(x: &Value, y: &Value) -> Value {
    Model::default().times(x, y)
}

fn by_q(value: &Value, by: &Q) -> Value {
    table(|t| symbol::by_number(t, value, by))
}

fn literal(of: &Value) -> Q {
    table(|t| t.of(of).literal.clone())
}

fn q_whole(q: &Q) -> Value {
    table(|t| t.literal(q.clone()))
}

fn hash(value: &Value) -> [u64; 2] {
    [value.word[0], value.word[1]]
}

fn reads_of(value: &Value) -> u64 {
    table(|t| t.sums[at(value) as usize].1.reads)
}

/// The terms of `value`, each with how often it is taken, and its literal.
fn terms(value: &Value) -> (Q, Vec<(Q, Value)>) {
    table(|t| {
        let held = t.of(value).clone();
        let terms = held.terms.into_iter().map(|(term, by)| {
            let sum = t.sum(Q::zero(), vec![(term, Q::one())]);
            (by, t.value(sum))
        });
        (held.literal, terms.collect())
    })
}

/// The node `value` is, where it is one and nothing else.
fn single(value: &Value) -> Option<u32> {
    table(
        |t| match (&t.of(value).terms[..], t.of(value).literal.is_zero()) {
            ([(term, by)], true) if by.is_one() => match &t.terms[*term as usize].0[..] {
                [(node, 1)] => Some(*node),
                _ => None,
            },
            _ => None,
        },
    )
}

/// The operands of the fold `code` that `value` is.
fn fold_of(value: &Value, code: u64) -> Option<Vec<Value>> {
    let node = single(value)?;
    table(|t| match &t.nodes[node as usize].0 {
        Node::Op(held, of) if *held == code => Some(of.iter().map(|of| t.value(*of)).collect()),
        _ => None,
    })
}

/// A value put in the place of the trip of one loop.
struct Put {
    level: u64,
    by: Value,
    /// Where `by` is a number of these and a last digit: how many, the trip of the others, and the last digit.
    digit: Option<(i64, Value, Value)>,
    sums: HashMap<u32, Value>,
    nodes: HashMap<u32, Value>,
}

/// `value` with `by` for the trip of the loop that took the number `level`.
fn put(value: &Value, level: u64, by: &Value) -> Value {
    let key = [at(value).into(), level, at(by).into(), how(), 0, 0];
    once(key, || put_in(value, level, by))
}

/// What is under way, which a sum is folded by.
fn how() -> u64 {
    u64::from(CHANGING.get()) + 2 * u64::from(SETTLING.get()) + 4 * DIGITS.get()
}

/// `work`, done once for `key`: what it works out follows from that and from the rules.
fn once(key: [u64; 6], work: impl FnOnce() -> Value) -> Value {
    if let Some(held) = table(|t| t.folds.get(&key).copied()) {
        return held;
    }
    let found = work();
    table(|t| t.folds.insert(key, found));
    found
}

fn put_in(value: &Value, level: u64, by: &Value) -> Value {
    let mut put = Put {
        level,
        by: *by,
        digit: None,
        sums: HashMap::new(),
        nodes: HashMap::new(),
    };
    put.sum(at(value))
}

/// The bits of the numbers that `reads` says.
fn bit(level: u64) -> u64 {
    1 << level.min(63)
}

impl Put {
    fn sum(&mut self, sum: u32) -> Value {
        if let Some(held) = self.sums.get(&sum) {
            return *held;
        }
        let (held, known) = table(|t| t.sums[sum as usize].clone());
        if known.reads & bit(self.level) == 0 {
            return table(|t| t.value(sum));
        }
        let mut out = q_whole(&held.literal);
        for (term, by) in &held.terms {
            let term = self.term(*term);
            out = out.plus(&by_q(&term, by));
        }
        self.sums.insert(sum, out);
        out
    }

    fn term(&mut self, term: u32) -> Value {
        let (factors, known) = table(|t| t.terms[term as usize].clone());
        if known.reads & bit(self.level) == 0 {
            return table(|t| {
                let sum = t.sum(Q::zero(), vec![(term, Q::one())]);
                t.value(sum)
            });
        }
        let mut out = one();
        // A test that the new trip turned round: `(1 - test) * x` is `x - test * x`, as a choice is held.
        let mut turned: Vec<Value> = Vec::new();
        for (node, count) in factors {
            let value = self.node(node);
            let test =
                table(|t| matches!(&t.nodes[node as usize].0, Node::Op(code, _) if tests(*code)));
            let opposite = one().minus(&value);
            if test && single(&value).is_none() && single(&opposite).is_some() {
                turned.push(opposite);
                continue;
            }
            for _ in 0..count {
                out = times(&out, &value);
            }
        }
        for test in turned {
            out = out.minus(&times(&test, &out));
        }
        out
    }

    fn node(&mut self, node: u32) -> Value {
        if let Some(held) = self.nodes.get(&node) {
            return *held;
        }
        let (held, known, binds) = table(|t| {
            let (held, known) = t.nodes[node as usize].clone();
            (held, known, t.binds.get(&node).copied())
        });
        let same = || {
            table(|t| {
                let term = t.term(vec![(node, 1)]);
                let sum = t.sum(Q::zero(), vec![(term, Q::one())]);
                t.value(sum)
            })
        };
        if known.reads & bit(self.level) == 0 {
            return same();
        }
        if binds.is_some_and(|level| reads_of(&self.by) & bit(level) != 0) {
            // What is put would be read as the trip of this loop.
            symbol::passed();
        }
        let out = match held {
            Node::Made(TRIP, words) if words[0] == self.level => self.by,
            Node::Made(CELL, words) if CELLS + words[0] == self.level => self.by,
            Node::Made(..) => same(),
            Node::Load(label, place) => {
                let place: Vec<Value> = place.iter().map(|place| self.sum(*place)).collect();
                symbol::load(label, &place)
            }
            Node::Sum(sum) => self.sum(sum),
            Node::Whole(factors) => {
                let mut out = one();
                for (term, count) in factors {
                    let value = self.term(term);
                    for _ in 0..count {
                        out = out.by_place(&value);
                    }
                }
                out
            }
            Node::Most(of, literal) => {
                let mut of: Vec<Value> = of.iter().map(|of| self.sum(*of)).collect();
                of.extend(literal.map(|literal| table(|t| t.value(literal))));
                most(of)
            }
            Node::Op(code, of) => {
                if let Some((by, others, last)) = self.digit
                    && let Some(own) = digit_of(code, &of, self.level)
                {
                    let others = low_digit(&others, &Value::whole(own / by));
                    let out = by_q(&others, &Q::from_integer(by.into())).plus(&last);
                    self.nodes.insert(node, out);
                    return out;
                }
                let of: Vec<Value> = of.iter().map(|of| self.sum(*of)).collect();
                self.applied(code, of, known.reads, binds)
            }
        };
        self.nodes.insert(node, out);
        out
    }

    fn applied(&self, op: u64, of: Vec<Value>, reads: u64, binds: Option<u64>) -> Value {
        let last = || {
            of.last()
                .and_then(Value::as_whole)
                .map(|level| level as u64)
        };
        if op == Code::of("low digit").0 {
            return low_digit(&of[0], &of[1]);
        }
        if op == Code::of("below nought").0 {
            return below(&of[0]);
        }
        if op == Code::of("is nought").0 {
            return is_nought(&of[0]);
        }
        if op == code() && of.len() == 3 && RULES.get().cut {
            return summed(
                &of[0],
                last().expect("a number"),
                &Value::whole(0),
                &of[1],
                true,
            );
        }
        if op == code() && of.len() == 4 {
            return summed(&of[0], last().expect("a number"), &of[1], &of[2], false);
        }
        if op == most_code() && of.len() == 4 {
            return most(most_over(&of[0], last().expect("a number"), &of[1], &of[2]));
        }
        match binds {
            Some(level) => symbol::folded(op, &of, level),
            None => symbol::applied_with(op, &of, (reads & !bit(self.level)) | reads_of(&self.by)),
        }
    }
}

/// The number by which a node takes the last digit of the bare trip of `level`.
fn digit_of(code: u64, of: &[u32], level: u64) -> Option<i64> {
    if code != Code::of("low digit").0 {
        return None;
    }
    let of: Vec<Value> = table(|t| of.iter().map(|of| t.value(*of)).collect());
    (of[0].word == trip(level).word).then(|| of[1].as_whole())?
}

/// The least number by which `body` takes a last digit of the trip of `level`, where it goes into all the others.
fn digits_in(body: &Value, level: u64) -> Option<i64> {
    if !RULES.get().digits || CHANGING.get() || DIGITS.get() > 1 {
        return None;
    }
    let mut found: Vec<i64> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut open = vec![at(body)];
    while let Some(sum) = open.pop() {
        if !seen.insert(sum) {
            continue;
        }
        let held = table(|t| t.sums[sum as usize].clone());
        if held.1.reads & bit(level) == 0 {
            continue;
        }
        for (term, _) in &held.0.terms {
            let nodes = table(|t| {
                (t.terms[*term as usize].0.iter())
                    .map(|(node, _)| t.nodes[*node as usize].0.clone())
                    .collect::<Vec<_>>()
            });
            for node in nodes {
                if let Node::Op(code, of) = &node {
                    found.extend(digit_of(*code, of, level));
                }
            }
            open.extend(table(|t| under(t, *term, true)));
        }
    }
    let least = *found.iter().min()?;
    found.iter().all(|by| by % least == 0).then_some(least)
}

/// `value` over `by`, where that is whole whatever the sizes are.
fn shared(value: &Value, by: i64) -> Option<Value> {
    let by = Q::from_integer(by.into());
    let whole = table(|t| {
        let held = t.of(value).clone();
        (held.literal / &by).is_integer()
            && (held.terms.iter()).all(|(term, q)| (q / &by).is_integer() && whole_term(t, *term))
    });
    whole.then(|| by_q(value, &by.recip()))
}

/// `body` with its trip as `by` times the trip of one loop and the trip of another, and the numbers of the two.
fn in_digits(body: &Value, level: u64, by: i64) -> (Value, u64, u64) {
    let (others, last) = (TURN + 4 + 2 * DIGITS.get(), TURN + 5 + 2 * DIGITS.get());
    let whole = by_q(&trip(others), &Q::from_integer(by.into())).plus(&trip(last));
    let mut put = Put {
        level,
        by: whole,
        digit: Some((by, trip(others), trip(last))),
        sums: HashMap::new(),
        nodes: HashMap::new(),
    };
    (put.sum(at(body)), others, last)
}

fn tests(code: u64) -> bool {
    code == Code::of("below nought").0 || code == Code::of("is nought").0
}

/// Whether a term is a whole number for sure: made of trips, sizes, cells and digits.
fn whole_term(t: &symbol::Table, term: u32) -> bool {
    t.terms[term as usize]
        .0
        .iter()
        .all(|(node, _)| match &t.nodes[*node as usize].0 {
            Node::Made(seed, _) => matches!(*seed, TRIP | SIZE | CELL),
            Node::Op(code, _) => *code == Code::of("low digit").0,
            Node::Whole(factors) => factors.iter().all(|(term, _)| whole_term(t, *term)),
            _ => false,
        })
}

/// The low digit of `value` to the base `by`: what `by` goes into says nothing of it.
pub(super) fn low_digit(value: &Value, by: &Value) -> Value {
    let base = literal(by);
    let kept = table(|t| {
        let held = t.of(value).clone();
        let gone = |q: &Q| (q / &base).is_integer();
        let terms = (held.terms.iter()).filter(|(term, q)| !(gone(q) && whole_term(t, *term)));
        let terms: Vec<_> = terms.cloned().collect();
        let literal = &held.literal - (&held.literal / &base).floor() * &base;
        let sum = t.sum(literal, terms);
        t.value(sum)
    });
    match kept.is_literal() {
        true => kept,
        false => symbol::applied(Code::of("low digit").0, &[kept, *by]),
    }
}

/// `value` over the largest whole number that goes into all of it, where it is made of whole numbers.
fn no_common(value: &Value) -> Value {
    let by = table(|t| {
        let held = t.of(value);
        let mut common = held.literal.numer().clone();
        let mut whole = held.literal.is_integer();
        for (_, by) in &held.terms {
            whole &= by.is_integer();
            common = num_integer::Integer::gcd(&common, by.numer());
        }
        (whole && !common.is_zero()).then(|| Q::from_integer(common.abs()))
    });
    by.map_or(*value, |by| by_q(value, &by.recip()))
}

fn below(value: &Value) -> Value {
    if value.is_literal() {
        return Value::whole(literal(value).is_negative().into());
    }
    let value = no_common(value);
    let other = value.negated().minus(&one());
    let code = Code::of("below nought").0;
    match other.word < value.word {
        true => one().minus(&symbol::applied(code, &[other])),
        false => symbol::applied(code, &[value]),
    }
}

fn is_nought(value: &Value) -> Value {
    if value.is_literal() {
        return Value::whole(literal(value).is_zero().into());
    }
    let value = no_common(value);
    let other = value.negated();
    symbol::applied(
        Code::of("is nought").0,
        &[if other.word < value.word {
            other
        } else {
            value
        }],
    )
}

/// A way to count the trips of a loop: `trip = (bare - from) * way`.
#[derive(Clone, Copy)]
struct Count {
    back: bool,
    from: Value,
}

/// The ways that some place of `body` reads the trip bare: one for each sum with the trip in it, from its other terms.
fn counts(body: &[Value], level: u64) -> Vec<Count> {
    // Inside a remainder a start is known only up to the divisor, so it says where to count from only where no other
    // place does.
    let found = counts_in(body, level, false);
    match found.is_empty() {
        true => counts_in(body, level, true),
        false => found,
    }
}

fn counts_in(body: &[Value], level: u64, digits: bool) -> Vec<Count> {
    let rules = RULES.get();
    if !rules.shift && !rules.turn {
        return Vec::new();
    }
    let inner = match level >= TURN {
        true => ((1 << TURN) - 1) | bit(level),
        false => (1 << (level + 1)) - 1,
    };
    let mut found: Vec<Count> = Vec::new();
    table(|t| {
        let mut seen = std::collections::HashSet::new();
        let mut open: Vec<u32> = body.iter().map(at).collect();
        while let Some(sum) = open.pop() {
            if t.sums[sum as usize].1.reads & bit(level) == 0 || !seen.insert(sum) {
                continue;
            }
            let held = t.sums[sum as usize].0.clone();
            let mut bare: Option<(Q, Vec<(u32, u64)>)> = None;
            let mut many = false;
            let mut lists = Vec::with_capacity(held.terms.len());
            for (term, by) in &held.terms {
                let list = whole_list(t, *term);
                let own = |(term, times): &(u32, u64)| *times == 1 && is_trip(t, *term, level);
                if let Some(place) = list.iter().position(own) {
                    many |= bare.is_some();
                    let mut rest = list.clone();
                    rest.remove(place);
                    bare = Some((by.clone(), rest));
                } else {
                    lists.push((*term, by.clone(), list));
                }
                open.extend(under(t, *term, digits));
            }
            let Some((by, rest)) = bare.filter(|_| !many) else {
                continue;
            };
            let size = by.abs();
            let mut parts: Vec<(u32, Q)> = Vec::new();
            let mut lone = Q::zero();
            if rest.is_empty() {
                lone = (&held.literal / &size).floor();
            }
            for (term, by, list) in lists {
                let Some(left) = without(&list, &rest) else {
                    continue;
                };
                let count = (&by / &size).floor();
                if count.is_zero() || t.terms[term as usize].1.reads & inner != 0 {
                    continue;
                }
                if left.is_empty() {
                    lone += count;
                } else if left.iter().all(|(term, _)| whole_term(t, *term)) {
                    let term = whole_product(t, left);
                    parts.push((term, count));
                }
            }
            let from = t.collected(lone, parts);
            let back = by.is_negative();
            found.push(Count { back, from });
        }
    });
    found.retain(|count| rules.turn || !count.back);
    // Of those that differ by a number the least: a window of cells is counted from its first.
    let mut least: Vec<(bool, u32, Count)> = Vec::new();
    for count in found {
        let lone = q_whole(&literal(&count.from));
        let rest = at(&count.from.minus(&lone));
        match least
            .iter_mut()
            .find(|held| (held.0, held.1) == (count.back, rest))
        {
            Some(held) => {
                if literal(&count.from) < literal(&held.2.from) {
                    held.2 = count;
                }
            }
            None => least.push((count.back, rest, count)),
        }
    }
    let still = |count: &Count| reads_of(&count.from) == 0;
    if least.iter().any(|(_, _, count)| still(count)) {
        least.retain(|(_, _, count)| still(count));
    }
    least.into_iter().map(|(_, _, count)| count).collect()
}

/// The whole numbers a term is the product of.
fn whole_list(t: &symbol::Table, term: u32) -> Vec<(u32, u64)> {
    match &t.terms[term as usize].0[..] {
        [(node, 1)] => match &t.nodes[*node as usize].0 {
            Node::Whole(of) => of.clone(),
            _ => vec![(term, 1)],
        },
        _ => vec![(term, 1)],
    }
}

fn is_trip(t: &symbol::Table, term: u32, level: u64) -> bool {
    match &t.terms[term as usize].0[..] {
        [(node, 1)] => {
            matches!(&t.nodes[*node as usize].0, Node::Made(TRIP, held) if held[0] == level)
        }
        _ => false,
    }
}

fn whole_product(t: &mut symbol::Table, mut list: Vec<(u32, u64)>) -> u32 {
    if let [(term, 1)] = list[..] {
        return term;
    }
    list.sort_by_key(|(term, _)| (t.terms[*term as usize].1.hash, *term));
    let node = t.node(Node::Whole(list));
    t.term(vec![(node, 1)])
}

/// `list` with the factors `gone` taken out, where it holds them.
fn without(list: &[(u32, u64)], gone: &[(u32, u64)]) -> Option<Vec<(u32, u64)>> {
    let mut left = list.to_vec();
    for (term, times) in gone {
        let held = left.iter_mut().find(|(held, _)| held == term)?;
        held.1 = held.1.checked_sub(*times)?;
    }
    left.retain(|(_, times)| *times > 0);
    Some(left)
}

/// The sums that the factors of a term are made of.
fn under(t: &symbol::Table, term: u32, digits: bool) -> Vec<u32> {
    let mut out = Vec::new();
    for (node, _) in &t.terms[term as usize].0 {
        match &t.nodes[*node as usize].0 {
            Node::Made(..) => {}
            Node::Op(code, _) if !digits && *code == Code::of("low digit").0 => {}
            Node::Load(_, of) | Node::Op(_, of) => out.extend(of),
            Node::Most(of, _) => out.extend(of),
            Node::Sum(sum) => out.push(*sum),
            Node::Whole(factors) => {
                for (term, _) in factors {
                    out.extend(under(t, *term, digits));
                }
            }
        }
    }
    out
}

/// One more than the numbers of the loops in `body` that read the trip of `level`.
fn height(body: &[Value], level: u64) -> u64 {
    table(|t| {
        let mut most = 0;
        let mut seen = std::collections::HashSet::new();
        let mut open: Vec<u32> = body.iter().map(at).collect();
        while let Some(sum) = open.pop() {
            if t.sums[sum as usize].1.reads & bit(level) == 0 || !seen.insert(sum) {
                continue;
            }
            for (term, _) in &t.sums[sum as usize].0.terms {
                if t.terms[*term as usize].1.reads & bit(level) == 0 {
                    continue;
                }
                for (node, _) in &t.terms[*term as usize].0 {
                    if t.nodes[*node as usize].1.reads & bit(level) != 0
                        && let Some(held) = t.binds.get(node)
                    {
                        most = most.max(1 + held);
                    }
                }
                open.extend(under(t, *term, true));
            }
        }
        most
    })
}

/// `body` with its trip counted in the one way that follows neither where the loop starts nor which way it runs, the
/// number its loop takes, and the way.
fn counted(body: &Value, level: u64) -> (Value, u64, Count) {
    let taken = reads_of(body) & !bit(level);
    // A loop around it may hold the number already, and it takes the next one that is free.
    let own = (height(&[*body], level)..TURN).find(|own| taken & bit(*own) == 0);
    let own = own.unwrap_or_else(|| {
        symbol::passed();
        level
    });
    let bare = trip(own);
    let forward = Count {
        back: false,
        from: Value::whole(0),
    };
    let mut best: Option<(Value, Count)> = None;
    let mut ways = counts(&[*body], level);
    if ways.is_empty() {
        ways.push(forward);
    }
    for way in ways {
        let by = bare.minus(&way.from);
        let found = put(body, level, &if way.back { by.negated() } else { by });
        match &best {
            Some((held, _)) if hash(held) < hash(&found) => {}
            Some((held, _)) if hash(held) == hash(&found) => {
                if held.word != found.word {
                    symbol::doubted();
                } else if !way.back && way.from.is_zero() {
                    // A body that is one both ways keeps the count it has.
                    best = Some((found, way));
                }
            }
            _ => best = Some((found, way)),
        }
    }
    let (body, way) = best.expect("a way to count");
    (body, own, way)
}

/// The sum of `body` over `count` trips from `from` on. `sure` says that there are no fewer than none.
pub(super) fn summed(body: &Value, level: u64, from: &Value, count: &Value, sure: bool) -> Value {
    let ends = [at(from), at(count)].map(u64::from);
    let key = [
        at(body).into(),
        level,
        ends[0],
        ends[1],
        how(),
        1 + u64::from(sure),
    ];
    once(key, || summed_in(body, level, from, count, sure))
}

fn summed_in(body: &Value, level: u64, from: &Value, count: &Value, sure: bool) -> Value {
    let (lone, parts) = terms(body);
    let mut out = match sure {
        true => by_q(count, &lone),
        false if lone.is_zero() => Value::whole(0),
        false => by_q(&symbol::applied(code(), &[one(), *count]), &lone),
    };
    for (by, part) in parts {
        let part = match (symbol::reads(&part.word, level), sure) {
            (false, true) => times(count, &part),
            (false, false) => {
                let of = [part, *count, Value::whole(-1)];
                symbol::folded(code(), &of, level)
            }
            (true, _) => over(&part, level, from, count, sure),
        };
        out = out.plus(&by_q(&part, &by));
    }
    out
}

fn over(part: &Value, level: u64, from: &Value, count: &Value, sure: bool) -> Value {
    let (body, own, way) = counted(part, level);
    if terms(&body).1.len() != 1 || !literal(&body).is_zero() {
        // The new trip made several terms of one, as of a product with a turned test.
        let by = match way.back {
            true => way.from.minus(from).minus(count).plus(&one()),
            false => way.from.plus(from),
        };
        let level = own;
        let (lone, parts) = terms(&body);
        let mut out = by_q(count, &lone);
        for (q, part) in parts {
            let part = match symbol::reads(&part.word, level) {
                false => times(count, &part),
                true => ended(&part, level, &by, count, sure),
            };
            out = out.plus(&by_q(&part, &q));
        }
        return out;
    }
    let first = match way.back {
        true => way.from.minus(from).minus(count).plus(&one()),
        false => way.from.plus(from),
    };
    ended(&body, own, &first, count, sure)
}

/// The sum of a counted body over `count` trips from `first` on.
fn ended(body: &Value, level: u64, first: &Value, count: &Value, sure: bool) -> Value {
    let number = Value::whole(level as i64);
    if !sure || !RULES.get().cut {
        if RULES.get().short
            && let Some(count) = count.as_whole().filter(|count| *count <= SHORT)
        {
            return (0..count).fold(Value::whole(0), |sum, trip| {
                sum.plus(&put(body, level, &first.plus(&Value::whole(trip))))
            });
        }
        let of = [*body, *first, *count, number];
        return symbol::folded(code(), &of, level);
    }
    running(body, level, &first.plus(count)).minus(&running(body, level, first))
}

/// The sum of a counted body over the trips from nought to `upto`, less the trips from `upto` to nought where that is
/// below.
fn running(body: &Value, level: u64, upto: &Value) -> Value {
    let lone = literal(upto);
    let near = |q: &Q| q.is_integer() && q.abs() <= Q::from_integer(SHORT.into());
    if upto.is_zero() {
        return Value::whole(0);
    }
    if RULES.get().short && !lone.is_zero() && near(&lone) {
        let rest = upto.minus(&q_whole(&lone));
        let count = lone.to_integer().to_i64().expect("a few");
        let mut out = running(body, level, &rest);
        for trip in count.min(0)..count.max(0) {
            let term = put(body, level, &rest.plus(&Value::whole(trip)));
            out = if count > 0 {
                out.plus(&term)
            } else {
                out.minus(&term)
            };
        }
        return out;
    }
    if let Some(by) = digits_in(body, level) {
        // What is left over behind the last whole number of them stands by itself.
        let left = low_digit(&q_whole(&lone), &Value::whole(by));
        if let Some(count) = shared(&upto.minus(&left), by) {
            let (body, others, last) = in_digits(body, level, by);
            DIGITS.set(DIGITS.get() + 1);
            let nought = Value::whole(0);
            let inner = summed(&body, last, &nought, &Value::whole(by), true);
            let mut out = summed(&inner, others, &nought, &count, true);
            if !left.is_zero() {
                out = out.plus(&summed(
                    &put(&body, others, &count),
                    last,
                    &nought,
                    &left,
                    true,
                ));
            }
            DIGITS.set(DIGITS.get() - 1);
            return out;
        }
    }
    if RULES.get().change
        && !CHANGING.get()
        && let Some(found) = changed(body, level, upto)
    {
        return found;
    }
    symbol::folded(code(), &[*body, *upto, Value::whole(level as i64)], level)
}

/// The least of the sums over loops that stand straight in each other, over the orders of them. All of them are one
/// sum, so any is right.
fn changed(body: &Value, level: u64, upto: &Value) -> Option<Value> {
    let mut loops = vec![(level, *upto)];
    let mut body = *body;
    while let Some(of) = fold_of(&body, code()).filter(|of| of.len() == 3) {
        let around = loops.iter().fold(0, |bits, (level, _)| bits | bit(*level));
        let own = of[2].as_whole().filter(|own| *own >= 0)?;
        if reads_of(&of[1]) & around != 0 || loops.len() == 4 {
            break;
        }
        loops.push((own as u64, of[1]));
        body = of[0];
    }
    if loops.len() < 2 {
        return None;
    }
    CHANGING.set(true);
    // An order in which the loops do not stand straight comes first: given so, no other order is seen.
    let mut best: Option<((bool, [u64; 2]), Value)> = None;
    for order in orders(loops.len()) {
        let mut held = body;
        for (place, at) in order.iter().enumerate() {
            held = put(&held, loops[*at].0, &trip(TURN + place as u64));
        }
        for (place, at) in order.iter().enumerate() {
            held = summed(
                &held,
                TURN + place as u64,
                &Value::whole(0),
                &loops[*at].1,
                true,
            );
        }
        let rank = (straight(&held, loops.len()), hash(&held));
        if best.is_some_and(|(least, of)| rank == least && held.word != of.word) {
            symbol::doubted();
        }
        if best.is_none_or(|(least, _)| rank < least) {
            best = Some((rank, held));
        }
    }
    CHANGING.set(false);
    best.map(|(_, held)| held)
}

fn one_set(x: &[Value], y: &[Value]) -> bool {
    x.iter().all(|x| y.iter().any(|y| x.word == y.word))
}

/// Whether `value` is one sum over `depth` loops of which none moves the end of another.
fn straight(value: &Value, depth: usize) -> bool {
    let (mut held, mut around) = (*value, 0);
    for _ in 0..depth {
        let Some(of) = fold_of(&held, code()).filter(|of| of.len() == 3) else {
            return false;
        };
        if reads_of(&of[1]) & around != 0 {
            return false;
        }
        around |= bit(of[2].as_whole().expect("a number") as u64);
        held = of[0];
    }
    true
}

fn orders(count: usize) -> Vec<Vec<usize>> {
    match count {
        0 => vec![Vec::new()],
        _ => (orders(count - 1).into_iter())
            .flat_map(|order| {
                (0..count).map(move |at| {
                    let mut order = order.clone();
                    order.insert(at, count - 1);
                    order
                })
            })
            .collect(),
    }
}

/// The loops of a sum that stand straight in each other, from the outermost in, each with where it ends, and the body.
type Nest = (Vec<(u64, Value)>, Value);

fn nest_of(value: &Value) -> Option<Nest> {
    let (mut loops, mut body, mut around) = (Vec::new(), *value, 0);
    while let Some(of) = fold_of(&body, code()).filter(|of| of.len() == 3) {
        if reads_of(&of[1]) & around != 0 {
            break;
        }
        let level = of[2].as_whole()? as u64;
        around |= bit(level);
        loops.push((level, of[1]));
        body = of[0];
    }
    (!loops.is_empty()).then_some((loops, body))
}

/// The sum of `body` over `loops`.
fn nested(loops: &[(u64, Value)], body: Value) -> Value {
    (loops.iter().rev()).fold(body, |body, (level, upto)| {
        summed(&body, *level, &Value::whole(0), upto, true)
    })
}

/// The part of a nest at the one trip `at` of its loop `place`.
fn slice(term: &Value, nest: &Nest, place: usize, trip: i64) -> Value {
    let key = (at(term), place, trip);
    if let Some(held) = table(|t| t.slices.get(&key).copied()) {
        return held;
    }
    let found = sliced(nest, place, trip);
    table(|t| t.slices.insert(key, found));
    found
}

fn sliced(nest: &Nest, place: usize, at: i64) -> Value {
    let mut loops = nest.0.clone();
    let (level, _) = loops.remove(place);
    nested(&loops, put(&nest.1, level, &Value::whole(at)))
}

/// A sum in which running sums over a number of trips take in the terms next to them: `S(20) + f(20)` is `S(21)`.
pub(super) fn settled(value: Value) -> Value {
    if !RULES.get().short || !RULES.get().cut || CHANGING.get() || SETTLING.get() {
        return value;
    }
    let given = value;
    if let Some(held) = table(|t| t.settled.get(&at(&given)).copied()) {
        return held;
    }
    let value = settle(value);
    table(|t| {
        t.settled.insert(at(&given), value);
        t.settled.insert(at(&value), value);
    });
    value
}

fn settle(value: Value) -> Value {
    let mut value = value;
    let mut left = 100;
    'again: loop {
        left -= 1;
        if left == 0 {
            symbol::passed();
            return value;
        }
        let held = terms(&value).1;
        let nests: Vec<(Q, Value, Nest)> = (held.into_iter())
            .filter_map(|(by, term)| nest_of(&term).map(|nest| (by, term, nest)))
            .filter(|(_, _, nest)| nest.0.iter().any(|(_, upto)| upto.is_literal()))
            .collect();
        if nests.is_empty() || (nests.len() == 1 && terms(&value).1.len() == 1) {
            return value;
        }
        // Two of one body that end near each other are the terms between.
        for (at, (by, term, nest)) in nests.iter().enumerate() {
            for (other_by, other, other_nest) in &nests[at + 1..] {
                if nest.1.word != other_nest.1.word
                    || nest.0.len() != other_nest.0.len()
                    || !(by + other_by).is_zero()
                {
                    continue;
                }
                let differ: Vec<usize> = (0..nest.0.len())
                    .filter(|at| nest.0[*at].1.word != other_nest.0[*at].1.word)
                    .collect();
                let [place] = differ[..] else { continue };
                let ends = [nest, other_nest].map(|nest| nest.0[place].1.as_whole());
                let [Some(upto), Some(other_upto)] = ends else {
                    continue;
                };
                if (upto - other_upto).abs() > SHORT {
                    continue;
                }
                let mut left = symbol::plain_plus(&value, &by_q(term, &-by.clone()));
                left = symbol::plain_plus(&left, &by_q(other, &-other_by.clone()));
                let by = if upto > other_upto { by } else { other_by };
                for trip in upto.min(other_upto)..upto.max(other_upto) {
                    left = symbol::plain_plus(&left, &by_q(&slice(term, nest, place, trip), by));
                }
                value = left;
                continue 'again;
            }
        }
        for (by, term, nest) in nests {
            for place in 0..nest.0.len() {
                let Some(upto) = nest.0[place].1.as_whole() else {
                    continue;
                };
                for (next, end) in [(upto, upto + 1), (upto - 1, upto - 1)] {
                    let sign = if end > upto { by.clone() } else { -by.clone() };
                    let own = by_q(&slice(&term, &nest, place, next), &sign);
                    if !own.is_literal() && holds(&value, &own) {
                        let mut loops = nest.0.clone();
                        loops[place].1 = Value::whole(end);
                        // Taken in here alone: a rebuilt sum that took its own terms in would come back here.
                        SETTLING.set(true);
                        let other = nested(&loops, nest.1);
                        SETTLING.set(false);
                        let left = symbol::plain_plus(&value, &own.negated());
                        let left = symbol::plain_plus(&left, &by_q(&term, &-by.clone()));
                        value = symbol::plain_plus(&left, &by_q(&other, &by));
                        continue 'again;
                    }
                }
            }
        }
        return value;
    }
}

/// Whether every term of `part` is one of `value`, taken as often.
fn holds(value: &Value, part: &Value) -> bool {
    table(|t| {
        let part = &t.of(part).terms;
        let held = &t.of(value).terms;
        part.iter().all(|term| held.contains(term))
    })
}

/// The maximum of `body` over `count` trips from `from` on, as the operands of it.
pub(super) fn most_over(body: &Value, level: u64, from: &Value, count: &Value) -> Vec<Value> {
    let (body, own, way) = counted(body, level);
    let first = match way.back {
        true => way.from.minus(from).minus(count).plus(&one()),
        false => way.from.plus(from),
    };
    if RULES.get().short
        && let Some(count) = count.as_whole().filter(|count| *count <= SHORT)
    {
        let trips = 0..count;
        return trips
            .map(|trip| put(&body, own, &first.plus(&Value::whole(trip))))
            .collect();
    }
    if let Some(by) = digits_in(&body, own)
        && let (Some(first), Some(count)) = (shared(&first, by), shared(count, by))
    {
        let (body, others, last) = in_digits(&body, own, by);
        symbol::surely(&count);
        DIGITS.set(DIGITS.get() + 1);
        let inner = most_over(&body, last, &Value::whole(0), &Value::whole(by));
        let inner = most(inner);
        let out = match symbol::reads(&inner.word, others) {
            true => most_over(&inner, others, &first, &count),
            false => vec![inner],
        };
        DIGITS.set(DIGITS.get() - 1);
        return out;
    }
    if RULES.get().change
        && !CHANGING.get()
        && let Some(found) = changed_most(&body, own, &first, count)
    {
        return found;
    }
    vec![symbol::folded(
        most_code(),
        &[body, first, *count, Value::whole(own as i64)],
        own,
    )]
}

/// [`changed`] for a maximum.
fn changed_most(body: &Value, level: u64, first: &Value, count: &Value) -> Option<Vec<Value>> {
    let mut loops = vec![(level, *first, *count)];
    let mut body = *body;
    while let Some(of) = fold_of(&body, most_code()).filter(|of| of.len() == 4) {
        let around = loops.iter().fold(0, |bits, (level, ..)| bits | bit(*level));
        let own = of[3].as_whole().filter(|own| *own >= 0)?;
        if reads_of(&of[2]) & around != 0 || loops.len() == 4 {
            break;
        }
        // Counted from nought it stands straight, wherever it starts.
        let own = own as u64;
        loops.push((own, Value::whole(0), of[2]));
        body = put(&of[0], own, &trip(own).plus(&of[1]));
    }
    if loops.len() < 2 {
        return None;
    }
    CHANGING.set(true);
    let mut best: Option<(Vec<[u64; 2]>, Vec<Value>)> = None;
    for order in orders(loops.len()) {
        let mut held = body;
        for (place, at) in order.iter().enumerate() {
            held = put(&held, loops[*at].0, &trip(TURN + place as u64));
        }
        let mut held = vec![held];
        for (place, at) in order.iter().enumerate() {
            let (_, first, count) = &loops[*at];
            held = (held.iter())
                .flat_map(|held| most_over(held, TURN + place as u64, first, count))
                .collect();
        }
        let mut hashes: Vec<[u64; 2]> = held.iter().map(hash).collect();
        hashes.sort_unstable();
        if let Some((least, of)) = &best
            && hashes == *least
            && !one_set(of, &held)
        {
            symbol::doubted();
        }
        if best.as_ref().is_none_or(|best| hashes < best.0) {
            best = Some((hashes, held));
        }
    }
    CHANGING.set(false);
    best.map(|(_, held)| held)
}

/// The maximum of `of`: folds over ranges that meet are one, and take in the terms next to them.
pub(super) fn most(of: Vec<Value>) -> Value {
    let (mut set, mut lone): (Vec<Value>, Option<Value>) = (Vec::new(), None);
    let mut open = of;
    while let Some(value) = open.pop() {
        if value.is_literal() {
            lone = Some(match lone {
                Some(held) if symbol::more(&held, &value) => held,
                _ => value,
            });
            continue;
        }
        let nested = single(&value).and_then(|node| {
            table(|t| match &t.nodes[node as usize].0 {
                Node::Most(of, literal) => {
                    let of = of.iter().chain(literal);
                    Some(of.map(|of| t.value(*of)).collect::<Vec<_>>())
                }
                _ => None,
            })
        });
        match nested {
            Some(nested) => open.extend(nested),
            None if set.iter().any(|held| held.word == value.word) => {}
            None => set.push(value),
        }
    }
    if RULES.get().cut {
        while joined_once(&mut set) {}
    }
    match (&set[..], lone) {
        ([], Some(lone)) => lone,
        ([one], None) => *one,
        _ => symbol::most(&set.iter().map(|value| value.word).collect(), lone),
    }
}

/// The loops of a maximum that stand straight in each other, each with its first trip and how many, and the body.
type Box_ = (Vec<(u64, Value, Value)>, Value);

fn box_of(value: &Value) -> Option<Box_> {
    let (mut loops, mut body, mut around) = (Vec::new(), *value, 0);
    while let Some(of) = fold_of(&body, most_code()).filter(|of| of.len() == 4) {
        if (reads_of(&of[1]) | reads_of(&of[2])) & around != 0 {
            break;
        }
        let level = of[3].as_whole()? as u64;
        around |= bit(level);
        loops.push((level, of[1], of[2]));
        body = of[0];
    }
    (!loops.is_empty()).then_some((loops, body))
}

/// The operands of the maximum of `body` over `loops`.
fn boxed(loops: &[(u64, Value, Value)], body: Value) -> Vec<Value> {
    (loops.iter().rev()).fold(vec![body], |held, (level, first, count)| {
        (held.iter())
            .flat_map(|body| most_over(body, *level, first, count))
            .collect()
    })
}

fn joined_once(set: &mut Vec<Value>) -> bool {
    let boxes: Vec<(usize, Box_)> = (set.iter().enumerate())
        .filter_map(|(place, value)| Some((place, box_of(value)?)))
        .collect();
    let sure = |count: &Value| count.as_whole().is_some() || symbol::is_sure(count);
    let replace =
        |set: &mut Vec<Value>, gone: &[Value], loops: &[(u64, Value, Value)], body: Value| {
            set.retain(|value| !gone.iter().any(|gone| gone.word == value.word));
            for value in boxed(loops, body) {
                if !set.iter().any(|held| held.word == value.word) {
                    set.push(value);
                }
            }
        };
    for (at, (loops, body)) in &boxes {
        for (other_at, (others, other_body)) in &boxes {
            if at == other_at || body.word != other_body.word || loops.len() != others.len() {
                continue;
            }
            let differ: Vec<usize> = (0..loops.len())
                .filter(|at| {
                    let ((_, a, b), (_, c, d)) = (&loops[*at], &others[*at]);
                    a.word != c.word || b.word != d.word
                })
                .collect();
            let [along] = differ[..] else { continue };
            let ((_, first, count), (_, second, more)) = (&loops[along], &others[along]);
            // The second starts in the first or right behind it. A cell that both hold is the maximum of one value.
            let ends = [first.plus(count), second.plus(more)];
            let behind = second.minus(first).as_whole().is_some_and(|by| by >= 0);
            let left = ends[0].minus(second).as_whole();
            if !(left == Some(0) || (behind && left.is_some_and(|left| left > 0)))
                || !sure(count)
                || !sure(more)
            {
                continue;
            }
            let count = match (left, ends[1].minus(&ends[0]).as_whole()) {
                (Some(0), _) => count.plus(more),
                (_, Some(past)) if past <= 0 => *count,
                (_, Some(_)) => ends[1].minus(first),
                _ => continue,
            };
            symbol::surely(&count);
            let mut loops = loops.clone();
            loops[along].2 = count;
            let gone = [set[*at], set[*other_at]];
            replace(set, &gone, &loops, *body);
            return true;
        }
        if !RULES.get().short {
            continue;
        }
        for along in 0..loops.len() {
            let (level, first, count) = loops[along];
            if !sure(&count) {
                continue;
            }
            for (next, from) in [
                (first.plus(&count), first),
                (first.minus(&one()), first.minus(&one())),
            ] {
                let mut rest = loops.clone();
                rest.remove(along);
                let slice = boxed(&rest, put(body, level, &next));
                if slice
                    .iter()
                    .all(|part| set.iter().any(|value| value.word == part.word))
                {
                    let count = count.plus(&one());
                    symbol::surely(&count);
                    let mut loops = loops.clone();
                    (loops[along].1, loops[along].2) = (from, count);
                    let gone: Vec<Value> = slice.into_iter().chain([set[*at]]).collect();
                    replace(set, &gone, &loops, *body);
                    return true;
                }
            }
        }
    }
    false
}

/// What the folds of a recurrence hold behind `count` trips, from what they start from and what one trip makes of
/// them: its trip counted as the steps read it, and on from another recurrence of the same steps as one.
pub(super) fn carried(starts: &[Value], steps: &[Value], level: u64, count: &Value) -> Vec<Value> {
    let code = Code::of("carried").0;
    let number = Value::whole(level as i64);
    let reads = steps.iter().any(|step| symbol::reads(&step.word, level));
    let mut steps = steps.to_vec();
    let mut first = Value::whole(0);
    if RULES.get().shift && reads {
        // It has one direction: a place that reads the trip backward says where it starts alone.
        let mut best: Option<(Vec<[u64; 2]>, Vec<Value>, Value)> = None;
        for way in counts(&steps, level) {
            let from = if way.back {
                way.from.negated()
            } else {
                way.from
            };
            let by = trip(level).minus(&from);
            let found: Vec<Value> = steps.iter().map(|step| put(step, level, &by)).collect();
            let hashes: Vec<[u64; 2]> = found.iter().map(hash).collect();
            if let Some((least, of, _)) = &best
                && hashes == *least
                && !one_set(of, &found)
            {
                symbol::doubted();
            }
            if best.as_ref().is_none_or(|best| hashes < best.0) {
                best = Some((hashes, found, from));
            }
        }
        if let Some((_, found, from)) = best {
            (steps, first) = (found, from);
        }
    }
    let mut starts = starts.to_vec();
    let mut count = *count;
    let made = |starts: &[Value], first: &Value, count: &Value, at: usize| {
        let mut of = vec![*count, *first, number];
        for (start, step) in starts.iter().zip(&steps) {
            of.extend([*start, *step]);
        }
        of.push(Value::whole(at as i64));
        of
    };
    if RULES.get().cut {
        loop {
            let ahead: Option<Vec<Vec<Value>>> =
                starts.iter().map(|start| fold_of(start, code)).collect();
            let Some(ahead) = ahead else { break };
            let held = &ahead[0];
            let old: Vec<Value> = (0..starts.len()).map(|at| held[3 + 2 * at]).collect();
            let meet = held[1].plus(&held[0]).word == first.word;
            let same = held.len() == 4 + 2 * starts.len()
                && (ahead.iter().enumerate()).all(|(at, of)| {
                    let own = made(&old, &held[1], &held[0], at);
                    own.iter()
                        .map(|value| value.word)
                        .eq(of.iter().map(|value| value.word))
                });
            if !same || (reads && !meet) || !(count.is_literal() || symbol::is_sure(&count)) {
                break;
            }
            count = count.plus(&held[0]);
            symbol::surely(&count);
            (first, starts) = (held[1], old);
        }
    }
    (0..starts.len())
        .map(|at| symbol::folded(code, &made(&starts, &first, &count, at), level))
        .collect()
}

/// `value` at the number `by` along `coordinate` of the stored cells.
pub(super) fn at_cell(value: &Value, coordinate: usize, by: &Value) -> Value {
    put(value, CELLS + coordinate as u64, by)
}

pub(super) fn joins_stores() -> bool {
    on() && RULES.get().cut
}
