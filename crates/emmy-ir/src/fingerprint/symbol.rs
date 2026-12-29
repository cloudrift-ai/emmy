//! PROTOTYPE for an experiment, not for a merge: values that are symbols in place of numbers.
//!
//! A value is a sum: a literal, and terms with exact rational coefficients. A term is a product of factors, each with
//! how often it stands. A factor is an atom, or a sum of several terms scaled so that its first coefficient is one.
//! That is the one spelling of a term (`spell` of the proofs), with each part held once in a table. Equal values are
//! one number of that table, so two values are compared and never hashed. The hash beside it settles an order alone.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) use num_rational::BigRational as Q;
use num_traits::{FromPrimitive, One, Signed, ToPrimitive, Zero};

use super::model::{Value, Word, mix};

/// What no law reads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Node {
    /// A free number: a trip, a carried state, a coordinate, a size.
    Made(u64, Vec<u64>),
    /// What the buffer of a label holds at a place.
    Load(u64, Vec<u32>),
    /// An operation on values in their order.
    Op(u64, Vec<u32>),
    /// The maximum of a set of values and a literal.
    Most(Vec<u32>, Option<u32>),
    /// A value of several terms, as a factor.
    Sum(u32),
    /// A product of whole numbers, which is multiplied out: terms and how often each stands.
    Whole(Vec<(u32, u64)>),
}

/// A sum: the literal, and the terms with their coefficients.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Sum {
    pub literal: Q,
    pub terms: Vec<(u32, Q)>,
}

/// What is known of a part of the table: a hash that follows no order of making, and the loops it reads the trip of.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known {
    pub hash: [u64; 2],
    pub reads: u64,
    /// Whether its sign was chosen between two that no hash tells apart: buffers of one colour stand in it.
    unsure: bool,
}

#[derive(Default)]
pub(super) struct Table {
    pub nodes: Vec<(Node, Known)>,
    of_node: HashMap<Node, u32>,
    pub terms: Vec<(Vec<(u32, u64)>, Known)>,
    of_term: HashMap<Vec<(u32, u64)>, u32>,
    pub sums: Vec<(Sum, Known)>,
    of_sum: HashMap<Sum, u32>,
    /// What the hash of a buffer or a size says of it, where that is not its label.
    colours: Colours,
    /// What [`super::fold`] worked out of sums: a nest at one trip of one of its loops, and a sum with all taken in.
    pub slices: HashMap<(u32, usize, i64), Value>,
    pub settled: HashMap<u32, Value>,
    pub folds: HashMap<[u64; 6], Value>,
    /// The number of the loop whose trip a fold binds.
    pub binds: HashMap<u32, u64>,
    /// The counts of trips that are known to be no fewer than none.
    sure: HashSet<u32>,
}

/// What a hash says of each buffer, by its label, and of each named size, by its place.
#[derive(Clone, Debug, Default)]
pub(super) struct Colours {
    pub buffers: HashMap<u64, u64>,
    pub sizes: HashMap<u64, u64>,
}

/// The seeds of the free numbers that a loop of a fold takes: its trip and what it carries.
pub(super) const TRIP: u64 = 1100;
const STATE: u64 = 1104;
/// The seed of the number of a coordinate of a stored cell, and the first bit that says one is read.
pub(super) const CELL: u64 = 1101;
pub(super) const CELLS: u64 = 40;
/// The seed of a named size.
pub(super) const SIZE: u64 = 1107;

/// The most bits a number of a coefficient may have, and the most terms a product of whole numbers may be.
const BITS: u64 = 1 << 14;
const TERMS: usize = 1 << 12;

thread_local! {
    /// Set where a value passed one of these limits. The run is refused then, whatever it goes on to.
    static PAST: Cell<bool> = const { Cell::new(false) };
    /// Set where the shape of a value was chosen between two that no hash tells apart.
    static DOUBT: Cell<bool> = const { Cell::new(false) };
    static ON: Cell<bool> = const { Cell::new(false) };
    static TABLE: RefCell<Table> = RefCell::new(Table::default());
    static NAMES: RefCell<HashMap<u64, String>> = RefCell::default();
}

/// Whether values are symbols now.
pub(super) fn on() -> bool {
    ON.get()
}

/// `work` with symbols for values, over a table of its own.
pub(super) fn with<T>(work: impl FnOnce() -> T) -> T {
    with_colours(Colours::default(), work)
}

/// [`with`], where the hash of a buffer and of a size says its colour. Two of one colour are two still: the order of
/// the terms follows the colours, and which values are one follows the labels.
pub(super) fn with_colours<T>(colours: Colours, work: impl FnOnce() -> T) -> T {
    TABLE.set(Table {
        colours,
        ..Table::default()
    });
    DOUBT.set(false);
    PAST.set(false);
    ON.set(true);
    let out = work();
    ON.set(false);
    out
}

/// Whether some value was too large to be held exactly.
pub(super) fn past() -> bool {
    PAST.get()
}

pub(super) fn doubt() -> bool {
    DOUBT.get()
}

fn bounded(q: Q) -> Q {
    if q.numer().bits() > BITS || q.denom().bits() > BITS {
        PAST.set(true);
        return Q::one();
    }
    q
}

/// Holds that `code` is `name` and no other name, so a code says its operation exactly.
pub(super) fn coded(code: u64, name: &str) {
    NAMES.with_borrow_mut(|names| {
        let held = names.entry(code).or_insert_with(|| name.to_string());
        assert_eq!(held, name, "two operations of one code");
    });
}

fn hashed(tag: u64, words: &[u64]) -> [u64; 2] {
    [mix(3000 + tag, words), mix(3100 + tag, words)]
}

pub(super) fn q_words(q: &Q, out: &mut Vec<u64>) {
    for part in [q.numer(), q.denom()] {
        out.push(u64::from(part.is_negative()));
        let digits = part.iter_u64_digits();
        out.push(digits.len() as u64);
        out.extend(digits);
    }
}

impl Table {
    pub(super) fn sum(&mut self, literal: Q, terms: Vec<(u32, Q)>) -> u32 {
        let literal = bounded(literal);
        let terms: Vec<(u32, Q)> = (terms.into_iter())
            .map(|(term, by)| (term, bounded(by)))
            .collect();
        if self.sums.is_empty() {
            let nought = Sum {
                literal: Q::zero(),
                terms: Vec::new(),
            };
            let known = Known {
                hash: [0; 2],
                reads: 0,
                unsure: false,
            };
            self.of_sum.insert(nought.clone(), 0);
            self.sums.push((nought, known));
        }
        let made = Sum { literal, terms };
        if let Some(at) = self.of_sum.get(&made) {
            return *at;
        }
        let reads = (made.terms.iter()).fold(0, |reads, (term, _)| {
            reads | self.terms[*term as usize].1.reads
        });
        let known = Known {
            hash: self.sum_hash(&made, false),
            reads,
            unsure: false,
        };
        let at = self.sums.len() as u32;
        self.sums.push((made.clone(), known));
        self.of_sum.insert(made, at);
        at
    }

    pub(super) fn term(&mut self, mut factors: Vec<(u32, u64)>) -> u32 {
        factors.sort_by_key(|(node, _)| (self.nodes[*node as usize].1.hash, *node));
        if let Some(at) = self.of_term.get(&factors) {
            return *at;
        }
        let (mut held, mut reads, mut unsure) = (Vec::with_capacity(factors.len()), 0, false);
        for (node, times) in &factors {
            let known = self.nodes[*node as usize].1;
            reads |= known.reads;
            unsure ^= known.unsure && times % 2 == 1;
            held.push([known.hash[0], known.hash[1], *times]);
        }
        held.sort_unstable();
        let known = Known {
            hash: hashed(2, &held.concat()),
            reads,
            unsure,
        };
        let at = self.terms.len() as u32;
        self.terms.push((factors.clone(), known));
        self.of_term.insert(factors, at);
        at
    }

    pub(super) fn node(&mut self, node: Node) -> u32 {
        if let Some(at) = self.of_node.get(&node) {
            return *at;
        }
        let mut words = Vec::new();
        let mut reads = 0;
        let mut unsure = false;
        let mut of = |table: &Table, sums: &[u32]| {
            for sum in sums {
                let known = table.sums[*sum as usize].1;
                reads |= known.reads;
                words.extend(known.hash);
            }
        };
        let tag = match &node {
            Node::Made(seed, held) => {
                words.push(*seed);
                match self.colours.sizes.get(&held[0]) {
                    Some(colour) if *seed == SIZE => words.push(*colour),
                    _ => words.extend(held),
                }
                if matches!(*seed, TRIP | STATE) {
                    reads |= bit(held[0]);
                }
                if *seed == CELL && super::fold::on() {
                    reads |= bit(CELLS + held[0]);
                }
                3
            }
            Node::Load(label, place) => {
                of(self, place);
                words.push(*self.colours.buffers.get(label).unwrap_or(label));
                4
            }
            Node::Op(code, operands) => {
                of(self, operands);
                words.push(*code);
                5
            }
            Node::Most(operands, literal) => {
                of(self, operands);
                words.push(operands.len() as u64);
                if let Some(literal) = literal {
                    words.extend(self.sums[*literal as usize].1.hash);
                }
                6
            }
            Node::Sum(sum) => {
                of(self, &[*sum]);
                let held = &self.sums[*sum as usize].0;
                unsure = self.oriented(held).1;
                7
            }
            Node::Whole(factors) => {
                for (term, times) in factors {
                    let known = self.terms[*term as usize].1;
                    reads |= known.reads;
                    words.extend(known.hash);
                    words.push(*times);
                }
                8
            }
        };
        let known = Known {
            hash: hashed(tag, &words),
            reads,
            unsure,
        };
        let at = self.nodes.len() as u32;
        self.nodes.push((node.clone(), known));
        self.of_node.insert(node, at);
        at
    }

    /// The hash of `held`, or of it taken less than nothing: its terms by their hashes and by how often each is taken.
    fn sum_hash(&self, held: &Sum, turned: bool) -> [u64; 2] {
        let mut words = Vec::new();
        let turn = |q: &Q| if turned { -q } else { q.clone() };
        q_words(&turn(&held.literal), &mut words);
        let mut terms: Vec<([u64; 2], Q)> = (held.terms.iter())
            .map(|(term, by)| {
                let known = self.terms[*term as usize].1;
                (known.hash, if known.unsure { by.abs() } else { turn(by) })
            })
            .collect();
        terms.sort();
        for (hash, by) in terms {
            words.extend(hash);
            q_words(&by, &mut words);
        }
        hashed(1, &words)
    }

    /// What a sum is over to be a factor, so that a sum and a multiple of it are one factor, and whether its sign is
    /// one of two that no hash tells apart.
    fn oriented(&self, held: &Sum) -> (Q, bool) {
        let known = |term: u32| self.terms[term as usize].1;
        let sure = held.terms.iter().any(|(term, _)| !known(*term).unsure);
        let mut lead = held
            .terms
            .iter()
            .filter(|(term, _)| !sure || !known(*term).unsure);
        // The terms stand by their hashes.
        let first = lead.next().expect("a sum of terms");
        let tied: Vec<&(u32, Q)> = std::iter::once(first)
            .chain(lead.take_while(|(term, _)| known(*term).hash == known(first.0).hash))
            .collect();
        if sure && tied.len() == 1 {
            return (first.1.clone(), false);
        }
        let by = (tied.iter()).map(|(_, by)| by.abs()).min().expect("a term");
        let (one, two) = (self.sum_hash(held, false), self.sum_hash(held, true));
        match one.cmp(&two) {
            std::cmp::Ordering::Less => (by, false),
            std::cmp::Ordering::Greater => (-by, false),
            // The sign of some term, for one answer to a sum and to it turned.
            std::cmp::Ordering::Equal => match first.1.is_negative() {
                true => (-by, true),
                false => (by, true),
            },
        }
    }

    fn atom(&mut self, node: Node) -> Value {
        let node = self.node(node);
        let term = self.term(vec![(node, 1)]);
        let sum = self.sum(Q::zero(), vec![(term, Q::one())]);
        self.value(sum)
    }

    pub(super) fn value(&self, sum: u32) -> Value {
        let (held, known) = &self.sums[sum as usize];
        let literal = held.terms.is_empty();
        let word = match sum {
            0 => [0; 4],
            _ => [
                known.hash[0],
                known.hash[1],
                u64::from(sum),
                if literal { 1 } else { 2 },
            ],
        };
        Value {
            word,
            number: match literal {
                true => held.literal.to_f64().expect("a number"),
                false => 0.0,
            },
        }
    }

    pub(super) fn literal(&mut self, q: Q) -> Value {
        let sum = self.sum(q, Vec::new());
        self.value(sum)
    }

    pub(super) fn of(&self, value: &Value) -> &Sum {
        &self.sums[at(value) as usize].0
    }

    /// The terms of `parts` put together, in their order.
    pub(super) fn collected(&mut self, literal: Q, parts: Vec<(u32, Q)>) -> Value {
        let mut held: HashMap<u32, Q> = HashMap::with_capacity(parts.len());
        for (term, by) in parts {
            match held.entry(term) {
                std::collections::hash_map::Entry::Occupied(mut held) => *held.get_mut() += by,
                std::collections::hash_map::Entry::Vacant(held) => {
                    held.insert(by);
                }
            }
        }
        let mut terms: Vec<(u32, Q)> = held.into_iter().filter(|(_, by)| !by.is_zero()).collect();
        terms.sort_by_key(|(term, _)| (self.terms[*term as usize].1.hash, *term));
        let sum = self.sum(literal, terms);
        self.value(sum)
    }

    /// `value` as a coefficient and the factors of one product.
    fn factors(&mut self, value: &Value) -> (Q, Vec<(u32, u64)>) {
        let held = self.of(value).clone();
        if let ([(term, by)], true) = (&held.terms[..], held.literal.is_zero()) {
            return (by.clone(), self.terms[*term as usize].0.clone());
        }
        let first = self.oriented(&held).0;
        let terms = held.terms.iter().map(|(term, by)| (*term, by / &first));
        let scaled = self.sum(&held.literal / &first, terms.collect());
        let node = self.node(Node::Sum(scaled));
        (first, vec![(node, 1)])
    }
}

fn bit(level: u64) -> u64 {
    if level > 63 {
        PAST.set(true);
    }
    1 << level.min(63)
}

pub(super) fn at(value: &Value) -> u32 {
    value.word[2] as u32
}

pub(super) fn table<T>(work: impl FnOnce(&mut Table) -> T) -> T {
    TABLE.with_borrow_mut(work)
}

fn joined(one: &[(u32, u64)], two: &[(u32, u64)]) -> Vec<(u32, u64)> {
    let mut out: Vec<(u32, u64)> = one.to_vec();
    for (of, times) in two {
        match out.iter_mut().find(|(held, _)| held == of) {
            Some((_, held)) => {
                *held = held.checked_add(*times).unwrap_or_else(|| {
                    PAST.set(true);
                    1
                });
            }
            None => out.push((*of, *times)),
        }
    }
    out
}

pub(super) fn literal(value: f64) -> Value {
    table(|t| t.literal(Q::from_f64(value).expect("a finite number")))
}

pub(super) fn whole(value: i64) -> Value {
    table(|t| t.literal(Q::from_i64(value).expect("a whole number")))
}

pub(super) fn is_literal(value: &Value) -> bool {
    value.word[3] != 2
}

pub(super) fn as_whole(value: &Value) -> Option<i64> {
    if !is_literal(value) {
        return None;
    }
    table(|t| {
        let q = &t.of(value).literal;
        let whole = q.is_integer().then(|| q.numer().to_i64()).flatten();
        whole.filter(|whole| whole.abs() < 9_000_000_000_000_000)
    })
}

/// Whether the literal `one` is more than the literal `other`.
pub(super) fn more(one: &Value, other: &Value) -> bool {
    table(|t| t.of(one).literal > t.of(other).literal)
}

pub(super) fn made(seed: u64, words: &[u64]) -> Value {
    table(|t| t.atom(Node::Made(seed, words.to_vec())))
}

pub(super) fn load(label: u64, place: &[Value]) -> Value {
    table(|t| t.atom(Node::Load(label, place.iter().map(at).collect())))
}

pub(super) fn applied(code: u64, operands: &[Value]) -> Value {
    table(|t| t.atom(Node::Op(code, operands.iter().map(at).collect())))
}

/// [`applied`] for a fold: the trip of the loop that took the number `level` is bound by it.
pub(super) fn folded(code: u64, operands: &[Value], level: u64) -> Value {
    table(|t| {
        let node = Node::Op(code, operands.iter().map(at).collect());
        let at = t.node(node.clone());
        t.nodes[at as usize].1.reads &= !bit(level);
        t.binds.insert(at, level);
        t.atom(node)
    })
}

/// [`applied`] for an operation whose operands are read through what it is: it reads the trips `reads`.
pub(super) fn applied_with(code: u64, operands: &[Value], reads: u64) -> Value {
    table(|t| {
        let node = Node::Op(code, operands.iter().map(at).collect());
        let at = t.node(node.clone());
        t.nodes[at as usize].1.reads = reads;
        t.atom(node)
    })
}

/// Has the run refused.
pub(super) fn passed() {
    PAST.set(true);
}

pub(super) fn doubted() {
    DOUBT.set(true);
}

pub(super) fn is_sure(count: &Value) -> bool {
    table(|t| t.sure.contains(&at(count)))
}

pub(super) fn surely(count: &Value) {
    table(|t| t.sure.insert(at(count)));
}

pub(super) fn plus(one: &Value, two: &Value) -> Value {
    match super::fold::on() {
        true => super::fold::settled(plain_plus(one, two)),
        false => plain_plus(one, two),
    }
}

pub(super) fn plain_plus(one: &Value, two: &Value) -> Value {
    table(|t| {
        let (one, two) = (t.of(one).clone(), t.of(two).clone());
        let terms = one.terms.into_iter().chain(two.terms).collect();
        t.collected(one.literal + two.literal, terms)
    })
}

pub(super) fn by_number(t: &mut Table, value: &Value, by: &Q) -> Value {
    if by.is_zero() {
        return t.literal(Q::zero());
    }
    let held = t.of(value).clone();
    let terms = held.terms.into_iter().map(|(term, of)| (term, of * by));
    let sum = t.sum(held.literal * by, terms.collect());
    t.value(sum)
}

/// `value` times the literal `by`, or over it.
pub(super) fn scaled(value: &Value, by: &Value, over: bool) -> Value {
    table(|t| {
        let by = t.of(by).literal.clone();
        by_number(t, value, &if over { by.recip() } else { by })
    })
}

/// The product of two values of which none is a literal.
pub(super) fn times(one: &Value, two: &Value) -> Value {
    table(|t| {
        let ((a, one), (b, two)) = (t.factors(one), t.factors(two));
        let term = t.term(joined(&one, &two));
        let sum = t.sum(Q::zero(), vec![(term, a * b)]);
        t.value(sum)
    })
}

/// The product of two whole numbers, multiplied out.
pub(super) fn whole_times(one: &Value, two: &Value) -> Value {
    table(|t| {
        let (one, two) = (t.of(one).clone(), t.of(two).clone());
        if one.terms.len().saturating_mul(two.terms.len()) > TERMS {
            PAST.set(true);
            return t.literal(Q::one());
        }
        let mut parts: Vec<(u32, Q)> = Vec::new();
        let split = |t: &Table, term: u32| match &t.terms[term as usize].0[..] {
            [(node, 1)] => match &t.nodes[*node as usize].0 {
                Node::Whole(of) => of.clone(),
                _ => vec![(term, 1)],
            },
            _ => vec![(term, 1)],
        };
        for (x, a) in &one.terms {
            parts.push((*x, a * &two.literal));
            for (y, b) in &two.terms {
                let mut factors = joined(&split(t, *x), &split(t, *y));
                factors.sort_by_key(|(term, _)| (t.terms[*term as usize].1.hash, *term));
                let node = t.node(Node::Whole(factors));
                let term = t.term(vec![(node, 1)]);
                parts.push((term, a * b));
            }
        }
        parts.extend(two.terms.iter().map(|(y, b)| (*y, b * &one.literal)));
        t.collected(one.literal * two.literal, parts)
    })
}

/// The maximum of a set of values.
pub(super) fn most(operands: &std::collections::BTreeSet<Word>, literal: Option<Value>) -> Value {
    let of = operands.iter().map(|word| word[2] as u32).collect();
    table(|t| t.atom(Node::Most(of, literal.as_ref().map(at))))
}

/// The word of a value with no place of a table in it: with symbols, its hash.
pub(super) fn told(word: &Word) -> Word {
    match on() {
        true => [word[0], word[1], 0, word[3]],
        false => *word,
    }
}

/// Whether the first term of `value`, in the order of its terms, is taken fewer times than none.
pub(super) fn leads_below(value: &Value) -> bool {
    table(|t| {
        let held = t.of(value);
        if held.terms.is_empty() {
            return false;
        }
        let (by, unsure) = t.oriented(held);
        if unsure {
            DOUBT.set(true);
        }
        by.is_negative()
    })
}

/// Whether `value` reads the trip or the state of the loop that took the number `level`.
pub(super) fn reads(value: &Word, level: u64) -> bool {
    table(|t| t.sums[value[2] as usize].1.reads & bit(level) != 0)
}

/// Twice the sum of `count` trips of the term that `twice` is twice, whose loop took the number `level`. It goes to
/// each term by itself, and one the trip does not move is taken as often as there are trips, where they are `sure`
/// to be no fewer than none.
pub(super) fn summed(twice: &Value, count: &Value, sure: bool, level: u64, code: u64) -> Value {
    let half = Q::new(1.into(), 2.into());
    if super::fold::on() {
        let once = table(|t| by_number(t, twice, &half));
        if sure {
            surely(count);
        }
        return super::fold::summed(&once, level, &whole(0), count, sure);
    }
    let (literal, terms) = table(|t| {
        let held = t.of(twice).clone();
        (held.literal * &half, held.terms)
    });
    let mut out = whole(0);
    let mut parts = vec![(literal.clone(), table(|t| t.literal(Q::one())))];
    for (term, by) in terms {
        let one = table(|t| {
            let sum = t.sum(Q::zero(), vec![(term, Q::one())]);
            t.value(sum)
        });
        parts.push((by * &half, one));
    }
    for (by, one) in parts {
        if by.is_zero() {
            continue;
        }
        let still = !reads(&one.word, level);
        let part = if still && sure {
            super::model::Model::default().times(count, &one)
        } else {
            let of = [one, *count, whole(if still { -1 } else { level as i64 })];
            folded(code, &of, level)
        };
        let part = table(|t| by_number(t, &part, &by));
        out = plus(&out, &part);
    }
    out
}

/// What the stored values of a run hold: how large they are, and what no law reads.
#[derive(Clone, Debug, Default)]
pub struct Size {
    /// The parts of the table that a stored value reaches: atoms, products and sums.
    pub atoms: usize,
    pub products: usize,
    pub sums: usize,
    /// The terms of all those sums, and of the longest.
    pub terms: usize,
    pub longest: usize,
    /// The bytes of the text.
    pub bytes: usize,
    /// The most sums that are multiplied together in one product, through the folds of sums.
    pub multiplied: u64,
    /// The most atoms in one product, through the sums and folds in it.
    pub degree: u64,
    /// The terms if every product of sums were multiplied out, with a choice as a node, and with a choice as the
    /// product it is written as: those of all values that stand by themselves, and of the largest.
    pub out: [f64; 4],
    /// How often each kind of atom stands.
    pub kinds: BTreeMap<String, usize>,
}

/// The multiplied-out counts of one value.
#[derive(Clone, Copy, Default)]
struct Out {
    kept: f64,
    all: f64,
    multiplied: u64,
    degree: u64,
}

struct Reader<'a> {
    table: &'a Table,
    flags: &'a HashSet<u32>,
    sum_over: u64,
    names: &'a HashMap<u64, String>,
    lines: String,
    nodes: HashMap<u32, usize>,
    sums: HashMap<u32, usize>,
    products: HashSet<u32>,
    outs: HashMap<u32, Out>,
    /// The values that stand by themselves: what is stored, and the operands of what no law reads.
    alone: HashSet<u32>,
    size: Size,
}

fn q_text(q: &Q) -> String {
    q.to_string()
}

impl Reader<'_> {
    fn sum(&mut self, sum: u32) -> usize {
        if let Some(at) = self.sums.get(&sum) {
            return *at;
        }
        let held = &self.table.sums[sum as usize].0;
        let mut text = Vec::new();
        for (term, by) in &held.terms {
            self.products.insert(*term);
            let factors: Vec<String> = (self.table.terms[*term as usize].0.iter())
                .map(|(node, times)| {
                    let at = self.node(*node);
                    match times {
                        1 => format!("n{at}"),
                        _ => format!("n{at}^{times}"),
                    }
                })
                .collect();
            text.push(match by.is_one() {
                true => factors.join("*"),
                false => format!("{}*{}", q_text(by), factors.join("*")),
            });
        }
        if text.is_empty() || !held.literal.is_zero() {
            text.push(q_text(&held.literal));
        }
        self.size.terms += held.terms.len();
        self.size.longest = self.size.longest.max(held.terms.len());
        let at = self.sums.len();
        self.sums.insert(sum, at);
        self.lines += &format!("v{at} = {}\n", text.join(" + "));
        at
    }

    fn values(&mut self, of: &[u32]) -> String {
        self.alone.extend(of);
        let of: Vec<String> = of
            .iter()
            .map(|sum| format!("v{}", self.sum(*sum)))
            .collect();
        of.join(", ")
    }

    fn node(&mut self, node: u32) -> usize {
        if let Some(at) = self.nodes.get(&node) {
            return *at;
        }
        let (kind, text) = match &self.table.nodes[node as usize].0 {
            Node::Made(seed, words) => {
                let kind = match *seed {
                    TRIP => "trip",
                    1101 => "coordinate",
                    STATE => "state",
                    1105 => "other trip",
                    1106 => "step or cell of a recurrence",
                    1107 => "size",
                    _ => "free number",
                };
                (kind.to_string(), format!("{words:?}"))
            }
            Node::Load(label, place) => {
                ("load".into(), format!("b{label}[{}]", self.values(place)))
            }
            Node::Op(code, of) if *code == self.sum_over => {
                self.alone.extend(&of[1..]);
                let of: Vec<String> = of
                    .iter()
                    .map(|sum| format!("v{}", self.sum(*sum)))
                    .collect();
                ("sum over trips".into(), of.join(", "))
            }
            Node::Op(code, of) => {
                let kind = self.names.get(code).cloned();
                (
                    kind.unwrap_or_else(|| format!("operation {code}")),
                    self.values(of),
                )
            }
            Node::Most(of, literal) => {
                let mut text = self.values(of);
                if let Some(literal) = literal {
                    text += &format!(
                        " | {}",
                        q_text(&self.table.sums[*literal as usize].0.literal)
                    );
                }
                ("maximum".into(), text)
            }
            Node::Sum(sum) => ("a sum in a product".into(), format!("v{}", self.sum(*sum))),
            Node::Whole(factors) => {
                let of: Vec<String> = (factors.iter())
                    .map(|(term, times)| {
                        let factors = &self.table.terms[*term as usize].0;
                        let of: Vec<String> = (factors.iter())
                            .map(|(node, times)| format!("n{}^{times}", self.node(*node)))
                            .collect();
                        format!("({})^{times}", of.join("*"))
                    })
                    .collect();
                ("product of whole numbers".into(), of.join("*"))
            }
        };
        let at = self.nodes.len();
        self.nodes.insert(node, at);
        self.lines += &format!("n{at} = {kind} {text}\n");
        *self.size.kinds.entry(kind).or_default() += 1;
        at
    }

    fn out(&mut self, sum: u32) -> Out {
        if let Some(out) = self.outs.get(&sum) {
            return *out;
        }
        let held = &self.table.sums[sum as usize].0;
        let lone = f64::from(u8::from(!held.literal.is_zero() || held.terms.is_empty()));
        let mut all = Out {
            kept: lone,
            all: lone,
            ..Out::default()
        };
        for (term, _) in &held.terms {
            let factors = &self.table.terms[*term as usize].0;
            let choice = factors.iter().any(|(node, _)| self.flags.contains(node));
            let mut own = Out {
                kept: 1.0,
                all: 1.0,
                ..Out::default()
            };
            for (node, times) in factors {
                let of = match &self.table.nodes[*node as usize].0 {
                    Node::Sum(of) => {
                        let mut of = self.out(*of);
                        of.multiplied += 1;
                        of
                    }
                    Node::Op(code, of) if *code == self.sum_over => self.out(of[0]),
                    _ => Out {
                        kept: 1.0,
                        all: 1.0,
                        multiplied: 0,
                        degree: 1,
                    },
                };
                // The products of `times` of `n` terms, in any order.
                let choose = |n: f64| {
                    let times = (*times).min(1000);
                    (0..times).fold(1.0, |held, at| held * (n + at as f64) / (at as f64 + 1.0))
                };
                own.kept *= choose(of.kept);
                own.all *= choose(of.all);
                own.multiplied += of.multiplied * times;
                own.degree += of.degree * times;
            }
            if choice {
                (own.kept, own.multiplied, own.degree) = (1.0, 0, 1);
            }
            all.kept += own.kept;
            all.all += own.all;
            all.multiplied = all.multiplied.max(own.multiplied);
            all.degree = all.degree.max(own.degree);
        }
        self.outs.insert(sum, all);
        all
    }
}

/// The text of `items`, each a list of values and words, and how large it is. Two lists of items of one text are one.
/// The order is that of the hashes, so where two hashes agree and the items do not, two kernels that are one may have
/// two texts, and never the other way round.
pub(super) fn text(
    items: Vec<(Vec<Value>, String)>,
    flags: impl Iterator<Item = Word>,
    sum_over: u64,
) -> (String, Size) {
    TABLE.with_borrow(|table| {
        NAMES.with_borrow(|names| {
            let mut items = items;
            items.sort_by_key(|(values, text)| {
                (
                    text.clone(),
                    values.iter().map(|v| v.word).collect::<Vec<_>>(),
                )
            });
            let single = |word: Word| -> Option<u32> {
                match &table.sums[word[2] as usize].0.terms[..] {
                    [(term, _)] => match &table.terms[*term as usize].0[..] {
                        [(node, 1)] => Some(*node),
                        _ => None,
                    },
                    _ => None,
                }
            };
            let flags: HashSet<u32> = flags.filter_map(single).collect();
            let mut reader = Reader {
                table,
                flags: &flags,
                sum_over,
                names,
                lines: String::new(),
                nodes: HashMap::new(),
                sums: HashMap::new(),
                products: HashSet::new(),
                outs: HashMap::new(),
                alone: HashSet::new(),
                size: Size::default(),
            };
            for (values, text) in &items {
                let of: Vec<u32> = values.iter().map(at).collect();
                let of = reader.values(&of);
                reader.lines += &format!("store {text} {of}\n");
            }
            let alone: Vec<u32> = reader.alone.iter().copied().collect();
            let mut size = std::mem::take(&mut reader.size);
            for sum in alone {
                let out = reader.out(sum);
                size.out[0] += out.kept;
                size.out[1] = size.out[1].max(out.kept);
                size.out[2] += out.all;
                size.out[3] = size.out[3].max(out.all);
                size.multiplied = size.multiplied.max(out.multiplied);
                size.degree = size.degree.max(out.degree);
            }
            // A side of a choice is no value that stands by itself, and is measured as one.
            for sum in reader.sums.keys().copied().collect::<Vec<_>>() {
                let out = reader.out(sum);
                size.out[1] = size.out[1].max(out.kept);
                size.multiplied = size.multiplied.max(out.multiplied);
                size.degree = size.degree.max(out.degree);
            }
            size.atoms = reader.nodes.len();
            size.products = reader.products.len();
            size.sums = reader.sums.len();
            size.bytes = reader.lines.len();
            (reader.lines, size)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Buffers, Cells, Kernel, Rules, probe, symbolic};
    use crate::text::parse_body;

    fn text(of: &str) -> String {
        probe::set(probe::Settings {
            plain: 1,
            reuse: true,
            labels: probe::Labels::Tied,
            free_plain: true,
            free_sizes: true,
            symbols: true,
            symbols_order: true,
            ..probe::Settings::default()
        });
        let body = parse_body(of).expect("a body");
        let told = symbolic(Kernel::of(&body, &Buffers::new(), 1_000_000, Cells::Free));
        probe::set(probe::Settings::default());
        told.expect("a key").text
    }

    fn scalar(lines: &str) -> String {
        let loads = "a = load X[0]\nb = load X[1]\nc = load X[2]\n";
        text(&format!("{loads}{lines}O[0] = z\n"))
    }

    /// A literal goes through a sum and a sum of a loop goes to each term; a product of sums stays one.
    #[test]
    fn the_laws_and_no_more() {
        let one = |x: &str, y: &str| assert_eq!(scalar(x), scalar(y));
        let two = |x: &str, y: &str| assert_ne!(scalar(x), scalar(y));
        one(
            "p = 2.0 * a\nq = 2.0 * b\nr = p + q\nz = r * c\n",
            "p = b + a\nq = c * p\nz = 2.0 * q\n",
        );
        two(
            "p = a + b\nz = p * c\n",
            "p = a * c\nq = b * c\nz = p + q\n",
        );
        two(
            "p = a + b\nz = p / c\n",
            "p = a / c\nq = b / c\nz = p + q\n",
        );
        let fold = |lines: &str, last: &str| {
            text(&format!(
                "c = load C[0]\nfor i in 0..12:\n  x = load X[i]\n{lines}  t <- add(t, v) over i\n{last}O[0] = z\n"
            ))
        };
        // A term the trip does not move comes out, though another beside it moves.
        assert_eq!(
            fold("  v = x + c\n", "z = t * 1.0\n"),
            fold("  v = x * 1.0\n", "u = 12.0 * c\nz = t + u\n")
        );
    }

    /// A sum says which loop it is over: two loops of one count are not one.
    #[test]
    fn a_sum_says_its_loop() {
        let of = |inner: &str, outer: &str| {
            text(&format!(
                "for b in 0..12:\n  for c in 0..12:\n    h = load H[b, c]\n    s <- add(s, h) over c\n  k = load K[b]\n  for a in 0..12:\n    f = load F[a]\n    g = load K[a]\n    v = f + {inner}\n    t <- add(t, v) over a\n  w = t + {outer}\n  z <- add(z, w) over b\nO[0] = z\n"
            ))
        };
        assert_ne!(of("s", "k"), of("g", "s"));
    }

    /// A named size is an atom, so a clamp or a rounding that no size of a table tells is told.
    #[test]
    fn a_size_is_an_atom() {
        let of = |end: &str| {
            text(&format!(
                "for i in 0..4:\n  for k in 0..{end}:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n"
            ))
        };
        assert_ne!(of("(N + 7) / 16"), of("(N + 8) / 16"));
        assert_ne!(of("min(N, 20000000)"), of("N"));
        assert_eq!(of("(N + 32) / 32"), of("N / 32 + 1"));
        assert_eq!(of("min(N + 3, 10)"), of("min(N, 7) + 3"));
    }

    /// What a key says with labels that follow no name, and with the rules for folds.
    fn keyed(of: &str, folds: bool, turn: u64) -> String {
        probe::set(probe::Settings {
            plain: 1,
            reuse: true,
            free_plain: true,
            free_sizes: true,
            symbols: true,
            symbols_roles: true,
            symbols_turn: turn,
            folds: Rules {
                cut: folds,
                shift: folds,
                turn: folds,
                short: folds,
                change: folds,
                digits: folds,
            },
            ..probe::Settings::default()
        });
        let body = parse_body(of).expect("a body");
        let told = symbolic(Kernel::of(&body, &Buffers::new(), 1_000_000, Cells::Free));
        probe::set(probe::Settings::default());
        told.expect("a key").text
    }

    /// Buffers and sizes in another order are one kernel, two buffers that change places among symmetric ones too; a
    /// buffer read in the place of another is another kernel.
    #[test]
    fn a_label_follows_no_name() {
        let of = |[a, b, c, d]: [&str; 4], turn| {
            let body = format!(
                "for i in 0..12:\n  a = load {a}[i]\n  b = load {b}[i]\n  c = load {c}[i]\n  d = load {d}[i]\n  p = a - b\n  q = c - d\n  r = p * q\n  O[i] = r\n"
            );
            keyed(&body, false, turn)
        };
        let base = of(["A", "B", "C", "D"], 0);
        for (names, turn) in [
            (["D", "A", "C", "B"], 0),
            (["C", "D", "A", "B"], 3),
            (["B", "A", "D", "C"], 5),
        ] {
            assert_eq!(base, of(names, turn));
        }
        // Two that share a label for a while do not cancel.
        assert_ne!(base, of(["A", "B", "A", "B"], 0));
        assert_ne!(base, of(["A", "B", "C", "A"], 0));
        let square = |last: &str| {
            keyed(
                &format!(
                    "a = load A[0]\nb = load B[0]\nd = a - b\ns = d * d\ne = exp({last})\nz = s + e\nO[0] = z\n"
                ),
                false,
                0,
            )
        };
        assert_eq!(square("a"), square("b"));
        let sized = |n: &str, m: &str| {
            keyed(
                &format!(
                    "for i in 0..{n}:\n  for j in 0..{m}:\n    x = load X[i, j]\n    s <- add(s, x) over j\n  O[i] = s\n"
                ),
                false,
                0,
            )
        };
        assert_eq!(sized("N", "M"), sized("M", "N"));
        assert_ne!(sized("N", "M"), sized("N", "N"));
    }

    /// Two buffers that trade places only with their loop turned: one text under one order of them does not make the one
    /// the other, so both are tried.
    #[test]
    fn a_symmetry_is_taken_where_it_maps_the_two() {
        let of = |[a, b, c, d]: [&str; 4], turn| {
            let body = format!(
                "for i in 0..100:\n  for k in 0..N:\n    for j in 0..N:\n      a = load {a}[k]\n      b = load {b}[j]\n      c = load {c}[99 - k]\n      d = load {d}[j]\n      p = sub(a, b)\n      q = add(p, c)\n      r = mul(q, d)\n      y = mul(r, r)\n      s <- add(s, y) over j\n    t <- add(t, s) over k\n  O[i] = t\n"
            );
            keyed(&body, true, turn)
        };
        let names = ["A", "B", "C", "D"];
        let base = of(names, 0);
        for turn in [0, 1, 5] {
            assert_eq!(base, of(["C", "D", "B", "A"], turn), "{turn}");
        }
    }

    /// Pairs of two kernels, and of one, that turn on what a loop does with its folds: which loop a sum is over, an update
    /// that names another loop, a fold that takes in itself, a second operation, a start in every trip, and two loops
    /// around a store at a loaded place.
    #[test]
    fn a_loop_says_all_it_does_with_its_folds() {
        let sum = |read: &str| {
            format!(
                "for a in 0..13:\n  for b in 0..12:\n    for c in 0..11:\n      x = load X[{read}]\n      s <- add(s, x) over c\n    z = b <= a ? s : s\n    t <- add(t, z) over b\n  r <- add(r, t) over a\nO[0] = r\n"
            )
        };
        let map = |of: &str, over: &str| {
            format!(
                "for k in 0..40:\n  for d in 0..20 seed=false:\n    v = load V[k, d]\n    w = {of}(v)\n    s <- add(s, w) over {over}\nO[0] = s\n"
            )
        };
        // What such a fold starts from is of its first update.
        let from = |op: &str| {
            format!(
                "for a in 0..12:\n  s <- {op}(s, s) over a\n  s <- add(s, s) over a\nO[0] = s\n"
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
        let at = |read: &str| {
            format!(
                "x = load X[0]\nfor a in 0..80:\n  for b in 0..4:\n    i32 at = load I[{read}]\n    O[at] = x\n"
            )
        };
        // A state that a second loop goes on with.
        let state = |from: &str, to: &str, at: &str, seed: &str| {
            format!(
                "for k in {from}..{to}{seed}:\n  x = load X[{at}]\n  y = load Y[{at}]\n  p = s * x\n  q = p + y\n  s <- add(s, q) over k\n"
            )
        };
        let whole = state("0", "100", "k", "") + "O[0] = s\n";
        let cut = |from: &str, at: &str| {
            state("0", "40", "k", "") + &state(from, "100", at, " seed=false") + "O[0] = s\n"
        };
        for folds in [false, true] {
            for (one, two) in [
                (sum("a"), sum("b")),
                (map("exp", "k"), map("sin", "k")),
                (itself.clone(), format!("{start}O[0] = s\n")),
                (twice("add", "maximum"), twice("add", "add")),
                (twice("add", "maximum"), twice("maximum", "add")),
                (from("multiply"), from("maximum")),
                (from("multiply"), from("add")),
                (inner(""), inner(" seed=false")),
                (at("a, b"), at("b, a")),
                (whole.clone(), cut("41", "k")),
                (whole.clone(), cut("40", "139 - k")),
            ] {
                assert_ne!(keyed(&one, folds, 0), keyed(&two, folds, 0), "{one}{two}");
            }
            assert_eq!(
                keyed(&map("exp", "k"), folds, 0),
                keyed(&map("exp", "k, d"), folds, 0)
            );
        }
        assert_eq!(keyed(&whole, true, 0), keyed(&cut("40", "k"), true, 0));
    }

    /// One fold in the ways that a loop can be written, for a sum and for a maximum.
    #[test]
    fn a_fold_has_one_form() {
        for op in ["add", "maximum"] {
            let part = |s: &str, from: &str, to: &str, at: &str| {
                format!(
                    "for k in {from}..{to}:\n  a = load A[{at}]\n  b = load B[{at}]\n  p = a * b\n  {s} <- {op}({s}, p) over k\n"
                )
            };
            let one = keyed(&(part("s", "0", "N", "k") + "O[0] = s\n"), true, 0);
            let join = format!("z = {op}(s, t)\nO[0] = z\n");
            let same = [
                part("s", "3", "N + 3", "k - 3") + "O[0] = s\n",
                part("s", "0", "N", "N - 1 - k") + "O[0] = s\n",
            ];
            for body in &same {
                assert_eq!(one, keyed(body, true, 0), "{body}");
                assert_ne!(keyed(&same[0], false, 0), keyed(&same[1], false, 0));
            }
            let whole = keyed(&(part("s", "0", "40", "k") + "O[0] = s\n"), true, 0);
            let cut = |to: &str, from: &str| {
                part("s", "0", to, "k") + &part("t", from, "40", "k") + &join
            };
            assert_eq!(whole, keyed(&cut("13", "13"), true, 0));
            assert_ne!(whole, keyed(&cut("13", "14"), true, 0));
            // In digits, turned or not, it is the nest of them.
            let read = |at: &str| {
                let last = part("s", "0", "16 * N", &format!("({at}) / 16, ({at}) % 16"));
                keyed(&(last + "O[0] = s\n"), true, 0)
            };
            let nest = |by: usize| {
                let load = |of: &str| format!("    {of} = load {}[h, l]\n", of.to_uppercase());
                format!(
                    "for h in 0..N:\n  for l in 0..{by}:\n{}{}    p = a * b\n    s <- {op}(s, p) over l\n  t <- {op}(t, s) over h\nO[0] = t\n",
                    load("a"),
                    load("b")
                )
            };
            assert_eq!(read("k"), keyed(&nest(16), true, 0));
            assert_eq!(read("16 * N - 1 - k"), keyed(&nest(16), true, 0));
            assert_ne!(read("k"), keyed(&nest(15), true, 0));
            // A maximum may take a trip twice, and a sum may not.
            assert_eq!(op == "maximum", whole == keyed(&cut("14", "13"), true, 0));
        }
    }
}
