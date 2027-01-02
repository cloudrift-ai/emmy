//! Values that are symbols, each held exactly in one form.
//!
//! A value is a sum: a literal, and terms with exact rational coefficients. A term is a product of factors, each with how
//! often it stands. A factor is an atom ([`Node`]), or a sum of several terms scaled so that its first coefficient is one.
//! So a product of sums is one term and is not multiplied out, since a value that rounds gives another number then. A
//! whole number in an index does not round, and a product of two is multiplied out ([`whole_times`]).
//!
//! Every part is held once in a table, so two values are one where their numbers in the table are one. The hash beside a
//! part follows what the part says and no number of the table. It settles an order, and never whether two parts are one.
//! A buffer goes into it by its colour, so that the order follows no name ([`super::order`]).

use std::cell::{Cell, RefCell};

use super::model::{Code, FAR, Value, mix};
use super::ratio::Q;
use crate::Name;
use crate::hash::{WordMap, WordSet};

/// A number nothing more is said of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Free {
    /// The trip of a loop, by the number its loop took.
    Trip(u64),
    /// What a fold holds where a trip of its loop starts: the number of the loop, and which fold.
    State(u64, u64),
    /// A coordinate of a stored cell.
    Cell(u64),
    /// The step of a recurrence, and behind it the coordinates of its cell.
    Step(u64),
    /// A named size, by its label.
    Size(u64),
    /// The infinity above every number.
    Endless,
}

/// What a loop makes of the terms of its trips. The first operand is the term, but for a carried fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Fold {
    /// The sum of the first trips: the term, and how many trips.
    Sum,
    /// A sum, a product and a maximum: the term, the first trip, and how many. A sum is one of these where the number of
    /// trips may be below nought. A maximum says whether it is known not to be.
    Terms,
    Product,
    Most(bool),
    /// The fold of this place behind some trips: how many, the first, then what each fold starts from and what a trip makes
    /// of it. It says too whether the number of trips is known not to be below nought.
    Carried(u64, bool),
}

/// The operation that asks whether two values are one, whose operands have no order.
pub(super) const EQUAL: &str = "equal";

/// The tests of a whole number of trips and sizes, and with [`EQUAL`] those of any two values: each is one or nought.
pub(super) const BELOW: &str = "below nought";
pub(super) const NOUGHT: &str = "is nought";
pub(super) const LESS: &str = "less";
pub(super) const AT_MOST: &str = "most";

/// Whether an operation is a test, which is one or nought.
pub(super) fn is_test(name: Name) -> bool {
    [BELOW, NOUGHT, LESS, AT_MOST, EQUAL].contains(&name.as_str())
}

/// What no law reads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Node {
    Free(Free),
    /// What the buffer of a label holds at a place.
    Load(u64, Vec<u32>),
    /// An operation on values in their order.
    Op(Name, Vec<u32>),
    /// The maximum of a set of values and a literal.
    Most(Vec<u32>, Option<u32>),
    /// A value of several terms, as a factor.
    Sum(u32),
    /// A product of whole numbers, each a term with how often it stands.
    Whole(Vec<(u32, u64)>),
    /// A fold over the trips of the loop that took this number. The trip is bound here and says nothing outside.
    Fold(Fold, u64, Vec<u32>),
}

/// A product: its factors, each with how often it stands.
pub(super) type Factors = Vec<(u32, u64)>;

/// A sum: the literal, and the terms with their coefficients.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Sum {
    pub literal: Q,
    pub terms: Vec<(u32, Q)>,
}

impl Sum {
    /// The number this is where `other` is nought, if its terms are a multiple of the terms of that.
    fn where_nought(&self, other: &Sum) -> Option<Q> {
        let ((first, one), (second, two)) = (self.terms.first()?, other.terms.first()?);
        let by = one / two;
        let same =
            |((term, one), (with, two)): (&(u32, Q), &(u32, Q))| term == with && *one == two * &by;
        let line = first == second
            && self.terms.len() == other.terms.len()
            && self.terms.iter().zip(&other.terms).all(same);
        line.then(|| &self.literal + &-&(&other.literal * &by))
    }
}

/// What is known of a part of the table.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known {
    pub hash: [u64; 2],
    /// The loops whose trip or state it reads, and the coordinates: a bit for each ([`bit`]).
    pub reads: u128,
    /// Of those, the ones that a test in it reads, however deep it stands.
    pub asked: u128,
    /// Whether its sign was chosen between two that no hash tells apart: buffers of one colour stand in it.
    unsure: bool,
    /// Whether it reads nothing: a number, or an infinity.
    fixed: bool,
    /// Whether it is a test, or multiplies one.
    flag: bool,
}

#[derive(Default)]
pub(super) struct Table {
    nodes: Vec<(Node, Known)>,
    of_node: WordMap<Node, u32>,
    terms: Vec<(Factors, Known)>,
    of_term: WordMap<Factors, u32>,
    sums: Vec<(Sum, Known)>,
    of_sum: WordMap<Sum, u32>,
    colours: Colours,
    /// The most trips a loop has that is written out, trip by trip.
    pub whole: i64,
    /// What [`super::fold`] worked out already.
    pub done: WordMap<[u64; 5], Value>,
    pub put: WordMap<(u64, u32, u64), super::fold::Done>,
    /// The atoms whose form was chosen between two that no hash tells apart.
    doubts: WordSet<u32>,
    pub readings: WordMap<(u32, u64), super::fold::Reading>,
}

/// What a hash says of a buffer or a size, by its label: the label itself where nothing is held here.
pub(super) type Colours = WordMap<u64, u64>;

/// The loops whose trips a fold has bound take the numbers up to here, and those that are still open the ones behind. The
/// bits of the coordinates stand last.
pub(super) const OPEN: u64 = 48;
pub(super) const CELLS: u64 = 104;

/// The most bits a number of a coefficient may have, and the most terms a product of whole numbers may be.
const BITS: u64 = 1 << 14;
const TERMS: usize = 1 << 12;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    /// Whether the runs of this thread take the laws of real numbers too.
    static REAL: Cell<bool> = const { Cell::new(false) };
    /// Set where a value passed one of the limits. The run is refused then, whatever it goes on to.
    static PAST: Cell<bool> = const { Cell::new(false) };
    static TABLE: RefCell<Table> = RefCell::new(Table::default());
}

/// Whether values are symbols now.
pub(super) fn on() -> bool {
    ON.get()
}

/// `work` with symbols for values, over a table of its own, a buffer hashed by its colour. Two buffers of one colour are
/// two still: the order of the terms follows the colours, and which values are one follows the labels.
pub(super) fn with<T>(colours: &Colours, work: impl FnOnce() -> T) -> T {
    struct Closed;
    impl Drop for Closed {
        fn drop(&mut self) {
            ON.set(false);
            TABLE.take();
        }
    }
    let mut made = Table {
        colours: colours.clone(),
        ..Table::default()
    };
    // Nought is the first sum.
    made.sum(Q::ZERO, Vec::new());
    TABLE.set(made);
    PAST.set(false);
    ON.set(true);
    let _closed = Closed;
    work()
}

/// Whether some value was too large to be held exactly.
pub(super) fn past() -> bool {
    PAST.get()
}

/// Has the run refused.
pub(super) fn passed() {
    PAST.set(true);
}

fn bounded(q: Q) -> Q {
    if q.bits() > BITS {
        passed();
        return Q::ONE;
    }
    q
}

/// The bit that says a trip or a state of the loop `level` is read.
pub(super) fn bit(level: u64) -> u128 {
    if level > 127 {
        passed();
    }
    1 << level.min(127)
}

fn hashed(tag: u64, words: &[u64]) -> [u64; 2] {
    [mix(3000 + tag, words), mix(3100 + tag, words)]
}

impl Free {
    fn reads(self) -> u128 {
        match self {
            Free::Trip(level) | Free::State(level, _) => bit(level),
            Free::Cell(at) => bit(CELLS + at),
            Free::Step(_) | Free::Size(_) | Free::Endless => 0,
        }
    }
}

impl Fold {
    pub fn name(self) -> &'static str {
        match self {
            Fold::Sum => "sum",
            Fold::Terms => "sum of",
            Fold::Product => "product",
            Fold::Most(true) => "maximum",
            Fold::Most(false) => "maximum of",
            Fold::Carried(..) => "carried",
        }
    }

    /// The numbers that tell it from every other.
    pub fn words(self) -> [u64; 3] {
        match self {
            Fold::Sum => [0, 0, 0],
            Fold::Terms => [1, 0, 0],
            Fold::Product => [2, 0, 0],
            Fold::Most(sure) => [3, sure.into(), 0],
            Fold::Carried(at, sure) => [4, sure.into(), at],
        }
    }
}

impl Table {
    pub fn sum_of(&self, sum: u32) -> &(Sum, Known) {
        &self.sums[sum as usize]
    }

    pub fn term_of(&self, term: u32) -> &(Factors, Known) {
        &self.terms[term as usize]
    }

    pub fn node_of(&self, node: u32) -> &(Node, Known) {
        &self.nodes[node as usize]
    }

    pub fn sum(&mut self, literal: Q, terms: Vec<(u32, Q)>) -> u32 {
        let literal = bounded(literal);
        let terms: Vec<(u32, Q)> = (terms.into_iter())
            .map(|(term, by)| (term, bounded(by)))
            .collect();
        let made = Sum { literal, terms };
        if let Some(at) = self.of_sum.get(&made) {
            return *at;
        }
        let parts = made.terms.iter().map(|(term, _)| self.term_of(*term).1);
        let known = Known {
            hash: self.sum_hash(&made, &Q::ONE),
            reads: parts.clone().fold(0, |reads, part| reads | part.reads),
            asked: parts.clone().fold(0, |asked, part| asked | part.asked),
            unsure: false,
            fixed: parts.clone().all(|part| part.fixed),
            flag: parts.clone().any(|part| part.flag),
        };
        let at = self.sums.len() as u32;
        self.sums.push((made.clone(), known));
        self.of_sum.insert(made, at);
        at
    }

    pub fn term(&mut self, mut factors: Factors) -> u32 {
        // One or nought is itself however often it is taken.
        for (node, times) in &mut factors {
            if self.is_flag(*node) {
                *times = 1;
            }
        }
        factors.sort_by_key(|(node, _)| (self.node_of(*node).1.hash, *node));
        if let Some(at) = self.of_term.get(&factors) {
            return *at;
        }
        let mut held = Vec::with_capacity(factors.len());
        let (mut reads, mut asked, mut unsure, mut fixed, mut flag) = (0, 0, false, true, false);
        for (node, times) in &factors {
            let known = self.node_of(*node).1;
            reads |= known.reads;
            asked |= known.asked;
            unsure ^= known.unsure && times % 2 == 1;
            fixed &= known.fixed;
            flag |= known.flag;
            held.push([known.hash[0], known.hash[1], *times]);
        }
        held.sort_unstable();
        let known = Known {
            hash: hashed(2, &held.concat()),
            reads,
            asked,
            unsure,
            fixed,
            flag,
        };
        let at = self.terms.len() as u32;
        self.terms.push((factors.clone(), known));
        self.of_term.insert(factors, at);
        at
    }

    pub fn node(&mut self, node: Node) -> u32 {
        if let Some(at) = self.of_node.get(&node) {
            return *at;
        }
        let (mut words, mut reads, mut asked) = (Vec::new(), 0, 0);
        let mut of = |table: &Table, sums: &[u32]| {
            for sum in sums {
                let known = table.sum_of(*sum).1;
                reads |= known.reads;
                asked |= known.asked;
                words.extend(known.hash);
            }
        };
        let colour = |label: &u64| *self.colours.get(label).unwrap_or(label);
        let mut unsure = false;
        let tag = match &node {
            Node::Free(free) => {
                reads = free.reads();
                words.extend(match free {
                    Free::Trip(level) => [0, *level, 0],
                    Free::State(level, at) => [1, *level, *at],
                    Free::Cell(at) => [2, *at, 0],
                    Free::Step(at) => [3, *at, 0],
                    Free::Size(label) => [4, colour(label), 0],
                    Free::Endless => [5, 0, 0],
                });
                3
            }
            Node::Load(label, place) => {
                of(self, place);
                words.push(colour(label));
                4
            }
            Node::Op(name, operands) => {
                of(self, operands);
                words.push(Code::of(name.as_str()).0);
                5
            }
            Node::Most(operands, literal) => {
                of(self, operands);
                words.push(operands.len() as u64);
                if let Some(literal) = literal {
                    words.extend(self.sum_of(*literal).1.hash);
                }
                6
            }
            Node::Sum(sum) => {
                of(self, &[*sum]);
                unsure = self.oriented(&self.sum_of(*sum).0).1;
                7
            }
            Node::Whole(factors) => {
                let mut held = Vec::with_capacity(factors.len());
                for (term, times) in factors {
                    let known = self.term_of(*term).1;
                    reads |= known.reads;
                    asked |= known.asked;
                    unsure ^= known.unsure && times % 2 == 1;
                    held.push([known.hash[0], known.hash[1], *times]);
                }
                // Two factors that no hash tells apart stand in the order of their labels.
                held.sort_unstable();
                words = held.concat();
                8
            }
            Node::Fold(fold, level, operands) => {
                of(self, operands);
                words.extend(fold.words());
                words.push(*level);
                reads &= !bit(*level);
                asked &= !bit(*level);
                9
            }
        };
        let flag = matches!(&node, Node::Op(name, _) if is_test(*name));
        let known = Known {
            hash: hashed(tag, &words),
            reads,
            asked: if flag { reads } else { asked },
            unsure,
            fixed: node == Node::Free(Free::Endless),
            flag,
        };
        let at = self.nodes.len() as u32;
        self.nodes.push((node.clone(), known));
        self.of_node.insert(node, at);
        at
    }

    /// The hash of `held` taken `times` over: its terms by their hashes and by how often each is taken.
    fn sum_hash(&self, held: &Sum, times: &Q) -> [u64; 2] {
        let mut words = Vec::new();
        (&held.literal * times).words(&mut words);
        let mut terms: Vec<([u64; 2], Q)> = (held.terms.iter())
            .map(|(term, by)| {
                let known = self.term_of(*term).1;
                let by = by * times;
                (known.hash, if known.unsure { by.abs() } else { by })
            })
            .collect();
        terms.sort();
        for (hash, by) in terms {
            words.extend(hash);
            by.words(&mut words);
        }
        hashed(1, &words)
    }

    /// What a sum is over to be a factor, so that a sum and a multiple of it are one factor, and whether its sign is one of
    /// two that no hash tells apart.
    fn oriented(&self, held: &Sum) -> (Q, bool) {
        let known = |term: u32| self.term_of(term).1;
        let sure = held.terms.iter().any(|(term, _)| !known(*term).unsure);
        let mut lead = (held.terms.iter()).filter(|(term, _)| !sure || !known(*term).unsure);
        // The terms stand by their hashes.
        let first = lead.next().expect("a sum of terms");
        let tied: Vec<&(u32, Q)> = std::iter::once(first)
            .chain(lead.take_while(|(term, _)| known(*term).hash == known(first.0).hash))
            .collect();
        if sure && tied.len() == 1 {
            return (first.1.clone(), false);
        }
        let by = (tied.iter()).map(|(_, by)| by.abs()).min().expect("a term");
        // The sum and a multiple of it are asked alike: both are taken to where the least of them is one.
        let once = by.over();
        match (self.sum_hash(held, &once)).cmp(&self.sum_hash(held, &-&once)) {
            std::cmp::Ordering::Less => (by, false),
            std::cmp::Ordering::Greater => (-&by, false),
            // The sign of some term, for one answer to a sum and to it turned.
            std::cmp::Ordering::Equal => match first.1.is_negative() {
                true => (-&by, true),
                false => (by, true),
            },
        }
    }

    pub fn atom(&mut self, node: Node) -> Value {
        let node = self.node(node);
        self.of_atom(node)
    }

    /// The value that is `node` alone.
    pub fn of_atom(&mut self, node: u32) -> Value {
        let term = self.term(vec![(node, 1)]);
        self.one_term(term)
    }

    pub fn one_term(&mut self, term: u32) -> Value {
        let sum = self.sum(Q::ZERO, vec![(term, Q::ONE)]);
        self.value(sum)
    }

    /// The value of the sum `sum`: its hash, its number in the table, and whether it is a literal, and a whole one.
    pub fn value(&self, sum: u32) -> Value {
        let (held, known) = self.sum_of(sum);
        let number = match (known.fixed, held.terms.first()) {
            (false, _) => 0.0,
            (true, None) => held.literal.as_float(),
            (true, Some((_, by))) if by.is_negative() => f64::NEG_INFINITY,
            (true, Some(_)) => f64::INFINITY,
        };
        let kind = match (sum, known.fixed) {
            (0, _) => {
                return Value {
                    word: [0; 4],
                    number,
                };
            }
            (_, false) => SYMBOL,
            (_, true) if held.terms.is_empty() && held.literal.is_whole() => WHOLE,
            (_, true) => LITERAL,
        };
        Value {
            word: [known.hash[0], known.hash[1], sum.into(), kind],
            number,
        }
    }

    pub fn literal(&mut self, q: Q) -> Value {
        let sum = self.sum(q, Vec::new());
        self.value(sum)
    }

    pub fn of(&self, value: &Value) -> &Sum {
        &self.sum_of(at(value)).0
    }

    /// Of the tests `nodes`, those that another one of them says: `a < b` says `a < b + 2`, and `a == b` says it too.
    /// Nothing where two of them never hold together, as `a == b` and `a < b` do not.
    fn said(&self, nodes: &[u32]) -> Option<Vec<u32>> {
        let asked = nodes
            .iter()
            .filter_map(|node| match &self.node_of(*node).0 {
                Node::Op(name, of) if [BELOW, NOUGHT].contains(&name.as_str()) => {
                    Some((*node, name.as_str() == NOUGHT, &self.sum_of(of[0]).0))
                }
                _ => None,
            });
        let asked: Vec<(u32, bool, &Sum)> = asked.collect();
        let mut said = Vec::new();
        for (one, equal, by) in &asked {
            for (other, other_equal, of) in asked.iter().filter(|(other, ..)| other != one) {
                if !equal {
                    if !other_equal && by.terms == of.terms && by.literal > of.literal {
                        said.push(*other);
                    }
                    continue;
                }
                // What the other one asks of where this one holds, if that is a number.
                let Some(left) = of.where_nought(by) else {
                    continue;
                };
                match if *other_equal {
                    left.is_zero()
                } else {
                    left.is_negative()
                } {
                    true => said.push(*other),
                    false => return None,
                }
            }
        }
        Some(said)
    }

    /// `term` with no test that another one it multiplies says, and nothing where it is nought for its tests.
    fn without_said(&mut self, term: u32) -> Option<u32> {
        let nodes: Vec<u32> = self.term_of(term).0.iter().map(|(node, _)| *node).collect();
        if let [node] = nodes[..] {
            let Node::Whole(factors) = self.node_of(node).0.clone() else {
                return Some(term);
            };
            let flags = factors.iter().filter_map(|(term, _)| self.flag_of(*term));
            let said = self.said(&flags.collect::<Vec<u32>>())?;
            if said.is_empty() {
                return Some(term);
            }
            let kept = factors
                .into_iter()
                .filter(|(term, _)| self.flag_of(*term).is_none_or(|flag| !said.contains(&flag)));
            let kept = kept.collect();
            return Some(self.whole_product(kept));
        }
        if !self.term_of(term).1.flag {
            return Some(term);
        }
        let said = self.said(&nodes)?;
        if said.is_empty() {
            return Some(term);
        }
        let factors = self.term_of(term).0.iter().copied();
        let kept = factors.filter(|(node, _)| !said.contains(node)).collect();
        Some(self.term(kept))
    }

    /// The terms of `parts` put together.
    pub fn collected(&mut self, literal: Q, parts: Vec<(u32, Q)>) -> Value {
        use std::collections::hash_map::Entry;
        let mut held: WordMap<u32, Q> = WordMap::default();
        for (term, by) in parts {
            let Some(term) = self.without_said(term) else {
                continue;
            };
            match held.entry(term) {
                Entry::Occupied(mut held) => *held.get_mut() += &by,
                Entry::Vacant(held) => {
                    held.insert(by);
                }
            }
        }
        let mut terms: Vec<(u32, Q)> = held.into_iter().filter(|(_, by)| !by.is_zero()).collect();
        terms.sort_by_key(|(term, _)| (self.term_of(*term).1.hash, *term));
        let sum = self.sum(literal, terms);
        self.value(sum)
    }

    /// `value` as a coefficient and the factors of one product.
    fn factors(&mut self, value: &Value) -> (Q, Factors) {
        let held = self.of(value).clone();
        if let ([(term, by)], true) = (&held.terms[..], held.literal.is_zero()) {
            return (by.clone(), self.term_of(*term).0.clone());
        }
        let first = self.oriented(&held).0;
        let scaled = self.by_number(value, &first.over());
        let node = self.node(Node::Sum(at(&scaled)));
        (first, vec![(node, 1)])
    }

    /// The one of the multiples of `value`, no literal, that a factor is.
    pub fn unscaled(&mut self, value: &Value) -> Value {
        let first = self.oriented(self.of(value)).0;
        self.by_number(value, &first.over())
    }

    /// The node `value` is, where it is one and nothing else.
    pub fn single(&self, value: &Value) -> Option<u32> {
        let held = self.of(value);
        match (&held.terms[..], held.literal.is_zero()) {
            ([(term, by)], true) if by.is_one() => match self.term_of(*term).0[..] {
                [(node, 1)] => Some(node),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn by_number(&mut self, value: &Value, by: &Q) -> Value {
        if by.is_zero() {
            return self.literal(Q::ZERO);
        }
        let held = self.of(value).clone();
        let terms = held.terms.into_iter().map(|(term, of)| (term, &of * by));
        let sum = self.sum(&held.literal * by, terms.collect());
        self.value(sum)
    }

    /// Whether the atom `node` is a test: one or nought.
    pub fn is_flag(&self, node: u32) -> bool {
        self.node_of(node).1.flag
    }

    /// The test that `term` is alone.
    pub fn flag_of(&self, term: u32) -> Option<u32> {
        match self.term_of(term).0[..] {
            [(node, 1)] if self.is_flag(node) => Some(node),
            _ => None,
        }
    }

    /// The whole numbers a term of an index is the product of. Tests taken together stand each by itself.
    pub fn whole_factors(&mut self, term: u32) -> Factors {
        let nodes = self.term_of(term).0.clone();
        if let [(node, 1)] = nodes[..]
            && let Node::Whole(of) = &self.node_of(node).0
        {
            return of.clone();
        }
        match nodes.len() > 1 && nodes.iter().all(|(node, _)| self.is_flag(*node)) {
            true => (nodes.iter())
                .map(|(node, _)| (self.term(vec![(*node, 1)]), 1))
                .collect(),
            false => vec![(term, 1)],
        }
    }

    /// The term that is the product of whole numbers.
    pub fn whole_product(&mut self, mut factors: Factors) -> u32 {
        for (term, times) in &mut factors {
            if self.flag_of(*term).is_some() {
                *times = 1;
            }
        }
        if let [(term, 1)] = factors[..] {
            return term;
        }
        let flags = factors.iter().map(|(term, _)| self.flag_of(*term));
        if let Some(flags) = flags.collect::<Option<Vec<u32>>>() {
            return self.term(flags.into_iter().map(|node| (node, 1)).collect());
        }
        factors.sort_by_key(|(term, _)| (self.term_of(*term).1.hash, *term));
        let node = self.node(Node::Whole(factors));
        self.term(vec![(node, 1)])
    }
}

/// The last word of a value: no literal, a literal, and a literal that is a whole number, as nought is too.
const SYMBOL: u64 = 1;
const LITERAL: u64 = 2;
const WHOLE: u64 = 3;

/// The number of `value` in the table.
pub(super) fn at(value: &Value) -> u32 {
    value.word[2] as u32
}

pub(super) fn table<T>(work: impl FnOnce(&mut Table) -> T) -> T {
    TABLE.with_borrow_mut(work)
}

fn joined(one: &Factors, two: &Factors) -> Factors {
    let mut out = one.clone();
    for (of, times) in two {
        match out.iter_mut().find(|(held, _)| held == of) {
            Some((_, held)) => *held = held.saturating_add(*times),
            None => out.push((*of, *times)),
        }
    }
    out
}

pub(super) fn literal(value: f64) -> Value {
    match value.is_infinite() {
        true => {
            let endless = free(Free::Endless);
            let sign = Q::float(value.signum());
            table(|t| t.by_number(&endless, &sign))
        }
        false => Value {
            number: value,
            ..table(|t| t.literal(Q::float(value)))
        },
    }
}

pub(super) fn whole(value: i64) -> Value {
    table(|t| t.literal(Q::whole(value)))
}

pub(super) fn is_literal(value: &Value) -> bool {
    value.word[3] != SYMBOL
}

pub(super) fn as_whole(value: &Value) -> Option<i64> {
    let whole = matches!(value.word[3], 0 | WHOLE) && value.number.abs() < FAR;
    whole.then_some(value.number as i64)
}

/// Whether the literal `one` is more than the literal `other`.
pub(super) fn more(one: &Value, other: &Value) -> bool {
    match one.number == other.number {
        true => table(|t| t.of(one).literal > t.of(other).literal),
        false => one.number > other.number,
    }
}

pub(super) fn free(of: Free) -> Value {
    table(|t| t.atom(Node::Free(of)))
}

pub(super) fn load(label: u64, place: &[Value]) -> Value {
    table(|t| t.atom(Node::Load(label, place.iter().map(at).collect())))
}

/// Whether the run takes the laws of real numbers too ([`super::under_real_laws`]): a product is multiplied out, `exp`
/// of a sum is a product, a quotient is a product by a reciprocal, a factor that a loop does not move leaves its sum,
/// a float type rounds nothing, and 8-bit float bits decode to the number a load of them is.
pub(super) fn real() -> bool {
    REAL.get()
}

/// `work` with the laws of real numbers on, as they were behind it.
pub(super) fn with_real_laws<T>(work: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            REAL.set(self.0);
        }
    }
    let _back = Back(REAL.replace(true));
    work()
}

const EXP: &str = "exp";
const QUOTIENT: &str = "quotient";
const RECIPROCAL: &str = "reciprocal";

fn atom_of(name: &str, operands: &[Value]) -> Value {
    table(|t| t.atom(Node::Op(Name::new(name), operands.iter().map(at).collect())))
}

/// `value` taken `times` times as a factor.
fn power(value: &Value, count: u64) -> Value {
    (1..count).fold(*value, |out, _| times(&out, value))
}

/// Under the real laws: `exp` of a sum as the product of `exp` of each of its terms, a whole multiple of a term as a power.
fn real_exp(of: &Value) -> Value {
    let held = table(|t| t.of(of).clone());
    let mut out = match held.literal.is_zero() {
        true => whole(1),
        false => atom_of(EXP, &[table(|t| t.literal(held.literal.clone()))]),
    };
    for (term, by) in &held.terms {
        let one = table(|t| t.one_term(*term));
        let count = by.abs();
        let factor = match count.is_whole() && count.as_float() <= 8.0 {
            true => {
                let one = match by.is_negative() {
                    true => table(|t| t.by_number(&one, &Q::whole(-1))),
                    false => one,
                };
                power(&atom_of(EXP, &[one]), count.as_float() as u64)
            }
            false => atom_of(EXP, &[table(|t| t.by_number(&one, by))]),
        };
        out = times(&out, &factor);
    }
    out
}

/// Under the real laws: one over `value`: of a product, the product of one over each factor, and of `exp` the `exp` of the
/// operand turned.
fn real_reciprocal(value: &Value) -> Value {
    let held = table(|t| t.of(value).clone());
    let ([(term, by)], true) = (&held.terms[..], held.literal.is_zero()) else {
        return atom_of(RECIPROCAL, &[*value]);
    };
    let mut out = table(|t| t.literal(by.over()));
    for (node, count) in table(|t| t.term_of(*term).0.clone()) {
        let factor = match table(|t| t.node_of(node).0.clone()) {
            Node::Op(name, of) if name.as_str() == EXP && of.len() == 1 => {
                let turned = table(|t| {
                    let of = t.value(of[0]);
                    t.by_number(&of, &Q::whole(-1))
                });
                real_exp(&turned)
            }
            Node::Op(name, of) if name.as_str() == RECIPROCAL && of.len() == 1 => {
                table(|t| t.value(of[0]))
            }
            _ => atom_of(RECIPROCAL, &[table(|t| t.of_atom(node))]),
        };
        out = times(&out, &power(&factor, count.min(64)));
    }
    out
}

pub(super) fn applied(name: Name, operands: &[Value]) -> Value {
    if real() {
        match (name.as_str(), operands) {
            (EXP, [of]) if !is_literal(of) => return real_exp(of),
            (QUOTIENT, [x, y]) => return times(x, &real_reciprocal(y)),
            // The number that 8-bit float bits hold is the number a load of them at that type is.
            ("from_f8e4m3" | "from_f8e5m2", [bits]) => return *bits,
            _ => {}
        }
    }
    let mut operands = operands.to_vec();
    if name.as_str() == EQUAL {
        operands.sort_by_key(|operand| operand.word);
    }
    table(|t| t.atom(Node::Op(name, operands.iter().map(at).collect())))
}

/// `fold` over the loop that took the number `level`, whose trip is bound by it.
pub(super) fn folded(fold: Fold, level: u64, operands: &[Value]) -> Value {
    table(|t| t.atom(Node::Fold(fold, level, operands.iter().map(at).collect())))
}

pub(super) fn plus(one: &Value, two: &Value) -> Value {
    table(|t| {
        let (one, two) = (t.of(one).clone(), t.of(two).clone());
        let terms = one.terms.into_iter().chain(two.terms).collect();
        t.collected(&one.literal + &two.literal, terms)
    })
}

/// `value` times the finite literal `by`, or over it.
pub(super) fn scaled(value: &Value, by: &Value, over: bool) -> Value {
    table(|t| {
        let by = t.of(by).literal.clone();
        t.by_number(value, &if over { by.over() } else { by })
    })
}

/// The product of two values. A literal goes to each term, and a product with a test is told for each answer to it.
pub(super) fn times(one: &Value, two: &Value) -> Value {
    let (by, of) = if is_literal(one) {
        (one, two)
    } else {
        (two, one)
    };
    match is_literal(by) {
        true if by.number.is_finite() => scaled(of, by, false),
        true => multiplied(by, of),
        false => table(|t| match t.by_answers(one, two) {
            Some(product) => product,
            None if real() => t.multiplied_out(one, two),
            None => t.plain_times(one, two),
        }),
    }
}

/// The most tests that a product is told by the answers to, and the most terms a choice or such a product has.
pub(super) const ANSWERS: usize = 4;
const SPREAD: usize = 64;

impl Table {
    /// The product of two values of which none is a literal, as one term.
    fn plain_times(&mut self, one: &Value, two: &Value) -> Value {
        let ((a, one), (b, two)) = (self.factors(one), self.factors(two));
        let term = self.term(joined(&one, &two));
        let sum = self.sum(Q::ZERO, vec![(term, &a * &b)]);
        self.value(sum)
    }

    /// Under the real laws: the product of two values with each term of one times each term of the other, where that is not
    /// long.
    fn multiplied_out(&mut self, one: &Value, two: &Value) -> Value {
        let (a, b) = (self.of(one).clone(), self.of(two).clone());
        let parts = |sum: &Sum| sum.terms.len() + usize::from(!sum.literal.is_zero());
        if parts(&a) * parts(&b) > SPREAD || parts(&a) * parts(&b) == 1 {
            return self.plain_times(one, two);
        }
        let mut out: Vec<(u32, Q)> = Vec::new();
        for (term, by) in &a.terms {
            if !b.literal.is_zero() {
                out.push((*term, by * &b.literal));
            }
            for (other, times) in &b.terms {
                let factors = joined(
                    &self.term_of(*term).0.clone(),
                    &self.term_of(*other).0.clone(),
                );
                out.push((self.term(factors), by * times));
            }
        }
        if !a.literal.is_zero() {
            out.extend(b.terms.iter().map(|(term, by)| (*term, by * &a.literal)));
        }
        self.collected(&a.literal * &b.literal, out)
    }

    /// The product of two values that multiply tests. A test is one or nought, so the product is the one that each answer
    /// gives, with nothing multiplied out within it: exact, whatever type it is at. So a choice goes through a product, and
    /// `f * (x - y)` is `f * x - f * y`. Nothing where there is no test, or where that would be long.
    fn by_answers(&mut self, one: &Value, two: &Value) -> Option<Value> {
        let mut tests: Vec<u32> = Vec::new();
        for value in [one, two] {
            if !self.sum_of(at(value)).1.flag {
                continue;
            }
            for (term, _) in &self.of(value).terms {
                let nodes = self.term_of(*term).0.iter().map(|(node, _)| *node);
                tests.extend(nodes.filter(|node| self.is_flag(*node)));
            }
        }
        tests.sort_unstable();
        tests.dedup();
        if tests.is_empty() || tests.len() > ANSWERS {
            return None;
        }
        let mut held = Vec::new();
        for set in 0..1usize << tests.len() {
            let on = |node: u32| tests.iter().position(|test| *test == node);
            let on = |node: u32| on(node).map(|at| set >> at & 1 == 1);
            let [one, two] = [one, two].map(|value| self.answered(value, &on));
            held.push(match (is_literal(&one), is_literal(&two)) {
                (true, _) => self.by_number(&two, &self.of(&one).literal.clone()),
                (_, true) => self.by_number(&one, &self.of(&two).literal.clone()),
                _ => self.plain_times(&one, &two),
            });
        }
        self.told(&tests, &held)
    }

    /// The value that is one of `held` for each answer to `tests`: the one whose number has a bit for each test that holds.
    /// Nothing where it would be long.
    pub fn told(&mut self, tests: &[u32], held: &[Value]) -> Option<Value> {
        // What each is, and what that is more than it is where fewer tests hold.
        let parts = held.iter().map(|value| {
            let held = self.of(value);
            let terms = held.terms.iter();
            let terms = terms.map(|(term, by)| (self.term_of(*term).0.clone(), by.clone()));
            std::iter::once((Vec::new(), held.literal.clone()))
                .chain(terms)
                .collect()
        });
        let held: Vec<Vec<(Factors, Q)>> = parts.collect();
        if held.iter().map(Vec::len).sum::<usize>() > SPREAD {
            return None;
        }
        let (mut literal, mut out) = (Q::ZERO, Vec::new());
        for set in 0..held.len() {
            let flags = tests
                .iter()
                .enumerate()
                .filter(|(at, _)| set >> at & 1 == 1);
            let flags: Factors = flags.map(|(_, node)| (*node, 1)).collect();
            for (within, parts) in held
                .iter()
                .enumerate()
                .filter(|(within, _)| within & set == *within)
            {
                let odd = (set.count_ones() - within.count_ones()) % 2 == 1;
                for (factors, by) in parts {
                    let by = if odd { -by } else { by.clone() };
                    match flags.is_empty() && factors.is_empty() {
                        true => literal += &by,
                        false => out.push((self.term(joined(&flags, factors)), by)),
                    }
                }
            }
        }
        Some(self.collected(literal, out))
    }

    /// `value` with each test that `on` answers one or nought.
    fn answered(&mut self, value: &Value, on: &dyn Fn(u32) -> Option<bool>) -> Value {
        let held = self.of(value).clone();
        let (mut literal, mut parts) = (held.literal, Vec::new());
        for (term, by) in held.terms {
            let factors = self.term_of(term).0.clone();
            if factors.iter().any(|(node, _)| on(*node) == Some(false)) {
                continue;
            }
            let left: Factors = (factors.into_iter())
                .filter(|(node, _)| on(*node).is_none())
                .collect();
            match left.is_empty() {
                true => literal += &by,
                false => parts.push((self.term(left), by)),
            }
        }
        self.collected(literal, parts)
    }
}

/// The product of an infinity and a value, each term by itself.
fn multiplied(by: &Value, of: &Value) -> Value {
    table(|t| {
        let (one, two) = (t.of(by).clone(), t.of(of).clone());
        let mut parts: Vec<(u32, Q)> = Vec::new();
        for (x, a) in &one.terms {
            parts.push((*x, a * &two.literal));
            for (y, b) in &two.terms {
                let factors = joined(&t.term_of(*x).0, &t.term_of(*y).0);
                parts.push((t.term(factors), a * b));
            }
        }
        parts.extend(two.terms.iter().map(|(y, b)| (*y, b * &one.literal)));
        t.collected(&one.literal * &two.literal, parts)
    })
}

/// The choice by the test `flag` of a whole number that is `more` than another, multiplied out where that is not long: a
/// choice in a choice is then one sum, whichever of the two is asked first.
pub(super) fn whole_choice(flag: &Value, more: &Value) -> Value {
    let size = |of: &Value| table(|t| t.of(of).terms.len() + 1);
    match size(flag).saturating_mul(size(more)) <= SPREAD {
        true => whole_times(flag, more),
        false => times(flag, more),
    }
}

/// The product of two whole numbers of an index, multiplied out.
pub(super) fn whole_times(one: &Value, two: &Value) -> Value {
    table(|t| {
        let (one, two) = (t.of(one).clone(), t.of(two).clone());
        if one.terms.len().saturating_mul(two.terms.len()) > TERMS {
            passed();
            return t.literal(Q::ONE);
        }
        let mut parts: Vec<(u32, Q)> = Vec::new();
        for (x, a) in &one.terms {
            parts.push((*x, a * &two.literal));
            for (y, b) in &two.terms {
                let factors = joined(&t.whole_factors(*x), &t.whole_factors(*y));
                parts.push((t.whole_product(factors), a * b));
            }
        }
        parts.extend(two.terms.iter().map(|(y, b)| (*y, b * &one.literal)));
        t.collected(&one.literal * &two.literal, parts)
    })
}

/// Whether `value` is one atom and nothing else.
pub(super) fn is_atom(value: &Value) -> bool {
    table(|t| t.single(value).is_some())
}

/// The maximum of a set of values, of which no two are one.
pub(super) fn most(of: &[Value], literal: Option<Value>) -> Value {
    let mut words: Vec<_> = of.iter().map(|value| value.word).collect();
    words.sort_unstable();
    let of = words.iter().map(|word| word[2] as u32).collect();
    table(|t| t.atom(Node::Most(of, literal.as_ref().map(at))))
}

/// The operands of the maximum `value` is, its literal behind the others: itself alone where it is none.
pub(super) fn operands(value: &Value) -> Vec<Value> {
    let found = table(|t| match &t.node_of(t.single(value)?).0 {
        Node::Most(of, literal) => {
            let of = of.iter().chain(literal);
            Some(of.map(|of| t.value(*of)).collect::<Vec<_>>())
        }
        _ => None,
    });
    found.unwrap_or_else(|| vec![*value])
}

/// Marks the atoms of `value`, whose form was chosen between two that no hash tells apart.
pub(super) fn doubted(value: &Value) {
    table(|t| {
        for (term, _) in t.of(value).terms.clone() {
            let nodes = t.term_of(term).0.iter().map(|(node, _)| *node);
            let nodes: Vec<u32> = nodes.collect();
            t.doubts.extend(nodes);
        }
    });
}

/// Whether the form of the atom `node` was chosen so.
pub(super) fn is_doubted(node: u32) -> bool {
    table(|t| t.doubts.contains(&node))
}

/// Whether the first term of `value`, in the order of its terms, is taken fewer times than none: the same for a value and
/// a multiple of it, and the other way round for the value turned. Beside it stands whether no hash tells the two apart.
pub(super) fn leads_below(value: &Value) -> (bool, bool) {
    table(|t| {
        let held = t.of(value);
        if held.terms.is_empty() {
            return (held.literal.is_negative(), false);
        }
        let (by, unsure) = t.oriented(held);
        (by.is_negative(), unsure)
    })
}

/// The loops and the coordinates `value` reads, by their bits.
pub(super) fn reads(value: &Value) -> u128 {
    table(|t| t.sum_of(at(value)).1.reads)
}

/// Prototype ([`super::memo`]): values with their free symbols replaced, each put in its one form again through the
/// table. A fold keeps the form its run gave it: only its operands are replaced.
pub(super) struct Renamed<'a> {
    map: &'a dyn Fn(Free) -> Free,
    /// Whether a sum over a loop is counted again behind the renaming ([`super::fold::summed`]): the way to count it
    /// follows hashes that read the numbers of the trips around it.
    again: Option<u64>,
    /// The number of a loop whose folds within stand as they are: they bind that number for themselves.
    pub bound: Option<u64>,
    nodes: WordMap<u32, Value>,
    terms: WordMap<u32, Value>,
    sums: WordMap<u32, Value>,
}

impl<'a> Renamed<'a> {
    /// With `again`, a sum over a loop is counted again, its trip under that number meanwhile: one no loop has.
    pub fn by(map: &'a dyn Fn(Free) -> Free, again: Option<u64>) -> Renamed<'a> {
        Renamed {
            map,
            again,
            bound: None,
            nodes: WordMap::default(),
            terms: WordMap::default(),
            sums: WordMap::default(),
        }
    }

    pub fn value(&mut self, value: &Value) -> Value {
        self.sum(at(value))
    }

    fn sum(&mut self, sum: u32) -> Value {
        if let Some(held) = self.sums.get(&sum) {
            return *held;
        }
        let held = table(|t| t.sum_of(sum).0.clone());
        let mut literal = held.literal.clone();
        let mut parts: Vec<(u32, Q)> = Vec::new();
        for (term, by) in &held.terms {
            let value = self.term(*term);
            let of = table(|t| t.of(&value).clone());
            literal = &literal + &(&of.literal * by);
            parts.extend(
                of.terms
                    .into_iter()
                    .map(|(term, times)| (term, &times * by)),
            );
        }
        let out = table(|t| t.collected(literal, parts));
        self.sums.insert(sum, out);
        out
    }

    fn term(&mut self, term: u32) -> Value {
        if let Some(held) = self.terms.get(&term) {
            return *held;
        }
        let factors = table(|t| t.term_of(term).0.clone());
        // A sum over a loop counted again may be the difference of two where it was an atom. Alone in its term it is
        // that value, and no factor of a product.
        if let [(node, 1)] = factors[..]
            && self.again.is_some()
            && table(|t| matches!(t.node_of(node).0, Node::Fold(..)))
        {
            let made = self.node(node);
            self.terms.insert(term, made);
            return made;
        }
        let mut coefficient = Q::ONE;
        let mut out: Factors = Vec::new();
        for (node, times) in factors {
            let value = self.node(node);
            let (by, of) = table(|t| t.factors(&value));
            for _ in 0..times.min(64) {
                coefficient = &coefficient * &by;
            }
            let of: Factors = (of.into_iter())
                .map(|(node, held)| (node, held.saturating_mul(times)))
                .collect();
            out = joined(&out, &of);
        }
        let made = table(|t| {
            let term = t.term(out);
            t.collected(Q::ZERO, vec![(term, coefficient)])
        });
        self.terms.insert(term, made);
        made
    }

    fn node(&mut self, node: u32) -> Value {
        if let Some(held) = self.nodes.get(&node) {
            return *held;
        }
        let held = table(|t| t.node_of(node).0.clone());
        let out = match held {
            Node::Fold(_, level, _) if Some(level) == self.bound => table(|t| t.of_atom(node)),
            Node::Free(of) => free((self.map)(of)),
            Node::Load(label, place) => {
                let place: Vec<Value> = place.iter().map(|sum| self.sum(*sum)).collect();
                load(label, &place)
            }
            Node::Op(name, operands) => {
                let operands: Vec<Value> = operands.iter().map(|sum| self.sum(*sum)).collect();
                applied(name, &operands)
            }
            Node::Most(operands, literal) => {
                let operands: Vec<Value> = operands.iter().map(|sum| self.sum(*sum)).collect();
                let literal = literal.map(|sum| self.sum(sum));
                most(&operands, literal)
            }
            Node::Sum(sum) => self.sum(sum),
            Node::Whole(factors) => {
                let mut product = whole(1);
                for (term, times) in factors {
                    let value = self.term(term);
                    for _ in 0..times.min(64) {
                        product = whole_times(&product, &value);
                    }
                }
                product
            }
            Node::Fold(fold, level, operands) => {
                let operands: Vec<Value> = operands.iter().map(|sum| self.sum(*sum)).collect();
                let open = |scratch: u64| super::fold::renumbered(&operands[0], level, scratch);
                match (self.again, fold) {
                    (Some(scratch), Fold::Sum) => {
                        super::fold::summed(&open(scratch), scratch, &whole(0), &operands[1], true)
                    }
                    (Some(scratch), Fold::Terms) => {
                        let (first, count) = (&operands[1], &operands[2]);
                        super::fold::summed(&open(scratch), scratch, first, count, false)
                    }
                    // A fold binds the number its loop took, so a renaming of that number renames what it binds.
                    _ => match (self.map)(Free::Trip(level)) {
                        Free::Trip(to) => folded(fold, to, &operands),
                        _ => folded(fold, level, &operands),
                    },
                }
            }
        };
        self.nodes.insert(node, out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fingerprint::fold;
    use crate::fingerprint::model::Model;

    /// `work` on three loads, with symbols for values.
    fn values(work: impl FnOnce(Model, [Value; 3])) {
        with(&Colours::default(), || {
            let loads = [1, 2, 3].map(|label| load(label, &[whole(0)]));
            work(Model::default(), loads);
            assert!(!past());
        });
    }

    fn one(x: &Value, y: &Value) {
        assert_eq!(x.word, y.word);
    }

    fn two(x: &Value, y: &Value) {
        assert_ne!(x.word, y.word);
    }

    /// A sum is one list of terms and a product one list of factors, whatever order they came in, and a literal is exact.
    #[test]
    fn the_operations_have_the_laws_and_no_more() {
        values(|model, [x, y, z]| {
            let lit = Value::literal;
            one(&x.plus(&y).minus(&x), &y);
            one(&x.minus(&x), &whole(0));
            assert!(x.minus(&x).is_zero());
            one(&x.plus(&x), &model.times(&lit(2.0), &x));
            // A float is the number it is: a tenth, two tenths and three are no six tenths, in any order.
            let tenths = lit(0.1).plus(&lit(0.2)).plus(&lit(0.3));
            one(&tenths, &lit(0.3).plus(&lit(0.1)).plus(&lit(0.2)));
            two(&tenths, &lit(0.6));
            one(
                &lit(1e300).plus(&lit(5e-324)).minus(&lit(1e300)),
                &lit(5e-324),
            );
            one(
                &model.times(&model.times(&x, &y), &z),
                &model.times(&z, &model.times(&y, &x)),
            );
            one(
                &model.times(&x.negated(), &y),
                &model.times(&x, &y).negated(),
            );
            // A multiple of a sum is one factor with it, and a product of sums is not multiplied out.
            let (sum, twice) = (x.plus(&y), x.plus(&y).plus(&x).plus(&y));
            one(
                &model.times(&twice, &z),
                &model.times(&sum, &z).plus(&model.times(&sum, &z)),
            );
            two(
                &model.times(&sum, &z),
                &model.times(&x, &z).plus(&model.times(&y, &z)),
            );
            one(
                &model.times(&x.minus(&y), &z),
                &model.times(&y.minus(&x), &z).negated(),
            );
            // A quotient by a power of two is a product, and no other is.
            one(
                &model.over(&x, &lit(4.0)).unwrap(),
                &model.times(&lit(0.25), &x),
            );
            let third = model.over(&lit(1.0), &lit(3.0)).unwrap();
            two(
                &model.over(&x, &lit(3.0)).unwrap(),
                &model.times(&x, &third),
            );
            one(&third.plus(&third).plus(&third), &whole(1));
        });
    }

    /// A maximum is a set of operands and the largest literal.
    #[test]
    fn a_maximum_is_a_set() {
        values(|mut model, [x, y, z]| {
            let xy = model.join(&x, &y);
            one(&xy, &model.join(&y, &x));
            one(&model.join(&xy, &x), &xy);
            let (left, right) = (model.join(&xy, &z), model.join(&y, &z));
            one(&left, &model.join(&x, &right));
            let low = model.join(&xy, &Value::literal(0.1));
            one(
                &model.join(&low, &Value::literal(0.3)),
                &model.join(&xy, &Value::literal(0.3)),
            );
            two(&low, &xy);
        });
    }

    /// A whole number of an index is multiplied out, and a digit of one drops what its base goes into.
    #[test]
    fn a_whole_number_of_an_index_is_multiplied_out() {
        values(|_, [x, ..]| {
            let [a, n, m] = [Free::Trip(OPEN), Free::Size(7), Free::Size(8)].map(free);
            let sum = a.plus(&n).plus(&whole(3));
            one(
                &sum.by_place(&m),
                &m.by_place(&a)
                    .plus(&n.by_place(&m))
                    .plus(&m.plus(&m).plus(&m)),
            );
            one(&a.by_place(&n).by_place(&m), &m.by_place(&a).by_place(&n));
            let eight = whole(8);
            let far = a.plus(&n.by_place(&m).by_place(&eight)).plus(&whole(19));
            one(
                &fold::low_digit(&far, &eight),
                &fold::low_digit(&a.plus(&whole(3)), &eight),
            );
            // A load may be no whole number, so its multiples stay.
            let loaded = a.plus(&x.plus(&x).plus(&x).plus(&x));
            two(
                &fold::low_digit(&loaded, &whole(4)),
                &fold::low_digit(&a, &whole(4)),
            );
        });
    }

    /// A test of a whole number has one form: with its common factor out, and asked from one of its two sides.
    #[test]
    fn a_test_of_a_whole_number_has_one_form() {
        values(|_, [x, ..]| {
            let [a, n] = [Free::Trip(OPEN), Free::Size(7)].map(free);
            let times = |value: &Value, by| value.by_place(&whole(by));
            // `4 * a - 5 < 0` is `a - 2 < 0`, and `a - n < 0` is no `n - a <= 0`, which is one less `a - n <= 0`.
            one(
                &fold::below(&times(&a, 4).minus(&whole(5))),
                &fold::below(&a.minus(&whole(2))),
            );
            let less = fold::below(&a.minus(&n));
            one(
                &whole(1).minus(&less),
                &fold::below(&n.minus(&a).minus(&whole(1))),
            );
            two(&whole(1).minus(&less), &fold::below(&n.minus(&a)));
            one(
                &fold::is_nought(&a.minus(&n)),
                &fold::is_nought(&times(&n, 3).minus(&times(&a, 3))),
            );
            // A load is no whole number for sure, so nothing is taken out of a test of one. A choice between whole numbers is.
            let twice = |of: &Value| times(of, 2).minus(&whole(1));
            two(&fold::below(&twice(&x)), &fold::below(&x.minus(&whole(1))));
            let chosen = Model::default().times(&less, &a.plus(&times(&n, 3)));
            one(
                &fold::below(&twice(&chosen)),
                &fold::below(&chosen.minus(&whole(1))),
            );
        });
    }

    /// An infinity goes to each term of what it is taken by, and is a literal by itself.
    #[test]
    fn an_infinity_is_a_literal() {
        values(|model, [x, y, _]| {
            let endless = Value::literal(f64::INFINITY);
            assert!(endless.is_literal() && endless.number == f64::INFINITY);
            one(&endless.negated(), &Value::literal(f64::NEG_INFINITY));
            assert_eq!(endless.negated().number, f64::NEG_INFINITY);
            let sum = model.times(&endless, &x.plus(&y));
            one(
                &sum,
                &model.times(&endless, &x).plus(&model.times(&y, &endless)),
            );
            one(&x.sum(&endless).unwrap(), &endless);
            assert!(endless.sum(&endless.negated()).is_none());
        });
    }
}
