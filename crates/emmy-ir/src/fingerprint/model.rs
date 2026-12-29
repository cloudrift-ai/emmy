//! The values a kernel is run on, and the operations on them.
//!
//! The key of a kernel takes symbols for values ([`super::symbol`]), which are held exactly. The run over every cell takes
//! numbers, and this is what they are. Both have the operations of a run in common, and those are here: each asks which
//! of the two the values of this run are.
//!
//! A value of numbers is four of them modulo a prime. Sums and multiples by a literal are the plain ones, so a sum is a
//! linear combination and a literal `q` is `q` in every place. A product is the plain one seen through a scramble that
//! reads ratios, so a multiple goes through it and it does not distribute over a sum. A maximum keeps its operands in a
//! table, since a value of fixed size cannot hold them. These are the operations the proofs call lawful: two terms
//! the laws call equal get one value, whatever the loads are.
//!
//! An infinity is one more literal, a number no other has: it stands for a number that grows past every other. The laws
//! hold at each such number, so two kernels with one value agree where it has no end, as long as no operation was given
//! what has no limit there: an infinity less an infinity, or nought times one. A value says which infinities it may be
//! ([`Value::infinities`]), and those operations are refused by it ([`Value::sum`], [`Model::product`]).

use std::collections::{BTreeMap, HashMap};

use super::{fold, symbol};
use crate::Name;

/// How far the prime is below `2^61`: what `2^61` is modulo it. Modulo `2^61 - 1` it would be one, and a float would be
/// every number that is 61 powers of two away from it. This one is no number that a kernel holds, and no power of two up
/// to the largest float is one.
const SHORT: u64 = 1_857_006_519;

/// The prime every number is taken modulo.
pub(crate) const P: u64 = (1 << 61) - SHORT;

/// The end of the whole numbers an index is. Up to here a float holds each, and two of them, and two sums or differences of a
/// few, are less than the prime apart.
pub(crate) const FAR: f64 = 9.0e15;

fn reduce(x: u128) -> u64 {
    const LOW: u64 = (1 << 61) - 1;
    let folded = u128::from(x as u64 & LOW) + (x >> 61) * u128::from(SHORT);
    let folded = (folded as u64 & LOW) + (folded >> 61) as u64 * SHORT;
    let folded = (folded & LOW) + (folded >> 61) * SHORT;
    if folded >= P { folded - P } else { folded }
}

fn add(a: u64, b: u64) -> u64 {
    let sum = a + b;
    if sum >= P { sum - P } else { sum }
}

fn neg(a: u64) -> u64 {
    if a == 0 { 0 } else { P - a }
}

fn sub(a: u64, b: u64) -> u64 {
    add(a, neg(b))
}

fn mul(a: u64, b: u64) -> u64 {
    reduce(u128::from(a) * u128::from(b))
}

fn power(mut base: u64, mut exponent: u64) -> u64 {
    let mut out = 1;
    while exponent > 0 {
        if exponent & 1 == 1 {
            out = mul(out, base);
        }
        base = mul(base, base);
        exponent >>= 1;
    }
    out
}

/// `a` to the power `P - 2`, its inverse. That power starts with 30 ones in binary, and the power to a row of ones is put
/// together from shorter rows.
fn inverse(a: u64) -> u64 {
    // `of` squared `times` times, then times `by`: a row of ones made longer by the ones of `by`.
    let longer =
        |of: u64, by: u64, times: usize| mul((0..times).fold(of, |held, _| mul(held, held)), by);
    let two = longer(a, a, 1);
    let three = longer(two, a, 1);
    let six = longer(three, three, 3);
    let twelve = longer(six, six, 6);
    let all = longer(longer(twelve, twelve, 12), six, 6);
    (0..31).rev().fold(all, |held, bit| {
        let held = mul(held, held);
        match (P - 2) >> bit & 1 {
            1 => mul(held, a),
            _ => held,
        }
    })
}

/// The inverses of three numbers by one inverse, of their product. A nought has none and is given a one.
fn inverses(of: [u64; 3]) -> [u64; 3] {
    let [x, y, z] = of.map(|one| if one == 0 { 1 } else { one });
    let xy = mul(x, y);
    let all = inverse(mul(xy, z));
    let of_xy = mul(all, z);
    [mul(of_xy, y), mul(of_xy, x), mul(all, xy)]
}

/// One step of a hash of words that is the same in every process.
fn stir(state: u64, word: u64) -> u64 {
    let mut z = (state ^ word).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A hash of `words` under `seed`.
pub(crate) fn mix(seed: u64, words: &[u64]) -> u64 {
    let start = stir(0x243f_6a88_85a3_08d3, seed);
    stir(
        words.iter().fold(start, |state, word| stir(state, *word)),
        words.len() as u64,
    )
}

/// The `at`-th number of the prime's field that `hash` gives.
fn number(hash: u64, at: u64) -> u64 {
    stir(hash, at) % P
}

/// The four numbers of a value: the first two are scrambled by the last two. A symbol is held by its hash, its number in
/// the table and what kind of value it is.
pub(crate) type Word = [u64; 4];

/// A value, and beside it the number its literal part is, as a float. The float follows sums and multiples exactly
/// as far as a float does, and is read only to order two literals. One that is not finite says which infinity the value
/// may be, and is no number where it may be both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Value {
    pub word: Word,
    pub number: f64,
}

/// The number `value` is modulo the prime: a float is a whole number times a power of two.
fn embedded(value: f64) -> u64 {
    if value == 0.0 {
        return 0;
    }
    if value.is_infinite() {
        let endless = number(mix(1300, &[]), 0);
        return if value < 0.0 { neg(endless) } else { endless };
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let (whole, by) = match exponent {
        0 => (fraction << 1, -1075),
        _ => (fraction | 0x0010_0000_0000_0000, exponent - 1075),
    };
    let base = if by < 0 { P.div_ceil(2) } else { 2 };
    let field = mul(whole, power(base, by.unsigned_abs()));
    if value < 0.0 { neg(field) } else { field }
}

impl Value {
    /// The literal `value`, which is a number or an infinity.
    pub fn literal(value: f64) -> Value {
        if symbol::on() {
            return symbol::literal(value);
        }
        Value {
            word: [embedded(value); 4],
            number: value,
        }
    }

    /// The whole number `value`.
    pub fn whole(value: i64) -> Value {
        if symbol::on() {
            return symbol::whole(value);
        }
        let field = (value.rem_euclid(P as i64)) as u64;
        Value {
            word: [field; 4],
            number: value as f64,
        }
    }

    /// Whether it is a literal: the same number in every place.
    pub fn is_literal(&self) -> bool {
        if symbol::on() {
            return symbol::is_literal(self);
        }
        self.word.iter().all(|place| *place == self.word[0])
    }

    /// The whole number it is, where it is a literal that is one.
    pub fn as_whole(&self) -> Option<i64> {
        if symbol::on() {
            return symbol::as_whole(self);
        }
        (self.is_literal() && self.number.fract() == 0.0 && self.number.abs() < FAR)
            .then_some(self.number as i64)
    }

    /// Whether it may be the infinity below every number, and the one above.
    pub fn infinities(&self) -> (bool, bool) {
        let both = self.number.is_nan();
        (
            both || self.number == f64::NEG_INFINITY,
            both || self.number == f64::INFINITY,
        )
    }

    pub fn may_be_infinite(&self) -> bool {
        !self.number.is_finite()
    }

    /// Whether it is an infinity, whatever is loaded.
    fn is_infinite(&self) -> bool {
        self.is_literal() && self.number.is_infinite()
    }

    /// The same value, which may be the infinities `ends` says and no other.
    pub fn ending(self, ends: (bool, bool)) -> Value {
        let number = match ends {
            (false, false) if self.may_be_infinite() => 0.0,
            (false, false) => self.number,
            (true, false) => f64::NEG_INFINITY,
            (false, true) => f64::INFINITY,
            (true, true) => f64::NAN,
        };
        Value { number, ..self }
    }

    /// The sum as the card has it: an infinity whatever is added to it, and nothing where the two may be opposite ones.
    pub fn sum(&self, other: &Value) -> Option<Value> {
        let ((low, high), (least, most)) = (self.infinities(), other.infinities());
        match (low && most) || (high && least) {
            true => None,
            false if self.is_infinite() => Some(*self),
            false if other.is_infinite() => Some(*other),
            false => Some(self.plus(other)),
        }
    }

    /// Whether this literal is more than the literal `other`.
    fn more(&self, other: &Value) -> bool {
        match symbol::on() {
            true => symbol::more(self, other),
            false => self.number > other.number,
        }
    }

    pub fn is_zero(&self) -> bool {
        self.word == [0; 4]
    }

    pub fn plus(&self, other: &Value) -> Value {
        if symbol::on() {
            return symbol::plus(self, other).marked(self.number + other.number);
        }
        Value {
            word: std::array::from_fn(|at| add(self.word[at], other.word[at])),
            number: self.number + other.number,
        }
    }

    /// The same symbol, with `number` where that says which infinities it may be.
    fn marked(self, number: f64) -> Value {
        match number.is_finite() {
            true => self,
            false => Value { number, ..self },
        }
    }

    pub fn negated(&self) -> Value {
        if symbol::on() {
            return self.scaled(&symbol::whole(-1));
        }
        Value {
            word: self.word.map(neg),
            number: -self.number,
        }
    }

    pub fn minus(&self, other: &Value) -> Value {
        self.plus(&other.negated())
    }

    /// The product of two whole numbers of an index, which is multiplied out.
    pub fn by_place(&self, other: &Value) -> Value {
        symbol::whole_times(self, other)
    }

    /// This whole number over the literal `by`, which is not nought.
    pub fn part(&self, by: i64) -> Value {
        if symbol::on() {
            return symbol::scaled(self, &symbol::whole(by), true);
        }
        let over = inverse(Value::whole(by).word[0]);
        Value {
            word: self.word.map(|place| mul(place, over)),
            number: self.number / by as f64,
        }
    }

    /// This value times the literal `by`.
    fn scaled(&self, by: &Value) -> Value {
        if symbol::on() {
            return symbol::times(self, by).marked(self.number * by.number);
        }
        Value {
            word: self.word.map(|place| mul(place, by.word[0])),
            number: self.number * by.number,
        }
    }
}

/// The first of the last two numbers that differs from the one ahead of it, as the difference: none for a literal,
/// and a multiple of a value has that multiple of it.
fn lead(word: &Word) -> u64 {
    sub(word[3], word[2])
}

/// `word` through the scramble of a product: a function of the ratios of its last two numbers is added to its first
/// two, `times` its lead, and nothing for a literal. `back` undoes it. `over` is the inverse of the lead.
fn scrambled(word: &Word, back: bool, over: u64) -> Word {
    let lead = lead(word);
    if lead == 0 {
        return *word;
    }
    let hash = mix(200, &[mul(word[2], over), mul(word[3], over)]);
    let moved = |at: usize| {
        let by = mul(lead, number(hash, at as u64));
        if back {
            sub(word[at], by)
        } else {
            add(word[at], by)
        }
    };
    [moved(0), moved(1), word[2], word[3]]
}

/// The operands of a maximum: the values that are no literals, and the largest literal. The infinity below every number
/// is no operand beside another, and the one above is the only one.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Operands {
    /// Each with the number its literal part is.
    values: BTreeMap<Word, f64>,
    literal: Option<Value>,
    /// Whether one of them is never the infinity below every number, and whether one may be the infinity above.
    bounded: bool,
    endless: bool,
}

impl Operands {
    /// Whether the operands `start` says are no news to it: it holds a literal that is no less.
    pub fn holds(&self, start: &Operands) -> bool {
        let number = |of: &Operands| of.literal.map(|literal| literal.number);
        start.values.is_empty() && number(self) >= number(start)
    }

    /// The values it holds, the literal behind the others.
    fn each(&self) -> Vec<Value> {
        let values = self.values.iter().map(|(word, number)| Value {
            word: *word,
            number: *number,
        });
        values.chain(self.literal).collect()
    }

    /// The words of all it holds.
    pub fn words(&self, out: &mut Vec<i64>) {
        out.push(self.values.len() as i64);
        out.extend(self.values.keys().flatten().map(|word| *word as i64));
        if let Some(literal) = self.literal {
            out.push(literal.number.to_bits() as i64);
        }
    }
}

/// What an operation that has no law is told apart by: a code of its name, the same in every process, and the name.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Code(pub u64, pub Name);

impl Code {
    /// The code of the operation spelled `name`.
    pub fn of(name: &str) -> Code {
        let words: Vec<u64> = name.bytes().map(u64::from).collect();
        Code(mix(300, &words), Name::new(name))
    }
}

/// The operations, with the table of the maxima taken so far.
#[derive(Default)]
pub(crate) struct Model {
    maxima: HashMap<Word, Operands>,
}

impl Model {
    /// What the cell of the buffer under `seed` at `place` holds when the kernel starts.
    pub fn load(&self, seed: u64, place: &[i64]) -> Value {
        let words: Vec<u64> = std::iter::once(seed)
            .chain(place.iter().map(|at| *at as u64))
            .collect();
        self.made(100, &words)
    }

    /// A value no law reads, from `words`.
    fn made(&self, seed: u64, words: &[u64]) -> Value {
        let hash = mix(seed, words);
        Value {
            word: std::array::from_fn(|at| number(hash, at as u64)),
            number: 0.0,
        }
    }

    /// The product: the plain one seen through the scramble.
    pub fn times(&self, x: &Value, y: &Value) -> Value {
        if symbol::on() {
            return symbol::times(x, y);
        }
        if x.is_literal() {
            return y.scaled(x);
        }
        if y.is_literal() {
            return x.scaled(y);
        }
        // The scramble leaves the last two numbers of a word, so the lead of the product is known ahead of it, and
        // one inverse gives the three a product needs.
        let last = |at: usize| mul(x.word[at], y.word[at]);
        let over = inverses([lead(&x.word), lead(&y.word), sub(last(3), last(2))]);
        let (x, y) = (
            scrambled(&x.word, false, over[0]),
            scrambled(&y.word, false, over[1]),
        );
        let product: Word = std::array::from_fn(|at| mul(x[at], y[at]));
        Value {
            word: scrambled(&product, true, over[2]),
            number: 0.0,
        }
    }

    /// The product as the card has it: nothing where an infinity may be taken nought times. So what multiplies one is
    /// a literal.
    pub fn product(&self, x: &Value, y: &Value) -> Option<Value> {
        let (of, by) = match x.may_be_infinite() {
            true => (x, y),
            false => (y, x),
        };
        if !of.may_be_infinite() {
            return Some(self.times(x, y));
        }
        let counts = by.is_literal() && !by.is_zero() && !by.may_be_infinite();
        counts.then(|| match of.is_infinite() {
            true => Value::literal(of.number * by.number),
            false => of.scaled(by),
        })
    }

    /// The operands `value` is the maximum of: itself where it is none.
    fn known(&self, value: &Value) -> Operands {
        let (low, endless) = value.infinities();
        if symbol::on() {
            let (literals, values): (Vec<Value>, Vec<Value>) = symbol::operands(value)
                .iter()
                .partition(|one| one.is_literal());
            let number = if values.len() == 1 { value.number } else { 0.0 };
            return Operands {
                values: values.iter().map(|one| (one.word, number)).collect(),
                literal: literals.first().copied(),
                bounded: !low,
                endless,
            };
        }
        if let Some(operands) = self.maxima.get(&value.word) {
            return operands.clone();
        }
        let literal = value.is_literal();
        Operands {
            values: (!literal)
                .then_some((value.word, value.number))
                .into_iter()
                .collect(),
            literal: literal.then_some(*value),
            bounded: !low,
            endless,
        }
    }

    /// `operands` and those of `value` together.
    pub fn joined(&self, operands: &mut Operands, value: &Value) {
        let more = self.known(value);
        operands.values.extend(more.values);
        operands.literal = match (operands.literal, more.literal) {
            (Some(one), Some(other)) => Some(if other.more(&one) { other } else { one }),
            (one, other) => one.or(other),
        };
        operands.bounded |= more.bounded;
        operands.endless |= more.endless;
        match operands.literal {
            Some(literal) if literal.number == f64::INFINITY => operands.values.clear(),
            Some(literal) if literal.number == f64::NEG_INFINITY && !operands.values.is_empty() => {
                operands.literal = None;
            }
            _ => {}
        }
    }

    /// The operands of the maximum over `count` trips, of which there are `least` at least, from those of its term at the
    /// open trip of the loop `level`. An operand that no trip moves is itself where there is a trip, and so is a literal.
    /// The number a maximum starts at is itself always.
    pub fn over_trips(
        &self,
        term: &Operands,
        level: u64,
        (count, least): (&Value, i64),
    ) -> Operands {
        let mut out = Operands {
            values: BTreeMap::new(),
            literal: None,
            ..*term
        };
        let start = |one: &Value| one.number.abs() > 1e29 && one.number != f64::INFINITY;
        let first = Value::whole(0);
        for one in term.each() {
            let itself = match one.is_literal() {
                true => least >= 1 || start(&one),
                false => least >= 1 && symbol::reads(&one) & symbol::bit(level) == 0,
            };
            let over = match itself {
                true => vec![one],
                false => fold::most_over(&one, level, &first, count, least >= 0),
            };
            over.iter().for_each(|one| self.joined(&mut out, one));
        }
        (out.bounded, out.endless) = (term.bounded, term.endless);
        out
    }

    /// The value of the maximum of `operands`, which holds one at least.
    pub fn packed(&mut self, operands: &Operands) -> Value {
        let ends = (!operands.bounded, operands.endless);
        match (operands.values.len(), operands.literal) {
            (0, Some(literal)) => literal,
            (1, None) => {
                let (word, number) = operands.values.iter().next().expect("one operand");
                Value {
                    word: *word,
                    number: *number,
                }
                .ending(ends)
            }
            _ if symbol::on() => fold::most(operands.each()).ending(ends),
            _ => {
                // The operands have no order, so their hashes are added.
                let sum = operands.values.keys().fold([0u64; 2], |sum, word| {
                    let hash = mix(900, word);
                    [
                        sum[0].wrapping_add(hash),
                        sum[1].wrapping_add(stir(hash, 1)),
                    ]
                });
                let literal = operands
                    .literal
                    .map_or([0, 0], |literal| [1, literal.word[0]]);
                let value = self.made(901, &[sum[0], sum[1], literal[0], literal[1]]);
                self.maxima.insert(value.word, operands.clone());
                value.ending(ends)
            }
        }
    }

    /// The maximum of two values.
    pub fn join(&mut self, x: &Value, y: &Value) -> Value {
        let mut operands = self.known(x);
        self.joined(&mut operands, y);
        self.packed(&operands)
    }

    /// The quotient. Zero over a value is zero, a quotient of literals is its number, and a quotient by a literal
    /// whose reciprocal is exact is the product by it. Any other is told apart by its two operands in their order.
    pub fn over(&self, x: &Value, y: &Value) -> Option<Value> {
        if x.is_zero() {
            return Some(*x);
        }
        if y.is_literal() {
            if y.is_zero() {
                // A number over nothing is no number.
                return None;
            }
            if symbol::on() && (x.is_literal() || exact_reciprocal(y.number)) {
                return Some(symbol::scaled(x, y, true).marked(x.number / y.number));
            }
            if x.is_literal() || exact_reciprocal(y.number) {
                return Some(Value {
                    word: x.word.map(|place| mul(place, inverse(y.word[0]))),
                    number: x.number / y.number,
                });
            }
        }
        Some(self.applied(Code::of("quotient"), &[*x, *y]))
    }

    /// An operation with no law, on its operands in their order.
    pub fn applied(&self, code: Code, operands: &[Value]) -> Value {
        if symbol::on() {
            return symbol::applied(code.1, operands);
        }
        let words: Vec<u64> = std::iter::once(code.0)
            .chain(operands.iter().flat_map(|operand| operand.word))
            .collect();
        self.made(500, &words)
    }
}

/// Whether the reciprocal of `q` is exact: `q` is a power of two, with either sign, from `2^-126` to `2^126`.
fn exact_reciprocal(q: f64) -> bool {
    let bits = q.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    bits & 0x000f_ffff_ffff_ffff == 0 && (-126..=126).contains(&exponent)
}

/// The operands of a maximum that starts from the literal `start`.
pub(crate) fn started(start: f64) -> Operands {
    Operands {
        values: BTreeMap::new(),
        literal: Some(Value::literal(start)),
        bounded: start.is_finite(),
        endless: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values() -> (Model, Value, Value, Value) {
        let model = Model::default();
        let load = |at| model.load(7, &[at]);
        let (x, y, z) = (load(0), load(1), load(2));
        (model, x, y, z)
    }

    /// An inverse by the shorter chain is the power it stands for, and three by one inverse are the three.
    #[test]
    fn an_inverse_is_the_power_it_stands_for() {
        for a in [1, 2, 3, P - 1, 123_456_789_012_345, embedded(0.1)] {
            assert_eq!(inverse(a), power(a, P - 2));
            assert_eq!(mul(a, inverse(a)), 1);
            assert_eq!(inverses([a, 0, 7]), [inverse(a), 1, inverse(7)]);
        }
    }

    /// The laws of a sum, a product and a quotient, and what they must not have.
    #[test]
    fn the_operations_have_the_laws_and_no_more() {
        let (model, x, y, z) = values();
        let lit = Value::literal;
        // A sum is a linear combination, and a literal is its number.
        assert_eq!(x.plus(&y).word, y.plus(&x).word);
        assert!(x.minus(&x).is_zero());
        assert_eq!(lit(0.5).plus(&lit(0.25)).word, lit(0.75).word);
        assert_eq!(
            lit(0.1).plus(&lit(0.2)).plus(&lit(0.3)).word,
            lit(0.1).plus(&lit(0.2).plus(&lit(0.3))).word
        );
        assert_eq!(model.times(&lit(2.0), &x).word, x.plus(&x).word);
        // A product has no order and no nesting, one is neutral, and a multiple goes through it.
        assert_eq!(model.times(&x, &y).word, model.times(&y, &x).word);
        assert_eq!(
            model.times(&model.times(&x, &y), &z).word,
            model.times(&x, &model.times(&y, &z)).word
        );
        assert_eq!(model.times(&lit(1.0), &x).word, x.word);
        assert_eq!(
            model.times(&model.times(&lit(3.0), &x), &y).word,
            model.times(&lit(3.0), &model.times(&x, &y)).word
        );
        assert_eq!(
            model.times(&x.negated(), &y).word,
            model.times(&x, &y).negated().word
        );
        // It does not distribute over a sum.
        assert_ne!(
            model.times(&x, &y.plus(&z)).word,
            model.times(&x, &y).plus(&model.times(&x, &z)).word
        );
        // A quotient by four is a product, one by three or by a value is not.
        let quarter = model.over(&x, &lit(4.0)).unwrap();
        assert_eq!(quarter.word, model.times(&lit(0.25), &x).word);
        let third = model.over(&x, &lit(3.0)).unwrap();
        assert_ne!(
            third.word,
            model
                .times(&x, &model.over(&lit(1.0), &lit(3.0)).unwrap())
                .word
        );
        assert_ne!(
            model.over(&x, &y).unwrap().word,
            model.times(&x, &model.over(&lit(1.0), &y).unwrap()).word
        );
        assert!(model.over(&lit(0.0), &y).unwrap().is_zero());
        assert_eq!(
            model
                .over(&lit(1.0), &lit(3.0))
                .unwrap()
                .plus(&model.over(&lit(2.0), &lit(3.0)).unwrap())
                .word,
            lit(1.0).word
        );
        assert!(model.over(&x, &lit(0.0)).is_none());
    }

    /// A maximum has no order, holds an operand once, computes with literals and forgets none of its operands.
    #[test]
    fn a_maximum_keeps_its_operands() {
        let (mut model, x, y, _) = values();
        let lit = Value::literal;
        let (xy, yx) = (model.join(&x, &y), model.join(&y, &x));
        assert_eq!(xy.word, yx.word);
        assert_eq!(model.join(&x, &x).word, x.word);
        assert_eq!(model.join(&xy, &y).word, xy.word);
        assert_eq!(model.join(&lit(2.0), &lit(5.0)).word, lit(5.0).word);
        let (low, high) = (model.join(&x, &lit(-1e30)), model.join(&x, &lit(0.0)));
        assert_ne!(low.word, x.word);
        assert_eq!(model.join(&low, &lit(0.0)).word, high.word);
        // The operand that a maximum in the order of numbers can forget.
        let (yy, xy) = (model.times(&y, &y), model.times(&x, &y));
        let inner = model.join(&yy, &xy);
        assert_ne!(model.join(&y, &inner).word, inner.word);
        assert_eq!(model.join(&yy, &inner).word, inner.word);
    }

    /// A float is embedded as the number it is.
    #[test]
    fn a_literal_is_its_number() {
        let lit = Value::literal;
        assert_eq!(lit(3.0).word, Value::whole(3).word);
        assert_eq!(lit(-3.0).word, Value::whole(-3).word);
        assert_eq!(lit(0.5).plus(&lit(0.5)).word, Value::whole(1).word);
        assert_eq!(lit(1e30).plus(&lit(-1e30)).word, Value::whole(0).word);
        assert_eq!(lit(5e-324).plus(&lit(5e-324)).word, lit(1e-323).word);
        assert_eq!(Value::whole(6).as_whole(), Some(6));
        assert!(exact_reciprocal(-0.125) && exact_reciprocal(4.0) && !exact_reciprocal(3.0));
    }
}
