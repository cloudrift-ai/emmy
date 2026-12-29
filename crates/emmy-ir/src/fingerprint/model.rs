//! The values a kernel is run on, and the operations on them.
//!
//! A value is four numbers modulo a prime. Sums and multiples by a literal are the plain ones, so a sum is a linear
//! combination and a literal `q` is `q` in every place. A product is the plain one seen through a scramble that reads
//! ratios, so a multiple goes through it and it does not distribute over a sum. A maximum keeps its operands in a
//! table, since a value of fixed size cannot hold them. These are the operations the proofs call lawful: two terms
//! the laws call equal get one value, whatever the loads are.

use std::collections::BTreeSet;

use super::symbol;
use crate::hash::WordMap;

/// The prime every number is taken modulo: `2^61 - 1`.
const P: u64 = (1 << 61) - 1;

fn reduce(x: u128) -> u64 {
    let folded = (x & P as u128) + (x >> 61);
    let folded = (folded & P as u128) as u64 + (folded >> 61) as u64;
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

/// `a` to the power `P - 2`, which is 59 ones, a nought and a one: the powers to a row of ones are put together, so
/// it takes 69 products and not 119.
fn inverse(a: u64) -> u64 {
    let ones =
        |of: u64, by: u64, times: usize| mul((0..times).fold(of, |held, _| mul(held, held)), by);
    let two = ones(a, a, 1);
    let three = ones(two, a, 1);
    let six = ones(three, three, 3);
    let twelve = ones(six, six, 6);
    let all = ones(twelve, twelve, 12);
    let all = ones(all, all, 24);
    let all = ones(all, six, 6);
    let all = ones(all, three, 3);
    let all = ones(all, two, 2);
    ones(all, a, 2)
}

/// The inverses of three numbers by one inverse of their product. A nought has none and counts as a one.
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

/// [`mix`] of words that stand in no list.
pub(crate) fn mixed(seed: u64, words: impl Iterator<Item = u64>) -> u64 {
    let start = stir(0x243f_6a88_85a3_08d3, seed);
    let (state, count) = words.fold((start, 0), |(state, count), word| {
        (stir(state, word), count + 1)
    });
    stir(state, count)
}

/// The `at`-th number of the prime's field that `hash` gives.
fn number(hash: u64, at: u64) -> u64 {
    stir(hash, at) % P
}

/// The four numbers of a value: the first two are scrambled by the last two.
pub(crate) type Word = [u64; 4];

/// A value, and beside it the number its literal part is, as a float. The float follows sums and multiples exactly
/// as far as a float does, and is read only to order two literals.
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
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let (whole, by) = match exponent {
        0 => (fraction << 1, -1075),
        _ => (fraction | 0x0010_0000_0000_0000, exponent - 1075),
    };
    // Two to the 61 is one modulo the prime.
    let field = mul(whole % P, power(2, by.rem_euclid(61) as u64));
    if value < 0.0 { neg(field) } else { field }
}

impl Value {
    /// The literal `value`, which is finite.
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
        (self.is_literal() && self.number.fract() == 0.0 && self.number.abs() < 9.0e15)
            .then_some(self.number as i64)
    }

    pub fn is_zero(&self) -> bool {
        self.word == [0; 4]
    }

    pub fn plus(&self, other: &Value) -> Value {
        if symbol::on() {
            return symbol::plus(self, other);
        }
        Value {
            word: std::array::from_fn(|at| add(self.word[at], other.word[at])),
            number: self.number + other.number,
        }
    }

    pub fn negated(&self) -> Value {
        if symbol::on() {
            return symbol::scaled(self, &symbol::whole(-1), false);
        }
        Value {
            word: self.word.map(neg),
            number: -self.number,
        }
    }

    pub fn minus(&self, other: &Value) -> Value {
        self.plus(&other.negated())
    }

    /// PROTOTYPE. A number no law reads, from `words`: what stands for a trip that is kept free. Its places are four
    /// numbers of their own, so it is no literal.
    pub fn free(seed: u64, words: &[u64]) -> Value {
        if symbol::on() {
            return symbol::made(seed, words);
        }
        Model::default().made(seed, words)
    }

    /// PROTOTYPE. The product of two whole numbers that are read place by place, as an index is.
    pub fn by_place(&self, other: &Value) -> Value {
        if symbol::on() {
            return symbol::whole_times(self, other);
        }
        Value {
            word: std::array::from_fn(|at| mul(self.word[at], other.word[at])),
            number: self.number * other.number,
        }
    }

    /// PROTOTYPE. This whole number over the literal `by`, which is not nought.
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

    /// PROTOTYPE. What a sum of `count` trips is of the term `self`, which holds the trip once from each end: a
    /// linear function of the term that `count` decides. Where the count is `sure`, a term that is a literal gives
    /// it as often as there are trips.
    ///
    /// Where the term is read from one end alone, twice, `level` is the number the loop took, and the sum says it.
    pub fn summed(&self, count: &Value, sure: bool, level: Option<u64>) -> Value {
        if symbol::on() {
            let level = level.expect("symbols read a loop from one end");
            return symbol::summed(self, count, sure, level, Code::of("sum over trips").0);
        }
        let hash = match level {
            None => mix(1200, &count.word),
            Some(level) => mixed(1201, count.word.into_iter().chain([level])),
        };
        let half = inverse(2);
        let word = std::array::from_fn(|row| {
            let (mut out, mut used) = (0, 0);
            for at in 0..3 {
                let by = number(hash, (4 * row + at) as u64);
                out = add(out, mul(by, self.word[at]));
                used = add(used, by);
            }
            let last = match sure {
                true => sub(mul(count.word[row], half), used),
                false => number(hash, (4 * row + 3) as u64),
            };
            add(out, mul(last, self.word[3]))
        });
        Value {
            word,
            number: if sure {
                self.number * count.number / 2.0
            } else {
                0.0
            },
        }
    }

    /// This value times the literal `by`.
    fn scaled(&self, by: &Value) -> Value {
        if symbol::on() {
            return symbol::scaled(self, by, false);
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
/// two, `times` its lead, and nothing for a literal. `back` undoes it.
/// `over` is the inverse of the lead.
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

/// The operands of a maximum: the values that are no literals, and the largest literal.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Operands {
    values: BTreeSet<Word>,
    literal: Option<Value>,
}

impl Operands {
    /// PROTOTYPE. Whether one value is an operand of both.
    pub fn meets(&self, other: &Operands) -> bool {
        self.values.iter().any(|word| other.values.contains(word))
    }
}

/// What an operation that has no law is told apart by: its code, the same in every process.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Code(pub u64);

impl Code {
    /// The code of the operation spelled `name`.
    pub fn of(name: &str) -> Code {
        // The names are few and spelled at every operation: each is hashed once.
        thread_local! {
            static CODES: std::cell::RefCell<crate::hash::WordMap<String, u64>> = Default::default();
        }
        if let Some(code) = CODES.with_borrow(|codes| codes.get(name).copied()) {
            return Code(code);
        }
        let code = mixed(300, name.bytes().map(u64::from));
        symbol::coded(code, name);
        CODES.with_borrow_mut(|codes| codes.insert(name.to_string(), code));
        Code(code)
    }
}

/// The operations, with the table of the maxima taken so far.
#[derive(Default)]
pub(crate) struct Model {
    maxima: WordMap<Word, Operands>,
}

impl Model {
    /// What the cell of the buffer under `seed` at `place` holds when the kernel starts.
    pub fn load(&self, seed: u64, place: &[i64]) -> Value {
        let words = std::iter::once(seed).chain(place.iter().map(|at| *at as u64));
        self.of_hash(mixed(100, words))
    }

    /// PROTOTYPE. What the buffer under `seed` holds at a place that free numbers give.
    pub fn load_at(&self, seed: u64, place: &[Value]) -> Value {
        if symbol::on() {
            return symbol::load(seed, place);
        }
        let mut words = Vec::with_capacity(5 * place.len());
        for value in place {
            match value.as_whole() {
                Some(number) => words.extend([0, number]),
                None => {
                    words.push(1);
                    words.extend(value.word.map(|word| word as i64));
                }
            }
        }
        self.load(seed, &words)
    }

    /// PROTOTYPE. [`Model::applied`] for what a loop folds, whose trip it binds: that of the number `level`.
    pub fn folded(&self, code: Code, operands: &[Value], level: u64) -> Value {
        match symbol::on() {
            true => symbol::folded(code.0, operands, level),
            false => self.applied(code, operands),
        }
    }

    /// A value no law reads, from `words`.
    fn made(&self, seed: u64, words: &[u64]) -> Value {
        self.of_hash(mix(seed, words))
    }

    fn of_hash(&self, hash: u64) -> Value {
        Value {
            word: std::array::from_fn(|at| number(hash, at as u64)),
            number: 0.0,
        }
    }

    /// The product: the plain one seen through the scramble.
    pub fn times(&self, x: &Value, y: &Value) -> Value {
        if x.is_literal() {
            return y.scaled(x);
        }
        if y.is_literal() {
            return x.scaled(y);
        }
        if symbol::on() {
            return symbol::times(x, y);
        }
        // The scramble leaves the last two numbers, so the lead of the product is known ahead of it, and one inverse
        // gives all three.
        let last = |at: usize| mul(x.word[at], y.word[at]);
        let leads = [lead(&x.word), lead(&y.word), sub(last(3), last(2))];
        let over = inverses(leads);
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

    /// The operands `value` is the maximum of: itself where it is none.
    fn known(&self, value: &Value) -> Operands {
        if let Some(operands) = self.maxima.get(&value.word) {
            return operands.clone();
        }
        match value.is_literal() {
            true => Operands {
                values: BTreeSet::new(),
                literal: Some(*value),
            },
            false => Operands {
                values: BTreeSet::from([value.word]),
                literal: None,
            },
        }
    }

    /// `operands` and those of `value` together.
    pub fn joined(&self, operands: &mut Operands, value: &Value) {
        let more = self.known(value);
        operands.values.extend(more.values);
        operands.literal = match (operands.literal, more.literal) {
            (Some(one), Some(other)) => Some(
                if match symbol::on() {
                    true => symbol::more(&other, &one),
                    false => other.number > one.number,
                } {
                    other
                } else {
                    one
                },
            ),
            (one, other) => one.or(other),
        };
    }

    /// PROTOTYPE. The operands of the maximum over `count` trips, from those of its term at a trip counted from each
    /// end. The maximum goes to each operand by itself. A literal is itself where there is `sure` to be a trip, and
    /// so is an operand of both ends that `third`, the operands at another trip, holds too: no trip moves it.
    pub fn over_trips(
        &self,
        ends: &[Operands],
        third: Option<&Operands>,
        (count, level): (&Value, u64),
        sure: bool,
    ) -> Operands {
        let number = Value::whole(level as i64);
        let code = Code::of("most over trips");
        let mut out = Operands::default();
        for end in ends {
            for word in &end.values {
                let of = Value {
                    word: *word,
                    number: 0.0,
                };
                let still = sure
                    && third.is_some_and(|third| third.values.contains(word))
                    && ends.iter().all(|end| end.values.contains(word));
                if super::fold::on() {
                    if sure && !symbol::reads(word, level) {
                        out.values.insert(*word);
                        continue;
                    }
                    if sure {
                        symbol::surely(count);
                    }
                    for value in super::fold::most_over(&of, level, &Value::whole(0), count) {
                        self.joined(&mut out, &value);
                    }
                    continue;
                }
                if symbol::on() {
                    out.values
                        .insert(match sure && !symbol::reads(word, level) {
                            true => *word,
                            false => symbol::folded(code.0, &[of, *count, number], level).word,
                        });
                    continue;
                }
                out.values.insert(match still {
                    true => *word,
                    false => self.applied(code, &[of, *count, number]).word,
                });
            }
            if let Some(literal) = end.literal {
                let held = match sure || literal.number.abs() > 1e29 {
                    true => literal,
                    false => self.applied(code, &[literal, *count]),
                };
                self.joined(&mut out, &held);
            }
        }
        out
    }

    /// The value of the maximum of `operands`, which holds one at least.
    pub fn packed(&mut self, operands: &Operands) -> Value {
        if super::fold::on() {
            let of = operands.values.iter().map(|word| Value {
                word: *word,
                number: 0.0,
            });
            let value = super::fold::most(of.chain(operands.literal).collect());
            self.maxima.insert(value.word, operands.clone());
            return value;
        }
        match (operands.values.len(), operands.literal) {
            (0, Some(literal)) => literal,
            (1, None) => Value {
                word: *operands.values.iter().next().expect("one operand"),
                number: 0.0,
            },
            _ if symbol::on() => {
                let value = symbol::most(&operands.values, operands.literal);
                self.maxima.insert(value.word, operands.clone());
                value
            }
            _ => {
                // The operands have no order, so their hashes are added.
                let sum = operands.values.iter().fold([0u64; 2], |sum, word| {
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
                value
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
                return Some(symbol::scaled(x, y, true));
            }
            if x.is_literal() || exact_reciprocal(y.number) {
                return Some(Value {
                    word: x.word.map(|place| mul(place, inverse(y.word[0]))),
                    number: x.number / y.number,
                });
            }
        }
        symbol::coded(400, "quotient");
        Some(self.applied(Code(400), &[*x, *y]))
    }

    /// An operation with no law, on its operands in their order.
    pub fn applied(&self, code: Code, operands: &[Value]) -> Value {
        if symbol::on() {
            return symbol::applied(code.0, operands);
        }
        let words = std::iter::once(code.0).chain(operands.iter().flat_map(|operand| operand.word));
        self.of_hash(mixed(500, words))
    }
}

/// Whether the reciprocal of `q` is exact: `q` is a power of two, with either sign, from `2^-126` to `2^126`.
fn exact_reciprocal(q: f64) -> bool {
    let bits = q.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1023;
    bits & 0x000f_ffff_ffff_ffff == 0 && (-126..=126).contains(&exponent)
}

/// The products of `x` and `y`, lane by lane: [`Model::times`] with one inverse for all the lanes.
pub(crate) fn times_all(x: &[Value], y: &[Value]) -> Vec<Value> {
    let model = Model::default();
    let plain: Vec<bool> = (x.iter().zip(y))
        .map(|(x, y)| !x.is_literal() && !y.is_literal())
        .collect();
    // The leads, their products so far, and from the inverse of the whole product back to each one.
    let mut leads: Vec<u64> = Vec::with_capacity(3 * x.len());
    for ((x, y), _) in x.iter().zip(y).zip(&plain).filter(|(_, plain)| **plain) {
        let last = |at: usize| mul(x.word[at], y.word[at]);
        leads.extend([lead(&x.word), lead(&y.word), sub(last(3), last(2))].map(|one| one.max(1)));
    }
    let mut so_far = Vec::with_capacity(leads.len());
    let mut all = 1;
    for one in &leads {
        so_far.push(all);
        all = mul(all, *one);
    }
    let mut left = inverse(all);
    for (one, so_far) in leads.iter_mut().zip(so_far).rev() {
        let own = mul(left, so_far);
        left = mul(left, *one);
        *one = own;
    }
    let mut over = leads.chunks_exact(3);
    (x.iter().zip(y).zip(plain))
        .map(|((x, y), plain)| match plain {
            true => {
                let over = over.next().expect("three inverses");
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
            false => model.times(x, y),
        })
        .collect()
}

/// The operands of a maximum that starts from the literal `start`.
pub(crate) fn started(start: f64) -> Operands {
    Operands {
        values: BTreeSet::new(),
        literal: Some(Value::literal(start)),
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

    #[test]
    fn an_inverse_is_the_power_it_was() {
        for a in [1, 2, 3, P - 1, 123_456_789_012_345, embedded(0.1)] {
            assert_eq!(inverse(a), power(a, P - 2));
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
