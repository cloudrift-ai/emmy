//! Digest material: the `Key` tree every number, parameter and tie is spelled in, and its hash.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, OnceLock};

use crate::Name;
use crate::closed_set;
use crate::expr::Num;
use crate::expr::{Expr, ExprType, Expression};
use crate::hash::Words;

/// Digest material: a tree of primitives, hashed to a number and ordered totally.
///
/// Two keys compare by their shape first, which is all they are with every literal left blank, and then by those
/// literals in the order the shape holds them, as numbers. So no size, offset or multiple takes part in an order
/// before everything else ties: a kernel at another size orders its parts alike.
#[derive(Clone, Debug)]
pub enum Key {
    None,
    Bool(bool),
    /// A place: a position, a rank, a binding depth. A number the program spells is a [`Key::Literal`].
    Int(i64),
    /// A name, or a short text of a closed vocabulary (a tag, a dtype, an operation): interned.
    Str(Name),
    /// A text of its own, hashed like a `Str`: a body's text, which no table should keep.
    Text(Box<str>),
    /// A number the program spells: an extent, an offset, a multiple, a constant.
    Literal(Num),
    Num(Number),
    Tuple(Vec<Key>),
    /// A tuple of places, one [`Key::Int`] each, held as the numbers they are: a value maps every parameter of what it
    /// reads onto its own. It hashes, compares and orders as that tuple.
    Places(Box<[u32]>),
    /// A parameter, shared rather than copied: it hashes, compares and orders as the key it holds.
    Param(Param),
}

/// What something is, as one number: the hash of its key. Two numbers are equal by their hashes and ordered by the keys
/// they hold, so no order follows a hash.
#[derive(Clone)]
pub struct Number(Arc<Hashed>);

struct Hashed {
    exact: u128,
    /// The hash of the key's shape, taken the first time the number is ordered.
    shape: OnceLock<u128>,
    key: Key,
}

impl Number {
    /// The number's hash as hex: the identity it spells.
    pub fn hex(&self) -> String {
        format!("{:032x}", self.0.exact)
    }

    /// The hash of the key's shape. The numbers the key holds take theirs first, as deep as values read one another,
    /// one by one and not one inside the other.
    fn shape(&self) -> u128 {
        let mut waiting = vec![self];
        while let Some(number) = waiting.last() {
            let before = waiting.len();
            if number.0.shape.get().is_none() {
                number.0.key.unshaped(&mut waiting);
            }
            if waiting.len() == before {
                let number = waiting.pop().unwrap();
                number.0.shape.get_or_init(|| number.0.key.hashed(true));
            }
        }
        *self.0.shape.get().unwrap()
    }
}

impl std::fmt::Debug for Number {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.hex())
    }
}

impl PartialEq for Number {
    fn eq(&self, other: &Number) -> bool {
        self.0.exact == other.0.exact
    }
}

impl Eq for Number {}

impl Hash for Number {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u128(self.0.exact);
    }
}

impl Ord for Number {
    fn cmp(&self, other: &Number) -> Ordering {
        match self == other {
            true => Ordering::Equal,
            false => self.0.key.cmp(&other.0.key),
        }
    }
}

impl PartialOrd for Number {
    fn partial_cmp(&self, other: &Number) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A number holds the numbers it is made of, as deep as a body's values read one another: they are dropped one by one
/// and not one inside the other.
impl Drop for Hashed {
    fn drop(&mut self) {
        let mut held = vec![std::mem::replace(&mut self.key, Key::None)];
        while let Some(key) = held.pop() {
            match key {
                Key::Tuple(parts) => held.extend(parts),
                Key::Num(Number(number)) => {
                    if let Some(mut last) = Arc::into_inner(number) {
                        held.push(std::mem::replace(&mut last.key, Key::None));
                    }
                }
                _ => {}
            }
        }
    }
}

closed_set! {
    /// The tags digest material carries. A tag's text is identity material.
    pub enum Tag ("digest tag") {
        Block = "block", Stmt = "stmt", Fixed = "fixed", Open = "open",
        Expr = "expr", Coordinate = "c", Operand = "v", Free = "free", State = "state", Buffer = "buffer",
        Bound = "bound", Parameter = "parameter",
        Load = "load", Assign = "assign", Affine = "affine", Init = "init", Reduce = "reduce",
        Select = "select", Store = "store", Loop = "loop", Cond = "cond", Other = "other",
        Composite = "composite", Call = "call",
    }
}

impl Key {
    pub fn str(text: &str) -> Key {
        Key::Str(Name::new(text))
    }

    pub fn text(text: String) -> Key {
        Key::Text(text.into())
    }

    pub fn tag(tag: Tag) -> Key {
        // Each tag's name is interned once: a key is built millions of times, and interning takes a global lock.
        static NAMES: std::sync::OnceLock<Vec<Name>> = std::sync::OnceLock::new();
        let names =
            NAMES.get_or_init(|| Tag::ALL.iter().map(|tag| Name::new(tag.text())).collect());
        Key::Str(names[tag as usize])
    }

    pub fn float(value: f64) -> Key {
        Key::Literal(Num::Float(value))
    }

    /// An integer the program spells.
    pub fn literal(value: i64) -> Key {
        Key::Literal(Num::Int(value))
    }

    pub fn tuple(parts: impl IntoIterator<Item = Key>) -> Key {
        Key::Tuple(parts.into_iter().collect())
    }

    pub fn option(text: Option<&str>) -> Key {
        text.map_or(Key::None, Key::str)
    }

    /// The bytes the hash reads, appended to `out`: a byte tag per primitive, lengths as eight little-endian bytes.
    /// With `shape` every literal is its tag alone.
    fn write(&self, shape: bool, out: &mut Vec<u8>) {
        out.push(self.peeled().rank());
        match self.peeled() {
            Key::None | Key::Param(_) => {}
            Key::Literal(_) if shape => {}
            Key::Bool(v) => out.push(*v as u8),
            Key::Int(v) => out.extend_from_slice(&v.to_le_bytes()),
            Key::Str(s) => Key::write_text(s, out),
            Key::Text(s) => Key::write_text(s, out),
            Key::Literal(value) => {
                let (kind, bits) = literal_bits(*value);
                out.push(kind);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Key::Num(number) => {
                let hash = if shape {
                    number.shape()
                } else {
                    number.0.exact
                };
                out.extend_from_slice(&hash.to_le_bytes());
            }
            Key::Tuple(parts) => {
                out.extend_from_slice(&(parts.len() as u64).to_le_bytes());
                for part in parts {
                    part.write(shape, out);
                }
            }
            Key::Places(places) => {
                out.extend_from_slice(&(places.len() as u64).to_le_bytes());
                for place in places {
                    out.push(Key::Int(0).rank());
                    out.extend_from_slice(&i64::from(*place).to_le_bytes());
                }
            }
        }
    }

    /// The key a parameter holds, or the key itself.
    fn peeled(&self) -> &Key {
        match self {
            Key::Param(param) => param.key(),
            other => other,
        }
    }

    /// The variant's position, which orders two keys of different variants and tags its bytes.
    fn rank(&self) -> u8 {
        match self {
            Key::None => 0,
            Key::Bool(_) => 1,
            Key::Int(_) => 2,
            Key::Str(_) => 3,
            Key::Text(_) => 4,
            Key::Literal(_) => 5,
            Key::Num(_) => 6,
            Key::Tuple(_) | Key::Places(_) => 7,
            Key::Param(_) => unreachable!("a peeled key is never a parameter"),
        }
    }

    fn write_text(text: &str, out: &mut Vec<u8>) {
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }

    /// The numbers this key holds whose shape has no hash yet, onto `out`.
    fn unshaped<'a>(&'a self, out: &mut Vec<&'a Number>) {
        match self.peeled() {
            Key::Num(number) if number.0.shape.get().is_none() => out.push(number),
            Key::Tuple(parts) => parts.iter().for_each(|part| part.unshaped(out)),
            _ => {}
        }
    }

    /// The first sixteen bytes of the BLAKE3 hash of the key's bytes ([`Key::write`]), little-endian. The bytes are
    /// gathered in one buffer and hashed at once, which costs far less than feeding the hasher a primitive at a time.
    fn hashed(&self, shape: bool) -> u128 {
        thread_local! {
            static BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let digest = BYTES.with(|bytes| {
            let mut bytes = bytes.borrow_mut();
            bytes.clear();
            self.write(shape, &mut bytes);
            blake3::hash(&bytes)
        });
        let mut head = [0u8; 16];
        head.copy_from_slice(&digest.as_bytes()[..16]);
        u128::from_le_bytes(head)
    }

    /// The key's number.
    pub fn number(self) -> Number {
        Number(Arc::new(Hashed {
            exact: self.hashed(false),
            shape: OnceLock::new(),
            key: self,
        }))
    }

    /// The order of two keys: by their shapes, every literal blank, or, where `literals`, of two keys of one shape by
    /// their literals in the order the shape holds them. What two numbers share is passed over by its hash, so the
    /// walk goes down one path to the first part that differs, as deep as the values read one another.
    fn compare(&self, other: &Key, literals: bool) -> Ordering {
        // What is left to compare, the next on top: two keys, or how the lengths of two tuples compare.
        let mut left = vec![Ok((self, other))];
        while let Some(next) = left.pop() {
            let (a, b) = match next {
                Ok((a, b)) => (a.peeled(), b.peeled()),
                Err(Ordering::Equal) => continue,
                Err(longer) => return longer,
            };
            let order = match (a, b) {
                (Key::Literal(a), Key::Literal(b)) if literals => {
                    let exactly = || literal_bits(*a).cmp(&literal_bits(*b));
                    // A machine decides the sign of the NaN an operation gives, and a text holds none.
                    let read = |value: Num| match value.as_f64() {
                        nan if nan.is_nan() => f64::NAN,
                        value => value,
                    };
                    match (a, b) {
                        (Num::Int(a), Num::Int(b)) => a.cmp(b),
                        _ => read(*a).total_cmp(&read(*b)).then_with(exactly),
                    }
                }
                (Key::Num(a), Key::Num(b)) => {
                    let alike = a.0.exact == b.0.exact || !literals && a.shape() == b.shape();
                    if !alike {
                        left.push(Ok((&a.0.key, &b.0.key)));
                    }
                    Ordering::Equal
                }
                (Key::Tuple(a), Key::Tuple(b)) => {
                    left.push(Err(a.len().cmp(&b.len())));
                    left.extend(a.iter().zip(b).rev().map(Ok));
                    Ordering::Equal
                }
                (Key::Places(a), Key::Places(b)) => a.cmp(b),
                (Key::Places(a), Key::Tuple(b)) => placed_before(a, b),
                (Key::Tuple(a), Key::Places(b)) => placed_before(b, a).reverse(),
                (Key::Bool(a), Key::Bool(b)) => a.cmp(b),
                (Key::Int(a), Key::Int(b)) => a.cmp(b),
                (Key::Str(a), Key::Str(b)) => a.cmp(b),
                (Key::Text(a), Key::Text(b)) => a.cmp(b),
                (a, b) => a.rank().cmp(&b.rank()),
            };
            if order.is_ne() {
                return order;
            }
        }
        Ordering::Equal
    }
}

/// How the tuple of places `a` orders against the tuple `b`.
fn placed_before(a: &[u32], b: &[Key]) -> Ordering {
    let each = a.iter().zip(b).map(|(place, other)| match other.peeled() {
        Key::Int(other) => i64::from(*place).cmp(other),
        other => Key::Int(0).rank().cmp(&other.rank()),
    });
    each.fold(Ordering::Equal, Ordering::then)
        .then(a.len().cmp(&b.len()))
}

/// What tells one literal from another: its kind and its bits, so a signed zero keys apart from zero as its text
/// does, and every NaN alike.
fn literal_bits(value: Num) -> (u8, u64) {
    match value {
        Num::Bool(v) => (0, v as u64),
        Num::Int(v) => (1, v as u64),
        Num::Float(v) if v.is_nan() => (2, f64::NAN.to_bits()),
        Num::Float(v) => (2, v.to_bits()),
    }
}

/// The number of a sequence of parts.
pub fn hash_parts(parts: impl IntoIterator<Item = Key>) -> Number {
    Key::tuple(parts).number()
}

impl PartialEq for Key {
    fn eq(&self, other: &Key) -> bool {
        if let (Key::Param(a), Key::Param(b)) = (self, other) {
            return a == b;
        }
        match (self.peeled(), other.peeled()) {
            (Key::None, Key::None) => true,
            (Key::Bool(a), Key::Bool(b)) => a == b,
            (Key::Int(a), Key::Int(b)) => a == b,
            (Key::Str(a), Key::Str(b)) => a == b,
            (Key::Text(a), Key::Text(b)) => a == b,
            (Key::Literal(a), Key::Literal(b)) => literal_bits(*a) == literal_bits(*b),
            (Key::Num(a), Key::Num(b)) => a == b,
            (Key::Tuple(a), Key::Tuple(b)) => a == b,
            (Key::Places(a), Key::Places(b)) => a == b,
            (Key::Places(a), Key::Tuple(b)) | (Key::Tuple(b), Key::Places(a)) => {
                placed_before(a, b).is_eq()
            }
            _ => false,
        }
    }
}

impl Eq for Key {}

impl Ord for Key {
    fn cmp(&self, other: &Key) -> Ordering {
        self.compare(other, false)
            .then_with(|| self.compare(other, true))
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Key) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let key = self.peeled();
        state.write_u8(key.rank());
        match key {
            Key::None | Key::Param(_) => {}
            Key::Bool(v) => v.hash(state),
            Key::Int(v) => v.hash(state),
            Key::Literal(v) => literal_bits(*v).hash(state),
            Key::Str(v) => v.hash(state),
            Key::Text(v) => v.hash(state),
            Key::Num(v) => v.hash(state),
            Key::Tuple(v) => v.hash(state),
            Key::Places(v) => {
                state.write_usize(v.len());
                v.iter()
                    .for_each(|place| Key::Int((*place).into()).hash(state));
            }
        }
    }
}

/// A parameter: the form of a coordinate-only expression, every axis spelled by its binding depth. A value carries
/// its parameters to every statement that reads it, so a parameter is shared rather than copied, and keeps a
/// fingerprint so two parameters compare at once unless they are equal.
#[derive(Clone, Debug)]
pub struct Param(Arc<(u64, Key)>);

impl Param {
    pub fn new(key: Key) -> Param {
        let mut hasher = Words::default();
        Hash::hash(&key, &mut hasher);
        Param(Arc::new((hasher.finish(), key)))
    }

    pub fn key(&self) -> &Key {
        &self.0.1
    }
}

/// Parameters as one key: a tuple of them, each shared.
pub fn params_key(params: &[Param]) -> Key {
    Key::Tuple(params.iter().cloned().map(Key::Param).collect())
}

impl PartialEq for Param {
    fn eq(&self, other: &Param) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || (self.0.0 == other.0.0 && self.0.1 == other.0.1)
    }
}

impl Eq for Param {}

impl Ord for Param {
    fn cmp(&self, other: &Param) -> Ordering {
        if Arc::ptr_eq(&self.0, &other.0) {
            return Ordering::Equal;
        }
        self.key().cmp(other.key())
    }
}

impl PartialOrd for Param {
    fn partial_cmp(&self, other: &Param) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Hash for Param {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.0);
    }
}

pub fn spelled_key(name: &Name) -> Key {
    Key::Str(*name)
}

/// An expression as digest material. `leaf` spells the subexpressions that have a form of their own in the caller's
/// eyes (a variable by its binding, a coordinate-only subexpression by its parameter index) and declines the rest,
/// which are spelled by their structure, the same way everywhere.
pub fn expression_key(e: &Expression, leaf: &mut dyn FnMut(&Expression) -> Option<Key>) -> Key {
    if let Some(key) = leaf(e) {
        return key;
    }
    match &**e {
        Expr::Var(name) => Key::tuple([Key::str(ExprType::Var.text()), Key::Str(*name)]),
        Expr::Literal(lit) => Key::tuple([
            Key::str(ExprType::Literal.text()),
            Key::Literal(lit.value),
            Key::str(lit.dtype.text()),
        ]),
        Expr::Builtin(builtin) => {
            Key::tuple([Key::str(ExprType::Builtin.text()), Key::str(builtin.text())])
        }
        Expr::Apply(op, args) => Key::tuple([
            Key::str(ExprType::Apply.text()),
            Key::str(op.name()),
            Key::Tuple(args.iter().map(|a| expression_key(a, leaf)).collect()),
        ]),
        Expr::Ternary(a, b, c) => Key::tuple([
            Key::str(ExprType::Ternary.text()),
            expression_key(a, leaf),
            expression_key(b, leaf),
            expression_key(c, leaf),
        ]),
        Expr::Cast(dtype, inner) => Key::tuple([
            Key::str(ExprType::Cast.text()),
            Key::str(&dtype.to_string()),
            expression_key(inner, leaf),
        ]),
        Expr::FlatIndex(buffer, index) => Key::tuple([
            Key::str(ExprType::FlatIndex.text()),
            Key::Str(*buffer),
            Key::Tuple(index.iter().map(|a| expression_key(a, leaf)).collect()),
        ]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loaded(buffer: &str, extent: i64, offset: i64) -> Number {
        hash_parts([Key::str(buffer), Key::literal(extent), Key::literal(offset)])
    }

    /// Two numbers order by what they are without their literals, and by the literals, as numbers, where that ties:
    /// doubled, every extent leaves the order as it was. A number made of them orders by them too.
    #[test]
    fn numbers_order_by_shape_and_then_by_their_literals() {
        for by in [1, 2, 1024] {
            assert!(loaded("x", 512 * by, 0) < loaded("x", 1024 * by, 0));
            assert!(loaded("x", 512 * by, 9 * by) < loaded("x", 1024 * by, 0));
            assert!(loaded("x", 512 * by, 9 * by) < loaded("x", 512 * by, 10 * by));
            assert_eq!(
                loaded("x", 512 * by, 0) < loaded("y", 1024, 0),
                loaded("x", 1024, 0) < loaded("y", 512 * by, 0)
            );
            let over = |number: Number| hash_parts([Key::str("exp"), Key::Num(number)]);
            assert!(over(loaded("x", 512 * by, 0)) < over(loaded("x", 1024 * by, 0)));
        }
        assert_ne!(loaded("x", 512, 0), loaded("x", 1024, 0));
    }

    /// Places held as numbers are the tuple of them to a hash, to a comparison and to an order, against each other and
    /// against a tuple.
    #[test]
    fn places_are_the_tuple_of_them() {
        let lists: [&[u32]; 5] = [&[], &[0], &[0, 3], &[1], &[1, 0]];
        let places = |held: &[u32]| Key::Places(held.into());
        let tuple = |held: &[u32]| Key::tuple(held.iter().map(|place| Key::Int((*place).into())));
        for one in lists {
            assert_eq!(places(one).number(), tuple(one).number());
            for other in lists {
                let order = tuple(one).cmp(&tuple(other));
                for (one, other) in [
                    (places(one), places(other)),
                    (places(one), tuple(other)),
                    (tuple(one), places(other)),
                ] {
                    assert_eq!(one.cmp(&other), order);
                    assert_eq!(one == other, order.is_eq());
                }
            }
        }
        assert!(places(&[7]) < Key::tuple([Key::str("a")]));
    }

    /// A chain of numbers as long as a body's values can read one another is dropped without a frame a link.
    /// Every NaN is one literal, whatever its sign.
    #[test]
    fn every_nan_stands_past_infinity() {
        let of = |value: f64| Key::Literal(Num::Float(value)).number();
        for nan in [f64::NAN.copysign(1.0), f64::NAN.copysign(-1.0)] {
            assert!(of(f64::INFINITY) < of(nan));
            assert_eq!(of(f64::NAN).cmp(&of(nan)), std::cmp::Ordering::Equal);
        }
    }

    #[test]
    fn a_long_chain_of_numbers_is_dropped() {
        let mut held = hash_parts([]);
        for _ in 0..1_000_000 {
            held = hash_parts([Key::Num(held)]);
        }
        drop(held);
    }
}
