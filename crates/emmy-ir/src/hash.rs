//! The hash of the tables a body is read through: names, parameters and numbers, each a word or two, looked up for
//! every statement. No table's order is read, so a hash that costs a multiplication a word stands for the standard
//! one, which is there to hold against chosen keys.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// A table under the hash [`Words`].
pub(crate) type WordMap<K, V> = HashMap<K, V, BuildHasherDefault<Words>>;

/// A set under the hash [`Words`].
pub(crate) type WordSet<K> = HashSet<K, BuildHasherDefault<Words>>;

/// A hash that folds each word in with one multiplication.
#[derive(Default)]
pub(crate) struct Words(u64);

impl Words {
    fn fold(&mut self, word: u64) {
        // The fraction of pi and of the golden ratio: odd bits with no pattern.
        let (start, by) = (0x243f_6a88_85a3_08d3, 0x9e37_79b9_7f4a_7c15);
        let product = u128::from(self.0 ^ word ^ start) * by;
        self.0 = product as u64 ^ (product >> 64) as u64;
    }
}

impl Hasher for Words {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.fold(u64::from_le_bytes(word));
        }
        self.fold(bytes.len() as u64);
    }

    fn write_u8(&mut self, value: u8) {
        self.fold(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.fold(value);
    }

    fn write_i64(&mut self, value: i64) {
        self.fold(value as u64);
    }

    fn write_usize(&mut self, value: usize) {
        self.fold(value as u64);
    }
}
