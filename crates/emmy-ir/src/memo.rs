//! The memos: what a process remembers across bodies. Six caches, the normal forms, the forms of the operations (by
//! the body given and by that body under sequential names), the written-out forms and
//! the optimized forms (a `Forms` each, beside the function that takes the form) and the identities
//! (`identity::identities`), each bounded by the statements its entries hold between them and keyed by a body's exact
//! form (`body::MemoKey`), never its text. The caches are `quick_cache`'s: sharded, locked per shard and never across a
//! computation (a second asker of a key waits for the first's value instead of computing it again), evicting by its one
//! policy (S3-FIFO: a probation queue ahead of the main one and a ghost list of what left, so an entry met once does
//! not push out one met many times).

use std::hash::Hash;
use std::sync::OnceLock;

use quick_cache::Weighter;
use quick_cache::sync::Cache;

use crate::Result;
use crate::body::{Body, MemoKey};

/// How many statements each body-keyed memo keeps, each body weighing its statement count: a cut's arms
/// lower the same pieces again and again, and a whole-layer body is thousands of statements, so the bound is on what
/// the memo holds rather than on how many bodies.
pub const BODY_MEMO_WEIGHT: u64 = 1_000_000;

/// The weight of an entry: a function of its key and value, so a memo is bounded by what it holds.
pub struct Weigh<K, V>(pub fn(&K, &V) -> u64);

impl<K, V> Clone for Weigh<K, V> {
    fn clone(&self) -> Self {
        Weigh(self.0)
    }
}

impl<K, V> Weighter<K, V> for Weigh<K, V> {
    fn weight(&self, key: &K, val: &V) -> u64 {
        (self.0)(key, val)
    }
}

/// Empty every memo of bodies: the five of forms and the identities. What only a memo
/// kept alive is freed, and a body met again is computed again: a memo holds nothing its key does not compute.
pub fn clear_all() {
    use crate::normalize::{
        NORMAL_FORMS, OPERATION_FORMS, OPTIMIZED_FORMS, RENAMED_FORMS, WRITTEN_FORMS,
    };
    for forms in [
        &NORMAL_FORMS,
        &OPERATION_FORMS,
        &RENAMED_FORMS,
        &WRITTEN_FORMS,
        &OPTIMIZED_FORMS,
    ] {
        forms.memo().clear();
    }
    crate::identity::identities().clear();
    crate::solver::clear_solutions();
    crate::expr::exact_ranges().clear();
    crate::expr::presburger::decisions().clear();
    crate::normalize::clear_readings();
    crate::numbering::digest::roles_told().clear();
}

/// One form of the bodies met in this process, by their exact form; an entry weighs the statements of both.
pub struct Forms {
    memo: OnceLock<Memo<MemoKey, Body>>,
    /// Whether a form is its own, and is kept under itself too.
    own: bool,
}

impl Forms {
    pub(crate) const fn new(own: bool) -> Forms {
        let memo = OnceLock::new();
        Forms { memo, own }
    }

    pub fn memo(&self) -> &Memo<MemoKey, Body> {
        self.memo.get_or_init(|| {
            Memo::weighted(BODY_MEMO_WEIGHT, |key, form| {
                (key.0.statement_count() + form.statement_count()) as u64
            })
        })
    }

    /// The form of `body`: the one kept, else the one `take` gives.
    pub(crate) fn of(&self, body: &Body, take: impl FnOnce(&Body) -> Result<Body>) -> Result<Body> {
        self.memo().get_or_try_insert(&MemoKey(body.clone()), || {
            let form = take(body)?;
            if self.own && !form.ptr_eq(body) {
                self.memo().insert(MemoKey(form.clone()), form.clone());
            }
            Ok(form)
        })
    }
}

/// A bounded cache: at most `capacity` of weight, each entry weighing what `weigh` says of it.
pub struct Memo<K, V> {
    cache: Cache<K, V, Weigh<K, V>>,
}

impl<K: Eq + Hash + Clone, V: Clone> Memo<K, V> {
    pub fn weighted(capacity: u64, weigh: fn(&K, &V) -> u64) -> Memo<K, V> {
        Memo {
            cache: Cache::with_weighter(1024, capacity, Weigh(weigh)),
        }
    }

    /// The value under `key`, computed by `compute` once when the memo has none; a second asker of one key waits
    /// for the first's result instead of computing it again.
    pub fn get_or_try_insert<E>(
        &self,
        key: &K,
        compute: impl FnOnce() -> std::result::Result<V, E>,
    ) -> std::result::Result<V, E> {
        self.cache.get_or_insert_with(key, compute)
    }

    /// Remember `value` under `key`.
    pub fn insert(&self, key: K, value: V) {
        self.cache.insert(key, value);
    }

    pub fn clear(&self) {
        self.cache.clear();
    }

    /// The weight the entries hold now.
    pub fn weight(&self) -> u64 {
        self.cache.weight()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memo_is_bounded_and_clears() {
        let squares: Memo<u64, u64> = Memo::weighted(8, |_, _| 1);
        for n in 0..1024u64 {
            assert_eq!(
                squares.get_or_try_insert(&n, || Ok::<u64, ()>(n * n)),
                Ok(n * n)
            );
        }
        // The cache rounds its bound up per shard, but it evicts: far fewer entries stay than went in.
        assert!(
            0 < squares.weight() && squares.weight() < 256,
            "{}",
            squares.weight()
        );
        // A probe that refuses to compute inserts nothing: a hit answers, a miss errors.
        let kept = (0..1024u64)
            .filter(|n| squares.get_or_try_insert(n, || Err::<u64, ()>(())).is_ok())
            .count();
        assert_eq!(kept as u64, squares.weight());
        squares.clear();
        assert_eq!(squares.weight(), 0);
    }
}
