//! Whether two bodies are the same, asked one way.
//!
//! Each answer is a key: a function of one body alone, kept on the body ([`Body::apart`]), with the equality, the
//! hash and the order of the standard traits. So bodies are grouped, sorted and looked up by a key through the
//! standard collections, and no two bodies are ever matched against each other to learn whether they are one.
//!
//! - A [`Body`] is its own key as it is written: its `==` and its hash read every name and the order of its
//!   statements.
//! - [`Told`] is what a body computes: where its statements stand and what its values are called are not read.
//! - [`Skeleton`] is that with the integers left out: bodies of one skeleton are one computation at several places.
//! - [`Identity`] is what a kernel is: what its normal form computes, each buffer told by its type and its use and
//!   not by its name ([`crate::identity`]). Evidence joins on it, and a kernel is named after it.
//!
//! [`same_computation`] takes the cheapest of them that answers, and the normal form where none does. A body of
//! another's skeleton lies some way from it, which is no equality: [`mapping`] gives the way.

use super::Number;
use crate::Result;
use crate::body::Body;
use crate::normalize::normalize_body;

/// What a body computes once its integers are left out: equal for one computation at two places.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Skeleton(Number);

/// What a body computes: its skeleton, and its integers in the order the skeleton fixes. Equal for two bodies that
/// compute one thing as they stand, however their statements are ordered and their values called.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Told {
    pub skeleton: Skeleton,
    pub integers: Vec<i64>,
}

/// What a kernel is, whatever its buffers are called: equal for two kernels that are one over other buffers. Its
/// hex is how it is written where a key has to leave the process: a kernel's name, a row of the tune database.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Identity(Number);

impl Identity {
    pub(crate) fn of(number: Number) -> Identity {
        Identity(number)
    }

    pub fn hex(&self) -> String {
        self.0.hex()
    }
}

impl Body {
    pub fn skeleton(&self) -> Skeleton {
        Skeleton(self.apart().number.clone())
    }

    pub fn told(&self) -> Told {
        Told {
            skeleton: self.skeleton(),
            integers: self.apart().values(),
        }
    }
}

/// Whether `one` and `other` compute one thing. Each step answers the same question at a greater cost, and a later
/// one is taken only where the ones before it did not say yes: the bodies as they are written, what each computes
/// as it stands, and what their normal forms compute. Only the last says no.
pub fn same_computation(one: &Body, other: &Body) -> Result<bool> {
    if one == other || one.told() == other.told() {
        return Ok(true);
    }
    let (one, other) = (normalize_body(one)?, normalize_body(other)?);
    Ok(one == other || one.told() == other.told())
}

/// How far `other` lies from `one`, where the two are one computation at two places: what each integer of `one`,
/// in the order their skeleton fixes, moves by. `None` where they are no such two. It reads the bodies as they
/// stand: a caller that wants what their normal forms say passes those.
pub fn mapping(one: &Body, other: &Body) -> Option<Vec<i64>> {
    let (from, to) = (one.apart(), other.apart());
    let alike = from.number == to.number && from.integers.len() == to.integers.len();
    alike.then(|| {
        let pairs = from.integers.iter().zip(&to.integers);
        pairs
            .map(|(here, there)| there.value - here.value)
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use super::{mapping, same_computation};
    use crate::normalize::testing::body;

    fn product(at: i64, extent: i64, names: [&str; 3]) -> crate::body::Body {
        let [x, y, p] = names;
        body(&format!(
            "for i in 0..{extent}:
  {x} = load X[i + {at}]
  {y} = load Y[i]
  {p} = {x} * {y}
  out[i + {at}] = {p}"
        ))
    }

    #[test]
    fn what_a_body_computes_reads_no_name_and_no_order() {
        let (one, other) = (
            product(0, 8, ["a", "b", "c"]),
            product(0, 8, ["u", "v", "w"]),
        );
        assert_ne!(one, other, "two texts");
        assert_eq!(one.told(), other.told());
        let turned = body(
            "for i in 0..8:
  b = load Y[i]
  a = load X[i]
  c = b * a
  out[i] = c",
        );
        assert_eq!(one.told(), turned.told());
        assert!(same_computation(&one, &turned).unwrap());
    }

    #[test]
    fn what_a_body_computes_reads_no_order_where_a_store_is_loaded_back() {
        // The two loads ahead of the store stand either way, and the integers they read at are told by their place:
        // what a later load of the stored buffer reads holds no such place.
        let stored = |first: &str, second: &str| {
            body(&format!(
                "for i in 0..8:
  {first}
  {second}
  c = a * b
  Z[i] = c
  d = load Z[i]
  out[i] = d"
            ))
        };
        let (a, b) = ("a = load X[i + 1]", "b = load Y[i + 2]");
        assert_eq!(stored(a, b).told(), stored(b, a).told());
    }

    #[test]
    fn a_body_at_another_place_is_another_computation_of_one_skeleton() {
        let (one, other) = (
            product(0, 8, ["a", "b", "c"]),
            product(4, 6, ["a", "b", "c"]),
        );
        assert_eq!(one.skeleton(), other.skeleton());
        assert_ne!(one.told(), other.told());
        assert!(!same_computation(&one, &other).unwrap());
        let moves = mapping(&one, &other).unwrap();
        let moved: BTreeSet<i64> = moves.iter().copied().collect();
        assert_eq!(
            moved,
            BTreeSet::from([-2, 0, 4]),
            "the extent, the row of Y, the rows of X and out"
        );
        let back = mapping(&other, &one).unwrap();
        assert!(
            moves
                .iter()
                .zip(&back)
                .all(|(there, here)| there + here == 0)
        );
        let another = body("for i in 0..8:\n  a = load X[i]\n  out[i] = a");
        assert_eq!(mapping(&one, &another), None);
    }

    #[test]
    fn only_the_normal_form_tells_two_spellings_that_differ_as_they_stand() {
        // A product by one, a loop of one trip and a nest written in two pieces compute what the plain nest does. No
        // number of the bodies as they stand says so, and the normal form does.
        let plain = body("for i in 0..8:\n  f32 a = load X[i]\n  out[i] = a");
        for spelled in [
            "for i in 0..8:\n  f32 a = load X[i]\n  b = a * 1.0\n  out[i] = b",
            "for i in 0..8:\n  for j in 0..1:\n    f32 a = load X[i]\n    out[i] = a",
            "for i in 0..4:\n  f32 a = load X[i]\n  out[i] = a\nfor j in 0..4:\n  f32 c = load X[j + 4]\n  out[j + 4] = c",
        ] {
            let spelled = body(spelled);
            assert_ne!(plain.told(), spelled.told());
            assert!(same_computation(&plain, &spelled).unwrap());
        }
        let other = body("for i in 0..8:\n  f32 a = load X[i]\n  b = a * 2.0\n  out[i] = b");
        assert!(!same_computation(&plain, &other).unwrap());
    }

    #[test]
    fn the_keys_group_and_order_bodies_through_the_standard_collections() {
        let bodies = [
            product(0, 8, ["a", "b", "c"]),
            product(4, 6, ["a", "b", "c"]),
            product(0, 8, ["u", "v", "w"]),
            body("for i in 0..8:\n  a = load X[i]\n  out[i] = a"),
        ];
        let mut groups: HashMap<_, Vec<usize>> = HashMap::new();
        for (at, body) in bodies.iter().enumerate() {
            groups.entry(body.skeleton()).or_default().push(at);
        }
        let mut sizes: Vec<usize> = groups.values().map(Vec::len).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [1, 3]);
        let told: BTreeSet<_> = bodies.iter().map(|body| body.told()).collect();
        assert_eq!(told.len(), 3, "the two that compute one thing are one key");
        // The key is kept on the body: asked again, it is the same object's.
        assert!(std::ptr::eq(bodies[0].apart(), bodies[0].apart()));
    }
}
