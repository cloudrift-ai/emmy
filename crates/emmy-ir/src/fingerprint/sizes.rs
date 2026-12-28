//! The numbers a run of a fingerprint takes for the named sizes of a kernel.
//!
//! One run is one possible input, and a size is part of the input. A size takes the column of its place among the
//! sizes of the kernel, and the row of the run. The table is fixed, the same for every kernel and far above what a
//! kernel holds, so no number of it is read off a kernel's text. Three runs are small, since a structure can be
//! wrong at a small size alone. Two take multiples of 430,080, which is `2^12 * 3 * 5 * 7`, where every block of a
//! common size is whole. One takes sizes two more than a multiple of four. Ten take primes one more and one less
//! than a multiple of 430,080, where a last block is always cut off, by one trip more or one less.

/// What the sizes of a run are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Small,
    Multiple,
    TwoMoreThanFour,
    Prime,
}

/// How many named sizes a kernel may have: the columns of the table.
pub(super) const PLACES: usize = 6;

/// The runs: the kind of each, and its number for each place.
pub(super) const RUNS: [(Kind, [i64; PLACES]); 16] = [
    (Kind::Small, [1, 2, 3, 1, 2, 3]),
    (Kind::Small, [2, 3, 1, 2, 3, 1]),
    (Kind::Small, [3, 1, 2, 3, 1, 2]),
    (
        Kind::Multiple,
        [
            4_730_880, 5_591_040, 7_311_360, 8_171_520, 9_891_840, 12_472_320,
        ],
    ),
    (
        Kind::Multiple,
        [
            12_472_320, 9_891_840, 8_171_520, 7_311_360, 5_591_040, 4_730_880,
        ],
    ),
    (
        Kind::TwoMoreThanFour,
        [
            1_000_018, 1_000_058, 1_000_082, 1_000_114, 1_000_138, 1_000_166,
        ],
    ),
    (
        Kind::Prime,
        [
            430_081, 1_720_321, 2_150_399, 3_870_719, 3_870_721, 4_300_801,
        ],
    ),
    (
        Kind::Prime,
        [
            1_720_321, 5_160_959, 10_321_919, 3_870_721, 7_741_441, 2_150_399,
        ],
    ),
    (
        Kind::Prime,
        [
            2_150_399, 7_741_441, 3_870_721, 10_321_919, 5_160_959, 1_720_321,
        ],
    ),
    (
        Kind::Prime,
        [
            3_870_719, 2_150_399, 1_720_321, 430_081, 10_321_919, 8_171_519,
        ],
    ),
    (
        Kind::Prime,
        [
            3_870_721, 4_300_801, 5_160_959, 5_591_039, 5_591_041, 7_741_441,
        ],
    ),
    (
        Kind::Prime,
        [
            4_300_801, 8_171_519, 3_870_719, 5_591_041, 1_720_321, 5_160_959,
        ],
    ),
    (
        Kind::Prime,
        [
            5_160_959, 1_720_321, 5_591_041, 3_870_719, 8_171_519, 4_300_801,
        ],
    ),
    (
        Kind::Prime,
        [
            5_591_039, 5_160_959, 4_300_801, 3_870_721, 3_870_719, 2_150_399,
        ],
    ),
    (
        Kind::Prime,
        [
            5_591_041, 7_741_441, 8_171_519, 10_321_919, 430_081, 1_720_321,
        ],
    ),
    (
        Kind::Prime,
        [
            7_741_441, 2_150_399, 5_591_039, 430_081, 4_300_801, 8_171_519,
        ],
    ),
];

/// The first run whose sizes are large and prime: the run the labels of buffers and sizes are taken in.
pub(super) const LABELS: usize = 6;

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: i64 = 430_080;

    fn prime(n: i64) -> bool {
        n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0)
    }

    /// The table has what was asked of it: the kinds of numbers, two sizes two numbers that are no multiples of
    /// each other, each the larger in some run, and room for a product of two sizes and a row of 4,096.
    #[test]
    fn the_table_of_sizes_has_its_properties() {
        assert_eq!(RUNS[LABELS].0, Kind::Prime);
        for (kind, sizes) in RUNS {
            for size in sizes {
                match kind {
                    Kind::Small => assert!((1..=3).contains(&size)),
                    Kind::Multiple => assert!(size % BLOCK == 0 && prime(size / BLOCK)),
                    Kind::TwoMoreThanFour => assert!(size % 4 == 2 && prime(size / 2)),
                    Kind::Prime => assert!(prime(size) && [1, BLOCK - 1].contains(&(size % BLOCK))),
                }
            }
            if kind != Kind::Small {
                for (at, one) in sizes.iter().enumerate() {
                    for other in &sizes[at + 1..] {
                        assert!(one != other && one % other != 0 && other % one != 0);
                    }
                }
            }
        }
        // In the small runs every place takes 1, 2 and 3; in the prime runs both kinds of prime.
        for place in 0..PLACES {
            let of = |kind: Kind| -> Vec<i64> {
                let runs = RUNS.iter().filter(|(held, _)| *held == kind);
                runs.map(|(_, sizes)| sizes[place]).collect()
            };
            let mut small = of(Kind::Small);
            small.sort();
            assert_eq!(small, [1, 2, 3]);
            let primes = of(Kind::Prime);
            assert!(primes.iter().any(|size| size % BLOCK == 1));
            assert!(primes.iter().any(|size| size % BLOCK == BLOCK - 1));
        }
        // For any two places, each is the larger in some large run; no two runs are alike.
        for one in 0..PLACES {
            for other in 0..PLACES {
                let large = RUNS.iter().filter(|(kind, _)| *kind != Kind::Small);
                assert!(one == other || large.clone().any(|(_, sizes)| sizes[one] > sizes[other]));
            }
        }
        for (at, (_, sizes)) in RUNS.iter().enumerate() {
            assert!(RUNS[at + 1..].iter().all(|(_, other)| other != sizes));
        }
        let most = RUNS.iter().flat_map(|(_, sizes)| sizes).max().unwrap();
        assert!(
            most.checked_mul(*most)
                .and_then(|area| area.checked_mul(4096))
                .is_some()
        );
    }
}
