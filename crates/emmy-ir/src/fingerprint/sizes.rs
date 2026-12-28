//! The numbers a run of a fingerprint takes for the named sizes of a kernel.
//!
//! One run is one possible input, and a size is part of the input. A size takes the column of its place among the
//! sizes of the kernel, and the row of the run. The table is fixed, the same for every kernel, so no number of it is
//! read off a kernel's text. It is the table the proofs state and check, `proofs/sizes.json`, which says what each
//! run is for: small sizes, where a structure can be wrong at a small size alone; multiples of 430,080, where every
//! block of a common size is whole; sizes two more than a multiple of four; primes one more and one less than a
//! multiple of 430,080, where a last block is always cut off; sizes in the middle, which a test against a literal
//! there tells; and one run with every size equal, which tells a test that two sizes are.

/// How many named sizes a kernel may have: the columns of the table.
pub(super) const PLACES: usize = 6;

/// The runs: the number each takes for each place.
#[rustfmt::skip]
pub(super) const RUNS: [[i64; PLACES]; 16] = [
    [1, 2, 3, 1, 2, 3],
    [2, 3, 1, 2, 3, 1],
    [3, 1, 2, 3, 1, 2],
    [4_730_880, 5_591_040, 7_311_360, 8_171_520, 9_891_840, 12_472_320],
    [12_472_320, 9_891_840, 8_171_520, 7_311_360, 5_591_040, 4_730_880],
    [1_000_018, 1_000_058, 1_000_082, 1_000_114, 1_000_138, 1_000_166],
    [430_081, 1_720_321, 2_150_399, 3_870_719, 3_870_721, 4_300_801],
    [4_300_801, 8_171_519, 3_870_719, 5_591_041, 1_720_321, 5_160_959],
    [5_160_959, 1_720_321, 5_591_041, 3_870_719, 8_171_519, 4_300_801],
    [5_591_039, 5_160_959, 4_300_801, 3_870_721, 3_870_719, 2_150_399],
    [5_591_041, 7_741_441, 8_171_519, 10_321_919, 430_081, 1_720_321],
    [7_741_441, 2_150_399, 5_591_039, 430_081, 4_300_801, 8_171_519],
    [67, 71, 73, 79, 83, 89],
    [1_024, 1_028, 1_036, 1_040, 1_048, 1_052],
    [16_381, 16_411, 16_417, 16_421, 16_427, 16_433],
    [430_081, 430_081, 430_081, 430_081, 430_081, 430_081],
];

/// The first run whose sizes are large and prime: the run the labels of buffers and sizes are taken in.
pub(super) const LABELS: usize = 6;

#[cfg(test)]
mod tests {
    use super::*;

    /// The table is the one the proofs state, row for row, and the run of the labels is its first of large primes.
    #[test]
    fn the_table_of_sizes_is_the_one_the_proofs_state() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../proofs/sizes.json");
        let stated: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let stated = stated.as_array().expect("the runs");
        assert_eq!(stated.len(), RUNS.len());
        for (run, row) in stated.iter().zip(RUNS) {
            let sizes: Vec<i64> = (run["sizes"].as_array().expect("the sizes").iter())
                .map(|size| size.as_i64().expect("a size"))
                .collect();
            assert_eq!(sizes, row);
        }
        let first_prime = stated.iter().position(|run| run["kind"] == "prime");
        assert_eq!(first_prime, Some(LABELS));
    }
}
