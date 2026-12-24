//! The decided forms of the forms cases (`tests/compiler/forms/cases`), held to the form of an index
//! (`emmy_ir::expr::IndexForm`): a store writes at a sum, and a load reads at a sum or at one choice between two.

use emmy_ir::text::parse_body;

/// The indexes of the decided forms that are outside the form, each a quotient or a remainder the digits of no loop
/// reach. One that leaves the list is a form the cut reaches now, and a new one is an index nothing reads as a sum.
const OUTSIDE: &[&str] = &[
    "clamped_group_given_by_head_and_row: load Y[128 * ((p0 < 16 ? p1 : 0) / 3)]",
    "clamped_group_given_by_head_and_row: load Z[16 * ((p0 < 16 ? p1 : 0) / 3)]",
    "divisors_that_do_not_nest: load X[(2 * a0 + a1) / 3]",
    "part_of_another_group: load W[a1 / 6]",
    "state_only_moved_on: load X[((((a0 + 1) % 4 + 1) % 4 + 1) % 4 + 1) % 4]",
    "test_over_a_parameter: load X[(0 == a0 ? 0 : p0) / 2]",
    "totals_read_ahead_of_their_updates: load X[a0 % 2]",
];

#[test]
fn the_decided_forms_read_and_write_at_indexes_of_the_form() {
    let cases = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/compiler/forms/cases"
    );
    let mut paths: Vec<_> = std::fs::read_dir(cases)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    let mut outside = Vec::new();
    for path in paths {
        let case = path.file_stem().unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(&path).unwrap();
        let form = text
            .split("\n# form")
            .nth(1)
            .unwrap_or_else(|| panic!("{case} has no form"));
        let form = form.split_once('\n').map_or("", |(_, form)| form);
        let body = parse_body(form).unwrap_or_else(|why| panic!("{case}: {why}"));
        let held = body.indexes_outside_the_form();
        outside.extend(held.into_iter().map(|held| format!("{case}: {held}")));
    }
    assert_eq!(outside, OUTSIDE, "{outside:#?}");
}
