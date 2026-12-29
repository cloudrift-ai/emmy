//! The pairs of terms the proofs state (`proofs/walk_terms.json`), replayed on the comparison of two terms.
//!
//! Lean answers each pair by putting the operands in, writing every trip out and comparing the spellings; no
//! comparison of this crate is asked there. Here each pair is compared both ways round. A yes on two values is a
//! fault, and one value has to get a yes. Where a law makes the two one, the comparison applies no law but the
//! joining of sums and products, so a no is no fault; the test holds how many it finds.

use std::path::PathBuf;
use std::sync::Arc;

use emmy_ir::Name;
use emmy_ir::axis::{Axis, Dim};
use emmy_ir::elementwise::ElementwiseOp;
use emmy_ir::text::parse_body;
use emmy_pure::fold::{Parts, Seed};
use emmy_pure::same::same;
use emmy_pure::{Fold, Lambda};
use serde_json::Value;

fn names(of: &Value) -> Vec<Name> {
    let names = of.as_array().expect("a list of names").iter();
    names
        .map(|name| Name::new(name.as_str().expect("a name")))
        .collect()
}

/// The term a row of the file states, with the axes its folds bind added to `axes`.
fn term(row: &Value, axes: &mut Vec<Arc<Axis>>) -> Fold {
    let operands: Vec<Fold> = (row["operands"].as_array().expect("operands").iter())
        .map(|operand| term(operand, axes))
        .collect();
    let body = parse_body(row["body"].as_str().expect("a body")).expect("a body that parses");
    let (mut params, results) = (names(&row["params"]), names(&row["results"]));
    let mut parts = Parts {
        operands,
        ..Parts::default()
    };
    if let Some(axis) = row.get("axis") {
        let (axis, op) = (
            axis.as_str().expect("an axis"),
            row["op"].as_str().expect("an op"),
        );
        axes.push(Axis::new(
            axis,
            Dim::static_(row["trips"].as_i64().expect("trips")),
            None,
        ));
        params.insert(0, Name::new(axis));
        parts.init = vec![Seed::Float(if op == "add" {
            0.0
        } else {
            f64::NEG_INFINITY
        })];
        parts.base =
            Some(Lambda::componentwise(&[ElementwiseOp::new(op)], &[Name::new("s")]).unwrap());
    }
    parts.lift = Some(Lambda::closing(params, &body, results).expect("a lift"));
    Fold::new(parts).expect("a term")
}

/// How many of the pairs of `group`, each both ways round, are called one value, and how many are not told.
fn asked(file: &Value, group: &str) -> (usize, usize, usize) {
    let (mut yes, mut untold, mut all) = (0, 0, 0);
    for pair in file[group].as_array().expect("a group of pairs") {
        let why = pair["why"].as_str().expect("why");
        for order in [[0, 1], [1, 0]] {
            let free = |name: &str| Axis::new(name, Dim::static_(4), None);
            let mut axes = [vec![free("i"), free("j")], vec![free("i"), free("j")]];
            let (x, y) = (
                term(&pair["terms"][order[0]], &mut axes[0]),
                term(&pair["terms"][order[1]], &mut axes[1]),
            );
            all += 1;
            match same(&x, &y, [&axes[0], &axes[1]], &[]) {
                Ok(true) => {
                    assert_ne!(group, "two_values", "two values are called one: {why}");
                    yes += 1;
                }
                Ok(false) => {
                    assert_ne!(group, "one_value", "one value is called two: {why}");
                    if group == "one_key" {
                        println!("  one key, and not found the same: {why}");
                    }
                }
                Err(refused) => {
                    assert_ne!(
                        group, "one_value",
                        "one value is not told: {why}: {refused}"
                    );
                    untold += 1;
                }
            }
        }
    }
    println!("{group}: {yes} of {all} called one value, {untold} not told");
    (yes, untold, all)
}

#[test]
fn the_pairs_of_terms_the_proofs_state_are_compared_as_they_say() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../proofs/walk_terms.json");
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(asked(&file, "one_value"), (22, 0, 22));
    assert_eq!(asked(&file, "two_values"), (0, 0, 44));
    // One by a law: found where making a lambda or joining a sum already gives one spelling, and no further. The
    // pair not found is an operand that a maximum has twice.
    assert_eq!(asked(&file, "one_key"), (12, 0, 14));
    assert_eq!(asked(&file, "one_by_a_law"), (0, 0, 4));
}
