//! The pairs of terms the proofs state (`proofs/walk_terms.json`), replayed on the comparison of two terms and on
//! the key of a term, each alone.
//!
//! Lean answers each pair by putting the operands in, writing every trip out and comparing the spellings; nothing of
//! this crate is asked there. Here each pair is compared both ways round. A yes on two values is a fault, and one
//! value has to get a yes. Where a law makes the two one, the comparison applies no law but the joining of sums and
//! products, so a no is no fault; the test holds how many it finds. The key knows the laws: it has to give one key
//! to one value and to the group `one_key`, and never one key to two values.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use emmy_ir::Name;
use emmy_ir::axis::{Axis, Dim};
use emmy_ir::elementwise::ElementwiseOp;
use emmy_ir::fingerprint::Buffers;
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

/// The term a row of the file states, with the axes its folds bind added to `axes`. The file names the values of
/// every lift alike; a kernel's terms name each value once, so each lift's parameters and values get names of their
/// own here.
fn term(row: &Value, axes: &mut Vec<Arc<Axis>>) -> Fold {
    let operands: Vec<Fold> = (row["operands"].as_array().expect("operands").iter())
        .map(|operand| term(operand, axes))
        .collect();
    let body = parse_body(row["body"].as_str().expect("a body")).expect("a body that parses");
    let (mut params, results) = (names(&row["params"]), names(&row["results"]));
    let own: Vec<Name> = params.clone();
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let at = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
        let state = Name::new(&format!("s__{at}"));
        parts.base = Some(Lambda::componentwise(&[ElementwiseOp::new(op)], &[state]).unwrap());
    }
    let lift = Lambda::closing(params, &body, results).expect("a lift");
    let renamed = (lift.body().defined().iter().copied().chain(own))
        .map(|name| (name, Name::new(&format!("{name}__{at}"))))
        .collect();
    parts.lift = Some(lift.rename(&renamed).expect("a lift renamed"));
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

/// The types of the buffers `row` loads: the file says every buffer is f32.
fn loaded(row: &Value, into: &mut Buffers) {
    for part in row["body"].as_str().expect("a body").split("load ").skip(1) {
        let buffer = part.split('[').next().expect("a buffer");
        into.insert(Name::new(buffer), "f32".parse().unwrap());
    }
    (row["operands"].as_array().expect("operands").iter())
        .for_each(|operand| loaded(operand, into));
}

/// How many of the pairs of `group` have one key, and how many have a term with none.
fn keyed(file: &Value, group: &str) -> (usize, usize, usize) {
    let (mut one, mut refused, mut all) = (0, 0, 0);
    for pair in file[group].as_array().expect("a group of pairs") {
        let why = pair["why"].as_str().expect("why");
        let key = |row: &Value| {
            let free = |name: &str| Axis::new(name, Dim::static_(4), None);
            let (mut axes, mut buffers) = (vec![free("i"), free("j")], Buffers::new());
            loaded(row, &mut buffers);
            term(row, &mut axes).key(&axes, &HashSet::new(), &buffers, &HashSet::new())
        };
        all += 1;
        match (key(&pair["terms"][0]), key(&pair["terms"][1])) {
            (Ok(x), Ok(y)) if x == y => {
                assert_ne!(group, "two_values", "two values have one key: {why}");
                one += 1;
            }
            (Ok(_), Ok(_)) => {
                assert!(
                    group != "one_value" && group != "one_key",
                    "one value has two keys: {why}"
                );
            }
            (x, y) => {
                let refusal = x.err().or(y.err()).expect("a refusal");
                assert!(
                    group == "two_values" || group == "one_by_a_law",
                    "{why}: {refusal}"
                );
                println!("  {group}, no key: {why}: {refusal}");
                refused += 1;
            }
        }
    }
    println!("{group}: {one} of {all} with one key, {refused} with a term that has none");
    (one, refused, all)
}

#[test]
fn the_pairs_of_terms_the_proofs_state_have_the_keys_they_say() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../proofs/walk_terms.json");
    let file: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(keyed(&file, "one_value"), (11, 0, 11));
    assert_eq!(keyed(&file, "one_key"), (7, 0, 7));
    assert_eq!(keyed(&file, "two_values"), (0, 0, 22));
    // With every trip run, a literal multiple moved out of a sum and two loops changed over are found too.
    assert_eq!(keyed(&file, "one_by_a_law"), (2, 0, 2));
}

/// Three things a term holds are not in the body a fingerprint is given. The key refuses each by name: a key that
/// missed one would give two values one key, with no second reader behind it.
#[test]
fn the_key_refuses_what_the_body_it_reads_does_not_hold() {
    let axis = |name: &str| Axis::new(name, Dim::static_(4), None);
    let axes = vec![axis("i"), axis("k")];
    let name = |text: &str| Name::new(text);
    let buffers: Buffers = [(name("X"), "f32".parse().unwrap())].into();
    let lift = |text: &str, params: &[&str], result: &str| {
        let params = params.iter().map(|param| name(param)).collect();
        Lambda::closing(params, &parse_body(text).unwrap(), vec![name(result)]).unwrap()
    };
    let sum = |init: f64, observe: Option<Lambda>| {
        Fold::new(Parts {
            lift: Some(lift("f32 x = load X[i, k]\n", &["k"], "x")),
            init: vec![Seed::Float(init)],
            base: Some(Lambda::componentwise(&[ElementwiseOp::new("add")], &[name("s")]).unwrap()),
            observe,
            ..Parts::default()
        })
        .unwrap()
    };
    let key = |term: &Fold, stored: &[&str]| {
        let stored: HashSet<Name> = stored.iter().map(|buffer| name(buffer)).collect();
        term.key(&axes, &HashSet::new(), &buffers, &stored)
    };
    let refusal = |term: &Fold, stored: &[&str]| key(term, stored).unwrap_err().to_string();
    let plain = sum(0.0, None);
    assert!(key(&plain, &[]).is_ok());
    // A fold that starts at one is another value than the sum, and a body has no place for the start.
    assert!(refusal(&sum(1.0, None), &[]).contains("starts at another value"));
    // A load of a buffer the kernel stores is another value on each side of the store.
    assert!(refusal(&plain, &["X"]).contains("a buffer the kernel stores"));
    // An observer reads the states at each trip: two folds that differ only there are two values.
    let observed = sum(0.0, Some(lift("o = s * 2.0\n", &["k", "s"], "o")));
    assert!(refusal(&observed, &[]).contains("a recipe or an observer"));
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

/// A sum is its summands with their signs, however it is cut into statements: `1.0 * m - s` and then
/// `0.0625 * t + that` is the one sum `m + 0.0625 * t - s`. The count of term comparisons found this pair in an
/// attention over a cache, where the comparison lost a fusion the canonical form found. A subtraction turned round,
/// and a summand with the other sign, are two values.
#[test]
fn a_sum_cut_into_two_statements_is_the_one_sum() {
    let free = |name: &str| Axis::new(name, Dim::static_(4), None);
    let axes = vec![free("i"), free("j")];
    let load = |buffer: &str| format!("f32 l = load {buffer}[i, j]\nr = l\n");
    let term = |body: &str| {
        let operands: Vec<Value> = (["M", "S", "T"].iter())
            .map(|buffer| serde_json::json!({"operands": [], "params": [], "body": load(buffer), "results": ["r"]}))
            .collect();
        let row = serde_json::json!({"params": ["m", "s", "t"], "body": body, "results": ["v"], "operands": operands});
        term(&row, &mut Vec::new())
    };
    let one = term("u = 1.0 * m - s\nv = 0.0625 * t + u\n");
    let same_as = |body: &str| same(&one, &term(body), [&axes, &axes], &[]).unwrap();
    assert!(same_as("v = m + 0.0625 * t - s\n"));
    assert!(same_as("u = 0.0625 * t - s\nv = u + m\n"));
    assert!(!same_as("v = s + 0.0625 * t - m\n"));
    assert!(!same_as("v = m + 0.0625 * t + s\n"));
    assert!(!same_as("v = m + 0.125 * t - s\n"));
}
