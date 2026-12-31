//! The pairs of values the proofs state (`proofs/values.json`), replayed on the key of a term and on the comparison
//! of two terms, each alone.
//!
//! Lean answers each pair by its own proofs; nothing of this crate is asked there. The key has to give one key to a
//! pair of `one_key` and never one to a pair of `two_keys`; where the file allows two keys to one value the test says
//! what it gives. The comparison is no key: a yes on `two_keys` is a fault, and of the pairs that are one value the
//! test holds how many it finds, since it applies no law but the joining of sums and products.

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

/// How many of the pairs of `group`, each both ways round, are called one value, and how many are not told. A pair of
/// one value that is not found is named in the output.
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
            let found = same(&x, &y, [&axes[0], &axes[1]], &[]);
            if matches!(found, Ok(true)) {
                assert_ne!(group, "two_keys", "two values are called one: {why}");
                yes += 1;
                continue;
            }
            untold += usize::from(found.is_err());
            if group != "two_keys" {
                println!("  {group}, not found the same: {why}: {found:?}");
            }
        }
    }
    println!("{group}, compared: {yes} of {all} called one value, {untold} not told");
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

/// Prints how many of the pairs of `group` have one key, two keys, and a term with none. A pair that is not as its group says
/// goes into `wrong`.
fn keyed(file: &Value, group: &str, wrong: &mut Vec<String>) {
    let (mut one, mut two, mut refused) = (0, 0, 0);
    for pair in file[group].as_array().expect("a group of pairs") {
        let why = pair["why"].as_str().expect("why");
        let key = |row: &Value| {
            let free = |name: &str| Axis::new(name, Dim::static_(4), None);
            let (mut axes, mut buffers) = (vec![free("i"), free("j")], Buffers::new());
            loaded(row, &mut buffers);
            term(row, &mut axes).key(&axes, &HashSet::new(), &buffers, &HashSet::new())
        };
        let (fault, told) = match (key(&pair["terms"][0]), key(&pair["terms"][1])) {
            (Ok(x), Ok(y)) if x == y => {
                one += 1;
                (group == "two_keys", "one key".to_string())
            }
            (Ok(_), Ok(_)) => {
                two += 1;
                (group == "one_key", "two keys".to_string())
            }
            (x, y) => {
                refused += 1;
                let refusal = x.err().or(y.err()).expect("a refusal");
                (group == "one_key", format!("refused, {refusal}"))
            }
        };
        if fault {
            wrong.push(format!("{group}: {told}: {why}"));
        }
    }
    let all = one + two + refused;
    println!("{group}: {all} pairs: {one} one key, {two} two keys, {refused} refused");
}

fn values() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../proofs/values.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_values_of_the_proofs_have_the_keys_they_say() {
    let (file, mut wrong) = (values(), Vec::new());
    for group in ["one_key", "one_value_two_keys", "two_keys"] {
        keyed(&file, group, &mut wrong);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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
fn the_values_of_the_proofs_are_compared_as_they_say() {
    let file = values();
    // The pair not found is an operand that a maximum has twice.
    let counts = ["two_keys", "one_key", "one_value_two_keys"].map(|group| asked(&file, group));
    assert_eq!(counts, [(0, 0, 44), (34, 0, 36), (0, 0, 4)]);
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
