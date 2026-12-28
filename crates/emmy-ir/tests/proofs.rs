//! The pairs of kernels the proofs write, replayed through the key of a kernel's fingerprint.
//!
//! Lean writes the files under `proofs/` and checks them in its build: pairs that are two kernels, pairs that are
//! one kernel in another spelling, and pairs that are one kernel a key may still tell apart. A key that joins two
//! kernels is the fault that costs a wrong body, so a pair of two kernels is held to two keys or a refusal by name.
//! A pair of one kernel is held to one key where the proofs say a key has to give it; where they allow two, the
//! replay says how many it found and holds nothing.

use std::path::PathBuf;

use emmy_ir::fingerprint;
use emmy_ir::text::parse_body;
use serde_json::Value;

/// The statements one run of a fingerprint may take.
const LIMIT: u64 = 2_000_000;

fn proofs(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../proofs")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()))
}

/// The key of the kernel `text`, or why it has none.
fn key(text: &str) -> Result<u128, String> {
    let body = parse_body(text).map_err(|refused| format!("not read: {refused}"))?;
    fingerprint::key(&body, LIMIT)
        .map(|found| found.key)
        .map_err(|refused| refused.to_string())
}

/// What the keys of a pair say: one key, two keys, or a refusal.
#[derive(Debug, PartialEq)]
enum Told {
    One,
    Two,
    Refused(String),
}

fn told(one: &str, other: &str) -> Told {
    match (key(one), key(other)) {
        (Ok(one), Ok(other)) if one == other => Told::One,
        (Ok(_), Ok(_)) => Told::Two,
        (Err(why), _) | (_, Err(why)) => Told::Refused(why),
    }
}

/// Holds every pair of `pairs` that is two kernels to two keys or a refusal, and gives how many were refused.
fn two_kernels(pairs: &[(String, String, String)]) -> usize {
    let mut refused = 0;
    for (why, one, other) in pairs {
        match told(one, other) {
            Told::One => panic!("two kernels with one key ({why}):\n{one}\nand\n{other}"),
            Told::Two => {}
            Told::Refused(_) => refused += 1,
        }
    }
    refused
}

/// Holds every pair of `pairs` that is one kernel to one key.
fn one_kernel(pairs: &[(String, String, String)]) {
    for (why, one, other) in pairs {
        assert_eq!(
            told(one, other),
            Told::One,
            "one kernel ({why}):\n{one}\nand\n{other}"
        );
    }
}

/// How many pairs of `pairs` get one key: of pairs the proofs let a key tell apart. Each that does not is named.
fn found_one(pairs: &[(String, String, String)]) -> usize {
    let one = |(why, one, other): &&(String, String, String)| {
        let found = told(one, other) == Told::One;
        if !found {
            println!("one kernel, no one key: {why}");
        }
        found
    };
    pairs.iter().filter(one).count()
}

fn text(value: &Value) -> String {
    value.as_str().expect("a text").to_string()
}

/// The pairs of the group `name` of a file whose kernels are Loop IR texts.
fn pairs_of(file: &Value, name: &str) -> Vec<(String, String, String)> {
    let group = file[name]
        .as_array()
        .unwrap_or_else(|| panic!("no group {name}"));
    let pair = |entry: &Value| {
        (
            text(&entry["why"]),
            text(&entry["kernels"][0]),
            text(&entry["kernels"][1]),
        )
    };
    group.iter().map(pair).collect()
}

#[test]
fn the_stretches_of_the_proofs_are_told_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("stretches.json")).unwrap();
    let apart = pairs_of(&file, "two_keys");
    let refused = two_kernels(&apart);
    let either = pairs_of(&file, "two_keys_or_refused");
    let refused_too = two_kernels(&either);
    one_kernel(&pairs_of(&file, "one_key"));
    let lost = pairs_of(&file, "one_kernel_two_keys");
    println!(
        "stretches: {} pairs of two kernels, {refused} refused; {} that may be refused, {refused_too} refused; \
         {} of {} allowed lost matches found as one",
        apart.len(),
        either.len(),
        found_one(&lost),
        lost.len()
    );
}

/// A kernel of the choices: each load at its type, and each cell one expression.
fn of_choices(loads: &Value, cells: &Value) -> String {
    let mut out = String::new();
    for (name, dtype) in loads.as_object().expect("the loads") {
        out += &format!("{} {name} = load {}[0]\n", text(dtype), name.to_uppercase());
    }
    for (at, cell) in cells.as_array().expect("the cells").iter().enumerate() {
        out += &format!("v{at} = {}\nO[{at}] = v{at}\n", text(cell));
    }
    out
}

#[test]
fn the_choices_of_the_proofs_are_told_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("choices.json")).unwrap();
    let pairs = |name: &str| -> Vec<(String, String, String)> {
        let group = file[name]
            .as_array()
            .unwrap_or_else(|| panic!("no group {name}"));
        let pair = |entry: &Value| {
            let kernel = |at: usize| of_choices(&file["loads"], &entry["kernels"][at]);
            (text(&entry["why"]), kernel(0), kernel(1))
        };
        group.iter().map(pair).collect()
    };
    let apart = pairs("two_kernels");
    let refused = two_kernels(&apart);
    one_kernel(&pairs("one_key"));
    let (written, either) = (pairs("one_when_written"), pairs("one_and_told_apart"));
    println!(
        "choices: {} pairs of two kernels, {refused} refused; one key for {} of {} that a written form joins and \
         {} of {} that a key may tell apart",
        apart.len(),
        found_one(&written),
        written.len(),
        found_one(&either),
        either.len()
    );
}

#[test]
fn the_pairs_of_the_proofs_are_one_kernel_or_two_as_they_say() {
    // Each pair: a comment, a kernel, and the same kernel in another spelling or another kernel.
    let file = proofs("one_or_two.loop");
    let mut pairs: Vec<(String, String, String, bool)> = Vec::new();
    let (mut why, mut part, mut kernel) = (String::new(), "", String::new());
    let mut held = String::new();
    let close =
        |part: &str, held: &mut String, kernel: &mut String, why: &str, pairs: &mut Vec<_>| {
            match part {
                "kernel" => *kernel = std::mem::take(held),
                "same" | "apart" => {
                    pairs.push((
                        why.to_string(),
                        kernel.clone(),
                        std::mem::take(held),
                        part == "same",
                    ));
                }
                _ => held.clear(),
            }
        };
    for line in file.lines() {
        match line.strip_prefix("# ") {
            Some(mark @ ("kernel" | "same" | "apart")) => {
                close(part, &mut held, &mut kernel, &why, &mut pairs);
                part = mark;
            }
            Some(comment) => {
                close(part, &mut held, &mut kernel, &why, &mut pairs);
                (part, why) = ("", comment.to_string());
            }
            None if !line.trim().is_empty() => held += &format!("{line}\n"),
            None => {}
        }
    }
    close(part, &mut held, &mut kernel, &why, &mut pairs);
    // A pair the file itself says no run of the table of sizes tells is two kernels a key joins: a limit of any
    // fixed list of sizes, stated by the proofs. The replay holds none of them and says how many it tells.
    let (limits, pairs): (Vec<_>, Vec<_>) =
        (pairs.into_iter()).partition(|(why, ..)| why.contains("no run of sizes.json tells it"));
    let told_all_the_same = (limits.iter())
        .filter(|(_, kernel, other, _)| told(kernel, other) != Told::One)
        .count();
    let of = |same: bool| -> Vec<(String, String, String)> {
        let kept = pairs.iter().filter(|pair| pair.3 == same);
        kept.map(|(why, one, other, _)| (why.clone(), one.clone(), other.clone()))
            .collect()
    };
    let (same, apart) = (of(true), of(false));
    assert!(!same.is_empty() && !apart.is_empty(), "no pair was read");
    let refused = two_kernels(&apart);
    let (mut one, mut two, mut none) = (0, 0, 0);
    for (why, kernel, other) in &same {
        match told(kernel, other) {
            Told::One => one += 1,
            Told::Two => {
                two += 1;
                println!("one kernel, two keys: {why}");
            }
            Told::Refused(refused) => {
                none += 1;
                println!("one kernel, refused ({refused}): {why}");
            }
        }
    }
    println!(
        "one or two: {} pairs of two kernels, {refused} refused; {told_all_the_same} of {} that no list of sizes \
         tells are told all the same; of {} pairs of one kernel {one} one key, {two} two keys, {none} refused",
        apart.len(),
        limits.len(),
        same.len()
    );
}
