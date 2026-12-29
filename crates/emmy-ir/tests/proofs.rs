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
    match fingerprint::key(&body, LIMIT) {
        Ok(found) => Ok(found.key),
        Err(refused) => Err(refused.to_string()),
    }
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

type Pair = (String, String, String);

/// How many pairs got one key, two keys, and a refusal. A refusal on one side tells a pair apart as two keys do,
/// and is another result: nothing was compared.
#[derive(Default)]
struct Counts {
    one: usize,
    two: usize,
    refused: usize,
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let all = self.one + self.two + self.refused;
        let Counts { one, two, refused } = self;
        write!(
            f,
            "{all} pairs: {one} one key, {two} two keys, {refused} refused"
        )
    }
}

/// What the keys say of each pair of `pairs`, counted. A pair that is not `wanted` is named in the output.
fn counted(pairs: &[Pair], wanted: Option<Told>) -> Counts {
    let mut counts = Counts::default();
    for (why, one, other) in pairs {
        let found = told(one, other);
        if wanted.as_ref().is_some_and(|wanted| *wanted != found) {
            println!("  {found:?}: {why}");
        }
        match found {
            Told::One => counts.one += 1,
            Told::Two => counts.two += 1,
            Told::Refused(_) => counts.refused += 1,
        }
    }
    counts
}

/// Holds every pair of `pairs` that is two kernels to two keys or a refusal.
fn two_kernels(pairs: &[Pair]) -> Counts {
    for (why, one, other) in pairs {
        let joined = told(one, other) == Told::One;
        assert!(
            !joined,
            "two kernels with one key ({why}):\n{one}\nand\n{other}"
        );
    }
    counted(pairs, None)
}

/// Holds every pair of `pairs` that is one kernel to one key.
fn one_kernel(pairs: &[Pair]) {
    for (why, one, other) in pairs {
        assert_eq!(
            told(one, other),
            Told::One,
            "one kernel ({why}):\n{one}\nand\n{other}"
        );
    }
}

fn text(value: &Value) -> String {
    value.as_str().expect("a text").to_string()
}

/// The pairs of the group `name` of `file`, each kernel as `kernel` reads it off the entry.
fn pairs_of(file: &Value, name: &str, kernel: &dyn Fn(&Value) -> String) -> Vec<Pair> {
    let group = file[name]
        .as_array()
        .unwrap_or_else(|| panic!("no group {name}"));
    let pair = |entry: &Value| {
        (
            text(&entry["why"]),
            kernel(&entry["kernels"][0]),
            kernel(&entry["kernels"][1]),
        )
    };
    group.iter().map(pair).collect()
}

#[test]
fn the_stretches_of_the_proofs_are_told_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("stretches.json")).unwrap();
    let pairs = |name: &str| pairs_of(&file, name, &text);
    println!("stretches:");
    println!("  two kernels: {}", two_kernels(&pairs("two_keys")));
    let either = two_kernels(&pairs("two_keys_or_refused"));
    println!("  two kernels that may be refused: {either}");
    one_kernel(&pairs("one_key"));
    let lost = counted(&pairs("one_kernel_two_keys"), Some(Told::One));
    println!("  one kernel a key may tell apart: {lost}");
}

#[test]
fn the_choices_of_the_proofs_are_told_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("choices.json")).unwrap();
    // A kernel of the choices: each load at its type, and each cell one expression.
    let kernel = |cells: &Value| {
        let mut out = String::new();
        for (name, dtype) in file["loads"].as_object().expect("the loads") {
            out += &format!("{} {name} = load {}[0]\n", text(dtype), name.to_uppercase());
        }
        for (at, cell) in cells.as_array().expect("the cells").iter().enumerate() {
            out += &format!("v{at} = {}\nO[{at}] = v{at}\n", text(cell));
        }
        out
    };
    let pairs = |name: &str| pairs_of(&file, name, &kernel);
    println!(
        "choices, two kernels: {}",
        two_kernels(&pairs("two_kernels"))
    );
    one_kernel(&pairs("one_key"));
    for name in ["one_when_written", "one_and_told_apart"] {
        println!("choices, {name}:");
        println!("  {}", counted(&pairs(name), Some(Told::One)));
    }
}

#[test]
fn the_pairs_of_the_proofs_are_one_kernel_or_two_as_they_say() {
    // Each pair: a comment, a kernel, and under a mark the same kernel in another spelling or another kernel.
    // `apart or one key` is another kernel that no run of the table of sizes tells: a limit of any fixed list of
    // sizes, stated by the proofs. The key settles no test by the table, so it has to tell these too.
    const MARKS: [&str; 3] = ["same", "apart", "apart or one key"];
    let file = proofs("one_or_two.loop");
    let mut pairs: Vec<(&str, Pair)> = Vec::new();
    let (mut why, mut part, mut kernel, mut held) =
        (String::new(), "", String::new(), String::new());
    let mut close =
        |part: &'static str, held: &mut String, kernel: &mut String, why: &str| match part {
            "kernel" => *kernel = std::mem::take(held),
            "" => held.clear(),
            mark => pairs.push((
                mark,
                (why.to_string(), kernel.clone(), std::mem::take(held)),
            )),
        };
    for line in file.lines() {
        let mark = line.strip_prefix("# ");
        let known = mark.and_then(|mark| {
            MARKS
                .into_iter()
                .chain(["kernel"])
                .find(|known| *known == mark)
        });
        match (known, mark) {
            (Some(known), _) => {
                close(part, &mut held, &mut kernel, &why);
                part = known;
            }
            (None, Some(comment)) => {
                close(part, &mut held, &mut kernel, &why);
                (part, why) = ("", comment.to_string());
            }
            (None, None) if !line.trim().is_empty() => held += &format!("{line}\n"),
            (None, None) => {}
        }
    }
    close(part, &mut held, &mut kernel, &why);
    let of = |mark: &str| -> Vec<Pair> {
        let marked = pairs.iter().filter(|(held, _)| *held == mark);
        marked.map(|(_, pair)| pair.clone()).collect()
    };
    let [same, apart, either] = MARKS.map(of);
    assert!(
        !same.is_empty() && !apart.is_empty() && !either.is_empty(),
        "no pair was read"
    );
    println!("one or two, two kernels: {}", two_kernels(&apart));
    println!(
        "one or two, two kernels no list of sizes tells: {}",
        two_kernels(&either)
    );
    println!("one or two, one kernel:");
    println!("  {}", counted(&same, Some(Told::One)));
}

/// The pairs of whole kernels, each buffer at f32 and none told by its name. Where the key says one, the buffers with
/// one label have to give one of the matchings the file lists. Every pair that is not as its group says is named
/// ahead of the failure.
#[test]
fn the_kernels_of_the_proofs_are_told_and_matched_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("kernels.json")).unwrap();
    let labelled = |text: &str| -> Result<fingerprint::Labelled, String> {
        let body = parse_body(text).unwrap_or_else(|refused| panic!("{refused}:\n{text}"));
        let (reads, writes) = body.buffers();
        let buffers: fingerprint::Buffers = (reads.iter().chain(writes))
            .map(|name| (*name, "f32".parse().unwrap()))
            .collect();
        let kernel = fingerprint::Kernel::of(&body, &buffers, LIMIT, fingerprint::Cells::Free);
        fingerprint::labelled(kernel).map_err(|refused| refused.to_string())
    };
    let mut wrong: Vec<String> = Vec::new();
    println!("kernels:");
    for group in ["one_key", "one_kernel_two_keys", "two_keys"] {
        let mut counts = Counts::default();
        for pair in file[group].as_array().expect("a group of pairs") {
            let why = text(&pair["why"]);
            let kernels = [0, 1].map(|at| labelled(&text(&pair["kernels"][at])));
            let (one, other) = match kernels {
                [Ok(one), Ok(other)] => (one, other),
                [Err(refused), _] | [_, Err(refused)] => {
                    counts.refused += 1;
                    println!("  {group}, refused: {why}: {refused}");
                    if group == "one_key" {
                        wrong.push(format!("{group}, refused: {why}: {refused}"));
                    }
                    continue;
                }
            };
            if one.found.key != other.found.key {
                counts.two += 1;
                if group == "one_key" {
                    wrong.push(format!("{group}, two keys: {why}"));
                }
                continue;
            }
            counts.one += 1;
            if group == "two_keys" {
                wrong.push(format!("{group}, one key: {why}"));
                continue;
            }
            let mut found: Vec<(String, String)> = Vec::new();
            for (mine, label) in one.buffers.iter().filter(|(_, label)| label.is_some()) {
                let its = other.buffers.iter().filter(|(_, held)| held == label);
                found.extend(its.map(|(its, _)| (mine.to_string(), its.to_string())));
            }
            found.sort();
            let allowed = pair["matchings"].as_array().expect("the matchings");
            let listed = allowed.iter().any(|matching| {
                let pairs = matching.as_array().expect("a matching").iter();
                let mut pairs: Vec<(String, String)> =
                    pairs.map(|of| (text(&of[0]), text(&of[1]))).collect();
                pairs.sort();
                pairs == found
            });
            if !listed {
                wrong.push(format!("{group}, a matching not listed: {why}: {found:?}"));
            }
        }
        println!("  {group}: {counts}");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
