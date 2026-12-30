//! The pairs of kernels the proofs write, replayed through the key of a kernel's fingerprint.
//!
//! Lean writes the files under `proofs/` and checks them in its build: pairs that are two kernels, pairs that are
//! one kernel in another spelling, and pairs that are one kernel a key may still tell apart. A key that joins two
//! kernels is the fault that costs a wrong body, so a pair of two kernels is held to two keys or a refusal by name.
//! A pair of one kernel is held to one key where the proofs say a key has to give it; where they allow two, the
//! replay says how many it found and holds nothing.

use std::collections::HashMap;
use std::path::PathBuf;

use emmy_ir::Name;
use emmy_ir::body::Body;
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

/// Holds every pair of `pairs` that is two kernels to two keys or a refusal. A pair is of kernels over the same buffers,
/// and the key names none, so two that are each other's renaming have one key rightly: `(x * y) * z` and `x * (y * z)`
/// with a rounding behind each product change places with `x` and `z`. The fault is one key where each buffer is told by
/// its name as well.
fn two_kernels(pairs: &[Pair]) -> Counts {
    let named = |text: &str| {
        let body = parse_body(text).unwrap_or_else(|refused| panic!("{refused}:\n{text}"));
        let none = fingerprint::Buffers::new();
        let kernel = fingerprint::Kernel::of(&body, &none, LIMIT, fingerprint::Cells::Free);
        fingerprint::fingerprint_of(kernel, &fingerprint::by_name).map(|found| found.key)
    };
    for (why, one, other) in pairs {
        let joined = told(one, other) == Told::One && named(one).ok() == named(other).ok();
        assert!(
            !joined,
            "two kernels with one key ({why}):\n{one}\nand\n{other}"
        );
    }
    counted(pairs, Some(Told::Two))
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

/// The pairs that the key was held to while it was made, `tests/key_pairs.json`: each fault that was found in it and each
/// rule it has. A pair of the last group has one kernel at least that is refused by name, and is told by nothing.
#[test]
fn the_faults_and_the_rules_of_the_key_are_told_as_they_say() {
    let file: Value = serde_json::from_str(include_str!("key_pairs.json")).unwrap();
    let pairs = |name: &str| pairs_of(&file, name, &text);
    println!("key pairs:");
    println!("  two kernels: {}", two_kernels(&pairs("two_keys")));
    one_kernel(&pairs("one_key"));
    let lost = counted(&pairs("one_kernel_two_keys"), Some(Told::One));
    println!("  one kernel a key may tell apart: {lost}");
    for (why, one, other) in pairs("refused") {
        assert!(matches!(told(&one, &other), Told::Refused(_)), "{why}");
    }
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

/// The marks of a pair of `one_or_two.loop`: the same kernel in another spelling, or another kernel.
/// `same or two keys` is one kernel that a key may tell apart or refuse: one whose sizes are symbols does not join a
/// quotient of a quotient with the quotient by the product, or a least and a greatest with their sum.
const MARKS: [&str; 3] = ["same", "apart", "same or two keys"];

/// The pairs of `one_or_two.loop`, each a comment, a kernel, and under its mark the other kernel.
fn one_or_two() -> Vec<(&'static str, Pair)> {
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
    pairs
}

#[test]
fn the_pairs_of_the_proofs_are_one_kernel_or_two_as_they_say() {
    let pairs = one_or_two();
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
    println!("one or two, one kernel:");
    println!("  {}", counted(&same, Some(Told::One)));
    println!("one or two, one kernel a key may tell apart:");
    println!("  {}", counted(&either, Some(Told::One)));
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

/// How many random kernels with named sizes are held to the table.
const KERNELS: usize = 2_000;

/// The rows of the table of sizes.
const ROWS: usize = 16;

/// The kernel `text`, and its key with the matching.
fn matched(text: &str) -> Option<(Body, fingerprint::Labelled)> {
    let body = parse_body(text).unwrap_or_else(|refused| panic!("{refused}:\n{text}"));
    let none = fingerprint::Buffers::new();
    let kernel = fingerprint::Kernel::of(&body, &none, LIMIT, fingerprint::Cells::Free);
    let found = fingerprint::labelled(kernel).ok()?;
    Some((body, found))
}

/// What a kernel stores at each row of the table, its buffers and sizes told as the key matches them: with every trip
/// free, and at the small sizes, which the first three rows hold, at every cell too.
fn in_the_table((body, found): &(Body, fingerprint::Labelled)) -> Vec<Result<u128, String>> {
    use fingerprint::Cells;
    let none = fingerprint::Buffers::new();
    let seed = |buffer: Name| {
        let held = found.buffers.iter().find(|(name, _)| *name == buffer);
        held.and_then(|(_, label)| *label).unwrap_or(0)
    };
    let rows = (0..ROWS).map(|row| (Cells::Free, row));
    rows.chain((0..3).map(|row| (Cells::Every, row)))
        .map(|(cells, row)| {
            let kernel = fingerprint::Kernel::of(body, &none, LIMIT, cells);
            let held = fingerprint::at_row(kernel, &seed, row, &found.sizes);
            held.map(|held| held.key)
                .map_err(|refused| refused.to_string())
        })
        .collect()
}

/// Kernels with named sizes, drawn at random: sums, products, clamps, quotients and remainders of sizes, trips and
/// small numbers, in the ends of loops, in indices and in tests.
struct Drawn(u64);

impl Drawn {
    fn below(&mut self, most: usize) -> usize {
        self.0 = (self.0)
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % most
    }

    fn of<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len())]
    }

    fn whole(&mut self, depth: usize, names: &[&str]) -> String {
        if depth == 0 || self.below(4) == 0 {
            return match self.below(4) {
                0 => self.below(5).to_string(),
                _ => self.of(names).to_string(),
            };
        }
        let one = self.whole(depth - 1, names);
        match self.below(9) {
            0 | 1 => format!("({one} + {})", self.whole(depth - 1, names)),
            2 | 3 => format!("({one} - {})", self.whole(depth - 1, names)),
            4 => format!("({one} * {})", self.whole(depth - 1, names)),
            5 => format!("minimum({one}, {})", self.whole(depth - 1, names)),
            6 => format!("maximum({one}, {})", self.whole(depth - 1, names)),
            7 => format!(
                "({one} // {})",
                self.of(&["2", "3", "4", "N", "M", "(N + 1)", "(N - M)"])
            ),
            _ => format!(
                "({one} % {})",
                self.of(&["2", "3", "4", "N", "M", "(M + 2)", "(N - M)"])
            ),
        }
    }

    fn value(&mut self, names: &[&str]) -> String {
        if self.below(3) == 0 {
            return self.of(&["copy(x)", "copy(y)"]).to_string();
        }
        let (one, other) = (self.whole(2, names), self.whole(1, names));
        let test = self.of(&["<", "<=", "==", "!="]);
        let arms = self.of(&["x : y", "y : x", "x : 0.0"]);
        format!("{one} {test} {other} ? {arms}")
    }

    fn kernel(&mut self) -> String {
        let sizes = ["N", "M"];
        let loads = |at: &str, tab: &str| format!("{tab}x = load X[{at}]\n{tab}y = load Y[{at}]\n");
        match self.below(4) {
            0 => {
                let last = self.whole(2, &sizes);
                let at = self.of(&["a", "a", "N - a"]);
                let value = self.value(&["a", "N", "M"]);
                format!(
                    "for a in 0..{last}:\n{}  v = {value}\n  O[a] = v\n",
                    loads(at, "  ")
                )
            }
            1 => {
                let (first, last) = (self.whole(1, &sizes), self.whole(1, &sizes));
                let value = self.value(&["a", "N", "M"]);
                let op = self.of(&["add", "maximum"]);
                format!(
                    "for a in {first}..{last}:\n{}  v = {value}\n  s <- {op}(s, v) over a\nO[0] = s\n",
                    loads("a", "  ")
                )
            }
            2 => {
                let first = self.of(&["0", "a", "a + 1"]);
                let last = self.of(&["N", "M", "a + 1", "a", "N - a"]);
                let value = self.value(&["a", "b", "N", "M"]);
                format!(
                    "for a in 0..N:\n  for b in {first}..{last}:\n{}    v = {value}\n    s <- add(s, v) over b\n  O[a] = s\n",
                    loads("b", "    ")
                )
            }
            _ => {
                let at = self.whole(3, &sizes);
                format!("{}O[0] = x\nO[1] = y\n", loads(&at, ""))
            }
        }
    }
}

/// The key of a kernel with named sizes takes each size as a symbol, and settles a test only by bounds that hold
/// at every size. So two kernels with one key agree at every row of the table of sizes, which settles each test by its
/// numbers. A pair that does not is two kernels with one key, or one kernel whose row leaves a test open in one of its
/// spellings: the trips of a row are free too, so it is no exact answer at the large sizes. The runs over every cell at
/// the small ones are.
#[test]
fn two_kernels_with_one_key_agree_at_every_row_of_the_table_of_sizes() {
    let mut wrong: Vec<String> = Vec::new();
    let mut compared = 0;
    let mut agree = |one: &str, other: &str, held: [&[Result<u128, String>]; 2]| {
        for (row, (mine, its)) in held[0].iter().zip(held[1]).enumerate() {
            // A row that is refused, as a number past every index is, says nothing. But a kernel that divides by nought
            // at a row has no key.
            let apart = match (mine, its) {
                (Ok(mine), Ok(its)) => mine != its,
                (mine, its) => [mine, its].iter().any(|held| {
                    (held.as_ref()).is_err_and(|why| why.contains("zero") || why.contains("nought"))
                }),
            };
            compared += usize::from(mine.is_ok() && its.is_ok());
            if apart {
                wrong.push(format!(
                    "row {row}: {mine:?} and {its:?}:\n{one}and\n{other}"
                ));
                break;
            }
        }
    };
    let (mut asked, mut one_key) = (0, 0);
    for (_, (_, one, other)) in one_or_two() {
        let [Some(mine), Some(its)] = [matched(&one), matched(&other)] else {
            continue;
        };
        if mine.1.sizes.is_empty() && its.1.sizes.is_empty() {
            continue;
        }
        asked += 1;
        if mine.1.found.key == its.1.found.key {
            one_key += 1;
            agree(&one, &other, [&in_the_table(&mine), &in_the_table(&its)]);
        }
    }
    println!("sizes: {asked} pairs of the proofs with a key each, {one_key} with one key");
    assert!(one_key > 0);
    let mut drawn = Drawn(7);
    // The first kernel met under each key, with what it stores in the table.
    let mut first: HashMap<u128, (String, Vec<Result<u128, String>>)> = HashMap::new();
    let (mut told, mut one_key) = (0, 0);
    for _ in 0..KERNELS {
        let text = drawn.kernel();
        let Some(kernel) = matched(&text) else {
            continue;
        };
        told += 1;
        let held = in_the_table(&kernel);
        match first.get(&kernel.1.found.key) {
            None => {
                first.insert(kernel.1.found.key, (text, held));
            }
            Some((other, its)) if *other != text => {
                one_key += 1;
                agree(other, &text, [its, &held]);
            }
            Some(_) => {}
        }
    }
    println!(
        "sizes: {KERNELS} random kernels, {told} with a key, {} keys, {one_key} with the key of another text",
        first.len()
    );
    println!("sizes: {compared} runs of two kernels with one key compared");
    assert!(one_key > 0);
    assert!(
        wrong.is_empty(),
        "{} pairs with one key that a row tells:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(12)].join("\n")
    );
}
