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

/// The cells a key is taken over: as a caller takes one, every cell where the run fits its limit, or the kept
/// cells alone, the sample, whatever the kernel's length.
#[derive(Clone, Copy)]
enum Over {
    AsTaken,
    Kept,
}

/// The key of the kernel `text`, or why it has none.
fn key(text: &str, over: Over) -> Result<u128, String> {
    let body = parse_body(text).map_err(|refused| format!("not read: {refused}"))?;
    let buffers = fingerprint::Buffers::new();
    let found = match over {
        Over::AsTaken => fingerprint::key(&body, LIMIT),
        Over::Kept => fingerprint::key_of(fingerprint::Kernel::of(
            &body,
            &buffers,
            LIMIT,
            fingerprint::Cells::Kept,
        )),
    };
    found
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

/// What the walk says of a pair: `Some(true)` the same kernel, `Some(false)` not told, nothing where a text is not
/// read at all.
fn walked(one: &str, other: &str) -> Option<bool> {
    let (one, other) = (parse_body(one).ok()?, parse_body(other).ok()?);
    let none = fingerprint::Buffers::new();
    let told = fingerprint::walk((&one, &none), (&other, &none));
    Some(matches!(told, fingerprint::Walked::Same { .. }))
}

/// Holds the walk to never call two kernels of `pairs` the same, and says what it tells of them.
fn never_the_same(name: &str, pairs: &[Pair]) {
    for (why, one, other) in pairs {
        let same = walked(one, other) == Some(true);
        assert!(
            !same,
            "the walk calls two kernels one ({why}):\n{one}\nand\n{other}"
        );
    }
    println!(
        "{name}, the walk: none of {} pairs of two kernels called the same",
        pairs.len()
    );
}

/// Says how many pairs of one kernel the walk finds the same. A pair it does not is a lost match. A pair it does
/// has one shape: a store of kernels is searched by shape ahead of a walk.
fn found_the_same(name: &str, pairs: &[Pair]) {
    let none = fingerprint::Buffers::new();
    let shape = |text: &str| fingerprint::shape_of(&parse_body(text).unwrap(), &none).unwrap();
    let same = |pair: &&Pair| {
        let found = walked(&pair.1, &pair.2) == Some(true);
        assert!(
            !found || shape(&pair.1) == shape(&pair.2),
            "the same, with two shapes ({})",
            pair.0
        );
        found
    };
    let found = pairs.iter().filter(same).count();
    println!(
        "{name}, the walk: {found} of {} pairs of one kernel found the same",
        pairs.len()
    );
}

fn told(one: &str, other: &str, over: Over) -> Told {
    match (key(one, over), key(other, over)) {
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
fn counted(pairs: &[Pair], wanted: Option<Told>, over: Over) -> Counts {
    let mut counts = Counts::default();
    for (why, one, other) in pairs {
        let found = told(one, other, over);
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
fn two_kernels(pairs: &[Pair], over: Over) -> Counts {
    for (why, one, other) in pairs {
        let joined = told(one, other, over) == Told::One;
        assert!(
            !joined,
            "two kernels with one key ({why}):\n{one}\nand\n{other}"
        );
    }
    counted(pairs, None, over)
}

/// Holds every pair of `pairs` that is one kernel to one key.
fn one_kernel(pairs: &[Pair], over: Over) {
    for (why, one, other) in pairs {
        assert_eq!(
            told(one, other, over),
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
    never_the_same(
        "stretches",
        &[pairs("two_keys"), pairs("two_keys_or_refused")].concat(),
    );
    found_the_same(
        "stretches",
        &[pairs("one_key"), pairs("one_kernel_two_keys")].concat(),
    );
    // The file is about the sample, so each group is held over the kept cells alone, and as a key is taken, which
    // is over every cell for a kernel this short.
    for (over, name) in [
        (Over::Kept, "kept cells"),
        (Over::AsTaken, "as a key is taken"),
    ] {
        println!("stretches over {name}:");
        println!("  two kernels: {}", two_kernels(&pairs("two_keys"), over));
        let either = two_kernels(&pairs("two_keys_or_refused"), over);
        println!("  two kernels that may be refused: {either}");
        // Over the kept cells a sum is not yet read as one fold for each summand, so some of these are lost
        // matches there: named, and held where a key is taken as today.
        match over {
            Over::AsTaken => one_kernel(&pairs("one_key"), over),
            Over::Kept => {
                println!(
                    "  one kernel: {}",
                    counted(&pairs("one_key"), Some(Told::One), over)
                );
            }
        }
        let lost = counted(&pairs("one_kernel_two_keys"), Some(Told::One), over);
        println!("  one kernel a key may tell apart: {lost}");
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
    never_the_same("choices", &pairs("two_kernels"));
    let one = ["one_key", "one_when_written", "one_and_told_apart"]
        .map(pairs)
        .concat();
    found_the_same("choices", &one);
    println!(
        "choices, two kernels: {}",
        two_kernels(&pairs("two_kernels"), Over::AsTaken)
    );
    one_kernel(&pairs("one_key"), Over::AsTaken);
    for name in ["one_when_written", "one_and_told_apart"] {
        println!("choices, {name}:");
        println!(
            "  {}",
            counted(&pairs(name), Some(Told::One), Over::AsTaken)
        );
    }
}

#[test]
fn the_pairs_of_the_proofs_are_one_kernel_or_two_as_they_say() {
    // Each pair: a comment, a kernel, and under a mark the same kernel in another spelling or another kernel.
    // `apart or one key` is another kernel that no run of the table of sizes tells: a limit of any fixed list of
    // sizes, stated by the proofs, so neither answer is a fault.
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
    // The pairs no list of sizes tells are where a walk is needed most: six of them have one key.
    never_the_same("one or two", &[apart.clone(), either.clone()].concat());
    found_the_same("one or two", &same);
    println!(
        "one or two, two kernels: {}",
        two_kernels(&apart, Over::AsTaken)
    );
    println!(
        "one or two, two kernels no list of sizes tells: {}",
        counted(&either, None, Over::AsTaken)
    );
    println!("one or two, one kernel:");
    println!("  {}", counted(&same, Some(Told::One), Over::AsTaken));
}

/// The walk's own file of pairs, each walked both ways round as its head says. A yes on a pair of two kernels is a
/// fault. A yes on any other pair has to give one of the matchings the file lists. A pair that is the same has to
/// get a yes; one that is one kernel by a law may get a no, since the walk knows no law.
#[test]
fn the_walks_pairs_of_the_proofs_are_walked_as_they_say() {
    let file: Value = serde_json::from_str(&proofs("walk.json")).unwrap();
    let none = fingerprint::Buffers::new();
    let mut counts: Vec<String> = Vec::new();
    for group in ["the_same", "one_by_a_law", "two_kernels"] {
        let (mut yes, mut no) = (0, 0);
        for pair in file[group]
            .as_array()
            .unwrap_or_else(|| panic!("no group {group}"))
        {
            let (why, texts) = (
                text(&pair["why"]),
                [text(&pair["kernels"][0]), text(&pair["kernels"][1])],
            );
            let bodies = [
                parse_body(&texts[0]).expect(&why),
                parse_body(&texts[1]).expect(&why),
            ];
            // The matchings the file allows, each a sorted list of a buffer of the first kernel and one of the second.
            let allowed: Vec<Vec<(String, String)>> =
                (pair["matchings"].as_array().into_iter().flatten())
                    .map(|matching| {
                        let pairs = matching.as_array().expect("a matching").iter();
                        let mut pairs: Vec<(String, String)> =
                            pairs.map(|of| (text(&of[0]), text(&of[1]))).collect();
                        pairs.sort();
                        pairs
                    })
                    .collect();
            for back in [false, true] {
                let (one, other) = if back {
                    (&bodies[1], &bodies[0])
                } else {
                    (&bodies[0], &bodies[1])
                };
                match fingerprint::walk((one, &none), (other, &none)) {
                    fingerprint::Walked::NotTold(told) => {
                        assert!(
                            group != "the_same",
                            "not told, and the same ({why}): {told}"
                        );
                        no += 1;
                    }
                    fingerprint::Walked::Same { buffers, .. } => {
                        assert!(
                            group != "two_kernels",
                            "two kernels called the same ({why})"
                        );
                        let mut found: Vec<(String, String)> = (buffers.iter())
                            .map(|(a, b)| {
                                if back {
                                    (b.to_string(), a.to_string())
                                } else {
                                    (a.to_string(), b.to_string())
                                }
                            })
                            .collect();
                        found.sort();
                        assert!(
                            allowed.contains(&found),
                            "a matching the proofs do not list ({why}): {found:?}"
                        );
                        yes += 1;
                    }
                }
            }
        }
        counts.push(format!("{group}: {yes} walks the same, {no} not told"));
    }
    println!(
        "the walk's pairs, each both ways round: {}",
        counts.join("; ")
    );
}
