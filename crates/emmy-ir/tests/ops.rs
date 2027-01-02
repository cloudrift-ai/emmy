//! The proofs' table of operations, `proofs/ops.json`, held to the crate's table, and its lists of cases replayed
//! through the fingerprint and the simplifier.
//!
//! Lean writes the file and checks it in its build: a row for each name of an operation, and lists of texts that
//! are one value, two values, or one value with two results. The crate's table is the place an operation is
//! registered, and this test is what keeps the two in agreement. A row is found by its name, so a second name is
//! held to the row of its first.
//!
//! What differs today is listed in `ops_not_yet.txt` beside this file, a line a row or a case under its reason, and the
//! list is strict: a line that no longer differs fails the test until it is taken out, and so does a difference that
//! is not listed. So a row the proofs change shows as one line.

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use emmy_ir::Name;
use emmy_ir::elementwise::{AffineRole, ElementwiseOp, Place};
use emmy_ir::expr::{Expr, Expression, SimplifyCtx, parse};
use emmy_ir::fingerprint;
use emmy_ir::text::parse_body;
use serde_json::Value;

/// The statements one run of a fingerprint may take.
const LIMIT: u64 = 2_000_000;

fn table() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../proofs/ops.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    serde_json::from_str(&text).expect("the table of operations")
}

/// Holds what differs to the list beside this file: the lines under `head`, each one difference.
fn held_to_the_list(head: &str, differs: BTreeSet<String>) {
    let listed: BTreeSet<String> = (include_str!("ops_not_yet.txt").lines())
        .filter_map(|line| line.strip_prefix(head))
        .map(|line| line.trim().to_string())
        .collect();
    let (new, gone): (Vec<_>, Vec<_>) = (
        differs.difference(&listed).collect(),
        listed.difference(&differs).collect(),
    );
    for line in &new {
        println!("differs and is not listed: {head}{line}");
    }
    for line in &gone {
        println!("listed and differs no more, take the line out: {head}{line}");
    }
    assert!(
        new.is_empty() && gone.is_empty(),
        "{} new, {} gone",
        new.len(),
        gone.len()
    );
}

/// An expression in the one spelling the crate prints, so that two texts of one expression compare equal.
fn spelled(text: &str) -> String {
    parse(text).map_or_else(|_| text.to_string(), |read| read.text())
}

/// What the crate reads `op` as today, as a text over `x` and `y`: its role in a sum, its operand where it is a
/// copy. Nothing where the crate has no reading of it.
fn read_today(op: &ElementwiseOp) -> Option<String> {
    let role = op.affine().map(|role| match role {
        AffineRole::Sum => "x + y",
        AffineRole::Difference => "x - y",
        AffineRole::Negation => "-x",
        AffineRole::Scale => "x * y",
        AffineRole::Quotient => "x / y",
    });
    if let Some(text) = role {
        return Some(spelled(text));
    }
    if op.copies() {
        return Some(spelled("x"));
    }
    None
}

#[test]
fn each_row_of_the_proofs_is_a_row_of_the_table() {
    let file = table();
    let mut differs = BTreeSet::new();
    for row in file["ops"].as_array().expect("the rows") {
        let name = row["name"].as_str().expect("a name");
        let at = row["literal"]
            .as_str()
            .map_or(String::new(), |literal| format!(" where {literal}"));
        let op = ElementwiseOp::new(name);
        let mut columns: Vec<&str> = Vec::new();
        match op.info() {
            // A text and an operation with no code have no row of the crate, and no conversion has.
            None if matches!(
                row["place"].as_str(),
                Some("text" | "nowhere" | "conversion")
            ) => {}
            None => columns.push("no such operation"),
            Some(info) => {
                if row["commutative"] != info.commutative {
                    columns.push("commutative");
                }
                if row["associative"] != info.associative {
                    columns.push("associative");
                }
                // The file lists a neutral element for a sum and a product alone: that of a maximum is what a
                // fold starts from, and no law.
                if row["kind"] == "head"
                    && !row["neutral"].is_null()
                    && row["neutral"].as_f64() != info.neutral
                {
                    columns.push("neutral");
                }
                let stated = match row["kind"].as_str() {
                    Some("opaque") => None,
                    _ => row["text"].as_str().map(spelled),
                };
                if stated != read_today(&op) || !at.is_empty() {
                    columns.push("reading");
                }
            }
        }
        if !columns.is_empty() {
            differs.insert(format!("{name}{at}: {}", columns.join(", ")));
        }
    }
    held_to_the_list("row ", differs);
}

/// Where an operation lives, as the table of the proofs says it and as the crate does: an operation of a loop kernel,
/// a text over the others, a form of the card, a conversion the types spell, or no operation with code. A second name
/// is a text: its first name over the same operands.
#[test]
fn each_operation_lives_where_the_proofs_say() {
    let file = table();
    let mut differs = BTreeSet::new();
    let mut stated = false;
    for row in file["ops"].as_array().expect("the rows") {
        let (Some(name), Some(place)) = (row["name"].as_str(), row["place"].as_str()) else {
            continue;
        };
        stated = true;
        // The rows of one name that differ by a literal operand: the row of the operation itself is the last.
        if row["literal"]
            .as_str()
            .is_some_and(|at| at != "none of the above")
        {
            continue;
        }
        let op = ElementwiseOp::new(name);
        let ours = match op.info() {
            None if matches!(place, "text" | "nowhere" | "conversion") => place,
            None => "no such operation",
            Some(_) if op.name() != name => "text",
            Some(info) => match info.place {
                Place::Loop => "itself",
                Place::Index => "an index",
                Place::Below => "below",
            },
        };
        if ours != place {
            differs.insert(format!("{name}: {place} there, {ours} here"));
        }
    }
    if !stated {
        differs.insert("no row of the proofs says where its operation lives".to_string());
    }
    held_to_the_list("place ", differs);
}

/// The key of the kernel that loads each name of `names` at `loads` and stores the value of `text`. Each load is
/// stored as it is too, in the order of the names: a key follows no name of a buffer, so without that `a < b` and
/// `b < a` would be one kernel with its two inputs the other way round.
fn key(loads: &str, names: &[&str], text: &str) -> Result<u128, String> {
    let mut kernel = String::new();
    for name in names {
        kernel += &format!("{loads} {name} = load {}[0]\n", name.to_uppercase());
    }
    for (at, name) in names.iter().enumerate() {
        kernel += &format!("P[{at}] = {name}\n");
    }
    kernel += &format!("v = {text}\nO[0] = v\n");
    let body = parse_body(&kernel).map_err(|refused| format!("not read: {refused}"))?;
    let found = fingerprint::key(&body, LIMIT);
    found
        .map(|found| found.key)
        .map_err(|refused| refused.to_string())
}

/// `of` with each operation a value of a loop kernel does not hold written as the text the proofs' table states for one
/// (`loop`), as a rule of the frontend writes it ahead of Loop IR. A key is asked of such a value and of no other.
fn written(of: &Expression, rows: &[Value]) -> Expression {
    let Expr::Apply(op, operands) = &**of else {
        return of.clone();
    };
    let operands: Vec<Expression> = operands.iter().map(|x| written(x, rows)).collect();
    let literal = operands.get(1).and_then(|y| y.text().parse::<f64>().ok());
    for row in rows.iter().filter(|row| row["name"] == op.name()) {
        let Some(text) = row["loop"].as_str() else {
            continue;
        };
        // What stands for `n` in the text of a row that a literal operand picks.
        let n = match (row["literal"].as_str(), literal) {
            (None, _) if op.info().is_none_or(|info| info.place != Place::Loop) => None,
            (Some("y is 2"), Some(2.0))
            | (Some("y is 0.5"), Some(0.5))
            | (Some("y is -0.5"), Some(-0.5)) => None,
            (Some("n is 2 to the y"), Some(y)) => Some(1 << y as i64),
            (Some("n is y + 1, a power of two"), Some(y)) => Some(y as i64 + 1),
            _ => continue,
        };
        let names = ["x", "y", "z"].into_iter().map(Name::new);
        let mut at: HashMap<Name, Expression> = names.zip(operands.iter().cloned()).collect();
        at.extend(n.map(|n| (Name::new("n"), Expression::int(n))));
        // Beside an operand that is a whole number a whole literal of the text is one.
        let text = match row["needs"]
            .as_str()
            .is_some_and(|needs| needs.starts_with("whole"))
        {
            true => text.replace(".0", ""),
            false => text.to_string(),
        };
        return parse(&text).expect("a text").substitute(&at);
    }
    Expression::call(op.name(), operands)
}

/// The keys of the texts of `case`, each over every name a text of the case reads.
fn keys(case: &Value, rows: &[Value]) -> Vec<Result<u128, String>> {
    let loads = case["loads"].as_str().expect("a type");
    let read = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let names = ["a", "b", "c"].into_iter().filter(|name| {
        texts(case).iter().any(|text| {
            text.match_indices(name).any(|(at, _)| {
                let before = text[..at].chars().next_back().is_some_and(read);
                let after = text[at + 1..].chars().next().is_some_and(read);
                !before && !after
            })
        })
    });
    let names: Vec<&str> = names.collect();
    texts(case)
        .iter()
        .map(|text| {
            let read = parse(text).map_err(|refused| format!("not read: {refused}"))?;
            key(loads, &names, &written(&read, rows).text())
        })
        .collect()
}

fn texts(case: &Value) -> Vec<&str> {
    let texts = case["texts"].as_array().expect("the texts");
    texts
        .iter()
        .map(|text| text.as_str().expect("a text"))
        .collect()
}

fn named(case: &Value) -> String {
    format!(
        "{} | {}",
        case["why"].as_str().expect("why"),
        texts(case).join(" | ")
    )
}

#[test]
fn texts_of_one_result_have_one_key() {
    let file = table();
    let rows = file["ops"].as_array().expect("the rows");
    let mut differs = BTreeSet::new();
    for case in file["one_result"].as_array().expect("the groups") {
        let keys = keys(case, rows);
        if keys.iter().any(|key| key.is_err() || *key != keys[0]) {
            differs.insert(named(case));
        }
    }
    held_to_the_list("one result ", differs);
}

#[test]
fn texts_of_two_values_have_two_keys_and_no_rewriting_joins_them() {
    let file = table();
    let rows = file["ops"].as_array().expect("the rows");
    let (mut joined, mut rewritten) = (BTreeSet::new(), BTreeSet::new());
    for case in file["two_values"].as_array().expect("the pairs") {
        let pair = texts(case);
        // A key that joins two values costs a wrong kernel: two keys, or a refusal by name.
        if let [Ok(one), Ok(other)] = &keys(case, rows)[..]
            && one == other
        {
            joined.insert(named(case));
        }
        let simplified = |text: &str| {
            let read = parse(text).ok()?;
            read.simplify(&SimplifyCtx::empty())
                .ok()
                .map(|out| out.text())
        };
        if simplified(pair[0]).is_some_and(|one| Some(one) == simplified(pair[1])) {
            rewritten.insert(named(case));
        }
    }
    held_to_the_list("two values, one key ", joined);
    held_to_the_list("two values, one text simplified ", rewritten);
}

/// Two texts of one value that a writer may leave as two results: a key may give one or two, so nothing is held,
/// and the count is said.
#[test]
fn texts_of_two_results_are_counted() {
    let file = table();
    let rows = file["ops"].as_array().expect("the rows");
    let pairs = file["two_results"].as_array().expect("the pairs");
    let one = |case: &&Value| matches!(&keys(case, rows)[..], [Ok(one), Ok(other)] if one == other);
    println!(
        "two results: {} of {} pairs have one key",
        pairs.iter().filter(one).count(),
        pairs.len()
    );
}
