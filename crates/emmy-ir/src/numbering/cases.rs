//! The comparison cases (`tests/compiler/numbering/cases/`), replayed: each case a body and what the numbering with
//! arguments apart says of some of its values.

use super::{Chains, Numbering, Parameters, Value, argument_of, numbered, spelled_key};
use crate::Name;
use crate::body::Body;
use crate::expr::{Expression, SimplifyCtx};
use crate::normalize::summed;
use crate::statement::Statement;
use crate::text::{parse_body, parse_statement};

/// Values of one number with arguments apart ([`Parameters::Arguments`]), as calls of one value. An argument every
/// value passes one constant at stays that constant; arguments every value passes one thing at are one parameter;
/// every other argument is a parameter of its own. Arguments are taken by their places, so a value read at `(i, i)`
/// is a call of one read at `(i, j)`.
#[derive(Debug)]
struct Calls {
    /// The constants, in the order of their arguments.
    constants: Vec<i64>,
    /// Per value, what it passes for each parameter, the parameters in the order of their first arguments.
    passed: Vec<Vec<Expression>>,
}

/// The [`Calls`] of `values` of `numbering`; `None` where they are not one number or a parameter is no argument.
fn calls(numbering: &Numbering, values: &[&Value]) -> Option<Calls> {
    let first = values.first()?;
    let argument = |param| argument_of(param).map(|(form, at)| (form, &numbering.arguments[at]));
    let mut taken = Vec::new();
    for (number, params) in values {
        if *number != first.0 || params.len() != first.1.len() {
            return None;
        }
        taken.push(params.iter().map(argument).collect::<Option<Vec<_>>>()?);
    }
    let (mut constants, mut parameters) = (Vec::new(), Vec::<usize>::new());
    for place in 0..first.1.len() {
        let mut passed = taken.iter().map(|held| held[place].1.int_literal());
        let constant = passed.next().flatten();
        if constant.is_some() && passed.all(|other| other == constant) {
            constants.extend(constant);
            continue;
        }
        let one = |other: &usize| taken.iter().all(|held| held[*other].0 == held[place].0);
        if !parameters.iter().any(one) {
            parameters.push(place);
        }
    }
    let passed = taken
        .iter()
        .map(|held| parameters.iter().map(|at| held[*at].1.clone()));
    Some(Calls {
        constants,
        passed: passed.map(|held| held.collect()).collect(),
    })
}

/// One section of a case under its body: the values it names are one value (`same`), each with what it passes for
/// each parameter and the constants they all pass, or each another (`apart`).
struct Verdict {
    header: String,
    same: bool,
    xfail: bool,
    values: Vec<(Name, Vec<String>)>,
    constants: Vec<String>,
}

fn spelled(e: &Expression) -> String {
    summed(e, &SimplifyCtx::empty()).text()
}

/// The expressions `text` lists, each in the one spelling of a sum.
fn listed(text: &str) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let read = parse_statement(&format!("x = load Q[{text}]")).unwrap();
    let Statement::Load(load) = &*read else {
        unreachable!()
    };
    load.index.iter().map(spelled).collect()
}

/// The body of a case and its verdicts.
fn read(text: &str) -> (String, Vec<Verdict>) {
    let mut body = String::new();
    let mut verdicts: Vec<Verdict> = Vec::new();
    let mut in_body = false;
    for line in text.lines() {
        if let Some(header) = line.strip_prefix("# ") {
            let (kind, xfail) = match header.split_once(" xfail: ") {
                Some((kind, _)) => (kind, true),
                None => (header, false),
            };
            in_body = kind == "body";
            if kind == "same" || kind == "apart" {
                verdicts.push(Verdict {
                    header: header.to_string(),
                    same: kind == "same",
                    xfail,
                    values: Vec::new(),
                    constants: Vec::new(),
                });
            }
            continue;
        }
        match verdicts.last_mut() {
            None if in_body => body.push_str(&format!("{line}\n")),
            None => {}
            Some(_) if line.trim().is_empty() => {}
            Some(verdict) if verdict.same => match line.strip_prefix("constants:") {
                Some(constants) => verdict.constants = listed(constants),
                None => {
                    let line = line.trim_end().strip_suffix(')').unwrap();
                    let (name, passed) = line.split_once('(').unwrap();
                    verdict
                        .values
                        .push((Name::from(name.trim()), listed(passed)));
                }
            },
            Some(verdict) => (verdict.values).extend(
                line.split_whitespace()
                    .map(|name| (Name::from(name), Vec::new())),
            ),
        }
    }
    (body, verdicts)
}

/// The columns of `rows`, one per parameter, sorted: what each value passes for it.
fn columns(rows: &[Vec<String>]) -> Vec<Vec<String>> {
    let count = rows.first().map_or(0, Vec::len);
    let mut out: Vec<Vec<String>> = (0..count)
        .map(|at| rows.iter().map(|row| row[at].clone()).collect())
        .collect();
    out.sort();
    out
}

/// Whether the numbering says of `body` what `verdict` says.
fn checked(body: &Body, verdict: &Verdict) -> Result<(), String> {
    let numbering = numbered(body, &spelled_key, Chains::Flat, Parameters::Arguments);
    let mut values: Vec<&Value> = Vec::new();
    for (name, _) in &verdict.values {
        values.push(
            numbering
                .values
                .get(name)
                .ok_or(format!("no value {name}"))?,
        );
    }
    if !verdict.same {
        for (at, one) in values.iter().enumerate() {
            if let Some(other) = values[..at].iter().position(|held| held.0 == one.0) {
                let names = (verdict.values[other].0, verdict.values[at].0);
                return Err(format!("{} and {} are one value", names.0, names.1));
            }
        }
        return Ok(());
    }
    let calls = calls(&numbering, &values).ok_or("they are not one value")?;
    let rows: Vec<Vec<String>> = calls
        .passed
        .iter()
        .map(|row| row.iter().map(spelled).collect())
        .collect();
    let stated: Vec<Vec<String>> = verdict.values.iter().map(|(_, row)| row.clone()).collect();
    let mut constants: Vec<String> = calls
        .constants
        .iter()
        .map(|held| held.to_string())
        .collect();
    let mut expected = verdict.constants.clone();
    constants.sort();
    expected.sort();
    if constants != expected {
        return Err(format!("the constants are {constants:?}"));
    }
    if stated.iter().any(|row| row.len() != rows[0].len()) || columns(&rows) != columns(&stated) {
        return Err(format!("they pass {rows:?}"));
    }
    Ok(())
}

/// Every case holds: a verdict with no mark is what the numbering says, and one marked `xfail` is not.
#[test]
fn the_comparison_cases_hold() {
    let cases = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/compiler/numbering/cases"
    );
    let mut paths: Vec<_> = std::fs::read_dir(cases)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    assert!(!paths.is_empty());
    let mut failures = Vec::new();
    for path in paths {
        let case = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (body, verdicts) = read(&std::fs::read_to_string(&path).unwrap());
        assert!(!verdicts.is_empty(), "{case} says nothing");
        let body = parse_body(&body).unwrap_or_else(|error| panic!("{case}: {error}"));
        for verdict in verdicts {
            match (checked(&body, &verdict), verdict.xfail) {
                (Ok(()), true) => failures.push(format!("{case}: {}: holds", verdict.header)),
                (Err(why), false) => failures.push(format!("{case}: {}: {why}", verdict.header)),
                _ => {}
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
