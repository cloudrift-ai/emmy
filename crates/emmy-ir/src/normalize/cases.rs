//! The comparison cases (`tests/compiler/numbering/cases/`), replayed: each case a body and what the comparison the
//! subroutine rule makes says of some of its values, which are calls of one subroutine and which are no call of another.
//! A verdict `over other buffers` is asked with a buffer going with another.

use crate::body::Body;
use crate::expr::{Expression, SimplifyCtx};
use crate::field::Exprs;
use crate::statement::Statement;
use crate::text::{parse_body, parse_statement};
use crate::{Name, not_built};

/// One section of a case under its body: the values it names are calls of one subroutine, each with what it passes for
/// each parameter of it (`same`), or none is a call of another (`apart`); `others` where it is asked with a buffer
/// going with another.
struct Verdict {
    header: String,
    same: bool,
    others: bool,
    xfail: bool,
    values: Vec<(Name, Vec<String>)>,
}

fn spelled(e: &Expression) -> String {
    let read = e.simplify(&SimplifyCtx::empty());
    read.unwrap_or_else(|_| e.clone()).text()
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
            let others = kind.strip_suffix(" over other buffers");
            let kind = others.unwrap_or(kind);
            if kind == "same" || kind == "apart" {
                verdicts.push(Verdict {
                    header: header.to_string(),
                    same: kind == "same",
                    others: others.is_some(),
                    xfail,
                    values: Vec::new(),
                });
            }
            continue;
        }
        match verdicts.last_mut() {
            None if in_body => body.push_str(&format!("{line}\n")),
            None => {}
            Some(_) if line.trim().is_empty() => {}
            Some(verdict) if verdict.same => {
                let line = line.trim_end().strip_suffix(')').unwrap();
                let (name, passed) = line.split_once('(').unwrap();
                let value = (Name::from(name.trim()), listed(passed));
                verdict.values.push(value);
            }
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

/// The values `asked` of `body`, those that are calls of one subroutine together, each with what it passes for each
/// parameter; with `others` a buffer may go with another.
fn calls(
    _body: &Body,
    _asked: &[Name],
    _others: bool,
) -> Result<Vec<Vec<(Name, Exprs)>>, crate::Error> {
    not_built("the comparison of a body's values")
}

/// Whether the comparison says of `body` what `verdict` says.
fn checked(body: &Body, verdict: &Verdict) -> Result<(), String> {
    let asked: Vec<Name> = verdict.values.iter().map(|(name, _)| *name).collect();
    let groups = calls(body, &asked, verdict.others).map_err(|error| error.to_string())?;
    if !verdict.same {
        let one = groups.iter().find(|group| group.len() > 1);
        return one.map_or(Ok(()), |group| {
            Err(format!("{} is a call of {}", group[1].0, group[0].0))
        });
    }
    let [group] = &groups[..] else {
        return Err("no value is called by the others".into());
    };
    let (stated, rows): (Vec<_>, Vec<_>) = (verdict.values.iter())
        .map(|(name, row)| {
            let (_, passed) = group.iter().find(|(held, _)| held == name).unwrap();
            (row.clone(), passed.iter().map(spelled).collect())
        })
        .unzip();
    match columns(&rows) == columns(&stated) {
        true => Ok(()),
        false => Err(format!("they pass {rows:?}")),
    }
}

/// Every case holds: a verdict with no mark is what the comparison says, and one marked `xfail` is not.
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
