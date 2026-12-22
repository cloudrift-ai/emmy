//! The comparison cases (`tests/compiler/numbering/cases/`), replayed: each case a body and what the comparison the
//! subroutine rule makes says of some of its values, which are calls of one of them and which are no call of another.
//! A call is one the rule takes: proved, and over a box that reads no further than the two do ([`within`]). A verdict
//! `over other buffers` is asked as the rule groups its values ([`by_value`]), a buffer going with another.

use std::slice::from_ref;

use super::outline::{Site, Sites, by_value, reached, within};
use crate::Name;
use crate::body::Body;
use crate::expr::{Expression, SimplifyCtx};
use crate::normalize::summed;
use crate::statement::Statement;
use crate::text::{parse_body, parse_statement};

/// One section of a case under its body: the values it names are calls of one of them, each with what it passes for
/// each parameter of that one (`same`), or none is a call of another (`apart`); `others` where it is asked with a buffer
/// going with another.
struct Verdict {
    header: String,
    same: bool,
    others: bool,
    xfail: bool,
    values: Vec<(Name, Vec<String>)>,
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

/// What `site` passes for each of its parameters.
fn passes(site: &Site) -> Vec<String> {
    site.passed_values().iter().map(spelled).collect()
}

/// Whether the rule's grouping says of `sites` what `verdict` says, every buffer going with another. The state of a
/// recurrence, which goes with itself alone, is the forms set's to hold: the rule tells one from the kernel it reads.
fn grouped(sites: Vec<Site>, verdict: &Verdict) -> Result<(), String> {
    let groups = by_value(sites, &|_, _| true).map_err(|error| error.to_string())?;
    if !verdict.same {
        let one = groups.iter().find(|group| group.len() > 1);
        return one.map_or(Ok(()), |group| {
            Err(format!(
                "{} is a call of {}",
                group[1].name(),
                group[0].name()
            ))
        });
    }
    let [group] = &groups[..] else {
        return Err("no value is called by the others".into());
    };
    let (stated, rows): (Vec<_>, Vec<_>) = (verdict.values.iter())
        .map(|(name, row)| {
            let site = group.iter().find(|site| site.name() == *name).unwrap();
            (row.clone(), passes(site))
        })
        .unzip();
    match columns(&rows) == columns(&stated) {
        true => Ok(()),
        false => Err(format!("they pass {rows:?}")),
    }
}

/// Whether the comparison says of `body` what `verdict` says.
fn checked(body: &Body, verdict: &Verdict) -> Result<(), String> {
    let mut reading = Sites::of(body, &[]);
    let mut sites = Vec::new();
    for (name, _) in &verdict.values {
        let site = reading.at(*name).map_err(|error| error.to_string())?;
        sites.push(site.ok_or(format!("{name} is no value"))?);
    }
    if verdict.others {
        return grouped(sites, verdict);
    }
    let calls = |general: &Site| -> Result<Vec<Option<Site>>, String> {
        let each = sites
            .iter()
            .map(|site| match site.name() == general.name() {
                true => Ok(Some(site.clone())),
                false => {
                    let moved = general
                        .call(site, &|_, _| false)
                        .map_err(|error| error.to_string())?;
                    let far = [&reached(general), &reached(site)];
                    let kept = |moved: &Site| within(&far, from_ref(general), from_ref(moved));
                    Ok(moved.filter(kept))
                }
            });
        each.collect()
    };
    if !verdict.same {
        for general in &sites {
            let called = calls(general)?.into_iter().flatten().count();
            if called > 1 {
                return Err(format!("a value is a call of {}", general.name()));
            }
        }
        return Ok(());
    }
    let stated: Vec<Vec<String>> = verdict.values.iter().map(|(_, row)| row.clone()).collect();
    let mut said = Vec::new();
    for general in &sites {
        let Some(called) = calls(general)?.into_iter().collect::<Option<Vec<_>>>() else {
            continue;
        };
        let rows: Vec<Vec<String>> = called.iter().map(passes).collect();
        if stated.iter().all(|row| row.len() == rows[0].len()) && columns(&rows) == columns(&stated)
        {
            return Ok(());
        }
        said.push(format!("{}: {rows:?}", general.name()));
    }
    match said.is_empty() {
        true => Err("no value is called by the others".into()),
        false => Err(format!("they pass {}", said.join("; "))),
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
