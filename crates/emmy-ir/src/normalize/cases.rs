//! The comparison cases (`tests/compiler/numbering/cases/`), replayed: each case a body and what the comparison the
//! subroutine rule makes says of some of its values, which are calls of one subroutine and which are no call of another.
//! A verdict `over other buffers` is asked with a buffer going with another.

use super::outline::{Site, Sites, by_value, one_subroutine, stands_over, summed};
use super::repeated::{Asked, at_their_integers};
use crate::Name;
use crate::body::Body;
use crate::expr::{Expression, SimplifyCtx};
use crate::statement::Statement;
use crate::text::{parse_body, parse_statement};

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

/// The values of `ways` that are calls of one subroutine where a buffer goes with another: those of one way whose
/// subroutine stands over one box ([`stands_over`]), as the rule keeps them together.
fn over_one_box(ways: Vec<Vec<Vec<Site>>>) -> Result<Vec<Vec<Site>>, crate::Error> {
    let mut groups = Vec::new();
    for way in ways {
        let mut held: Vec<(_, Vec<Site>)> = Vec::new();
        for set in way {
            let over = stands_over(&set.iter().collect::<Vec<_>>())?;
            match held.iter_mut().find(|(other, _)| *other == over) {
                Some((_, group)) => group.extend(set),
                None => held.push((over, set)),
            }
        }
        groups.extend(held.into_iter().map(|(_, group)| group));
    }
    Ok(groups)
}

/// Whether the comparison says of `body` what `verdict` says: the values it names are read as the rule reads the
/// values of one kind ([`at_their_integers`], then [`by_value`]), a buffer going with another where the verdict
/// asks so. The values that are calls of one subroutine are those of one way over the same buffers, or of one way
/// over one box where a buffer goes with another ([`over_one_box`]).
fn checked(body: &Body, verdict: &Verdict) -> Result<(), String> {
    let said = |error: crate::Error| error.to_string();
    let reading = Sites::of(body, &[]);
    let mut sites = Vec::new();
    for (name, _) in &verdict.values {
        let site = reading.at(*name).map_err(said)?;
        sites.push(site.ok_or(format!("{name} is no value"))?);
    }
    at_their_integers(body, &[], &mut sites, &mut Asked::new()).map_err(said)?;
    let ways = by_value(sites, verdict.others).map_err(said)?;
    let groups: Vec<Vec<Site>> = match verdict.others {
        true => over_one_box(ways).map_err(said)?,
        false => ways.concat(),
    };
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
    // What each passes is what the one subroutine of the group is called with: the parameters the solver leaves.
    let members: Vec<&Site> = group.iter().collect();
    let (_, passed) = one_subroutine(&members).map_err(said)?;
    let (stated, rows): (Vec<_>, Vec<_>) = (verdict.values.iter())
        .map(|(name, row)| {
            let at = group.iter().position(|site| site.name() == *name).unwrap();
            (row.clone(), passed[at].iter().map(spelled).collect())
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
