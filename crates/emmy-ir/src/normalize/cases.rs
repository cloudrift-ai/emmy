//! The cases of `tests/compiler/numbering/cases/`, replayed on the key: each a body, and which of its values are one value
//! and at what coordinates of each. A value at a coordinate is a kernel that stores it there. A verdict `over other buffers`
//! is asked with a buffer going with another.

use std::collections::HashMap;
use std::sync::Arc;

use crate::Name;
use crate::axis::Axis;
use crate::body::Body;
use crate::expr::{Expression, SimplifyCtx};
use crate::fingerprint::{self, Cells, Kernel, by_name};
use crate::statement::Statement;
use crate::text::{parse_body, parse_statement};

/// One section of a case under its body: the values it names are one value where each passes the same (`same`), or are not
/// (`apart`); `others` where it is asked with a buffer going with another.
struct Verdict {
    header: String,
    same: bool,
    others: bool,
    xfail: bool,
    values: Vec<(Name, Vec<Expression>)>,
}

/// The expressions `text` lists.
fn listed(text: &str) -> Vec<Expression> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let read = parse_statement(&format!("x = load Q[{text}]")).unwrap();
    let Statement::Load(load) = &*read else {
        unreachable!()
    };
    load.index.to_vec()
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

/// The loops around the value `name` in `body`, and the statements it may read: those of its scope and of each scope around it.
fn scope(body: &Body, name: Name) -> (Vec<Arc<Axis>>, Vec<Arc<Statement>>) {
    let stmts = body.stmts();
    // A sum stands beside the outermost loop that folds it.
    let here = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Loop(l) => l.body.escaping_states().contains(&name),
        _ => stmt.defines().contains(&name),
    };
    if stmts.iter().any(here) {
        return (Vec::new(), stmts.to_vec());
    }
    let within = stmts.iter().find_map(|stmt| match &**stmt {
        Statement::Loop(l) if l.body.defined().contains(&name) => Some((stmt, l)),
        _ => None,
    });
    let (at, l) = within.unwrap_or_else(|| panic!("no value {name}"));
    let (mut axes, inner) = scope(&l.body, name);
    axes.insert(0, l.axis.clone());
    let around = stmts.iter().filter(|stmt| !Arc::ptr_eq(stmt, at));
    (axes, around.cloned().chain(inner).collect())
}

/// Coordinates, each at a number.
type Point = HashMap<Name, i64>;

/// The kernel that stores the value `name`, which reads `held`, at `index`.
fn stored_at(held: &[Arc<Statement>], name: Name, index: &str) -> Body {
    // What else the statements store is no part of the value.
    let held = Body::new(held.to_vec()).map_stmts(&mut |stmt| match &**stmt {
        Statement::Write(_) => None,
        _ => Some(stmt.clone()),
    });
    let cone = held.backward_cone(&[name]);
    let mut stmts: Vec<Arc<Statement>> = cone.0.iter().map(|here| here.stmt().clone()).collect();
    let store = parse_body(&format!("_out[{index}] = {name}")).unwrap();
    stmts.extend(store.stmts().iter().cloned());
    Body::new(stmts)
}

/// What tells a value: its key, and what it is in runs over every cell that each answer a test one way, each buffer under its
/// own name.
fn told(kernel: &Body) -> Result<String, String> {
    let none = Default::default();
    let of = |cells| Kernel::of(kernel, &none, 1_000_000, cells);
    let found = fingerprint::fingerprint_of(of(Cells::Free), &by_name).and_then(|key| {
        let every = fingerprint::at_row(of(Cells::Every), &by_name, 0, &[])?;
        Ok(format!("{} {}", key.text(), every.text()))
    });
    found.map_err(|why| why.to_string())
}

/// The key of the value `name` of `body` over all the loops around it, with any buffer in the place of another.
fn whole(body: &Body, name: Name) -> Result<String, String> {
    let (axes, held) = scope(body, name);
    let index: Vec<String> = axes.iter().map(|axis| axis.name.to_string()).collect();
    let mut kernel = stored_at(&held, name, &index.join(", "));
    for axis in axes.iter().rev() {
        let around = parse_body(&format!(
            "for {} in 0..{}:\n  x = 0.0",
            axis.name, axis.extent.expression
        ))
        .unwrap();
        let around = Statement::rebuild_bodies(&around.stmts()[0], vec![kernel]);
        kernel = Body::new(vec![around]);
    }
    let key = fingerprint::key(&kernel, 1_000_000);
    key.map(|key| key.text()).map_err(|why| why.to_string())
}

/// Every value that the value `name` of `body` takes: where the loops around it are, and what tells it.
fn taken(body: &Body, name: Name) -> Result<Vec<(Point, String)>, String> {
    let (axes, held) = scope(body, name);
    let mut points = vec![Point::new()];
    for axis in axes {
        let (name, trips) = (axis.name, axis.extent.as_static().unwrap());
        let of = |point: Point| {
            (0..trips).map(move |trip| {
                let mut point = point.clone();
                point.insert(name, trip);
                point
            })
        };
        points = points.into_iter().flat_map(of).collect();
    }
    let told = points.into_iter().map(|point| {
        let numbers = point.iter();
        let numbers = numbers.map(|(name, at)| (*name, Expression::int(*at)));
        let kernel = stored_at(&held, name, "0").substitute(&numbers.collect());
        Ok((point, told(&kernel)?))
    });
    told.collect()
}

/// Whether the keys say of `body` what `verdict` says. Values that are calls of one subroutine are one value wherever they
/// pass the same for each of its parameters. Of two values that are not, neither takes only values that the other takes.
fn checked(body: &Body, verdict: &Verdict) -> Result<(), String> {
    if verdict.others {
        // A buffer goes with another in the whole of a value alone.
        let keys = verdict.values.iter().map(|(name, _)| whole(body, *name));
        let keys: Vec<String> = keys.collect::<Result<_, _>>()?;
        let one = keys.iter().all(|key| *key == keys[0]);
        let said = if one {
            "they are one value"
        } else {
            "they are two values"
        };
        return (one == verdict.same).then_some(()).ok_or(said.into());
    }
    let mut all = Vec::new();
    for (name, passed) in &verdict.values {
        all.push((*name, passed, taken(body, *name)?));
    }
    if !verdict.same {
        for (one, _, held) in &all {
            for (other, _, others) in all.iter().filter(|(other, ..)| other != one) {
                if (held.iter()).all(|(_, told)| others.iter().any(|(_, other)| other == told)) {
                    return Err(format!("each value of {one} is one of {other}"));
                }
            }
        }
        return Ok(());
    }
    let mut seen: HashMap<Vec<i64>, (Name, &String)> = HashMap::new();
    let mut shared = false;
    for (name, passed, held) in &all {
        for (point, told) in held {
            let numbers = point.iter();
            let numbers = numbers.map(|(name, at)| (*name, Expression::int(*at)));
            let numbers = numbers.collect();
            let at = |e: &Expression| {
                let at = e.substitute(&numbers).simplify(&SimplifyCtx::empty());
                at.unwrap().eval(&HashMap::new()).unwrap().as_int().unwrap()
            };
            let at: Vec<i64> = passed.iter().map(at).collect();
            let (first, value) = *seen.entry(at.clone()).or_insert((*name, told));
            shared |= first != *name;
            if value != told {
                return Err(format!(
                    "{first} and {name} are two values where they pass {at:?}"
                ));
            }
        }
    }
    match shared {
        true => Ok(()),
        false => Err("no two of them pass the same".into()),
    }
}

/// Every case holds: a verdict with no mark is what the keys say, and one marked `xfail` is not.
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
