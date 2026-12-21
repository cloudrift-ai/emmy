//! A prototype of the rule's grouping read off one value numbering of the whole body, beside the one
//! [`super::repeated`] takes, for comparison. Values of one number are one computation, each at the place its
//! parameters say; values of one number with every buffer a caller passes unnamed are one computation over other
//! buffers. Which groups are repeated work is the rule's own ([`Reads`]), with no loop
//! asked whether it repeats a value: a group is kept where its values go into more computations than one, or two of
//! them into one.

use std::collections::{HashMap, HashSet};

use super::in_place::InPlace;
use super::repeated::{Readers, Reads, candidates};
use crate::Name;
use crate::body::Body;
use crate::numbering::{Chains, Key, Number, spelled_key, value_numbers};

/// The values of `body` that are repeated work, each group the values that are one subroutine, by the place of their
/// first value. `body` is the one body the rule reads, and `states` its recurrences ([`InPlace`]).
pub(super) fn by_number(body: &Body, states: &InPlace) -> Vec<Vec<Name>> {
    grouped(body, states, false)
}

/// [`by_number`], and where `loops`, a value a loop repeats repeated work as the rule says ([`Reads::of`]).
fn grouped(body: &Body, states: &InPlace, loops: bool) -> Vec<Vec<Name>> {
    let values = candidates(body);
    let names: Vec<Name> = values.iter().map(|(name, _)| *name).collect();
    let mut groups = buckets(body, &names, &spelled_key);
    let passed = |buffer: &Name| match states.is_state(*buffer) {
        true => Key::Str(*buffer),
        false => Key::None,
    };
    let shapes = buckets(body, &names, &passed);
    let shape: HashMap<Name, usize> = (shapes.iter().enumerate())
        .flat_map(|(at, held)| held.iter().map(move |name| (*name, at)))
        .collect();
    let mut first: HashMap<usize, usize> = HashMap::new();
    let shape_of: Vec<usize> = (groups.iter().enumerate())
        .map(|(at, group)| *first.entry(shape[&group[0]]).or_insert(at))
        .collect();
    let mut reads = Reads::of(&Readers::of(body), values, &groups, &shape_of);
    if !loops {
        reads.of.values_mut().for_each(|read| read.repeated = false);
    }
    reads.name(&groups);
    groups.retain(|group| reads.named.contains(&group[0]));
    groups
}

/// `names` by their numbers in `body`, each buffer spelled by `buffer`: the groups in the order of their first values,
/// each name once.
fn buckets(body: &Body, names: &[Name], buffer: &dyn Fn(&Name) -> Key) -> Vec<Vec<Name>> {
    let numbering = value_numbers(body, buffer, Chains::Flat);
    let mut at: HashMap<Number, usize> = HashMap::new();
    let (mut out, mut seen): (Vec<Vec<Name>>, HashSet<Name>) = (Vec::new(), HashSet::new());
    for name in names.iter().filter(|name| seen.insert(**name)) {
        // A value the numbering holds no number for is one of its own.
        let place = match numbering.values.get(name) {
            Some((number, _)) => *at.entry(number.clone()).or_insert(out.len()),
            None => out.len(),
        };
        if place == out.len() {
            out.push(Vec::new());
        }
        out[place].push(*name);
    }
    out
}

#[cfg(test)]
pub(super) mod compare {
    //! The comparison of [`super::by_number`] with the rule's own grouping: where `SUBROUTINE_TABLE_LOG` names a file,
    //! each body the rule reads appends one line of JSON to it, the body and the groups each gives.

    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::time::{Duration, Instant};

    use super::{Body, InPlace, Name, buckets, by_number, candidates, grouped, spelled_key};
    use crate::text::body_text;

    fn quoted(text: &str) -> String {
        let mut out = String::from("\"");
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn listed(groups: &[Vec<Name>]) -> String {
        let group = |group: &Vec<Name>| {
            let names: Vec<String> = group.iter().map(|name| quoted(&name.to_string())).collect();
            format!("[{}]", names.join(","))
        };
        format!(
            "[{}]",
            groups.iter().map(group).collect::<Vec<_>>().join(",")
        )
    }

    /// Appends `body`, the groups `heads` gave it in `took`, and the groups the table gives, with and without the
    /// rule's loop check, to the log.
    pub(in crate::normalize) fn compared(
        body: &Body,
        states: &InPlace,
        heads: &[Vec<Name>],
        took: Duration,
    ) {
        let Some(path) = std::env::var_os("SUBROUTINE_TABLE_LOG") else {
            return;
        };
        let started = Instant::now();
        let table = by_number(body, states);
        let table_took = started.elapsed();
        let with_loops = grouped(body, states, true);
        let names: Vec<Name> = candidates(body).into_iter().map(|(name, _)| name).collect();
        let numbered = buckets(body, &names, &spelled_key);
        let thread = std::thread::current();
        let line = format!(
            "{{\"test\":{},\"body\":{},\"heads\":{},\"table\":{},\"table_loops\":{},\"buckets\":{},\"heads_us\":{},\"table_us\":{}}}\n",
            quoted(thread.name().unwrap_or("")),
            quoted(&body_text(body).unwrap_or_default()),
            listed(heads),
            listed(&table),
            listed(&with_loops),
            listed(&numbered),
            took.as_micros(),
            table_took.as_micros(),
        );
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap();
        file.write_all(line.as_bytes()).unwrap();
    }

    /// Normalizes every section of every case file under `tests/compiler/forms/cases/`, each read as one body, in a
    /// thread named after its case, so the log says which case each body is of. A section that does not normalize is
    /// skipped.
    #[test]
    #[ignore = "a harness: run with SUBROUTINE_TABLE_LOG set"]
    fn the_forms_cases_are_logged() {
        let cases = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/compiler/forms/cases"
        );
        let mut paths: Vec<_> = std::fs::read_dir(cases)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        for path in paths {
            let text = std::fs::read_to_string(&path).unwrap();
            let case = path.file_stem().unwrap().to_string_lossy().into_owned();
            let mut sections: Vec<(String, String)> = Vec::new();
            for line in text.lines() {
                let header = ["# body", "# kernels", "# form"]
                    .iter()
                    .any(|mark| line.starts_with(mark));
                match (header, sections.last_mut()) {
                    (true, _) => sections.push((line[2..].to_string(), String::new())),
                    (false, Some((_, held))) => writeln!(held, "{line}").unwrap(),
                    (false, None) => {}
                }
            }
            for (at, (header, given)) in sections.into_iter().enumerate() {
                let name = format!("forms::{case}::{at}::{header}");
                std::thread::Builder::new()
                    .name(name)
                    .spawn(move || {
                        crate::memo::clear_all();
                        let Ok(body) = crate::text::parse_body(&given) else {
                            return;
                        };
                        let _ = crate::normalize::normalize_body(&body);
                    })
                    .unwrap()
                    .join()
                    .ok();
            }
        }
    }
}
