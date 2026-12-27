//! Answer whether two different trips of a nest pass the same arguments, by parts, for `repeats.py`: with the theorems
//! of `proofs/NormalForm/OneToOne.lean` and no decision procedure. `T` marks where each is used.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

use super::{Reader, Term, Test, gcd};

/// What is tried beside the steps, each off unless `by_parts` is told so.
#[derive(Clone, Copy)]
struct Way {
    /// The most numbers of one coordinate, the most trips of a box and the most steps of a search that are listed.
    listed: i128,
    /// List a range whose size is a name as well: what repeats in the part listed repeats at a size that reaches it.
    named: bool,
    /// Where a range follows another coordinate, ask a box inside the trips too, the coordinates that others follow at
    /// their last number (T `work_inside`: what repeats there repeats on the trips).
    within: bool,
    /// Take a coordinate that one argument settles as the same at both trips in every other argument. This is NOT one of
    /// the theorems: two trips that pass the same arguments agree on it, so what reads it alone only adds a number.
    held: bool,
}

/// The most values of the parameters that are answered one by one.
const VALUES: i128 = 1 << 16;
/// The range the normalizer gives a coordinate whose size is a name.
const STAND_IN: i128 = 1 << 30;

#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|byte| self.write_u64((*byte).into()));
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write_i128(&mut self, n: i128) {
        self.write_u64(n as u64);
    }
}

type Seen = HashSet<Vec<i128>, BuildHasherDefault<Mix>>;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Said {
    No,
    Repeats,
    Left,
}

/// What is said of one group, by which step and which fact, and the group.
#[derive(Clone, Debug)]
struct Part {
    said: Said,
    step: u8,
    by: &'static str,
    coordinates: Vec<usize>,
    shape: &'static str,
}

/// A name's numbers `low..=high`; whether a size that is a name ends them; the bound that reads other names.
#[derive(Clone, Debug)]
struct Numbers {
    low: i128,
    high: i128,
    named: bool,
    ranged: bool,
    bound: Option<Term>,
}

/// A sum: a number, and parts that are no sums themselves, each with its multiple.
struct Sum {
    number: i128,
    parts: Vec<(Term, i128)>,
}

fn reads(term: &Term) -> Vec<usize> {
    let mut read = Vec::new();
    term.reads(&mut read);
    read.sort_unstable();
    read.dedup();
    read
}

fn sum(term: &Term) -> Sum {
    fn add(term: &Term, by: i128, out: &mut Sum) {
        match term {
            Term::Number(n) => out.number += by * n,
            Term::Add(a, b, times) => {
                add(a, by, out);
                add(b, by * times, out);
            }
            Term::Times(n, a) => add(a, by * n, out),
            _ => match out.parts.iter_mut().find(|(held, _)| held == term) {
                Some((_, held)) => *held += by,
                None => out.parts.push((term.clone(), by)),
            },
        }
    }
    let mut out = Sum { number: 0, parts: Vec::new() };
    add(term, 1, &mut out);
    out.parts.retain(|(_, by)| *by != 0);
    out
}

/// `sum` as a term again.
fn term(sum: Sum) -> Term {
    let parts = sum.parts.into_iter().map(|(part, by)| if by == 1 { part } else { Term::Times(by, Box::new(part)) });
    let all = parts.reduce(|a, b| Term::Add(Box::new(a), Box::new(b), 1));
    all.unwrap_or(Term::Number(sum.number))
}

/// `held` with a number for every name `at` knows.
fn fixed(held: &Term, at: &dyn Fn(usize) -> Option<i128>) -> Term {
    let sub = |a: &Term| Box::new(fixed(a, at));
    let out = match held {
        Term::Number(_) => held.clone(),
        Term::Read(name) => at(*name).map_or_else(|| held.clone(), Term::Number),
        Term::Add(a, b, by) => Term::Add(sub(a), sub(b), *by),
        Term::Times(n, a) => Term::Times(*n, sub(a)),
        Term::Quotient(a, n) => Term::Quotient(sub(a), *n),
        Term::Remainder(a, n) => Term::Remainder(sub(a), *n),
        Term::Least(a, b, least) => Term::Least(sub(a), sub(b), *least),
        Term::Choice(t, a, b) => Term::Choice(Box::new(fixed_test(t, at)), sub(a), sub(b)),
    };
    match reads(&out).is_empty() {
        true => Term::Number(out.at(&[])),
        false => out,
    }
}

fn fixed_test(held: &Test, at: &dyn Fn(usize) -> Option<i128>) -> Test {
    let sub = |a: &Test| Box::new(fixed_test(a, at));
    match held {
        Test::Holds(_) => held.clone(),
        Test::Compared(op, a, b, several) => Test::Compared(*op, fixed(a, at), fixed(b, at), *several),
        Test::Both(a, b) => Test::Both(sub(a), sub(b)),
        Test::Either(a, b) => Test::Either(sub(a), sub(b)),
        Test::Choice(t, a, b) => Test::Choice(sub(t), sub(a), sub(b)),
    }
}

/// `term` as the digit `x / scale % size` of a coordinate, `size` nought where nothing is taken off above it.
fn digit(term: &Term) -> Option<(i128, i128)> {
    let of = |inner: &Term| {
        let held = sum(inner);
        match &held.parts[..] {
            [(Term::Read(_), 1)] if held.number == 0 => Some((1, 0)),
            [(part, 1)] if held.number == 0 => digit(part),
            _ => None,
        }
    };
    match term {
        Term::Quotient(a, by) => match of(a)? {
            (scale, 0) => Some((scale * by, 0)),
            (scale, size) if size % by == 0 => Some((scale * by, size / by)),
            _ => None,
        },
        Term::Remainder(a, by) => match of(a)? {
            (scale, size) if size % by == 0 => Some((scale, *by)),
            (scale, size) if by % size == 0 => Some((scale, size)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether digits from `scale` up are all there: up to one with nothing taken off, or past the range.
fn chain(digits: &[(i128, i128)], scale: i128, held: &Numbers) -> bool {
    (held.low >= 0 && held.high < scale)
        || digits.iter().any(|(at, size)| *at == scale && (*size == 0 || (*size > 1 && chain(digits, scale * size, held))))
}

/// The multiples of `coordinates` in each argument, where every argument is a sum of them.
fn weights(coordinates: &[usize], arguments: &[&Sum]) -> Option<Vec<Vec<i128>>> {
    let row = |held: &&Sum| {
        let mut row = vec![0; coordinates.len()];
        for (part, by) in &held.parts {
            let Term::Read(name) = part else { return None };
            row[coordinates.iter().position(|held| held == name)?] = *by;
        }
        Some(row)
    };
    let mut rows: Vec<Vec<i128>> = arguments.iter().map(row).collect::<Option<_>>()?;
    rows.sort();
    rows.dedup();
    Some(rows)
}

fn independent(rows: &[Vec<i128>], columns: usize) -> bool {
    let mut rows = rows.to_vec();
    let mut rank = 0;
    for column in 0..columns {
        let Some(at) = (rank..rows.len()).find(|at| rows[*at][column] != 0) else { return false };
        rows.swap(rank, at);
        let head = rows[rank].clone();
        for row in &mut rows[rank + 1..] {
            let by = row[column];
            row.iter_mut().zip(&head).for_each(|(held, top)| *held = *held * head[column] - top * by);
            let all = row.iter().fold(0, |all, held| gcd(all, *held)).abs();
            row.iter_mut().for_each(|held| *held /= all.max(1));
        }
        rank += 1;
    }
    true
}

/// Whether one argument is a flat index over the box, its coordinates in some order.
fn flat(row: &[i128], lengths: &[i128]) -> bool {
    let mut held: Vec<(i128, i128)> = row.iter().copied().zip(lengths.iter().copied()).collect();
    held.sort();
    let mut next = 1;
    held.iter().all(|(by, length)| {
        let fits = *by == next;
        next *= length;
        fits
    })
}

/// A step that is not nought, shorter than `lengths`, that changes no row. `None` where the search is too long.
fn step(rows: &[Vec<i128>], lengths: &[i128], listed: i128) -> Option<bool> {
    fn search(rows: &[Vec<i128>], lengths: &[i128], order: &[usize], sums: &[i128], moved: bool, left: &mut i128) -> Option<bool> {
        *left -= 1;
        if *left < 0 {
            return None;
        }
        let Some((at, rest)) = order.split_first() else { return Some(moved) };
        let most = lengths[*at] - 1;
        // The first that moves goes up: a step and its opposite are one.
        let (mut low, mut high) = (if moved { -most } else { 0 }, most);
        for (row, held) in rows.iter().zip(sums) {
            let reach: i128 = rest.iter().map(|at| row[*at].abs() * (lengths[*at] - 1)).sum();
            match row[*at] {
                0 if held.abs() > reach => return Some(false),
                0 => {}
                by => {
                    // `-reach <= held + by * d <= reach`.
                    let (one, other) = ((-reach - held) * by.signum(), (reach - held) * by.signum());
                    let (from, to) = (one.min(other), one.max(other));
                    low = low.max(-(-from).div_euclid(by.abs()));
                    high = high.min(to.div_euclid(by.abs()));
                }
            }
        }
        for d in low..=high {
            let sums: Vec<i128> = rows.iter().zip(sums).map(|(row, held)| held + row[*at] * d).collect();
            if search(rows, lengths, rest, &sums, moved || d != 0, left)? {
                return Some(true);
            }
        }
        Some(false)
    }
    let mut order: Vec<usize> = (0..lengths.len()).collect();
    order.sort_by_key(|at| -rows.iter().map(|row| row[*at].abs()).max().unwrap_or(0));
    search(rows, lengths, &order, &vec![0; rows.len()], false, &mut listed.clone())
}

/// Every trip of `spans`, until `see` says stop. Whether it did.
fn trips(spans: &[(usize, i128, i128)], x: &mut [i128], see: &mut dyn FnMut(&[i128]) -> bool) -> bool {
    if spans.iter().any(|(_, low, high)| low > high) {
        return false;
    }
    spans.iter().for_each(|(name, low, _)| x[*name] = *low);
    loop {
        if see(x) {
            return true;
        }
        let next = spans.iter().any(|(name, low, high)| {
            x[*name] += 1;
            let over = x[*name] > *high;
            if over {
                x[*name] = *low;
            }
            !over
        });
        if !next {
            return false;
        }
    }
}

/// The box of `coordinates` by its values: two trips with the same arguments, or none, or too many to list.
fn listed(coordinates: &[usize], numbers: &[Numbers], arguments: &[&Term], most: i128) -> Said {
    let mut kept: Vec<&Term> = Vec::new();
    arguments.iter().for_each(|held| if !kept.contains(held) { kept.push(held) });
    let whole = |name: &usize| numbers[*name].high - numbers[*name].low + 1;
    let mut side = 4;
    let mut x = vec![0; numbers.len()];
    loop {
        // T `work_inside`: two trips of a part of the box are two trips of the box.
        let spans: Vec<(usize, i128, i128)> = (coordinates.iter())
            .map(|name| (*name, numbers[*name].low, numbers[*name].low + whole(name).min(side) - 1))
            .collect();
        let points = spans.iter().try_fold(1i128, |all, (_, low, high)| all.checked_mul(high - low + 1));
        if points.is_none_or(|points| points > most) {
            return Said::Left;
        }
        // T `coordinate_by_values` for one coordinate, `work_by_count` for several.
        let mut seen = Seen::default();
        if trips(&spans, &mut x, &mut |x| !seen.insert(kept.iter().map(|held| held.at(x)).collect())) {
            return Said::Repeats;
        }
        if coordinates.iter().all(|name| whole(name) <= side) {
            return Said::No;
        }
        side *= 4;
    }
}

/// What the arguments of a group that are no sums are like.
fn shape(arguments: &[&Sum], numbers: &[Numbers]) -> &'static str {
    let mut most = 0;
    for held in arguments {
        for (part, _) in &held.parts {
            let several = reads(part).len() > 1;
            most = most.max(match part {
                Term::Read(_) => 0,
                Term::Quotient(a, by) | Term::Remainder(a, by) if several => {
                    let inner = sum(a);
                    let (mut low, mut high) = (inner.number, inner.number);
                    let mut plain = true;
                    for (held, times) in inner.parts.iter().filter(|(_, times)| times % by != 0) {
                        let Term::Read(name) = held else {
                            plain = false;
                            break;
                        };
                        let (one, other) = (times * numbers[*name].low, times * numbers[*name].high);
                        low += one.min(other);
                        high += one.max(other);
                    }
                    if plain && low >= 0 && high < *by { 3 } else { 4 }
                }
                _ if several => 5,
                Term::Least(..) | Term::Choice(..) => 2,
                _ => 1,
            });
        }
    }
    [
        "sums",
        "a sum of parts of one coordinate each, with a quotient or a remainder",
        "a sum of parts of one coordinate each, with a choice",
        "digits written back that fit",
        "a quotient or a remainder of a sum that does not fit",
        "a choice that reads several coordinates",
    ][most]
}

/// Steps 1 to 5 on a box, where no argument reads any other name than these `coordinates` but as a number added.
fn on_box(coordinates: &[usize], numbers: &[Numbers], arguments: &[Term], way: Way) -> Vec<Part> {
    if coordinates.iter().any(|name| numbers[*name].low > numbers[*name].high) {
        // T `work_no_trip`.
        return vec![Part { said: Said::No, step: 2, by: "no trip", coordinates: Vec::new(), shape: "" }];
    }
    // A coordinate of one number is that number.
    let one = |name: usize| {
        let held = &numbers[name];
        (coordinates.contains(&name) && held.low == held.high).then_some(held.low)
    };
    let alone = coordinates.iter().any(|name| one(*name).is_some());
    let mut sums: Vec<Sum> = Vec::new();
    for held in arguments {
        let mut held = if alone { sum(&fixed(held, &one)) } else { sum(held) };
        // A part that reads no coordinate is one number at both trips.
        held.parts.retain(|(part, _)| reads(part).iter().any(|name| coordinates.contains(name)));
        held.number = 0;
        if !held.parts.is_empty() && !sums.iter().any(|other| other.parts == held.parts) {
            sums.push(held);
        }
    }
    let mut settled: Vec<usize> = Vec::new();
    while way.held {
        let alone = |held: &Sum| match &held.parts[..] {
            [(Term::Read(name), _)] => Some((*name, (1, 0))),
            [(part, _)] => digit(part).map(|digit| (reads(part)[0], digit)),
            _ => None,
        };
        let of = |name: usize| -> Vec<(i128, i128)> {
            sums.iter().filter_map(alone).filter(|held| held.0 == name).map(|held| held.1).collect()
        };
        let next = coordinates.iter().find(|name| !settled.contains(name) && chain(&of(**name), 1, &numbers[**name]) && !of(**name).is_empty());
        let Some(name) = next.copied() else { break };
        settled.push(name);
        for held in &mut sums {
            if held.parts.iter().any(|(part, _)| reads(part) != [name]) {
                held.parts.retain(|(part, _)| reads(part) != [name]);
            }
        }
    }
    let read: Vec<Vec<usize>> = (sums.iter())
        .map(|held| {
            let mut all: Vec<usize> = held.parts.iter().flat_map(|(part, _)| reads(part)).collect();
            all.sort_unstable();
            all.dedup();
            all
        })
        .collect();
    let moving = coordinates.iter().copied().filter(|name| one(*name).is_none());
    // T `work_free_coordinate`.
    if let Some(free) = moving.clone().find(|name| !read.iter().any(|read| read.contains(name))) {
        return vec![Part { said: Said::Repeats, step: 2, by: "no argument reads it", coordinates: vec![free], shape: "" }];
    }
    // T `work_by_groups`.
    let mut groups: Vec<Vec<usize>> = moving.map(|name| vec![name]).collect();
    for read in &read {
        let (into, apart): (Vec<_>, Vec<_>) = groups.into_iter().partition(|held| held.iter().any(|name| read.contains(name)));
        groups = apart;
        groups.push(into.into_iter().flatten().collect());
    }
    let mut out = Vec::new();
    let mut later = Vec::new();
    for group in groups {
        let own: Vec<&Sum> = (sums.iter().zip(&read)).filter(|(_, read)| read.iter().any(|name| group.contains(name))).map(|(held, _)| held).collect();
        let mut say = |said, step, by, shape| out.push(Part { said, step, by, coordinates: group.clone(), shape });
        if let [name] = group[..] {
            // T `coordinate_line`.
            if own.iter().any(|held| matches!(held.parts[..], [(Term::Read(_), _)])) {
                say(Said::No, 3, "a line of it", "");
                continue;
            }
            let digits: Vec<(i128, i128)> = (own.iter())
                .filter_map(|held| match &held.parts[..] {
                    [(part, _)] => digit(part),
                    _ => None,
                })
                .collect();
            // T `coordinate_quotient`, `coordinate_digits`.
            if chain(&digits, 1, &numbers[name]) {
                say(Said::No, 3, "its digits", "");
                continue;
            }
            later.push((group, own, None));
            continue;
        }
        let lengths: Vec<i128> = group.iter().map(|name| numbers[*name].high - numbers[*name].low + 1).collect();
        // T `work_flat_index`, whatever the other arguments are.
        let single = |held: &&Sum| weights(&group, &[held]).is_some_and(|rows| flat(&rows[0], &lengths));
        let rows = weights(&group, &own);
        let step_of = if rows.is_some() { 4 } else { 5 };
        if own.iter().any(single) {
            say(Said::No, step_of, "a flat index", if rows.is_some() { "sums" } else { shape(&own, numbers) });
            continue;
        }
        if let Some(rows) = &rows {
            // T `work_independent`.
            if independent(rows, group.len()) {
                say(Said::No, 4, "independent columns", "sums");
                continue;
            }
            // T `work_two_weights`.
            if let ([row], 2) = (&rows[..], group.len()) {
                let all = gcd(row[0].abs(), row[1].abs());
                let fits = row[1].abs() / all < lengths[0] && row[0].abs() / all < lengths[1];
                say(if fits { Said::Repeats } else { Said::No }, 4, "two weights", "sums");
                continue;
            }
        }
        later.push((group, own, rows.map(|rows| (rows, lengths))));
    }
    if out.iter().any(|part| part.said == Said::Repeats) {
        return out;
    }
    for (group, own, rows) in later {
        let several = group.len() > 1;
        let shape = if several { shape(&own, numbers) } else { "one coordinate" };
        let mut say = |said, step, by| out.push(Part { said, step, by, coordinates: group.clone(), shape });
        if let Some((rows, lengths)) = &rows {
            // T `work_of_sums`.
            if let Some(found) = step(rows, lengths, way.listed) {
                say(if found { Said::Repeats } else { Said::No }, 4, "a small step searched");
                if found {
                    return out;
                }
                continue;
            }
        }
        if !way.named && group.iter().any(|name| numbers[*name].named) {
            say(Said::Left, if several { 5 } else { 3 }, "a named size");
            continue;
        }
        let terms: Vec<Term> = (own.iter()).map(|held| term(Sum { number: 0, parts: held.parts.clone() })).collect();
        let said = listed(&group, numbers, &terms.iter().collect::<Vec<_>>(), way.listed);
        let by = match (said, several) {
            (Said::Left, true) => "a box too large to list",
            (Said::Left, false) => "a range too long to list",
            (_, true) => "its box listed",
            (_, false) => "its values listed",
        };
        say(said, if several && rows.is_some() { 4 } else if several { 5 } else { 3 }, by);
        if said == Said::Repeats {
            return out;
        }
    }
    out
}

struct Asked {
    names: Vec<String>,
    coordinates: Vec<usize>,
    numbers: Vec<Numbers>,
    arguments: Vec<Term>,
}

fn read(text: &str) -> Option<Asked> {
    let lines: Vec<Vec<&str>> = text.lines().map(|line| line.splitn(5, ' ').collect()).collect();
    let named: Vec<&Vec<&str>> = lines.iter().filter(|line| line[0] != "a").collect();
    let at: HashMap<&str, usize> = named.iter().enumerate().map(|(at, line)| (line[1], at)).collect();
    let term = |words: &str| {
        let mut reader = Reader { words: words.split_whitespace(), names: &at };
        reader.term().filter(|_| reader.words.next().is_none())
    };
    let mut numbers: Vec<Numbers> = Vec::new();
    for line in &named {
        let ranged = line[2] != "-";
        let bound = if line[4] == "-" { None } else { Some(term(line[4])?) };
        let (low, high) = if ranged { (line[2].parse().ok()?, line[3].parse().ok()?) } else { (0, 0) };
        numbers.push(Numbers { low, high, named: high >= STAND_IN - 1, ranged, bound });
    }
    for name in 0..numbers.len() {
        let Some(bound) = numbers[name].bound.clone() else { continue };
        if let Term::Number(n) = bound {
            numbers[name].high = numbers[name].high.min(n - 1);
            numbers[name].bound = None;
            // As large as what stands in for a size, and a number still.
            numbers[name].named = false;
        } else if reads(&bound).iter().any(|name| !numbers[*name].ranged) {
            numbers[name].named = true;
            // A size alone ends no range that stands in for it.
            if reads(&bound).iter().all(|name| !numbers[*name].ranged) {
                numbers[name].bound = None;
            }
        }
    }
    let arguments = lines.iter().filter(|line| line[0] == "a");
    let arguments = arguments.map(|line| term(&line[1..].join(" "))).collect::<Option<_>>()?;
    Some(Asked {
        names: named.iter().map(|line| line[1].to_string()).collect(),
        coordinates: (0..named.len()).filter(|at| named[*at][0] == "c").collect(),
        numbers,
        arguments,
    })
}

/// The names other than coordinates that more than a number added is made with, and those their bounds read.
fn inside(asked: &Asked) -> Vec<usize> {
    let other = |name: &usize| !asked.coordinates.contains(name);
    let mut out: Vec<usize> = Vec::new();
    for held in &asked.arguments {
        for (part, _) in sum(held).parts {
            let read = reads(&part);
            if !read.iter().all(other) {
                out.extend(read.iter().filter(|name| other(name)));
            }
        }
    }
    let bounds = asked.coordinates.iter().filter_map(|name| asked.numbers[*name].bound.as_ref());
    out.extend(bounds.flat_map(reads).filter(other));
    out.sort_unstable();
    out.dedup();
    let mut at = 0;
    while at < out.len() {
        let more = asked.numbers[out[at]].bound.as_ref().map(reads).unwrap_or_default();
        out.extend(more.iter().filter(|name| other(name) && !out.contains(name)).copied().collect::<Vec<_>>());
        at += 1;
    }
    out
}

struct Answer {
    parts: Vec<Part>,
    /// The values of the parameters answered one by one, nought where none was needed.
    values: i128,
    follows: bool,
    left: &'static str,
}

fn said(parts: &[Part]) -> Said {
    match () {
        () if parts.iter().any(|part| part.said == Said::Repeats) => Said::Repeats,
        () if parts.iter().any(|part| part.said == Said::Left) => Said::Left,
        () => Said::No,
    }
}

/// Steps 1 to 5 on a box inside the trips: the parameters that matter and the coordinates others follow each at the last
/// number its own bound allows. Nothing where one of them reads a size that is a name.
fn inner(asked: &Asked, inside: &[usize], way: Way) -> Vec<Part> {
    let followed = asked.coordinates.iter().filter_map(|name| asked.numbers[*name].bound.as_ref()).flat_map(reads);
    let mut held: Vec<usize> = inside.iter().copied().chain(followed).collect();
    held.sort_unstable();
    held.dedup();
    let mut numbers = asked.numbers.clone();
    let mut at: HashMap<usize, i128> = HashMap::new();
    let end = |numbers: &Numbers, at: &HashMap<usize, i128>| match &numbers.bound {
        None => Some(numbers.high),
        Some(bound) => match fixed(bound, &|name| at.get(&name).copied()) {
            Term::Number(n) => Some(numbers.high.min(n - 1)),
            _ => None,
        },
    };
    while at.len() < held.len() {
        let next = held.iter().find_map(|name| {
            let free = !at.contains_key(name) && numbers[*name].ranged && !numbers[*name].named;
            free.then(|| end(&numbers[*name], &at).filter(|last| *last >= numbers[*name].low)).flatten().map(|last| (*name, last))
        });
        let Some((name, last)) = next else { return Vec::new() };
        at.insert(name, last);
    }
    let left: Vec<usize> = asked.coordinates.iter().copied().filter(|name| !at.contains_key(name)).collect();
    for name in &left {
        let Some(last) = end(&numbers[*name], &at) else { return Vec::new() };
        numbers[*name].high = last;
    }
    let arguments: Vec<Term> = asked.arguments.iter().map(|held| fixed(held, &|name| at.get(&name).copied())).collect();
    on_box(&left, &numbers, &arguments, way)
}

fn answer(asked: &Asked, way: Way) -> Answer {
    let coordinates = &asked.coordinates;
    // Step 7: whether a range follows another coordinate.
    let follows = coordinates.iter().any(|name| {
        let bound = asked.numbers[*name].bound.as_ref();
        bound.is_some_and(|bound| reads(bound).iter().any(|name| coordinates.contains(name)))
    });
    let inside = inside(asked);
    let done = |parts: Vec<Part>, values: i128, left: &'static str| Answer { parts, values, follows, left };
    // On the box around the trips (T `work_inside`): "no" there is an answer.
    let around = |parts: Vec<Part>, values: i128| {
        if follows && way.within && said(&parts) == Said::Repeats {
            let inner = inner(asked, &inside, way);
            if said(&inner) == Said::Repeats {
                return done(inner, values, "");
            }
        }
        let left = if follows && said(&parts) == Said::Repeats { "a range follows another coordinate" } else { "" };
        done(parts, values, left)
    };
    if inside.is_empty() {
        return around(on_box(coordinates, &asked.numbers, &asked.arguments, way), 0);
    }
    // Where parameters are read by bounds alone the box around every value of theirs may settle it at once.
    let bounds_alone = asked.arguments.iter().all(|held| {
        let parts = sum(held).parts;
        parts.iter().all(|(part, _)| {
            let read = reads(part);
            read.iter().all(|name| coordinates.contains(name)) || !read.iter().any(|name| coordinates.contains(name))
        })
    });
    if bounds_alone {
        let parts = on_box(coordinates, &asked.numbers, &asked.arguments, way);
        if said(&parts) == Said::No {
            return done(parts, 0, "");
        }
    }
    if inside.iter().any(|name| !asked.numbers[*name].ranged) {
        return done(Vec::new(), 0, "a parameter with no range is more than added");
    }
    if inside.iter().any(|name| asked.numbers[*name].named) {
        return done(Vec::new(), 0, "a parameter that is a named size is more than added");
    }
    // Step 6, one value after the other, the greatest first: a range that reads it is the longest there.
    let spans: Vec<(usize, i128, i128)> = (inside.iter())
        .map(|name| (*name, -asked.numbers[*name].high, -asked.numbers[*name].low))
        .collect();
    let all = spans.iter().try_fold(1i128, |all, (_, low, high)| all.checked_mul((high - low + 1).max(0)));
    if all.is_none_or(|all| all > VALUES) {
        return done(Vec::new(), 0, "too many values of the parameters");
    }
    let mut x = vec![0; asked.numbers.len()];
    let (mut kept, mut found, mut open): (Vec<Part>, Option<Vec<Part>>, Option<Vec<Part>>) = (Vec::new(), None, None);
    let mut values = 0;
    trips(&spans, &mut x, &mut |x| {
        let at = |name: usize| inside.contains(&name).then(|| -x[name]);
        let within = |name: &usize| {
            let bound = asked.numbers[*name].bound.as_ref().map(|bound| fixed(bound, &at));
            !matches!(bound, Some(Term::Number(n)) if -x[*name] >= n)
        };
        if !inside.iter().all(within) {
            return false;
        }
        values += 1;
        let mut numbers = asked.numbers.clone();
        for name in coordinates {
            if let Some(Term::Number(n)) = numbers[*name].bound.as_ref().map(|bound| fixed(bound, &at)) {
                numbers[*name].high = numbers[*name].high.min(n - 1);
            }
        }
        let arguments: Vec<Term> = asked.arguments.iter().map(|held| fixed(held, &at)).collect();
        let parts = on_box(coordinates, &numbers, &arguments, way);
        match said(&parts) {
            Said::Repeats => found = Some(parts),
            Said::Left => open = Some(parts),
            Said::No if parts.iter().map(|part| part.step).max() > kept.iter().map(|part| part.step).max() => kept = parts,
            Said::No => {}
        }
        found.is_some()
    });
    match (found, open) {
        (Some(parts), _) | (None, Some(parts)) => around(parts, values),
        _ => around(kept, values),
    }
}

/// The trips themselves by their values, each parameter that is more than added at every value, where they are few.
fn every(asked: &Asked, most: i128) -> Said {
    let inside = inside(asked);
    let all: Vec<usize> = inside.iter().chain(&asked.coordinates).copied().collect();
    if all.iter().any(|name| !asked.numbers[*name].ranged || asked.numbers[*name].named) {
        return Said::Left;
    }
    let spans: Vec<(usize, i128, i128)> = all.iter().map(|name| (*name, asked.numbers[*name].low, asked.numbers[*name].high)).collect();
    let points = spans.iter().try_fold(1i128, |all, (_, low, high)| all.checked_mul((high - low + 1).max(0)));
    if points.is_none_or(|points| points > most) {
        return Said::Left;
    }
    // The names that are only added are nought at both trips.
    let mut x = vec![0; asked.numbers.len()];
    let mut seen = Seen::default();
    let found = trips(&spans, &mut x, &mut |x| {
        let within = |name: &usize| asked.numbers[*name].bound.as_ref().is_none_or(|bound| x[*name] < bound.at(x));
        all.iter().all(within) && {
            let own = inside.iter().map(|name| x[*name]);
            !seen.insert(own.chain(asked.arguments.iter().map(|held| held.at(x))).collect())
        }
    });
    if found { Said::Repeats } else { Said::No }
}

/// `text` is a line for each coordinate (`c name low high bound`), for each other name (`p name low high bound`, `-`
/// where there is none) and for each argument (`a` and its prefix form). `out` takes a line `answer nanoseconds values
/// follows whole` and the reason it is left out, then a line for each group: `answer step by|shape|coordinates`. `ways`
/// adds 1 for [`Way::named`], 2 for [`Way::within`] and 4 for [`Way::held`]. `most` is the most trips `whole` tries.
///
/// # Safety
/// `text` ends in nought and `out` holds `room` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn by_parts(text: *const c_char, ways: u32, listed: i64, most: i64, out: *mut u8, room: usize) {
    let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap();
    let mut held = String::from("Left 0 0 false Left|not read\n");
    if let Some(asked) = read(text) {
        let way = Way { listed: listed.into(), named: ways & 1 != 0, within: ways & 2 != 0, held: ways & 4 != 0 };
        let start = Instant::now();
        let answer = answer(&asked, way);
        let took = start.elapsed().as_nanos();
        let all = if answer.left.is_empty() { said(&answer.parts) } else { Said::Left };
        let whole = every(&asked, most.into());
        held = format!("{all:?} {took} {} {} {whole:?}|{}\n", answer.values, answer.follows, answer.left);
        for part in &answer.parts {
            let names: Vec<&str> = part.coordinates.iter().map(|name| asked.names[*name].as_str()).collect();
            held += &format!("{:?} {} {}|{}|{}\n", part.said, part.step, part.by, part.shape, names.join(" "));
        }
    }
    let bytes = held.as_bytes();
    let n = bytes.len().min(room - 1);
    let out = unsafe { std::slice::from_raw_parts_mut(out, room) };
    out[..n].copy_from_slice(&bytes[..n]);
    out[n] = 0;
}
