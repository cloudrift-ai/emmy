//! A measuring aid, off unless `EMMY_SOLVER_DUMP` names a file: every table the solver is asked, with its answer, and
//! what the rule for what is a subroutine makes of each group of places, a JSON line each. Nothing reads it back.

use std::cell::Cell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::Solved;
use crate::Name;
use crate::expr::{Expression, SimplifyCtx, probe::prefix};

static ASKED: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static LAST: Cell<u64> = const { Cell::new(0) };
    static KEPT: Cell<u64> = const { Cell::new(0) };
}

fn file() -> Option<&'static Mutex<File>> {
    static FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();
    let open = || {
        let path = std::env::var("EMMY_SOLVER_DUMP").ok()?;
        let path = format!("{path}.{}", std::process::id());
        let file = OpenOptions::new().create(true).append(true).open(path);
        file.ok().map(Mutex::new)
    };
    FILE.get_or_init(open).as_ref()
}

fn text(held: &str) -> String {
    format!("\"{}\"", held.replace('\\', "\\\\").replace('"', "\\\""))
}

fn list(held: impl IntoIterator<Item = String>) -> String {
    format!("[{}]", held.into_iter().collect::<Vec<_>>().join(","))
}

fn texts(held: &[Expression]) -> String {
    list(held.iter().map(|held| text(&held.text())))
}

/// Each of `held` in the prefix form of `probe.rs`, which holds what its text leaves out.
fn prefixes(held: &[Expression]) -> String {
    list(held.iter().map(|held| {
        let mut out = String::new();
        prefix(held, &mut out);
        text(&out)
    }))
}

/// Whether `held`, one line but for its number and its test, is written. With `EMMY_SOLVER_DUMP_FOLLOWED` set only
/// what reads a coordinate whose range follows another coordinate or a name (`followed`) is, each three times at most.
fn wanted(followed: bool, held: &str) -> bool {
    static WRITTEN: OnceLock<Option<Mutex<HashMap<String, usize>>>> = OnceLock::new();
    let asked = || std::env::var("EMMY_SOLVER_DUMP_FOLLOWED").is_ok();
    let Some(written) = WRITTEN.get_or_init(|| asked().then(Mutex::default)) else {
        return true;
    };
    if !followed {
        return false;
    }
    let mut written = written.lock().unwrap();
    let times = written.entry(held.to_string()).or_default();
    *times += 1;
    *times <= 3
}

/// The names of `read`, and those the bounds of these read under `ctx`.
fn reached(read: impl IntoIterator<Item = Name>, ctx: &SimplifyCtx) -> Vec<Name> {
    let mut names: Vec<Name> = Vec::new();
    let mut left: Vec<Name> = read.into_iter().collect();
    while let Some(name) = left.pop() {
        if !names.contains(&name) {
            names.push(name);
            left.extend((ctx.bounds.get(&name)).map_or(Vec::new(), Expression::free_vars));
        }
    }
    names.sort();
    names
}

/// Whether the bound of one of `names` reads a coordinate or a name.
fn follows(names: &[Name], ctx: &SimplifyCtx) -> bool {
    let bounds = names.iter().filter_map(|name| ctx.bounds.get(name));
    bounds
        .into_iter()
        .any(|bound| !bound.free_vars().is_empty())
}

/// The ranges and the bounds of `names` in `ctx`, `[name, least, most, exclusive bound]` each.
fn under(names: &[Name], ctx: &SimplifyCtx) -> String {
    let names = names.iter().copied();
    let names = names.filter(|name| ctx.ranges.contains_key(name));
    list(names.map(|name| {
        let (range, bound) = (ctx.ranges[&name], ctx.bounds.get(&name));
        let bound = bound.map_or("null".into(), |bound| text(&bound.text()));
        format!("[{},{},{},{bound}]", text(&name), range.lo, range.hi)
    }))
}

/// The bounds of `names` in `ctx`, in the order of [`under`], in prefix form.
fn bounds(names: &[Name], ctx: &SimplifyCtx) -> String {
    let names = names.iter().filter(|name| ctx.ranges.contains_key(name));
    list(names.map(|name| {
        let bound = ctx.bounds.get(name);
        bound.map_or("null".into(), |bound| prefixes(std::slice::from_ref(bound)))
    }))
}

fn line(file: &Mutex<File>, held: String) {
    let test = std::env::var("PYTEST_CURRENT_TEST").unwrap_or_default();
    let held = format!("{{\"test\":{},{held}}}\n", text(&test));
    let _ = file.lock().unwrap().write_all(held.as_bytes());
}

/// The table `table` under the ranges `given`, each coordinate named by where it is first read, and its answer.
pub(super) fn asked(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    found: Option<&Solved>,
    from: &Location,
) {
    let Some(file) = file() else { return };
    let id = ASKED.fetch_add(1, Ordering::Relaxed) + 1;
    LAST.set(id);
    let answer = found.map_or("null".into(), |found| {
        format!(
            "{{\"sides\":{},\"stands\":{},\"passed\":{}}}",
            list(found.sides.iter().map(u128::to_string)),
            texts(&found.stands),
            list(found.passed.iter().map(|held| texts(held))),
        )
    });
    let read = |place: &Vec<Expression>, ctx: &SimplifyCtx| {
        reached(place.iter().flat_map(Expression::free_vars), ctx)
    };
    let read: Vec<Vec<Name>> = (table.iter().zip(given))
        .map(|(place, ctx)| read(place, ctx))
        .collect();
    let followed = (read.iter().zip(given)).any(|(names, ctx)| follows(names, ctx));
    let from = format!(
        "{}:{}",
        from.file().rsplit('/').next().unwrap(),
        from.line()
    );
    let held = format!(
        "\"from\":{},\"table\":{},\"prefix\":{},\"bounds\":{},\"given\":{},\"answer\":{answer}",
        text(&from),
        list(table.iter().map(|place| texts(place))),
        list(table.iter().map(|place| prefixes(place))),
        list((read.iter().zip(given)).map(|(names, ctx)| bounds(names, ctx))),
        list((read.iter().zip(given)).map(|(names, ctx)| under(names, ctx))),
    );
    if wanted(followed, &held) {
        line(file, format!("\"ask\":{id},{held}"));
    }
}

/// One decision a step took by a count: what is counted against what at the bound of every range (`counts`, `null`
/// where a side has no number), what the step made of it, the expressions each place passes for what is counted, the
/// coordinates it walks or the extents of the box (`over`), and the ranges and bounds each place stands under.
pub(crate) fn decided(
    kind: &str,
    counts: [Option<u128>; 2],
    held: bool,
    passed: &[Vec<Expression>],
    over: &[String],
    given: &[&SimplifyCtx],
) {
    let Some(file) = file() else { return };
    let count = |count: Option<u128>| count.map_or("null".into(), |count| count.to_string());
    let read = |place: &Vec<Expression>, ctx: &SimplifyCtx| {
        let walked = over.iter().map(|held| Name::new(held));
        let walked = walked.filter(|name| ctx.ranges.contains_key(name));
        reached(
            place.iter().flat_map(Expression::free_vars).chain(walked),
            ctx,
        )
    };
    let read: Vec<Vec<Name>> = (passed.iter().zip(given))
        .map(|(place, ctx)| read(place, ctx))
        .collect();
    let followed = (read.iter().zip(given)).any(|(names, ctx)| follows(names, ctx));
    let held = format!(
        "\"decision\":{},\"counts\":{},\"held\":{held},\"passed\":{},\"over\":{},\"given\":{}",
        text(kind),
        list(counts.map(count)),
        list(passed.iter().map(|place| texts(place))),
        list(over.iter().map(|held| text(held))),
        list((read.iter().zip(given)).map(|(names, ctx)| under(names, ctx))),
    );
    if wanted(followed, &held) {
        line(file, held);
    }
}

/// Keep the number of the table this thread asked last: the table of the places a subroutine is made of.
pub(crate) fn keep() {
    KEPT.set(LAST.get());
}

/// The number kept last.
pub(crate) fn kept() -> u64 {
    KEPT.get()
}

/// Of the places of the table `ask`, those the rule made calls of one subroutine, by where they stand in it, and the
/// box of that subroutine.
pub(crate) fn grouped(ask: u64, places: usize, taken: &[usize], sides: &[Option<i64>]) {
    let Some(file) = file() else { return };
    // The table it was asked for is not written unless every table is.
    if std::env::var("EMMY_SOLVER_DUMP_FOLLOWED").is_ok() {
        return;
    }
    let sides = sides
        .iter()
        .map(|side| side.map_or("null".into(), |side| side.to_string()));
    let taken = list(taken.iter().map(usize::to_string));
    line(
        file,
        format!(
            "\"group\":{ask},\"places\":{places},\"taken\":{taken},\"sides\":{}",
            list(sides)
        ),
    );
}
