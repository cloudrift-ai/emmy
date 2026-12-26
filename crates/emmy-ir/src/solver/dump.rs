//! A measuring aid, off unless `EMMY_SOLVER_DUMP` names a file: every table the solver is asked, with its answer, and
//! what the rule for what is a subroutine makes of each group of places, a JSON line each. Nothing reads it back.

use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::Solved;
use crate::expr::{Expression, SimplifyCtx};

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
    let under = |ctx: &&SimplifyCtx| {
        let mut names: Vec<_> = ctx.ranges.keys().copied().collect();
        names.sort();
        list(names.into_iter().map(|name| {
            let (range, bound) = (ctx.ranges[&name], ctx.bounds.get(&name));
            let bound = bound.map_or("null".into(), |bound| text(&bound.text()));
            format!("[{},{},{},{bound}]", text(&name), range.lo, range.hi)
        }))
    };
    let answer = found.map_or("null".into(), |found| {
        format!(
            "{{\"sides\":{},\"stands\":{},\"passed\":{}}}",
            list(found.sides.iter().map(u128::to_string)),
            texts(&found.stands),
            list(found.passed.iter().map(|held| texts(held))),
        )
    });
    let held = format!(
        "\"ask\":{id},\"from\":{},\"table\":{},\"given\":{},\"answer\":{answer}",
        text(&format!(
            "{}:{}",
            from.file().rsplit('/').next().unwrap(),
            from.line()
        )),
        list(table.iter().map(|place| texts(place))),
        list(given.iter().map(under)),
    );
    line(file, held);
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
