//! A measuring aid, off unless `EMMY_QUESTIONS_DUMP` names a file: every question the decision of whole-number sums is
//! asked, with who asked it, how often, what was told and how long it took, and how often the ranges alone decided. It
//! is kept in the process and written by [`write`]. A question that is not answered within `EMMY_QUESTIONS_LIMIT` seconds
//! (60), or a process that ran for `EMMY_QUESTIONS_WHOLE` seconds (600) since the last [`write`], is written and stopped.
//! Nothing reads it back.

use std::cell::Cell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::Location;
use std::sync::{Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::{Affine, Expr, Expression, Interval, LitType, SimplifyCtx};
use crate::Name;

type Ranges = Vec<(Name, Option<Interval>, Option<Expression>)>;

/// Tests, the first asked where every other fails, under the ranges of the names they read; or an integer polyhedron.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Question {
    Tests(Vec<Expression>, Ranges),
    Polyhedron(String),
}

/// The calls of one question by one asker.
#[derive(Default, Clone)]
struct Calls {
    calls: u64,
    computed: u64,
    nanoseconds: u128,
    computing: u128,
    least: u128,
}

/// The coordinates two trips are told apart by, each with its range and its bound; what is passed that reads one of
/// them; and the ranges of every other name these read, which is the same at both trips.
type Work = (Ranges, Vec<Expression>, Ranges);

/// The question a thread is on, who asked it, and since when.
type Pending = HashMap<ThreadId, (Question, String, Instant)>;

#[derive(Default)]
struct Kept {
    pending: Pending,
    since: Option<Instant>,
    questions: HashMap<Question, (String, HashMap<(String, bool), Calls>)>,
    tallies: HashMap<String, (u64, u128)>,
    works: HashMap<Work, (String, Calls)>,
}

fn kept() -> &'static Mutex<Kept> {
    static KEPT: OnceLock<Mutex<Kept>> = OnceLock::new();
    KEPT.get_or_init(Mutex::default)
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("EMMY_QUESTIONS_DUMP").is_some())
}

/// The time now, where a question is measured.
pub(crate) fn start() -> Option<Instant> {
    on().then(Instant::now)
}

fn seconds(name: &str, held: u64) -> Duration {
    let given = std::env::var(name)
        .ok()
        .and_then(|given| given.parse().ok());
    Duration::from_secs(given.unwrap_or(held))
}

/// Write what is kept and end this process at once: its exit handlers would wait for the thread that is on a question.
fn stop() -> ! {
    let _ = write();
    let own = std::process::id().to_string();
    let _ = (std::process::Command::new("kill").args(["-9", &own])).status();
    std::process::abort()
}

/// `question` is computed from now on: a second thread writes it down and stops the process where it is not answered.
fn begin(question: Question, who: String) {
    static WATCHED: OnceLock<()> = OnceLock::new();
    WATCHED.get_or_init(|| {
        let limit = seconds("EMMY_QUESTIONS_LIMIT", 60);
        let whole = seconds("EMMY_QUESTIONS_WHOLE", 600);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(Duration::from_millis(200));
                let mut held = kept().lock().unwrap();
                let late = (held.pending.values()).find(|(_, _, since)| since.elapsed() > limit);
                if let Some((question, who, since)) = late.cloned() {
                    let took = since.elapsed().as_nanos();
                    drop(held);
                    note(question, "unfinished", who, [took; 2], true);
                    stop();
                }
                if held.since.get_or_insert_with(Instant::now).elapsed() > whole {
                    drop(held);
                    stop();
                }
            }
        });
    });
    let own = (question, who, Instant::now());
    (kept().lock().unwrap().pending).insert(std::thread::current().id(), own);
}

/// The tests of `key` are computed from now on.
pub(crate) fn computing(key: &(Vec<Expression>, Ranges), who: &Location) {
    if on() {
        begin(
            Question::Tests(key.0.clone(), key.1.clone()),
            who.file().into(),
        );
    }
}

/// One more of `kind`.
pub(crate) fn tally(kind: impl FnOnce() -> String) {
    if on() {
        kept().lock().unwrap().tallies.entry(kind()).or_default().0 += 1;
    }
}

thread_local! {
    static WITHIN: Cell<u32> = const { Cell::new(0) };
    /// What the last question of this thread was told, how long it took, how long it was computed where it was, and
    /// the least it was computed in.
    static LAST: Cell<(&'static str, u128, Option<u128>, u128)> = const { Cell::new(("", 0, None, 0)) };
}

/// The exact range of an expression, found by `find`: how often one is asked from outside of another, and how long.
pub(crate) fn exact_range<T>(find: impl FnOnce() -> T) -> T {
    let Some(from) = start() else { return find() };
    WITHIN.set(WITHIN.get() + 1);
    let found = find();
    WITHIN.set(WITHIN.get() - 1);
    if WITHIN.get() == 0 {
        let took = from.elapsed().as_nanos();
        let mut kept = kept().lock().unwrap();
        let held = kept.tallies.entry("exact range".into()).or_default();
        *held = (held.0 + 1, held.1 + took);
    }
    found
}

/// Keep one more call of `question`; the least time it was computed in.
fn note(question: Question, told: &str, who: String, took: [u128; 2], computed: bool) -> u128 {
    let mut kept = kept().lock().unwrap();
    kept.pending.remove(&std::thread::current().id());
    let (held, by) =
        (kept.questions.entry(question)).or_insert_with(|| (told.into(), HashMap::new()));
    if held != told {
        *held = format!("{held}|{told}");
    }
    let calls = by.entry((who, WITHIN.get() > 0)).or_default();
    calls.calls += 1;
    calls.nanoseconds += took[0];
    if computed {
        calls.least = match calls.computed {
            0 => took[1],
            _ => calls.least.min(took[1]),
        };
        calls.computed += 1;
        calls.computing += took[1];
    }
    calls.least
}

/// A question asked of the decision since `from`, computed in `computing` nanoseconds or answered by the memo.
pub(crate) fn asked(
    from: Option<Instant>,
    key: &(Vec<Expression>, Ranges),
    told: &'static str,
    who: &Location,
    computing: Option<u128>,
) {
    let Some(from) = from else { return };
    let took = [from.elapsed().as_nanos(), computing.unwrap_or(0)];
    let question = Question::Tests(key.0.clone(), key.1.clone());
    let least = note(question, told, who.file().into(), took, computing.is_some());
    LAST.set((told, took[0], computing, least));
}

/// Whether two trips of `coordinates` pass the same `arguments`, as `ask` asks it of the decision: the question before
/// it is written as one test.
pub(crate) fn repeated_work(
    coordinates: &[Name],
    arguments: &[&Expression],
    ctx: &SimplifyCtx,
    ask: impl FnOnce() -> Option<bool>,
) -> Option<bool> {
    let found = ask();
    if on() {
        let (told, took, computing, least) = LAST.get();
        let mut names = coordinates.to_vec();
        names.extend(arguments.iter().flat_map(|held| held.free_vars()));
        let said = ctx.of(&names);
        let of = |name: &Name| said.iter().find(|held| held.0 == *name).unwrap().clone();
        let others = said.iter().filter(|held| !coordinates.contains(&held.0));
        let work = (
            coordinates.iter().map(of).collect(),
            arguments.iter().map(|held| (*held).clone()).collect(),
            others.cloned().collect(),
        );
        let mut kept = kept().lock().unwrap();
        let (_, calls) =
            (kept.works.entry(work)).or_insert_with(|| (told.into(), Calls::default()));
        calls.calls += 1;
        calls.nanoseconds += took;
        calls.computed += u64::from(computing.is_some());
        calls.computing += computing.unwrap_or(0);
        calls.least = least;
    }
    found
}

/// A polyhedron as it is written.
fn sums(nought: &[&Affine], least: &[&Affine]) -> Question {
    let mut held = String::new();
    for (op, sums) in [("equal", nought), ("greater_equal", least)] {
        for sum in sums {
            let _ = write!(held, "{op}/2");
            for (name, by) in &sum.terms {
                let _ = write!(held, " add/2 multiply/2 {by} ${name}");
            }
            let _ = write!(held, " {} 0;", sum.constant);
        }
    }
    Question::Polyhedron(held)
}

/// A polyhedron is asked for a point from now on.
pub(crate) fn entering(nought: &[&Affine], least: &[&Affine]) -> Option<Instant> {
    on().then(|| {
        begin(sums(nought, least), "polyhedron".into());
        Instant::now()
    })
}

/// A polyhedron asked for a point since `from`.
pub(crate) fn polyhedron(from: Option<Instant>, nought: &[&Affine], least: &[&Affine], none: bool) {
    let Some(from) = from else { return };
    let took = from.elapsed().as_nanos();
    let told = if none { "nowhere" } else { "somewhere" };
    note(
        sums(nought, least),
        told,
        "polyhedron".into(),
        [took; 2],
        true,
    );
}

/// `e` in prefix form: an integer, `$name`, `true`, `false`, `?` with its three parts, `operation/arity` with its
/// operands, and `@` with its names for whatever else.
pub(crate) fn prefix(e: &Expression, out: &mut String) {
    match &**e {
        Expr::Literal(lit) if lit.dtype == LitType::Int && lit.value.int().is_some() => {
            let _ = write!(out, "{}", lit.value.int().unwrap());
        }
        Expr::Literal(lit) if lit.dtype == LitType::Bool => out.push_str(match e.is_truthy() {
            true => "true",
            false => "false",
        }),
        Expr::Var(name) => {
            let _ = write!(out, "${name}");
        }
        Expr::Ternary(test, one, other) => {
            out.push('?');
            for part in [test, one, other] {
                out.push(' ');
                prefix(part, out);
            }
        }
        _ => match e.operation() {
            Some((op, operands)) => {
                let _ = write!(
                    out,
                    "{}/{}",
                    format!("{op:?}").to_lowercase(),
                    operands.len()
                );
                for operand in operands {
                    out.push(' ');
                    prefix(operand, out);
                }
            }
            None => {
                let names: Vec<String> =
                    e.free_vars().iter().map(|name| name.to_string()).collect();
                let _ = write!(out, "@{}", names.join(","));
            }
        },
    }
}

fn quoted(held: &str) -> String {
    format!("\"{}\"", held.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Write what is kept to the file `EMMY_QUESTIONS_DUMP` names, a JSON line each, and forget it.
pub fn write() -> std::io::Result<()> {
    let Ok(path) = std::env::var("EMMY_QUESTIONS_DUMP") else {
        return Ok(());
    };
    let kept = std::mem::take(&mut *kept().lock().unwrap());
    let path = format!("{path}.{}", std::process::id());
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let mut file = std::io::BufWriter::new(file);
    let prefixed = |e: &Expression| {
        let mut out = String::new();
        prefix(e, &mut out);
        quoted(&out)
    };
    let ranged = |ranges: &Ranges| -> Vec<String> {
        (ranges.iter())
            .map(|(name, range, bound)| {
                let range = range.map_or("null,null".into(), |held| {
                    format!("{},{}", held.lo, held.hi)
                });
                let bound = bound.as_ref().map_or("null".into(), prefixed);
                format!("[{},{range},{bound}]", quoted(name))
            })
            .collect()
    };
    for ((coordinates, arguments, others), (told, held)) in &kept.works {
        let texts: Vec<String> = arguments.iter().map(|e| quoted(&e.text())).collect();
        let arguments: Vec<String> = arguments.iter().map(prefixed).collect();
        let [coordinates, others] = [coordinates, others].map(|held| ranged(held).join(","));
        writeln!(
            file,
            "{{\"work\":[{coordinates}],\"arguments\":[{}],\"text\":[{}],\"others\":[{others}],\"told\":{},\"calls\":[{},{},{},{},{}]}}",
            arguments.join(","),
            texts.join(","),
            quoted(told),
            held.calls,
            held.computed,
            held.nanoseconds,
            held.computing,
            held.least
        )?;
    }
    for (question, (told, by)) in &kept.questions {
        let (tests, texts, ranges) = match question {
            Question::Polyhedron(held) => {
                let sums = held
                    .trim_end_matches(';')
                    .split(';')
                    .filter(|sum| !sum.is_empty());
                (sums.map(quoted).collect::<Vec<_>>(), Vec::new(), Vec::new())
            }
            Question::Tests(tests, ranges) => (
                tests.iter().map(prefixed).collect(),
                tests.iter().map(|test| quoted(&test.text())).collect(),
                ranged(ranges),
            ),
        };
        let by: Vec<String> = (by.iter())
            .map(|((who, within), held)| {
                format!(
                    "[{},{within},{},{},{},{},{}]",
                    quoted(who),
                    held.calls,
                    held.computed,
                    held.nanoseconds,
                    held.computing,
                    held.least
                )
            })
            .collect();
        let [tests, texts, ranges, by] = [tests, texts, ranges, by].map(|held| held.join(","));
        writeln!(
            file,
            "{{\"tests\":[{tests}],\"text\":[{texts}],\"ranges\":[{ranges}],\"told\":{},\"by\":[{by}]}}",
            quoted(told)
        )?;
    }
    for (kind, (times, took)) in &kept.tallies {
        writeln!(
            file,
            "{{\"tally\":{},\"times\":{times},\"ns\":{took}}}",
            quoted(kind)
        )?;
    }
    file.flush()
}
