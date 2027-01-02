//! The sets of `tests/compiler/forms/` a crate test replays: which kernels are one (`identity/`), what an expression
//! simplifies to (`expressions/`) and what the optimizing steps make of a Kernel IR body (`optimized/`). The bodies
//! of every other set are spelled again here, renamed and reordered, and must stay the kernels they are. One kernel
//! is told from another by the key of its fingerprint.
//! `tests/compiler/forms/ARCHITECTURE.md` owns the formats.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use emmy_ir::Name;
use emmy_ir::axis::{Axis, Dim};
use emmy_ir::body::Body;
use emmy_ir::dtype::DType;
use emmy_ir::elementwise::Operation;
use emmy_ir::expr::{ExprClass, Expression, Interval, Num, QuasiAffine, SimplifyCtx, parse};
use emmy_ir::fingerprint;
use emmy_ir::identity::canonicalize_identity;
use emmy_ir::memo::clear_all;
use emmy_ir::normalize::{distinct_names, extend_simplify_ctx, normalize_body, optimize_body};
use emmy_ir::order::ordering_constraints_within;
use emmy_ir::statement::{Layer, Statement, StatementType};
use emmy_ir::text::{body_text, parse_body};

/// The files of the set `name`, each with its name and its text.
fn files(name: &str) -> Vec<(String, String)> {
    let set = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/compiler/forms")
        .join(name);
    let mut paths: Vec<_> = std::fs::read_dir(set)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "{name} holds no file");
    let read = |path: PathBuf| {
        let file = path.file_stem().unwrap().to_string_lossy().into_owned();
        (
            format!("{name}/{file}"),
            std::fs::read_to_string(path).unwrap(),
        )
    };
    paths.into_iter().map(read).collect()
}

/// The sections of `text`: each header of `headers`, without its name or its mark, with the lines under it. Any other
/// line that starts with `#` is prose, and ends the section above it where that holds a line.
fn sections(text: &str, headers: &[&str]) -> Vec<(String, String)> {
    let mut found: Vec<(String, String)> = Vec::new();
    let mut open = false;
    for line in text.lines() {
        if let Some(said) = line.strip_prefix('#') {
            let header = said.trim().split(" xfail: ").next().unwrap();
            let header = header.split(": ").next().unwrap();
            if headers.contains(&header) {
                found.push((header.to_string(), String::new()));
                open = true;
            } else if found.last().is_some_and(|(_, held)| !held.is_empty()) {
                open = false;
            }
        } else if open {
            let held = &mut found.last_mut().unwrap().1;
            held.push_str(line);
            held.push('\n');
        } else {
            assert!(line.trim().is_empty(), "under no header: {line}");
        }
    }
    found
}

fn body(text: &str) -> Body {
    parse_body(text).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

fn text(body: &Body) -> String {
    body_text(body).unwrap()
}

fn report(failures: Vec<String>) {
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

// --- known gaps ---

/// Kernels that the key or the writer refuses by name: how many of a file, and by what. A gap is held strictly: a kernel that is
/// refused and is not listed fails, and so does one that is listed and is no longer refused, or is refused by another name.
/// A refusal joins nothing and gives no value.
type Gaps = [(&'static str, usize, &'static str)];

/// `failures` without the known `gaps`, and with each gap that is not as it is listed.
fn beside(gaps: &Gaps, failures: Vec<String>) -> Vec<String> {
    let of = |gap: &(&str, usize, &str), failure: &String| {
        failure.starts_with(&format!("{}: {}", gap.0, gap.2))
    };
    let closed = gaps.iter().filter_map(|gap| {
        let found = failures.iter().filter(|failure| of(gap, failure)).count();
        let (file, count, why) = gap;
        (found != *count)
            .then(|| format!("{file}: {found} are refused, and {count} are listed: {why}"))
    });
    let closed: Vec<String> = closed.collect();
    let new = failures
        .into_iter()
        .filter(|failure| !gaps.iter().any(|gap| of(gap, failure)));
    new.chain(closed).collect()
}

/// A kernel that stores one cell at more than one trip, or in two loops that may meet: which store is the last is its meaning, and
/// the key has no word for it.
const TWICE: &str = "the fingerprint is not told: a cell stored twice";
/// The writer finds no order of the statements of a trip in which every load of a state stands behind its store, so it writes
/// no body.
const AHEAD: &str = "a load is not behind the store of its cell";
const NO_VALUE: &str = "the fingerprint is not told: a named size, or a name with no value";
/// A kernel that stores nothing has no cell to tell it by.
const NO_CELL: &str = "the fingerprint is not told: a kernel that stores no cell";

const NOT_KEYED: &Gaps = &[
    ("identity/names_and_orders", 2, TWICE),
    ("identity/one_kernel_or_two", 1, NO_VALUE),
    ("identity/one_kernel_or_two", 1, NO_CELL),
];

const NOT_READ: &Gaps = &[
    ("identity/names_and_orders", 2, TWICE),
    (
        "cases/recurrence_cells_in_order_of_content # body",
        2,
        TWICE,
    ),
    (
        "cases/recurrence_cells_in_order_of_content # form",
        1,
        TWICE,
    ),
    (
        "answers/reviewed # kernel",
        2,
        "the fingerprint is not told: free trips of two stores that may meet in one cell",
    ),
    // An update in place: the key has no word for the order of a load and a store of one cell.
    (
        "cases/read_in_a_loop_that_stores_its_buffer # body",
        1,
        "the fingerprint is not told: free trips of a kernel that loads a cell it stores",
    ),
    (
        "cases/read_in_a_loop_that_stores_its_buffer # form",
        1,
        "the fingerprint is not told: free trips of a kernel that loads a cell it stores",
    ),
    ("cases/ring_of_a_state_and_three_values # body", 2, AHEAD),
    ("cases/state_and_the_value_its_step_reads # body", 1, AHEAD),
    (
        "cases/step_and_value_that_wait_on_each_other # body",
        2,
        AHEAD,
    ),
    (
        "cases/step_and_value_that_wait_under_shared_loops # body",
        2,
        AHEAD,
    ),
    ("cases/two_states_read_each_other # body", 1, AHEAD),
    // The number 0.5 as an i32: the key converts no literal to a type that does not have it.
    (
        "answers/reviewed # kernel",
        1,
        "the fingerprint is not told: a number that i32 does not hold",
    ),
    // A maximum that starts from an infinity and goes on over bytes.
    (
        "answers/two_updates # kernel",
        1,
        "the fingerprint is not told: an infinity that may give no number",
    ),
    ("identity/one_kernel_or_two", 1, NO_VALUE),
    ("identity/one_kernel_or_two", 4, NO_CELL),
];

// --- identity ---------------------------------------------------------------------------------------------------------

/// Whether `body` holds a statement only a Kernel IR body has: it has no normal form, and is keyed as it is.
fn of_a_kernel(body: &Body) -> bool {
    // A prologue that clears a buffer is of the launch.
    let of_a_kernel = |stmt: &Arc<Statement>| {
        stmt.layer() == Layer::Kernel || stmt.ty() == StatementType::ZeroPrologue
    };
    body.iter_stmts().iter().any(of_a_kernel)
}

/// The exact identity of a body: its text, under names by first use.
fn identity(given: &Body) -> String {
    canonicalize_identity(given, None).unwrap().key.hex()
}

/// The statements one run of a fingerprint may take.
const LIMIT: u64 = 2_000_000;

/// What tells `given` from another kernel: the key of its fingerprint, which follows no name and no order of
/// statements. A Kernel IR body has no normal form and is told by its exact identity. A kernel the fingerprint is
/// not told is an error that names what the run met.
fn told(given: &Body) -> Result<String, String> {
    all_told(&[given]).remove(0)
}

/// What tells each of `given`, all in one way.
fn all_told(given: &[&Body]) -> Vec<Result<String, String>> {
    if given.iter().any(|body| of_a_kernel(body)) {
        return given.iter().map(|body| Ok(identity(body))).collect();
    }
    let keys = over_the_same_cells(given, &fingerprint::key_of);
    keys.into_iter()
        .map(|key| key.map(|key| key.text()))
        .collect()
}

/// What a run over every cell cannot read of a kernel that has a key: more statements than the limit, and a number it
/// drew for a loaded one that a type does not hold or does not say. Any other refusal is of the kernel.
const OF_THE_RUN: [&str; 3] = [
    "the fingerprint is not told: a run longer than its limit of statements",
    "the fingerprint is not told: a number that ",
    "the fingerprint is not told: a conversion from ",
];

/// What `told` gives for each of `bodies`, all over the same cells: every cell, under the case's own limit, and as
/// a key is taken where that run does not read one of them. A case's kernels are small enough to run whole, and that
/// run holds the laws and nothing else, so it stands ahead: a kernel it refuses for more than a limit of its own
/// ([`OF_THE_RUN`]) has no key either.
fn over_the_same_cells(
    bodies: &[&Body],
    told: &dyn Fn(fingerprint::Kernel) -> emmy_ir::Result<fingerprint::Fingerprint>,
) -> Vec<Result<fingerprint::Fingerprint, String>> {
    let none = Default::default();
    let over = |cells| {
        let found = bodies
            .iter()
            .map(|body| told(fingerprint::Kernel::of(body, &none, LIMIT, cells)));
        found.collect::<Vec<_>>()
    };
    let every = over(fingerprint::Cells::Every);
    let found = match every.iter().all(|found| found.is_ok()) {
        true => every,
        false => {
            let free = over(fingerprint::Cells::Free);
            for (refused, key) in every.iter().zip(&free) {
                let Err(refused) = refused else { continue };
                let refused = refused.to_string();
                let of_the_run = OF_THE_RUN.iter().any(|why| refused.starts_with(why));
                assert!(of_the_run || key.is_err(), "a key all the same: {refused}");
            }
            free
        }
    };
    (found.into_iter())
        .map(|found| found.map_err(|refused| refused.to_string()))
        .collect()
}

/// The kernels of a file of the identity set, each group a list of kernels that are apart, each kernel a list of its
/// spellings.
fn kernels(text: &str) -> Vec<Vec<Vec<String>>> {
    let mut groups: Vec<Vec<Vec<String>>> = Vec::new();
    for (header, given) in sections(text, &["kernel", "same", "apart"]) {
        match header.as_str() {
            "kernel" => groups.push(vec![vec![given]]),
            "same" => (groups.last_mut().unwrap().last_mut().unwrap()).push(given),
            _ => groups.last_mut().unwrap().push(vec![given]),
        }
    }
    groups
}

/// The spellings of one kernel have one key, and two kernels of a group have two.
#[test]
fn the_identity_cases_hold() {
    let mut failures = Vec::new();
    for (file, given) in files("identity") {
        for group in kernels(&given) {
            let given: Vec<&String> = group.iter().flatten().collect();
            let bodies: Vec<Body> = given.iter().map(|given| body(given)).collect();
            for read in &bodies {
                // A store of a name nothing binds is a kernel without the computation it was written for.
                assert!(
                    read.free().is_empty(),
                    "{file}: {:?} is unbound",
                    read.free()
                );
            }
            let told = all_told(&bodies.iter().collect::<Vec<_>>());
            if let Some((at, Err(refused))) = told.iter().enumerate().find(|(_, key)| key.is_err())
            {
                failures.push(format!("{file}: {refused}:\n{}", given[at]));
                continue;
            }
            let mut told = told.into_iter().map(|key| key.expect("a key"));
            let mut seen: Vec<(String, &String)> = Vec::new();
            for spellings in &group {
                let keys: Vec<String> = told.by_ref().take(spellings.len()).collect();
                for (key, given) in keys.iter().zip(spellings) {
                    if *key != keys[0] {
                        let first = &spellings[0];
                        failures.push(format!("{file}: two kernels:\n{first}and\n{given}"));
                    }
                }
                if let Some((_, other)) = seen.iter().find(|(key, _)| *key == keys[0]) {
                    let given = &spellings[0];
                    failures.push(format!("{file}: one kernel:\n{other}and\n{given}"));
                }
                seen.push((keys[0].clone(), &spellings[0]));
            }
        }
    }
    report(beside(NOT_KEYED, failures));
}

/// A run of numbers a seed decides.
struct Random(u64);

impl Random {
    fn below(&mut self, count: usize) -> usize {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % count
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for at in (1..items.len()).rev() {
            items.swap(at, self.below(at + 1));
        }
    }
}

/// `body` in another order its statements may stand in, at every depth. `outer` are the names bound around it.
fn reordered(body: &Body, outer: &HashSet<Name>, random: &mut Random) -> Body {
    let mut around = outer.clone();
    around.extend(body.defined().iter().copied());
    let stmts: Vec<Arc<Statement>> = (body.stmts().iter())
        .map(|stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                return stmt.clone();
            }
            let mut around = around.clone();
            if let Statement::Loop(l) = &**stmt {
                around.insert(l.axis.name);
            }
            let inner = nested.iter().map(|body| reordered(body, &around, random));
            Statement::with_bodies(stmt, inner.collect()).unwrap()
        })
        .collect();
    let given = Body::new(stmts);
    let waits = ordering_constraints_within(&given, true, outer);
    let mut order: Vec<usize> = Vec::new();
    while order.len() < waits.len() {
        let ready: Vec<usize> = (0..waits.len())
            .filter(|at| !order.contains(at) && waits[*at].iter().all(|on| order.contains(on)))
            .collect();
        order.push(ready[random.below(ready.len())]);
    }
    Body::new(
        order
            .into_iter()
            .map(|at| given.stmts()[at].clone())
            .collect(),
    )
}

/// The words of a body's text that are no name: the operations, the types and the words of the syntax.
fn words() -> HashSet<String> {
    let syntax = "for in load call recur sub select when init let over seed if else true false inf nan step window \
                  parent partition unroll carried zero words of";
    let operations = Operation::ALL.iter().map(|op| op.text());
    let types = DType::ALL.iter().map(|dtype| dtype.text());
    let words = syntax.split_whitespace().chain(operations).chain(types);
    words.map(str::to_string).collect()
}

/// The names `body` reads and does not bind, a symbolic size among them: they are part of the kernel.
fn unbound(body: &Body) -> HashSet<Name> {
    let mut names: HashSet<Name> = body.free().iter().copied().collect();
    for stmt in body.iter_stmts() {
        if let Statement::Loop(l) = &*stmt {
            names.extend(l.axis.extent.expression.free_vars());
        }
    }
    names
}

/// `given` with every name another one, but those of `kept`.
fn renamed(given: &str, kept: &HashSet<Name>, random: &mut Random) -> String {
    let words = words();
    let of_a_name = |c: char| c.is_alphanumeric() || c == '_';
    // The text cut where a word starts or ends, each word with whether it may be a name.
    let mut parts: Vec<(String, bool)> = Vec::new();
    for c in given.chars() {
        match parts.last_mut() {
            Some((part, named)) if *named == of_a_name(c) => part.push(c),
            _ => parts.push((c.to_string(), of_a_name(c))),
        }
    }
    let is_name = |part: &str| {
        !part.starts_with(|c: char| c.is_ascii_digit())
            && !part.starts_with("_return")
            && !words.contains(part)
            && !kept.contains(&Name::from(part))
    };
    let mut names: Vec<String> = Vec::new();
    for (part, named) in &parts {
        if *named && is_name(part) && !names.contains(part) {
            names.push(part.clone());
        }
    }
    let mut fresh: Vec<usize> = (0..names.len()).collect();
    random.shuffle(&mut fresh);
    let fresh: HashMap<String, String> = (names.into_iter())
        .zip(fresh.iter().map(|at| format!("n{at:03}")))
        .collect();
    let spelled = parts
        .into_iter()
        .map(|(part, _)| fresh.get(&part).cloned().unwrap_or(part));
    spelled.collect()
}

/// Every body of the forms, settles, answers and identity sets, in another order and under other names: neither changes the
/// kernel's identity, and what the writer makes of every order stores what the kernel stores. It may write two orders of
/// one kernel as two bodies (the owner, 2026-12-28: "Stop requiring one body").
#[test]
fn a_kernel_is_one_whatever_its_names_and_its_order() {
    let mut given: Vec<(String, String, u64)> = Vec::new();
    for (set, headers) in [
        ("cases", &["body", "body, kernels", "kernels", "form"][..]),
        ("settles", &["body"]),
        ("answers", &["kernel"]),
    ] {
        for (file, held) in files(set) {
            for (header, text) in sections(&held, headers) {
                if header != "kernels" {
                    // The lines a kernel of `answers/` marks its parts with.
                    let text = text.replace("{part}\n", "");
                    given.push((format!("{file} # {header}"), text, 1));
                }
            }
        }
    }
    for (file, held) in files("identity") {
        for text in kernels(&held).into_iter().flatten().flatten() {
            if !of_a_kernel(&body(&text)) {
                given.push((file.clone(), text, 8));
            }
        }
    }
    let (next, failures) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let work = || {
        while let Some((name, given, spellings)) = given.get(next.fetch_add(1, Ordering::Relaxed)) {
            let said = |what: &str, spelled: &str| {
                let failure = format!("{name}: {what}:\n{given}and\n{spelled}");
                failures.lock().unwrap().push(failure);
            };
            // Bound once each and ahead of what reads it, a name says which value a statement waits on.
            let first = distinct_names(&body(given)).unwrap();
            let key = match told(&first) {
                Ok(key) => key,
                Err(refused) => {
                    said(&refused, "");
                    continue;
                }
            };
            // What the writer makes of a kernel stores what the kernel stores: the two over the same cells.
            let written = |given: &Body| {
                let written = normalize_body(given).map_err(|refused| refused.to_string())?;
                let own = over_the_same_cells(&[given, &written], &|kernel| {
                    fingerprint::fingerprint_of(kernel, &fingerprint::by_name)
                });
                let own = |at: usize| own[at].clone().map(|found| found.key);
                match own(0)? == own(1).map_err(|refused| format!("written: {refused}"))? {
                    true => Ok(()),
                    false => Err(format!(
                        "written, it stores another value: {}",
                        text(&written)
                    )),
                }
            };
            if let Err(refused) = written(&first) {
                said(&refused, "");
                continue;
            }
            let kept = unbound(&first);
            for seed in 0..*spellings {
                let mut random = Random(seed + 7);
                let other = reordered(&first, &HashSet::new(), &mut random);
                if told(&other).as_ref() != Ok(&key) {
                    said("another key in another order", &text(&other));
                    continue;
                }
                let spelled = renamed(&text(&other), &kept, &mut random);
                if told(&body(&spelled)).as_ref() != Ok(&key) {
                    said("another key under other names", &spelled);
                }
                if let Err(refused) = written(&other) {
                    said(&format!("in another order: {refused}"), &text(&other));
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let worker = std::thread::Builder::new().stack_size(64 << 20);
            worker.spawn_scoped(scope, work).unwrap();
        }
    });
    let mut failures = beside(NOT_READ, failures.into_inner().unwrap());
    failures.sort();
    report(failures);
}

// --- expressions ------------------------------------------------------------------------------------------------------

/// The names the rows under a `with` line read: the coordinates, each from its start below its extent, and the values
/// a kernel loads.
#[derive(Default)]
struct With {
    coordinates: Vec<(String, i64, Expression)>,
    loaded: Vec<String>,
}

impl With {
    fn read(line: &str) -> With {
        let mut with = With::default();
        for said in line
            .split(',')
            .map(str::trim)
            .filter(|said| *said != "no range")
        {
            if let Some(name) = said.strip_suffix(" loaded") {
                with.loaded.push(name.to_string());
                continue;
            }
            let (name, range) = said.split_once(" in ").unwrap();
            let (start, extent) = range.split_once("..").unwrap();
            let row = (
                name.to_string(),
                start.parse().unwrap(),
                parse(extent).unwrap(),
            );
            with.coordinates.push(row);
        }
        with
    }

    fn ctx(&self) -> SimplifyCtx {
        let mut ctx = SimplifyCtx::empty();
        for (name, start, extent) in &self.coordinates {
            ctx = match (extent.int_literal(), extent.range(&ctx)) {
                (Some(end), _) => {
                    ctx.extend(name, Interval::new(*start as i128, end as i128 - 1), None)
                }
                (None, Some(range)) => {
                    let range = Interval::new(*start as i128, range.hi - 1);
                    ctx.extend(name, range, Some(extent.clone()))
                }
                // An extent of no known range is a symbolic size.
                (None, None) => {
                    let axis = Axis::new(name, Dim::new(extent.clone(), None), None);
                    extend_simplify_ctx(&ctx, &axis)
                }
            };
        }
        ctx
    }

    /// Cells to compare the values of `names` at: every one of a short range, some of a long one. A name of no range
    /// is a number, or a size where a range ends at it.
    fn cells(&self, names: &[Name]) -> Vec<HashMap<Name, Num>> {
        let range = |name: &Name| {
            let held = self.coordinates.iter().find(|(held, ..)| **held == **name);
            held.map(|(_, start, extent)| (*start, extent))
        };
        // The names an extent reads stand ahead of its coordinate.
        let mut order: Vec<Name> = Vec::new();
        let mut sizes: HashSet<Name> = HashSet::new();
        for name in names {
            let bounds = range(name).map_or(Vec::new(), |(_, extent)| extent.free_vars());
            sizes.extend(bounds.iter().filter(|bound| range(bound).is_none()));
            for name in bounds.iter().chain([name]) {
                if !order.contains(name) {
                    order.push(*name);
                }
            }
        }
        let mut cells = vec![HashMap::new()];
        for name in order {
            let values = |cell: &HashMap<Name, Num>| -> Vec<Num> {
                if let Some((start, extent)) = range(&name) {
                    let end = extent.eval(cell).unwrap().as_int().unwrap();
                    let some = [0, 1, 2, 7, 15, 16, 127, 128, 1023, 1024].map(|at| start + at);
                    let last = [(start + end) / 2, end - 2, end - 1];
                    return match end - start <= 64 {
                        true => (start..end).map(Num::Int).collect(),
                        false => (some.into_iter().chain(last))
                            .filter(|at| *at < end)
                            .map(Num::Int)
                            .collect(),
                    };
                }
                if self.loaded.iter().any(|held| **held == *name) {
                    return [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0].map(Num::Float).to_vec();
                }
                if sizes.contains(&name) {
                    return [7, 64].map(Num::Int).to_vec();
                }
                let far = [63, 64, 255, 256, 511, 512, 513, 1025, 12287];
                (-5..18).chain(far).map(Num::Int).collect()
            };
            let mut held = Vec::new();
            for cell in cells {
                for value in values(&cell) {
                    let mut cell = cell.clone();
                    cell.insert(name, value);
                    held.push(cell);
                }
            }
            cells = held;
        }
        cells
    }

    /// Where the two expressions differ, at a cell the first has a value at.
    fn apart(&self, one: &Expression, other: &Expression) -> Option<String> {
        let mut names = one.free_vars();
        names.extend(other.free_vars());
        let differs = |cell: &HashMap<Name, Num>| {
            let Ok(want) = one.eval(cell) else {
                return false;
            };
            let got = other.eval(cell).unwrap();
            want.as_f64() != got.as_f64() && !(want.as_f64().is_nan() && got.as_f64().is_nan())
        };
        let cell = self.cells(&names).into_iter().find(differs)?;
        Some(format!("`{one}` and `{other}` differ at {cell:?}"))
    }

    /// The kernel that holds `inner` in the loops of the coordinates, under the loads of the loaded values.
    fn around(&self, inner: &str) -> Body {
        let names: Vec<&str> = (self.coordinates.iter())
            .map(|(name, ..)| name.as_str())
            .collect();
        let mut held = String::new();
        let mut margin = String::new();
        for (name, start, extent) in &self.coordinates {
            held += &format!("{margin}for {name} in {start}..{extent}:\n");
            margin += "  ";
        }
        for name in &self.loaded {
            held += &format!("{margin}{name} = load {name}s[{}]\n", names.join(", "));
        }
        let inner = inner.replace("{cell}", &names.join(", "));
        for line in inner.lines() {
            held += &format!("{margin}{line}\n");
        }
        body(&held)
    }
}

/// An interval as a row writes it: from its first value to one past its last.
fn spelled(range: Option<Interval>) -> String {
    range.map_or("none".into(), |range| {
        format!("{}..{}", range.lo, range.hi + 1)
    })
}

/// What a row of the expressions set says, held: `Err` says what is so instead.
fn row_holds(with: &With, row: &str) -> Result<(), String> {
    let kinds = ["value", "index", "range", "exact", "test", "cell"];
    let (kind, row) = match row.split_once(' ') {
        Some((kind, rest)) if kinds.contains(&kind) => (kind, rest),
        _ => ("", row),
    };
    let ctx = with.ctx();
    let simplified = |e: &Expression| match kind {
        "value" => e.simplify_as(&ctx, ExprClass::Value),
        "index" => e.simplify_as(&ctx, ExprClass::Index),
        _ => e.simplify(&ctx),
    };
    let read = |text: &str| parse(text).unwrap_or_else(|error| panic!("{error}: {text}"));
    if kind == "test" {
        // A test may be written in more ways than one: the two are one kernel, and hold in the same cells.
        let (given, want) = row.split_once(" -> ").expect("a test and what it is");
        let of = |test: &str| {
            let kernel = with.around(&format!(
                "x = load X[{{cell}}]\nif {test}:\n  O[{{cell}}] = x"
            ));
            let none = Default::default();
            // Each run answers a test on a loaded value one way.
            let every = fingerprint::Kernel::of(&kernel, &none, LIMIT, fingerprint::Cells::Every);
            let every = fingerprint::at_row(every, &fingerprint::by_name, 0, &[])
                .map(|key| key.text())
                .map_err(|refused| refused.to_string());
            let free = fingerprint::Kernel::of(&kernel, &none, LIMIT, fingerprint::Cells::Free);
            let free = fingerprint::key_of(free).map(|key| key.text());
            (every, free.map_err(|refused| refused.to_string()))
        };
        let (one, other) = (of(given), of(want));
        // One that never holds stores nothing: it has no cell, and no key.
        let nothing = |(_, key): &(_, Result<String, String>)| matches!(key, Err(refused) if refused.ends_with("a kernel that stores no cell"));
        let never = nothing(&one) && nothing(&other) && one.0 == other.0;
        if !never && (one.0.is_err() || one.1.is_err() || one != other) {
            return Err(format!("the keys are {one:?} and {other:?}"));
        }
        return with.apart(&read(given), &read(want)).map_or(Ok(()), Err);
    }
    if let Some((given, want)) = row.split_once(" -> ") {
        let given = read(given);
        let got = match kind {
            "range" => spelled(given.range(&ctx)),
            "exact" => {
                let range = given.exact_range(&ctx);
                let cells = with.cells(&given.free_vars());
                let taken = cells.iter().map(|cell| given.eval(cell).unwrap().as_int());
                let taken: Vec<i128> = taken.map(|value| value.unwrap() as i128).collect();
                let ends =
                    Interval::new(*taken.iter().min().unwrap(), *taken.iter().max().unwrap());
                if range.is_some_and(|range| range != ends) {
                    return Err(format!("it takes {}", spelled(Some(ends))));
                }
                spelled(range)
            }
            _ => simplified(&given).unwrap().text(),
        };
        if got != want {
            return Err(format!("it is `{got}`"));
        }
        let of_values = !matches!(kind, "range" | "exact");
        let apart = of_values.then(|| with.apart(&given, &read(&got))).flatten();
        return apart.map_or(Ok(()), Err);
    }
    let (row, one) = match row.split_once(" !~ ") {
        Some(row) => (row, false),
        None => (
            row.split_once(" ~ ").expect("a row says `->`, `~` or `!~`"),
            true,
        ),
    };
    if kind == "cell" {
        let [first, other] = [row.0, row.1]
            .map(|at| told(&with.around(&format!("x = load X[{at}]\nO[{{cell}}] = x"))).unwrap());
        let said = if one { "two kernels" } else { "one kernel" };
        return ((first == other) == one).then_some(()).ok_or(said.into());
    }
    let (first, other) = (read(row.0), read(row.1));
    let forms = [&first, &other].map(|e| simplified(e).unwrap());
    let sums = [&forms[0], &forms[1]].map(|e| QuasiAffine::of(e, &ctx));
    let same = forms[0] == forms[1] || (sums[0].is_some() && sums[0] == sums[1]);
    if same != one {
        return Err(format!("they are `{}` and `{}`", forms[0], forms[1]));
    }
    let given = [(&first, &forms[0]), (&other, &forms[1])];
    let apart = given
        .iter()
        .find_map(|(given, form)| with.apart(given, form));
    apart.map_or(Ok(()), Err)
}

#[test]
fn the_expression_rows_hold() {
    let mut failures = Vec::new();
    for (file, held) in files("expressions") {
        let mut with = With::default();
        for (at, line) in held.lines().enumerate() {
            if let Some(names) = line.strip_prefix("with ") {
                with = With::read(names);
            } else if !line.starts_with('#')
                && !line.is_empty()
                && let Err(why) = row_holds(&with, line)
            {
                failures.push(format!("{file}:{}: {line}: {why}", at + 1));
            }
        }
    }
    report(failures);
}

// --- Kernel IR --------------------------------------------------------------------------------------------------------

/// The optimizing steps make of each body the one its section states, which they leave as it is.
#[test]
fn the_optimized_cases_hold() {
    let mut failures = Vec::new();
    let optimized = |given: &str| {
        clear_all();
        text(&optimize_body(&body(given)).unwrap())
    };
    for (file, held) in files("optimized") {
        let mut given: Vec<String> = Vec::new();
        for (header, held) in sections(&held, &["given", "optimized", "given, optimized"]) {
            let held = held.trim_end().to_string();
            if header != "optimized" {
                given.push(held.clone());
            }
            if header != "given" {
                for given in given.drain(..).chain([held.clone()]) {
                    let got = optimized(&given);
                    if got != held {
                        failures.push(format!("{file}: of\n{given}\nthe steps make\n{got}\n"));
                    }
                }
            }
        }
        assert!(given.is_empty(), "{file}: a given body of no optimized one");
    }
    report(failures);
}

// --- the form of an index ---------------------------------------------------------------------------------------------

/// The decided forms hold their indices to the form of an index (`IndexForm`): a store writes at a sum, and a load
/// reads at a sum, at one choice between two, or at a sum kept between numbers.
#[test]
fn the_decided_forms_read_and_write_at_indexes_of_the_form() {
    let mut outside = Vec::new();
    for (file, held) in files("cases") {
        let found = sections(&held, &["body", "body, kernels", "kernels", "form"]);
        let (header, form) = found.last().unwrap();
        assert_eq!(header, "form", "{file}");
        let held = body(form).indexes_outside_the_form();
        outside.extend(held.into_iter().map(|held| format!("{file}: {held}")));
    }
    report(outside);
}
