//! A search for two kernels with one key.
//!
//! Small kernels are drawn at random, each beside kernels one choice apart from it, and the kernels that share a key are
//! held to one answer. Three judges give it: the run over every cell, which refuses a store at a loaded place, [`Plain`],
//! which runs the statements in the order written on small whole numbers, and [`Rounded`], which runs sums and products
//! on real numbers of their types. Every loop of more than a trip or
//! two keeps its trips free here, so a small kernel goes the way a large one does.
//!
//! `KEY_SEARCH` is how many kernels each seed draws and `KEY_SEARCH_SEEDS` how many seeds, for a longer run by hand.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::every::Taken;
use super::ratio::Q;
use super::{Buffers, Cells, Kernel, Labelled, agree_at_row, by_name, labelled, model::mix};
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression};
use crate::statement::Statement;
use crate::text::parse_body;
use crate::{Error, Name, Result};

/// The statements a run may take.
const LIMIT: u64 = 100_000;

/// Choices drawn at random. Those of `held` are taken first, so a kernel is written again but for one of its choices.
struct Drawn {
    state: u64,
    held: Vec<usize>,
    at: usize,
}

impl Drawn {
    fn below(&mut self, count: usize) -> usize {
        if self.at == self.held.len() {
            self.state = self.state.wrapping_add(1);
            self.held.push(mix(self.state, &[]) as usize);
        }
        self.at += 1;
        self.held[self.at - 1] % count
    }

    /// Whether one draw in `count` holds.
    fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }

    fn of<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len())]
    }

    fn name(&mut self, all: &[String]) -> String {
        all[self.below(all.len())].clone()
    }

    /// The kernel `write` draws, and `beside` more that differ from it in one choice.
    fn family(&mut self, write: fn(&mut Drawn) -> String, beside: usize) -> Vec<String> {
        (self.held, self.at) = (Vec::new(), 0);
        let mut out = vec![write(self)];
        let choices = self.held.clone();
        for _ in 0..beside {
            self.state = self.state.wrapping_add(1);
            let hash = mix(self.state, &[1]) as usize;
            (self.held, self.at) = (choices.clone(), 0);
            self.held[hash % choices.len()] = hash >> 20;
            out.push(write(self));
        }
        out
    }
}

/// A recurrence whose step calls subroutines, with loops in them and without, and values of its steps read behind it.
/// After the generators of recurrences of the search that found the first faults.
fn recurrence(d: &mut Drawn) -> String {
    let mut out = String::new();
    let trips = d.of(&["4", "5", "3"]);
    let (x, y) = (d.of(&["i", "k", "max(i, k)"]), d.of(&["i", "k"]));
    let value = d.of(&["x * y", "x + y", "i < k ? x : y", "k < i ? x : y"]);
    let op = d.of(&["maximum", "add"]);
    out += &match d.one_in(4) {
        true => "sub row(i in 0..5) -> s:\n  x = load X[i, 1]\n  y = load Y[i]\n  s = x * y\n"
            .to_string(),
        false => format!(
            "sub row(i in 0..5) -> s:\n  for k in 0..{trips}:\n    x = load X[{x}, k]\n    y = load Y[{y}]\n    v = {value}\n    s <- {op}(s, v) over k\n"
        ),
    };
    let outer = d.one_in(3);
    if outer {
        let (arg, z) = (d.of(&["i", "j"]), d.of(&["i", "j"]));
        out += &format!(
            "sub out(i in 0..5) -> q:\n  for j in 0..3:\n    u = call row[X, Y]({arg})\n    z = load X[{z}, 0]\n    w = u * z\n    q <- add(q, w) over j\n"
        );
    }
    out += "sub back(n in 0..6, i in 0..5) -> u:\n  h = recur(n, i)\n  u = h * 2.0\n";
    // Whether the steps read a value of the step before by a call, and in which cell.
    let (looks_back, at) = (d.one_in(2), d.of(&["0", "i"]));
    for name in ["walk", "wolk"] {
        let seed = d.of(&["1.0", "2.0", "row[X, Y]"]);
        // A read may leave the range of the cells, and a test of the cell may turn where it does.
        let cell = d.of(&["i", "i", "0", "(i + 1) % 5", "i + 1"]);
        let arg = d.of(&["i", "i", "t"]);
        let value = match d.below(4) {
            0 if outer => format!("call out[X, Y]({arg})"),
            1 => format!("load X[{arg}, t]"),
            _ => format!("call row[X, Y]({arg})"),
        };
        out += &format!(
            "sub {name}(t in 0..6, i in 0..5) -> z seed {seed}:\n  p = recur(t - 1, {cell})\n  u = {value}\n  y = load Y[t]\n"
        );
        let mut held = "u";
        if looks_back {
            let (last, sum) = (d.of(&["min(t, 1)", "t"]), d.of(&["u + g", "u * g"]));
            out += &format!(
                "  for k in 0..{last}:\n    a = call back[](0, {at})\n    g <- add(g, a) over k\n  m = {sum}\n"
            );
            held = "m";
        }
        let by = d.of(&["*", "+", "-"]);
        out += &match d.one_in(4) {
            true => format!("  c = p {by} {held}\n  z = i < 5 ? c : 0.0\n"),
            false => format!("  z = p {by} {held}\n"),
        };
    }
    out += "for i in 0..5:\n";
    for place in 0..3 {
        let (name, cell) = (d.of(&["walk", "wolk"]), d.of(&["i", "0"]));
        out += &match d.below(3) < place {
            true => {
                let step = d.of(&["0", "0", "1", "5", "i"]);
                format!("  v{place} = call back[]({step}, {cell}) recur {name}[X, Y]\n")
            }
            false => {
                let step = d.of(&["1", "2", "5", "i", "0 - 1"]);
                format!("  v{place} = call {name}[X, Y]({step}, {cell})\n")
            }
        };
    }
    let op = d.of(&["add", "maximum"]);
    out + &format!("  w = v0 + v1\n  P[i] = w\n  r <- {op}(r, v2) over i\nO[0] = r\n")
}

/// Two stores of one buffer at sums of trips and at loaded places: in one nest or in two, and in either order. After the
/// generator of kernels with several stores of the same search.
fn stores(d: &mut Drawn) -> String {
    let (one, other) = (d.of(&["4", "5", "3", "N"]), d.of(&["4", "2", "3", "M"]));
    let mut head = format!("for i in 0..{one}:\n");
    let (tab, trips, places): (_, _, [&str; 16]) = match d.one_in(2) {
        true => {
            head += &format!("  for j in 0..{other}:\n");
            let places = [
                "k",
                "k + 1",
                "k + 2",
                "k, j",
                "k + 1, j",
                "i, k",
                "i, k + 1",
                "0, k",
                "1, k",
                "i, j",
                "i, j + M",
                "i, j + 5",
                "5 * i + j",
                "5 * i + j + 25",
                "0, 5 * i + j",
                "i + j, k",
            ];
            ("    ", d.of(&["i, j", "j, i"]), places)
        }
        false => {
            let places = [
                "k",
                "k + 1",
                "k + 2",
                "i",
                "i + 1",
                "i + 5",
                "i + N",
                "2 * i",
                "2 * i + 1",
                "i * i",
                "i * i + 1",
                "0, k",
                "1, k",
                "1, i",
                "i, k",
                "i, k + 1",
            ];
            ("  ", "i", places)
        }
    };
    let mut stored = || {
        let value = d.of(&["x", "y"]);
        format!("{tab}O[{}] = {value}\n", d.of(&places))
    };
    let (first, second) = (stored(), stored());
    let loads =
        format!("{tab}i32 k = load K[{trips}]\n{tab}x = load X[{trips}]\n{tab}y = load Y[i]\n");
    let kernel = match d.below(4) {
        0 => format!("{head}{loads}{first}{second}"),
        1 => format!("{head}{loads}{second}{first}"),
        2 => format!("{head}{loads}{first}{head}{loads}{second}"),
        _ => format!("{head}{loads}{second}{head}{loads}{first}"),
    };
    kernel + "w = load W[N, M]\nQ[0] = w\n"
}

/// The whole number `choice`, or what is left of it behind a whole quotient, which is the number again for a float. A choice
/// between two whole numbers is a whole number, and `/` of it the whole quotient.
fn parted(d: &mut Drawn, choice: &str) -> String {
    match d.below(4) {
        0 => format!("(2 * ({choice} / 2))"),
        1 => format!("(2 * ({choice} // 2))"),
        2 => format!("({choice} / 2)"),
        _ => choice.to_string(),
    }
}

/// Formulas and tests of two trips and two sizes, over ranges that read the trip and the sizes around them. After the
/// generator of tests that are settled by bounds of the same search.
fn bounded(d: &mut Drawn) -> String {
    fn whole(d: &mut Drawn, depth: usize) -> String {
        if depth == 0 || d.one_in(4) {
            let names = ["a", "b", "a", "b", "N", "M", "0", "1", "2", "3", "5"];
            return d.of(&names).to_string();
        }
        let (one, other) = (whole(d, depth - 1), whole(d, depth - 1));
        let by = d.of(&["1", "2", "3", "4"]);
        match d.below(13) {
            0 | 1 => format!("({one} + {other})"),
            2 | 3 => format!("({one} - {other})"),
            4 => format!("({one} * {by})"),
            5 => format!("({one} * {other})"),
            6 => format!("({one} // {by})"),
            7 => format!("({one} % {by})"),
            8 => format!("min({one}, {other})"),
            9 | 10 => {
                let choice = format!("({one} < {by} ? {other} : {})", d.of(&["0", "a", "N"]));
                parted(d, &choice)
            }
            11 => format!("({one} / {by})"),
            _ => format!("max({one}, {other})"),
        }
    }
    let outer = d.of(&[
        "0..N",
        "0..N - 1",
        "1..N",
        "0..5",
        "N..2 * N",
        "2..N + 1",
        "N..N + M",
        "0..min(N, M)",
        "0..N // 2 + 1",
        "M..N + 1",
    ]);
    let inner = d.of(&[
        "0..M",
        "a..N",
        "0..a + 1",
        "a + 1..N",
        "0..4",
        "a % 3..M",
        "a // 2..N",
        "max(a - 3, 0)..N",
        "a % 2..4",
        "max(M - a, 0)..M",
        "min(a, M)..max(a, M)",
        "0..a % 3 + 1",
        "a..2 * a",
        "a..a + 4",
        "a - 2..N",
        "N - M..N",
    ]);
    let test = d.of(&["<", "<=", "==", "<", "!="]);
    // One arm of a choice may be a float: the choice is one then, whichever arm is taken.
    let first = match d.one_in(4) {
        true => format!("({} < 2 ? {} : 0.5) / 2", whole(d, 1), whole(d, 1)),
        false => whole(d, 2),
    };
    let test = format!("{first} {test} {}", whole(d, 1));
    let value = match d.below(6) {
        0 => format!("    x = load X[a, {}]\n    v = x * 1.0\n", whole(d, 2)),
        1 => format!("    x = load X[a, b]\n    v = x * ({})\n", whole(d, 2)),
        2 => {
            let test = format!("{} < {}", whole(d, 1), d.of(&["1", "2", "3"]));
            let choice = format!("({test} ? {} : {})", d.of(&["a", "b"]), d.of(&["0", "1"]));
            let at = parted(d, &choice);
            format!("    x = load X[a, {at}]\n    v = x * 1.0\n")
        }
        _ => format!("    x = load X[a, b]\n    y = load Y[a, b]\n    v = {test} ? x : y\n"),
    };
    let last = match d.below(4) {
        0 => "    s <- add(s, v) over b\n  O[a] = s\n",
        1 => "    s <- maximum(s, v) over b\n  t <- add(t, s) over a\nO[0] = t\n",
        2 => "    O[a, 3 * N - b] = v\n",
        _ => "    O[a, b] = v\n",
    };
    // Every kernel names both sizes, so that what each is stays part of it, and a value may read them.
    format!("for a in {outer}:\n  for b in {inner}:\n{value}{last}w = load W[N, M]\nQ[0] = w\n")
}

/// Kernels of one fold that two loops update: the loop within goes on with it or starts it again in every trip, names the
/// loop around in its update or not, and stands ahead of an update of the loop around, behind it or between two. An update
/// may take in the fold itself, by another operation too, and a term may read the trip of the loop around in digits.
fn one_fold(d: &mut Drawn) -> String {
    let (outer, seed) = (d.of(&["4", "6", "12", "N"]), d.of(&["", " seed=false"]));
    let (inner, over) = (
        d.of(&["0..3", "1..4", "0..4", "0..a + 1"]),
        d.of(&["b", "a, b", "a"]),
    );
    let ops = ["add", "add", "maximum", "multiply"];
    let first = d.of(&ops);
    let update = |d: &mut Drawn, over: &str, terms: &[&str]| {
        let op = if d.one_in(3) { d.of(&ops) } else { first };
        format!("s <- {op}(s, {}) over {over}\n", d.of(terms))
    };
    let within = update(d, over, &["x", "x", "w", "v", "s"]);
    let around = |d: &mut Drawn| match d.one_in(2) {
        true => format!("  {}", update(d, "a", &["v", "u", "w", "s"])),
        false => String::new(),
    };
    let (ahead, behind) = (around(d), around(d));
    let going_on = match d.one_in(3) {
        true => format!(
            "for c in 0..{}{seed}:\n  z = load Z[c]\n  s <- {first}(s, z) over c\n",
            d.of(&["3", "4"])
        ),
        false => String::new(),
    };
    format!(
        "w = load W[0]\nfor a in 0..{outer}:\n  v = load V[{}]\n  u = a % 2 < 1 ? v : w\n{ahead}  for b in {inner}{seed}:\n    x = load X[{}]\n    {within}{behind}{going_on}O[0] = s\n",
        d.of(&["a", "a // 2, a % 2", "a % 2"]),
        d.of(&["b", "a", "a, b", "a % 2, b"]),
    )
}

/// Kernels of one nest or two, each of one to three loops: loads at sums and quotients of trips and at loaded places,
/// folds that run through a loop within or are read as they run, choices by a trip or by a loaded value, calls, and
/// stores at trips and at loaded places. Half of them have named sizes.
#[derive(Default)]
struct Nest {
    out: String,
    names: usize,
    sized: bool,
    stores: usize,
}

impl Nest {
    fn fresh(&mut self, letter: &str) -> String {
        self.names += 1;
        format!("{letter}{}", self.names)
    }

    /// The name of a loop: mostly one of its own, and sometimes that of a loop around it.
    fn trip(&mut self, d: &mut Drawn, trips: &[String]) -> String {
        let own = self.fresh("i");
        match !trips.is_empty() && d.one_in(8) {
            true => d.name(trips),
            false => own,
        }
    }

    fn line(&mut self, depth: usize, text: &str) {
        self.out += &format!("{}{text}\n", "  ".repeat(depth));
    }

    fn index(&self, d: &mut Drawn, trips: &[String]) -> String {
        if trips.is_empty() {
            return d.of(&["0", "1"]).to_string();
        }
        let (a, b) = (d.name(trips), d.name(trips));
        let size = if self.sized { d.of(&["N", "M"]) } else { "4" };
        match d.below(21) {
            0 => format!("{a} + 1"),
            1 => format!("{a} + {b}"),
            2 => format!("4 * {a} + {b}"),
            3 => format!("{a} // 2"),
            4 => format!("{a} % 2"),
            5 => format!("{size} - 1 - {a}"),
            6 => format!("{a} + {size}"),
            7 => format!("min({a}, {b})"),
            8 => format!("{size} * {a} + {b}"),
            9 => format!("({a} + {b}) % 3"),
            10 => format!("{a} - {b}"),
            11 | 12 => {
                let choice = format!("({a} < 2 ? {b} : {})", d.of(&["0", "1", &a]));
                parted(d, &choice)
            }
            _ => a,
        }
    }

    fn test(&self, d: &mut Drawn, trips: &[String], values: &[String]) -> String {
        let (one, by) = (self.index(d, trips), d.of(&["<", "<=", "==", "<"]));
        match d.below(4) {
            0 if !values.is_empty() => format!("{} < 1.0", d.name(values)),
            1 | 2 => format!("{one} {by} {}", self.index(d, trips)),
            _ => format!("{one} {by} {}", d.of(&["1", "2", "3"])),
        }
    }

    /// One more value.
    fn value(&mut self, d: &mut Drawn, trips: &[String], values: &mut Vec<String>) {
        let (depth, name) = (trips.len(), self.fresh("v"));
        let buffer = d.of(&["X", "Y"]);
        let text = match d.below(if values.is_empty() { 5 } else { 13 }) {
            0 => {
                let (place, at) = (self.fresh("k"), self.index(d, trips));
                self.line(depth, &format!("i32 {place} = load K[{at}]"));
                format!("load {buffer}[{place}]")
            }
            1 => format!("call f[X, Y]({})", self.index(d, trips)),
            2 | 3 => format!("load {buffer}[{}]", self.index(d, trips)),
            4 => format!(
                "({}) {} {}",
                self.index(d, trips),
                d.of(&["/", "//"]),
                d.of(&["2", "3", "4"])
            ),
            5 | 11 => format!("load {buffer}[{}]", self.index(d, trips)),
            6 => format!(
                "{} ? {} : {}",
                self.test(d, trips, values),
                d.name(values),
                d.name(values)
            ),
            7 => format!("maximum({}, {})", d.name(values), d.name(values)),
            8 => format!("exp({})", d.name(values)),
            _ => {
                let by = d.of(&["*", "+", "-", "*"]);
                format!("{} {by} {}", d.name(values), d.name(values))
            }
        };
        self.line(depth, &format!("{name} = {text}"));
        values.push(name);
    }

    fn range(&self, d: &mut Drawn, trips: &[String]) -> String {
        let last = match self.sized {
            true => d.of(&["N", "N", "M", "4", "N + 1", "N - 1"]),
            false => d.of(&["4", "4", "5", "3", "2", "1"]),
        };
        match (trips.is_empty(), d.below(8)) {
            (false, 0) => format!("{}..{last}", d.name(trips)),
            (false, 1) => format!("0..{} + 1", d.name(trips)),
            (false, 2) => format!("{} % 2..{last}", d.name(trips)),
            (_, 3) => format!("1..{last}"),
            _ => format!("0..{last}"),
        }
    }

    /// A loop that folds, and the name it folds into.
    fn fold(&mut self, d: &mut Drawn, trips: &[String], values: &[String]) -> String {
        let (depth, trip, name) = (trips.len(), self.trip(d, trips), self.fresh("s"));
        let started = !values.is_empty() && d.one_in(5);
        if started {
            let from = d.name(values);
            self.line(depth, &format!("{name} = copy({from})"));
        }
        let going_on = if started { " seed=false" } else { "" };
        let range = self.range(d, trips);
        self.line(depth, &format!("for {trip} in {range}{going_on}:"));
        let trips = [trips, std::slice::from_ref(&trip)].concat();
        let mut values = values.to_vec();
        // A trip may read what the trips ahead of it left.
        if d.one_in(6) {
            values.push(name.clone());
        }
        (0..1 + d.below(2)).for_each(|_| self.value(d, &trips, &mut values));
        if trips.len() < 3 && d.one_in(2) {
            let within = self.fold(d, &trips, &values);
            values.push(within);
        }
        if d.one_in(2) {
            self.value(d, &trips, &mut values);
        }
        let (op, term) = (d.of(&["add", "maximum", "add", "multiply"]), &values);
        let term = &term[term.len() - 1 - d.below(term.len().min(2))];
        self.line(
            depth + 1,
            &format!("{name} <- {op}({name}, {term}) over {trip}"),
        );
        name
    }

    fn store(&mut self, d: &mut Drawn, trips: &[String], values: &[String]) {
        let mut depth = trips.len();
        let value = values.last().expect("a value").clone();
        let mut place = trips.join(", ");
        if d.one_in(3) {
            place = self.fresh("k");
            let at = self.index(d, trips);
            self.line(depth, &format!("i32 {place} = load K[{at}]"));
            place += d.of(&["", "", " + 1", " + 2"]);
        } else if d.one_in(3) {
            let at = self.index(d, trips);
            place = match d.one_in(3) {
                true => at,
                false => format!("{place}, {at}"),
            };
        }
        let place = if place.is_empty() {
            "0"
        } else {
            place.trim_start_matches(", ")
        };
        if d.one_in(5) {
            let test = self.test(d, trips, values);
            self.line(depth, &format!("if {test}:"));
            depth += 1;
        }
        // Mostly a buffer of its own, and sometimes that of the store ahead.
        self.stores += usize::from(self.stores == 0 || d.below(3) > 0);
        self.line(depth, &format!("O{}[{place}] = {value}", self.stores));
    }

    fn drawn(d: &mut Drawn) -> String {
        let mut nest = Nest {
            sized: d.one_in(2),
            ..Nest::default()
        };
        nest.out += &match d.one_in(2) {
            true => {
                let (x, y) = (d.of(&["p", "k", "p + k"]), d.of(&["p", "k", "min(p, k)"]));
                let op = d.of(&["add", "maximum"]);
                format!(
                    "sub f(p in 0..20) -> s:\n  for k in 0..4:\n    x = load X[{x}]\n    y = load Y[{y}]\n    v = x * y\n    s <- {op}(s, v) over k\n"
                )
            }
            false => "sub f(p in 0..20) -> z:\n  x = load X[p]\n  y = load Y[p + 1]\n  z = x - y\n"
                .to_string(),
        };
        for _ in 0..1 + d.below(2) {
            let (mut trips, mut values) = (Vec::new(), Vec::new());
            for _ in 0..d.below(3) {
                let (range, trip) = (nest.range(d, &trips), nest.trip(d, &trips));
                nest.line(trips.len(), &format!("for {trip} in {range}:"));
                trips.push(trip);
                if d.one_in(4) {
                    nest.value(d, &trips, &mut values);
                }
            }
            nest.value(d, &trips, &mut values);
            if d.one_in(2) || trips.is_empty() {
                let folded = nest.fold(d, &trips, &values);
                values.push(folded);
            }
            if d.one_in(3) {
                nest.value(d, &trips, &mut values);
            }
            (0..1 + d.below(3) / 2).for_each(|_| nest.store(d, &trips, &values));
        }
        if nest.sized {
            nest.out += "w = load W[N, M]\nQ[0] = w\n";
        }
        nest.out
    }
}

type Held = HashMap<Name, i64>;

/// A run of the statements in the order written, on small whole numbers. A sum, a difference and a product wrap, which
/// keeps their laws.
struct Plain<'a> {
    draw: u64,
    label: &'a dyn Fn(Name) -> u64,
    sizes: Held,
    stored: BTreeMap<(u64, Vec<i64>), i64>,
    left: u64,
}

/// Whether `e` spells no float: the names of an index and of a test of these kernels are whole numbers.
fn is_whole(e: &Expression) -> bool {
    match &**e {
        Expr::Literal(literal) => !matches!(literal.value, crate::expr::Num::Float(_)),
        _ => e.children().iter().all(is_whole),
    }
}

impl Plain<'_> {
    /// A number of an index, a bound or a test.
    fn eval(&self, e: &Expression, held: &Held) -> Result<i64> {
        self.eval_in(e, held, false)
    }

    /// The number `e` is, where a statement `computes` it: a quotient of whole numbers is a float there.
    fn eval_in(&self, e: &Expression, held: &Held, computes: bool) -> Result<i64> {
        use Operation as O;
        match &**e {
            Expr::Var(name) => held
                .get(name)
                .copied()
                .ok_or_else(|| Error::Value(format!("no value: {name}"))),
            Expr::Literal(literal) => match literal.value.as_f64() {
                number if number.fract() != 0.0 => Err(Error::Value("a float".into())),
                number => Ok(number as i64),
            },
            Expr::Ternary(test, yes, no) => match self.eval_in(test, held, false)? {
                0 => self.eval_in(no, held, computes),
                _ => self.eval_in(yes, held, computes),
            },
            Expr::Apply(op, operands) => {
                let computes = computes && !op.known().is_some_and(O::is_comparison);
                let given = operands.iter().map(|of| self.eval_in(of, held, computes));
                let given: Vec<i64> = given.collect::<Result<_>>()?;
                match (op.known(), given.as_slice()) {
                    (Some(O::Add), [x, y]) => Ok(x.wrapping_add(*y)),
                    (Some(O::Subtract), [x, y]) => Ok(x.wrapping_sub(*y)),
                    (Some(O::Multiply), [x, y]) => Ok(x.wrapping_mul(*y)),
                    // The key knows one value of it.
                    (Some(O::Exp), [0]) => Ok(1),
                    (Some(O::Exp), [x]) => Ok((mix(1, &[*x as u64]) % 97) as i64),
                    (_, [x]) if op.copies() => Ok(*x),
                    (Some(O::Divide), given) if !computes && operands.iter().all(is_whole) => {
                        let whole = O::FloorDivide.on_whole(given)?;
                        whole.ok_or_else(|| Error::Value("no whole quotient".into()))
                    }
                    // A float, which this run does not hold.
                    (Some(O::Divide), _) => Err(Error::Value("a float quotient".into())),
                    (Some(op), _) => match op.on_whole(&given)? {
                        Some(value) => Ok(value),
                        None => Err(Error::Value(format!("no number: {}", op.text()))),
                    },
                    _ => Err(Error::Value("an operation of no name".into())),
                }
            }
            _ => Err(Error::Value("no number".into())),
        }
    }

    fn places(&self, index: &[Expression], held: &Held) -> Result<Vec<i64>> {
        index.iter().map(|at| self.eval(at, held)).collect()
    }

    fn folded(op: &crate::elementwise::ElementwiseOp, held: i64, term: i64) -> i64 {
        match op.known() {
            Some(Operation::Add) => held.wrapping_add(term),
            Some(Operation::Multiply) => held.wrapping_mul(term),
            _ => held.max(term),
        }
    }

    fn body(&mut self, body: &Body, held: &mut Held, walk: Option<&Subroutine>) -> Result<()> {
        for stmt in body.stmts() {
            self.left =
                (self.left.checked_sub(1)).ok_or_else(|| Error::Value("too long".into()))?;
            let within = |held: &mut Held, inner: Held, body: &Body| {
                let crossing = body.escaping_states();
                held.extend(
                    inner
                        .into_iter()
                        .filter(|(name, _)| crossing.contains(name)),
                );
            };
            match &**stmt {
                Statement::Loop(l) => {
                    if l.seed {
                        for stmt in l.body.iter_stmts().iter().rev() {
                            if let Statement::Accum(accum) = &**stmt
                                && l.body.escaping_states().contains(&accum.name)
                            {
                                let start = accum.op.seed().unwrap_or(0.0).max(-1e15) as i64;
                                held.insert(accum.name, start);
                            }
                        }
                    }
                    let (first, last) = match &l.range {
                        Some((first, last)) => (self.eval(first, held)?, self.eval(last, held)?),
                        None => (0, self.eval(&l.axis.extent.expression, held)?),
                    };
                    for trip in first..last {
                        let mut inner = held.clone();
                        inner.insert(l.axis.name, trip);
                        self.body(&l.body, &mut inner, walk)?;
                        within(held, inner, &l.body);
                    }
                }
                Statement::Cond(cond) => {
                    let body = match self.eval(&cond.cond, held)? {
                        0 => &cond.else_body,
                        _ => &cond.body,
                    };
                    let mut inner = held.clone();
                    self.body(body, &mut inner, walk)?;
                    within(held, inner, body);
                }
                Statement::Load(load) => {
                    let mut words = vec![(self.label)(load.input)];
                    words.extend(self.places(&load.index, held)?.iter().map(|at| *at as u64));
                    let drawn = (mix(self.draw, &words) % 6) as i64;
                    let whole = load.dtype == Some(DType::I32);
                    held.insert(load.names[0], if whole { drawn } else { drawn - 2 });
                }
                Statement::Assign(assign) => {
                    let value = self.eval_in(&assign.value, held, true)?;
                    held.insert(assign.name, value);
                }
                Statement::Accum(accum) => {
                    let term = self.eval_in(&accum.value, held, true)?;
                    let from = held.get(&accum.base.unwrap_or(accum.name)).copied();
                    let from = from.ok_or_else(|| Error::Value("no start".into()))?;
                    held.insert(accum.name, Self::folded(&accum.op, from, term));
                }
                Statement::Write(write) => {
                    let place = self.places(&write.index, held)?;
                    let value = held.get(&write.values[0]).copied();
                    let value = value.ok_or_else(|| Error::Value("no value".into()))?;
                    self.stored
                        .insert(((self.label)(write.output), place), value);
                }
                Statement::Call(call) => {
                    let place = self.places(&call.args, held)?;
                    let walk = call.recur.as_ref().map(|recur| &*recur.0).or(walk);
                    let value = self.call(&call.target.0, &place, walk)?;
                    held.insert(call.name, value);
                }
                Statement::Recur(recur) => {
                    let place = self.places(&recur.args, held)?;
                    let walk = walk.ok_or_else(|| Error::Value("no recurrence".into()))?;
                    let value = self.call(walk, &place, None)?;
                    held.insert(recur.name, value);
                }
                _ => return Err(Error::Value("a statement of another kind".into())),
            }
        }
        Ok(())
    }

    fn call(&mut self, sub: &Subroutine, place: &[i64], walk: Option<&Subroutine>) -> Result<i64> {
        match &sub.seed {
            Some(Seed::Value(seed)) if place[0] < 0 => return self.call(seed, &place[1..], None),
            Some(Seed::Number(number)) if place[0] < 0 => return Ok(number.value.as_f64() as i64),
            _ => {}
        }
        let walk = if sub.seed.is_some() { Some(sub) } else { walk };
        let mut held = self.sizes.clone();
        held.extend(sub.params().into_iter().zip(place.iter().copied()));
        self.body(&sub.body, &mut held, walk)?;
        (held.get(&sub.result).copied()).ok_or_else(|| Error::Value("no result".into()))
    }
}

/// A number of a [`Rounded`] run, exact, with its type and, where an operation at f16 made it, the operands of the chain it
/// is behind: whether a product, and each of them.
#[derive(Clone)]
struct Number {
    exact: Q,
    ty: DType,
    chain: Option<(bool, Vec<Q>)>,
}

/// A third judge: sums and products run on real numbers of the types that a kernel states, each rounded to the nearest where
/// its type rounds. Two groupings of a chain at f16 are one kernel by law though their numbers differ, so such a chain is
/// computed in the order of its operands' sizes. A number at f32 is exact, as it is to the key. It covers a kernel of
/// loops, loads, sums, products and copies alone.
struct Rounded<'a> {
    draw: u64,
    label: &'a dyn Fn(Name) -> u64,
    buffers: &'a Buffers,
    stored: Numbers,
}

/// `exact` at `ty`: the nearest number that has the digits of the type, the even one of two.
fn nearest(exact: &Q, ty: DType) -> Q {
    let digits = match ty {
        DType::F16 => 11,
        DType::BF16 => 8,
        _ => return exact.clone(),
    };
    if exact.is_zero() {
        return exact.clone();
    }
    // One unit in the last place. No number here is near the ends of its type.
    let unit = Q::float(2f64.powi(exact.as_float().abs().log2().floor() as i32 + 1 - digits));
    let many = exact / &unit;
    let (low, half) = (many.floor(), Q::float(0.5));
    let left = &many + &-&low;
    let up = left > half || (left == half && !(&low * &half).is_whole());
    &(if up { &low + &Q::ONE } else { low }) * &unit
}

impl Rounded<'_> {
    fn operated(product: bool, one: &Number, other: &Number, stated: Option<DType>) -> Number {
        let of = |x: &Q, y: &Q| if product { x * y } else { x + y };
        let narrow = |ty: DType| ty == DType::F16;
        if !(narrow(one.ty) && narrow(other.ty) && stated.is_none_or(narrow)) {
            let exact = of(&one.exact, &other.exact);
            return Number {
                exact,
                ty: DType::F32,
                chain: None,
            };
        }
        let mut operands = Vec::new();
        for side in [one, other] {
            match &side.chain {
                Some((held, of)) if *held == product => operands.extend(of.iter().cloned()),
                _ => operands.push(side.exact.clone()),
            }
        }
        operands.sort();
        let steps = operands[1..].iter();
        let exact = steps.fold(operands[0].clone(), |held, next| {
            nearest(&of(&held, next), DType::F16)
        });
        Number {
            exact,
            ty: DType::F16,
            chain: Some((product, operands)),
        }
    }

    fn converted(number: Number, to: DType) -> Number {
        match number.ty == to {
            true => number,
            false => Number {
                exact: nearest(&number.exact, to),
                ty: to,
                chain: None,
            },
        }
    }

    fn eval(e: &Expression, held: &HashMap<Name, Number>, stated: Option<DType>) -> Option<Number> {
        match &**e {
            Expr::Var(name) => held.get(name).cloned(),
            Expr::Apply(op, operands) => match (op.known(), &operands[..]) {
                (_, [one]) if op.copies() => Self::eval(one, held, None),
                (Some(op @ (Operation::Add | Operation::Multiply)), [one, other]) => {
                    let (one, other) =
                        (Self::eval(one, held, None)?, Self::eval(other, held, None)?);
                    Some(Self::operated(
                        op == Operation::Multiply,
                        &one,
                        &other,
                        stated,
                    ))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn body(&mut self, body: &Body, trips: &Held, held: &mut HashMap<Name, Number>) -> Option<()> {
        let places = |index: &[Expression]| -> Option<Vec<i64>> {
            let place = |at: &Expression| match &**at {
                Expr::Var(name) => trips.get(name).copied(),
                _ => at.int_literal(),
            };
            index.iter().map(place).collect()
        };
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Loop(l) if l.range.is_none() => {
                    for trip in 0..l.axis.extent.expression.int_literal()? {
                        let mut within = trips.clone();
                        within.insert(l.axis.name, trip);
                        self.body(&l.body, &within, held)?;
                    }
                    // What it folds is started again at the next trip of the loop around it.
                }
                Statement::Load(load) => {
                    let mut words = vec![self.draw, (self.label)(load.input)];
                    words.extend(places(&load.index)?.iter().map(|at| *at as u64));
                    let declared = self.buffers.get(&load.input).copied();
                    let ty = load.dtype.or(declared).unwrap_or(DType::F32);
                    let digits = match ty {
                        DType::F32 => 23,
                        DType::F16 => 10,
                        DType::BF16 => 7,
                        _ => return None,
                    };
                    let part = (mix(3, &words) % (1 << digits)) as f64 / (1u64 << digits) as f64;
                    let exact = Q::float(1.0 + part);
                    held.insert(
                        load.names[0],
                        Number {
                            exact,
                            ty,
                            chain: None,
                        },
                    );
                }
                Statement::Assign(assign) => {
                    // A square that states no type is at f32, for it may pass what a half holds.
                    let square = matches!(assign.value.operation(), Some((Operation::Multiply, [one, other])) if one == other);
                    let stated = assign.dtype.or(square.then_some(DType::F32));
                    let value = Self::eval(&assign.value, held, stated)?;
                    let ty = assign.dtype.unwrap_or(value.ty);
                    held.insert(assign.name, Self::converted(value, ty));
                }
                Statement::Accum(accum) => {
                    let term = Self::eval(&accum.value, held, None)?;
                    let product = match accum.op.known() {
                        Some(Operation::Add) => false,
                        Some(Operation::Multiply) => true,
                        _ => return None,
                    };
                    let ty = accum.dtype.unwrap_or(DType::F32);
                    let first = accum.axes.iter().all(|axis| trips.get(axis) == Some(&0));
                    let value = match held.get(&accum.name).filter(|_| !first) {
                        Some(from) => Self::operated(product, from, &term, Some(ty)),
                        None => term,
                    };
                    held.insert(accum.name, Self::converted(value, ty));
                }
                Statement::Write(write) => {
                    let place = ((self.label)(write.output), places(&write.index)?);
                    self.stored
                        .insert(place, held.get(&write.values[0])?.exact.clone());
                }
                _ => return None,
            }
        }
        Some(())
    }
}

/// What each cell of each buffer holds.
type Numbers = BTreeMap<(u64, Vec<i64>), Q>;

/// What a kernel stores by [`Rounded`] at a few draws. Nothing where it does not cover the kernel.
fn rounded(body: &Body, found: &Labelled) -> Option<Vec<Numbers>> {
    let (label, buffers) = (label(found), declared(body));
    let draws = (0..6).map(|draw| {
        let mut run = Rounded {
            draw,
            label: &label,
            buffers: &buffers,
            stored: BTreeMap::new(),
        };
        run.body(body, &Held::new(), &mut HashMap::new())?;
        Some(run.stored)
    });
    draws.collect()
}

/// The type of each buffer: the one that a load of `body` states, or where none does what its name ends in, `h` for a half
/// and `b` for a brain float.
fn declared(body: &Body) -> Buffers {
    let stmts = body.iter_stmts();
    let loads = stmts.iter().filter_map(|stmt| match &**stmt {
        Statement::Load(load) => {
            let named = match load.input.chars().last() {
                Some('h') => Some(DType::F16),
                Some('b') => Some(DType::BF16),
                _ => None,
            };
            Some((load.input, load.dtype.or(named)?))
        }
        _ => None,
    });
    loads.collect()
}

/// The label of a buffer or a size, as the key of its kernel matches it.
fn label(found: &Labelled) -> impl Fn(Name) -> u64 + '_ {
    |buffer| {
        let held = found.buffers.iter().find(|(name, _)| *name == buffer);
        held.and_then(|(_, label)| *label)
            .unwrap_or_else(|| by_name(buffer))
    }
}

/// What a kernel stores by [`Plain`] at a few small sizes and draws, its buffers and sizes told as its key matches them.
/// Nothing where it does not cover the kernel.
fn plain(body: &Body, found: &Labelled) -> Vec<Option<u128>> {
    const SIZES: [[i64; 2]; 7] = [[3, 4], [1, 1], [2, 1], [1, 2], [5, 2], [2, 5], [6, 5]];
    let label = label(found);
    let rows = if found.sizes.is_empty() {
        &SIZES[..1]
    } else {
        &SIZES
    };
    let told = rows.iter().flat_map(|row| {
        let sizes = (found.sizes.iter().enumerate()).map(|(at, size)| (*size, row[at % 2]));
        let sizes: Held = sizes.collect();
        let label = &label;
        (0..4).map(move |draw| {
            let mut run = Plain {
                draw,
                label,
                sizes: sizes.clone(),
                stored: BTreeMap::new(),
                left: LIMIT,
            };
            run.body(body, &mut sizes.clone(), None).ok()?;
            let cell = |((buffer, place), value): (&(u64, Vec<i64>), &i64)| {
                let mut words = vec![*buffer, *value as u64];
                words.extend(place.iter().map(|at| *at as u64));
                u128::from(mix(2, &words))
            };
            Some(run.stored.iter().map(cell).sum::<u128>())
        })
    });
    told.collect()
}

/// What the judges say of two kernels with one key.
#[derive(Default)]
struct Verdict {
    /// Whether a judge covers both.
    compared: bool,
    /// Whether a judge tells them apart.
    wrong: bool,
    /// Whether a run that takes no side of a test tells them apart where the judges do not. That is no fault: such a run holds
    /// fewer laws than a choice has.
    doubted: bool,
    /// How the runs over every cell were taken.
    taken: Vec<Taken>,
}

/// The judges on two kernels with one key: the runs over every cell at three rows of the sizes, [`Plain`] and [`Rounded`].
fn judged(kernels: [(&Body, &Labelled); 2]) -> Verdict {
    let buffers = kernels.map(|(body, _)| declared(body));
    let mut verdict = Verdict::default();
    let few = |found: &Labelled| if found.sizes.is_empty() { 1 } else { 3 };
    let labels = kernels.map(|(_, found)| label(found));
    // A kernel with no size says one thing at every row, and one with sizes may still be the same kernel.
    for row in 0..few(kernels[0].1).min(few(kernels[1].1)) {
        let of = |at: usize| {
            let (body, found) = kernels[at];
            let label: &dyn Fn(Name) -> u64 = &labels[at];
            let kernel = Kernel::of(body, &buffers[at], LIMIT, Cells::Every);
            (kernel, label, &found.sizes[..])
        };
        if let Ok((same, taken, no_side)) = agree_at_row([of(0), of(1)], row) {
            verdict.compared = true;
            verdict.wrong |= !same;
            verdict.doubted |= !no_side;
            verdict.taken.push(taken);
        }
    }
    let [one, other] = kernels.map(|(body, found)| plain(body, found));
    for (one, other) in one
        .iter()
        .zip(&other)
        .filter_map(|(one, other)| one.zip(*other))
    {
        verdict.compared = true;
        verdict.wrong |= one != other;
    }
    if let [Some(one), Some(other)] = kernels.map(|(body, found)| rounded(body, found)) {
        verdict.compared = true;
        verdict.wrong |= one != other;
    }
    verdict.doubted &= !verdict.wrong;
    verdict
}

/// Searches `count` kernels of `write`, with a loop of at most `whole` trips run whole. Two kernels with one key and two
/// answers fail it.
fn searched(what: &str, write: fn(&mut Drawn) -> String, seed: u64, count: usize, whole: i64) {
    let mut drawn = Drawn {
        state: mix(seed, &[2]),
        held: Vec::new(),
        at: 0,
    };
    type Known = (String, Body, Labelled);
    let mut first: HashMap<u128, Known> = HashMap::new();
    let (mut told, mut shared, mut compared) = (0, 0, 0);
    let mut wrong: Vec<(String, String)> = Vec::new();
    let mut doubted: Vec<(String, String)> = Vec::new();
    let mut taken: BTreeMap<Taken, usize> = BTreeMap::new();
    let mut lost: Vec<String> = Vec::new();
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let mut met: HashSet<String> = HashSet::new();
    for text in (0..count.div_ceil(6)).flat_map(|_| drawn.family(write, 5)) {
        if !met.insert(text.clone()) {
            continue;
        }
        let body = parse_body(&text).unwrap_or_else(|why| panic!("{why}:\n{text}"));
        let buffers = declared(&body);
        let kernel = Kernel {
            whole,
            ..Kernel::of(&body, &buffers, LIMIT, Cells::Free)
        };
        let found = match labelled(kernel) {
            Ok(found) => found,
            Err(Error::NotTold(why)) => {
                *refused.entry(why).or_default() += 1;
                continue;
            }
            Err(why) => panic!("{why}:\n{text}"),
        };
        told += 1;
        let key = found.found.key;
        // Two buffers and two sizes under each other's names are the same kernel: asked of one kernel in four.
        if told % 4 == 1 {
            let swapped = text.chars().map(|letter| match letter {
                'X' => 'Y',
                'Y' => 'X',
                'N' => 'M',
                'M' => 'N',
                other => other,
            });
            let body = parse_body(&swapped.collect::<String>()).unwrap();
            let buffers = declared(&body);
            let renamed = labelled(Kernel {
                body: &body,
                buffers: &buffers,
                ..kernel
            });
            if renamed.map_or(true, |other| other.text != found.text) {
                lost.push(text.clone());
            }
        }
        let Some((other, held, labels)) = first.get(&key) else {
            first.insert(key, (text, body, found));
            continue;
        };
        shared += 1;
        let verdict = judged([(held, labels), (&body, &found)]);
        compared += usize::from(verdict.compared);
        for how in verdict.taken {
            *taken.entry(how).or_default() += 1;
        }
        if verdict.wrong {
            wrong.push((other.clone(), text));
        } else if verdict.doubted {
            doubted.push((other.clone(), text));
        }
    }
    println!(
        "{what}, seed {seed}, whole {whole}: {} kernels, {told} with a key, {} keys, {shared} with the key of another text, {compared} compared",
        met.len(),
        first.len()
    );
    println!(
        "  runs over every cell: {taken:?}; {} pairs that a run with no side tells apart",
        doubted.len()
    );
    doubted.sort_by_key(|(one, other)| one.len() + other.len());
    for (one, other) in doubted.iter().take(2) {
        println!("  told apart with no side:\n{one}and\n{other}");
    }
    for (why, count) in &refused {
        println!("  {count} refused: {why}");
    }
    wrong.sort_by_key(|(one, other)| one.len() + other.len());
    let few = wrong.iter().take(4);
    let few: Vec<String> = few
        .map(|(one, other)| format!("{one}and\n{other}"))
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: {} pairs of two kernels with one key:\n{}",
        wrong.len(),
        few.join("\n")
    );
    lost.sort_by_key(String::len);
    assert!(
        lost.is_empty(),
        "{what}: {} keys that follow a name:\n{}",
        lost.len(),
        lost[..lost.len().min(4)].join("\n")
    );
    assert!(compared > 0, "{what}: nothing compared");
}

/// The seeds and the number of kernels for each: a few here, and what the environment says for a run by hand.
fn all_searched(what: &str, write: fn(&mut Drawn) -> String, count: usize) {
    let asked = |name: &str, few: usize| {
        let said = std::env::var(name).ok();
        said.map_or(few, |said| said.parse().expect("a number"))
    };
    for seed in 0..asked("KEY_SEARCH_SEEDS", 2) as u64 {
        let whole = if seed % 2 == 0 { 1 } else { 3 };
        searched(what, write, seed, asked("KEY_SEARCH", count), whole);
    }
}

/// A fold over numbers with choices by its trip, in its value and in an index: as one loop or as two, from nought or from a
/// trip around, and with a store or a second fold in the loop or in one of its own.
fn choices(d: &mut Drawn) -> String {
    fn test(d: &mut Drawn) -> String {
        let by = d.of(&["0", "1", "2", "3", "5", "6"]);
        match d.below(8) {
            0..=2 => format!("k < {by}"),
            3 => format!("k >= {by}"),
            4 => format!("k == {by}"),
            5 => format!("a < {}", d.of(&["1", "2"])),
            6 => format!("(k < 3 ? k : {}) < {by}", d.of(&["0", "a"])),
            _ => "5 - k < 2".to_string(),
        }
    }
    fn place(d: &mut Drawn, depth: usize) -> String {
        if depth == 0 || d.one_in(3) {
            return d
                .of(&["k", "k", "5 - k", "0", "a", "k // 2", "k % 2"])
                .to_string();
        }
        let test = test(d);
        format!(
            "({test} ? {} : {})",
            place(d, depth - 1),
            place(d, depth - 1)
        )
    }
    fn value(d: &mut Drawn, depth: usize) -> String {
        if depth == 0 || d.one_in(4) {
            return d.of(&["x", "x", "y", "z", "0.0"]).to_string();
        }
        let one = value(d, depth - 1);
        match d.below(5) {
            0..=2 => {
                // Every other test asks something of a loaded value, so that two in each other often do.
                let test = match d.one_in(2) {
                    true => {
                        // Or whether a value is nought, beside another test.
                        let tests = ["x < y", "x == y", "y < z", "x < z", "x && y", "y < z || x"];
                        d.of(&tests).to_string()
                    }
                    false => test(d),
                };
                format!("({test} ? {one} : {})", value(d, depth - 1))
            }
            3 => format!("({one} * {})", d.of(&["y", "z"])),
            _ => format!("({one} + {})", d.of(&["x", "z"])),
        }
    }
    let op = d.of(&["add", "add", "add", "maximum"]);
    let (first, second) = (value(d, 2), value(d, 2));
    let at = place(d, 2);
    let fold = |term: &str| {
        format!(
            "    x = load X[a, {at}]\n    y = load Y[k]\n    z = load Z[a]\n    v = {term}\n    s <- {op}(s, v) over k\n"
        )
    };
    let beside = d.of(&[
        "",
        "    p = load P[k // 2]\n    t <- add(t, p) over k\n",
        "    p = load P[k // 2]\n    Q[a, k] = p\n",
        "    t <- add(t, s) over k\n",
    ]);
    let last = if beside.contains("t <-") {
        "w = s * t"
    } else {
        "w = copy(s)"
    };
    let loops = match d.below(5) {
        0 | 1 => format!("  for k in 0..6:\n{}{beside}", fold(&first)),
        2 if !beside.contains("(t, s)") => {
            let own = if beside.is_empty() {
                ""
            } else {
                "  for k in 0..6:\n"
            };
            format!("  for k in 0..6:\n{}{own}{beside}", fold(&first))
        }
        3 => {
            let start = d.of(&["6 * a", "2 * a", "a"]);
            format!("  for k in {start}..{start} + 6:\n{}{beside}", fold(&first))
        }
        _ => {
            let cut = d.of(&["1", "2", "3", "5"]);
            format!(
                "  for k in 0..{cut}:\n{}  for k in {cut}..6 seed=false:\n{}  t = load P[a]\n",
                fold(&first),
                fold(&second)
            )
        }
    };
    format!("for a in 0..4:\n{loops}  {last}\n  O[a] = w\n")
}

#[test]
fn no_two_folds_with_a_choice_by_the_trip_have_one_key() {
    all_searched("choices", choices, 1_600);
}

/// A choice by "and" and "or" of tests and of loaded values, and no fold. There are few kernels so small, so two that say
/// nearly the same are both drawn.
fn truths(d: &mut Drawn) -> String {
    fn value(d: &mut Drawn, depth: usize) -> String {
        if depth == 0 || d.one_in(4) {
            return d.of(&["x", "y", "z", "0.0"]).to_string();
        }
        let (one, by) = (value(d, depth - 1), d.of(&["x", "y"]));
        match d.below(4) {
            0 => format!("({one} * {by})"),
            1 => format!("({one} + {by})"),
            _ => {
                let test = d.of(&["x < y", "x && y", "x || y", "x < y && x", "x < y || x"]);
                format!("({test} ? {one} : {})", value(d, depth - 1))
            }
        }
    }
    format!(
        "for a in 0..4:\n  x = load X[a]\n  y = load Y[a]\n  z = load Z[a]\n  v = {}\n  O[a] = v\n",
        value(d, 2)
    )
}

#[test]
fn no_two_choices_by_a_loaded_value_have_one_key() {
    all_searched("truths", truths, 600);
}

/// Sums and products at three float types, with conversions between them, and a sum over a loop among them.
fn types(d: &mut Drawn) -> String {
    let kinds = ["f16", "f16", "bf16", "f32"];
    let main = d.of(&kinds);
    let ty = |d: &mut Drawn| if d.one_in(3) { d.of(&kinds) } else { main };
    let mut out = "for i in 0..4:\n".to_string();
    for (name, buffer) in [("x", "X"), ("y", "Y"), ("z", "Z")] {
        // A load may leave its type to the buffer.
        out += &match (ty(d), d.one_in(3)) {
            ("f16", true) => format!("  {name} = load {buffer}h[i]\n"),
            ("bf16", true) => format!("  {name} = load {buffer}b[i]\n"),
            (kind, _) => format!("  {kind} {name} = load {buffer}[i]\n"),
        };
    }
    let mut names = vec!["x", "y", "z"];
    if d.one_in(2) {
        let stated = d.of(&["", "", "f16 ", "f32 "]);
        out += &format!(
            "  for k in 0..{}:\n    {} h = load H[i, k]\n    {stated}s <- {}(s, h) over k\n",
            d.of(&["2", "4", "5"]),
            ty(d),
            d.of(&["add", "add", "multiply"])
        );
        names.push("s");
    }
    let op = d.of(&["*", "+"]);
    let mut last = if d.one_in(2) {
        names[names.len() - 1]
    } else {
        d.of(&names)
    };
    for made in ["u", "v", "w", "r"].into_iter().take(1 + d.below(4)) {
        // So may a line, to what it computes.
        let kind = match d.one_in(3) {
            true => String::new(),
            false => format!("{} ", ty(d)),
        };
        // Most lines go on with the line ahead, so that chains are long.
        let (one, other) = (if d.one_in(4) { d.of(&names) } else { last }, d.of(&names));
        // A value often goes with itself.
        let other = if d.one_in(3) { one } else { other };
        out += &match d.below(4) {
            0 => format!("  {kind}{made} = copy({one})\n"),
            1 => format!("  {kind}{made} = {one} {} {other}\n", d.of(&["*", "+"])),
            _ => format!("  {kind}{made} = {one} {op} {other}\n"),
        };
        names.push(made);
        last = made;
    }
    format!("{out}  O[i] = {last}\n")
}

#[test]
fn no_two_chains_at_narrow_types_have_one_key() {
    all_searched("types", types, 2_400);
}

#[test]
fn no_two_recurrences_have_one_key() {
    all_searched("recurrences", recurrence, 1_200);
}

#[test]
fn no_two_kernels_with_a_test_of_trips_and_sizes_have_one_key() {
    all_searched("tests", bounded, 1_800);
}

#[test]
fn no_two_folds_of_two_loops_have_one_key() {
    all_searched("folds", one_fold, 2_000);
}

#[test]
fn no_two_nests_have_one_key() {
    all_searched("nests", Nest::drawn, 1_600);
}

#[test]
fn no_two_kernels_with_two_stores_have_one_key() {
    all_searched("stores", stores, 4_000);
}
