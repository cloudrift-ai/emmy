//! What the reading shares and what it leaves apart. Every body it returns is held to the same guards ([`guarded`]).

use std::collections::{BTreeMap, HashMap};

use super::loops_shared;
use crate::Name;
use crate::body::Body;
use crate::expr::Num;
use crate::fingerprint::{Buffers, Cells, Kernel, by_name, fingerprint_of, key};
use crate::normalize::testing::{body, text};
use crate::statement::*;

/// The loops of `body` as text: a loop by its range over the loops around it by their depth, a store by its buffer and
/// a fold by its name, the statements of one trip in the order of their text. What stands in which loop, and nothing
/// of the order or of the names of the loops.
fn tree(body: &Body) -> String {
    fn lines(scope: &Body, around: &mut Vec<Name>) -> Vec<String> {
        let mut held: Vec<String> = Vec::new();
        for stmt in scope.stmts() {
            let pad = "  ".repeat(around.len());
            match &**stmt {
                Statement::Write(write) => held.push(format!("{pad}{}", write.output)),
                Statement::Accum(accum) => held.push(format!("{pad}{} <-", accum.name)),
                Statement::Loop(l) => {
                    let names: HashMap<Name, _> = (around.iter().enumerate())
                        .map(|(at, name)| (*name, crate::expr::Expression::var(&format!("d{at}"))))
                        .collect();
                    let walk = l.walk();
                    let end = |e: &crate::expr::Expression| e.substitute(&names).text();
                    let range = format!("{pad}for {}..{}:", end(&walk.start), end(&walk.end));
                    around.push(l.axis.name);
                    let inner = lines(&l.body, around);
                    around.pop();
                    held.push([vec![range], inner].concat().join("\n"));
                }
                other => {
                    for inner in other.nested() {
                        held.extend(lines(&inner, around));
                    }
                }
            }
        }
        held.sort();
        held
    }
    lines(body, &mut Vec::new()).join("\n")
}

/// How many times each buffer is stored to, trip by trip, whatever a test says.
fn stores(body: &Body) -> BTreeMap<Name, i64> {
    fn count(scope: &Body, at: &mut HashMap<Name, Num>, out: &mut BTreeMap<Name, i64>) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) => *out.entry(write.output).or_default() += 1,
                Statement::Loop(l) => {
                    let walk = l.walk();
                    let end = |e: &crate::expr::Expression| match e.eval(at).unwrap() {
                        Num::Int(end) => end,
                        other => panic!("{other:?}"),
                    };
                    for trip in end(&walk.start)..end(&walk.end) {
                        at.insert(l.axis.name, Num::Int(trip));
                        count(&l.body, at, out);
                    }
                }
                other => (other.nested().iter()).for_each(|inner| count(inner, at, out)),
            }
        }
    }
    let mut out = BTreeMap::new();
    count(body, &mut HashMap::new(), &mut out);
    out
}

/// The reading of `given`, held to what every reading owes: each name is bound where it is read (the reading answers
/// an error where one is not), the cells stored are as many for each buffer, every cell holds the value it held, by
/// the run over every cell, no name is two loops of two extents, and a second reading finds nothing more to share.
fn guarded(given: &Body) -> Body {
    let out = loops_shared(given).unwrap_or_else(|why| panic!("{why}\n{}", text(given)));
    let shown = || format!("{}\n--- read as\n{}", text(given), text(&out));
    assert_eq!(stores(given), stores(&out), "{}", shown());
    let run = |body: &Body| {
        let buffers = Buffers::new();
        fingerprint_of(
            Kernel::of(body, &buffers, 1_000_000, Cells::Every),
            &by_name,
        )
        .map(|found| (found.key, found.cells))
        .map_err(|why| why.to_string())
    };
    assert_eq!(run(given), run(&out), "{}", shown());
    let mut extents: HashMap<Name, String> = HashMap::new();
    for stmt in out.iter_stmts() {
        if let Statement::Loop(l) = &*stmt {
            let own = l.axis.extent.expression.text();
            let held = extents.entry(l.axis.name).or_insert(own.clone());
            assert_eq!(*held, own, "{}: {}", l.axis.name, shown());
        }
    }
    let again = loops_shared(&out).unwrap();
    assert_eq!(tree(&again), tree(&out), "{}", shown());
    out
}

/// A body and the loops it is read as; the same loops where nothing may be shared.
struct Held {
    what: &'static str,
    given: &'static str,
    read: &'static str,
    /// Whether the key of the body is another once its loops are shared.
    another_key: bool,
}

const SHARED: &[Held] = &[
    Held {
        what: "two folds over one range that read different operands are one loop with two states",
        given: "for i in 0..3:\n  for k in 0..12:\n    x = load X[i, k]\n    g = load G[k]\n    p = x * g\n    s <- add(s, p) over k\n  for m in 0..12:\n    y = load X[i, m]\n    u = load U[m]\n    q = y * u\n    t <- add(t, q) over m\n  o = s * t\n  O[i] = o",
        read: "for 0..3:\n  O\n  for 0..12:\n    s <-\n    t <-",
        another_key: false,
    },
    Held {
        what: "folds by two operations are one loop",
        given: "for k in 0..12:\n  x = load X[k]\n  s <- add(s, x) over k\nfor m in 0..12:\n  y = load Y[m]\n  t <- maximum(t, y) over m\no = s * t\nO[0] = o",
        read: "O\nfor 0..12:\n  s <-\n  t <-",
        another_key: false,
    },
    Held {
        what: "a fold and a store of one extent",
        given: "for k in 0..12:\n  x = load X[k]\n  s <- add(s, x) over k\nfor i in 0..12:\n  y = load Y[i]\n  O[i] = y\nP[0] = s",
        read: "P\nfor 0..12:\n  O\n  s <-",
        another_key: false,
    },
    Held {
        what: "two stores of one extent",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor j in 0..12:\n  y = load Y[j]\n  z = exp(y)\n  P[j] = z",
        read: "for 0..12:\n  O\n  P",
        another_key: false,
    },
    Held {
        what: "the nests of two outputs are one grid",
        given: "for i in 0..4:\n  for j in 0..12:\n    x = load X[i, j]\n    O[i, j] = x\nfor p in 0..4:\n  for q in 0..12:\n    y = load X[p, q]\n    z = exp(y)\n    P[p, q] = z",
        read: "for 0..4:\n  for 0..12:\n    O\n    P",
        another_key: false,
    },
    Held {
        what: "three loops are one",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor j in 0..12:\n  y = load Y[j]\n  P[j] = y\nfor k in 0..12:\n  z = load Z[k]\n  s <- add(s, z) over k\nQ[0] = s",
        read: "Q\nfor 0..12:\n  O\n  P\n  s <-",
        another_key: false,
    },
    Held {
        what: "stores with the same outer loop share it",
        given: "for i in 0..4:\n  for j in 0..12:\n    x = load X[i, j]\n    O[i, j] = x\nfor i in 0..4:\n  y = load Y[i]\n  P[i] = y",
        read: "for 0..4:\n  P\n  for 0..12:\n    O",
        another_key: false,
    },
    Held {
        what: "stores that walk one buffer in two orders share its loops: the loads tie them",
        given: "for i in 0..4:\n  for j in 0..12:\n    x = load A[i, j]\n    y = exp(x)\n    O[i, j] = y\nfor j in 0..12:\n  for i in 0..4:\n    x = load A[i, j]\n    y = tanh(x)\n    P[j, i] = y",
        read: "for 0..4:\n  for 0..12:\n    O\n    P",
        another_key: false,
    },
    Held {
        what: "a square walked in two orders is one square, by the ties and not by the extents",
        given: "for i in 0..12:\n  for j in 0..12:\n    x = load A[i, j]\n    y = exp(x)\n    O[i, j] = y\nfor q in 0..12:\n  for p in 0..12:\n    x = load O[p, q]\n    y = tanh(x)\n    P[q, p] = y",
        read: "for 0..12:\n  for 0..12:\n    O\n    P",
        another_key: false,
    },
    Held {
        what: "a loop two stores can share stands outside one that only one takes",
        given: "for i in 0..4:\n  for h in 0..3:\n    for j in 0..12:\n      x = load A[i, h, j]\n      O[i, h, j] = x\nfor i in 0..4:\n  for j in 0..12:\n    y = load B[i, j]\n    P[i, j] = y",
        read: "for 0..4:\n  for 0..12:\n    P\n    for 0..3:\n      O",
        another_key: false,
    },
    Held {
        what: "a loop is brought outside with the values ahead of it",
        given: "for h in 0..3:\n  for k in 0..5:\n    w = load W[h, k]\n    s <- add(s, w) over k\n  for i in 0..12:\n    x = load X[h, i]\n    v = x * s\n    O[i, h] = v\nfor i in 0..12:\n  y = load Y[i]\n  P[i] = y",
        read: "for 0..12:\n  P\n  for 0..3:\n    for 0..12:\n      O\n    for 0..5:\n      s <-",
        another_key: false,
    },
    Held {
        what: "the folds of two axes each are one nest with two states, whatever order each takes its axes in",
        given: "for k in 0..12:\n  for m in 0..5 seed=false:\n    x = load X[k, m]\n    s <- add(s, x) over k, m\nfor n in 0..5:\n  for l in 0..12 seed=false:\n    y = load X[l, n]\n    z = y * y\n    t <- add(t, z) over l, n\no = s * t\nO[0] = o",
        read: "O\nfor 0..12:\n  for 0..5:\n    s <-\n    t <-",
        another_key: false,
    },
    Held {
        what: "a store and the load of its cell in the same trip",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor i in 0..12:\n  y = load O[i]\n  z = exp(y)\n  P[i] = z",
        read: "for 0..12:\n  O\n  P",
        another_key: false,
    },
    Held {
        what: "a store and the load of the cell of an earlier trip",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor i in 1..12:\n  y = load O[i - 1]\n  P[i] = y\nfor j in 1..12:\n  z = load X[j]\n  Q[j] = z",
        read: "for 0..12:\n  O\nfor 1..12:\n  P\n  Q",
        another_key: false,
    },
    Held {
        what: "loops of as many trips from other starts",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor j in 2..14:\n  y = load Y[j]\n  P[j] = y",
        read: "for 0..12:\n  O\n  P",
        another_key: false,
    },
    Held {
        what: "a range that follows the loop around it",
        given: "for i in 0..4:\n  for j in 0..i + 1 of 4:\n    x = load X[i, j]\n    O[i, j] = x\nfor p in 0..4:\n  for q in 0..p + 1 of 4:\n    y = load Y[p, q]\n    P[p, q] = y",
        read: "for 0..4:\n  for 0..d0 + 1:\n    O\n    P",
        another_key: false,
    },
    Held {
        what: "a loop between two that share a loop goes behind the one it does not wait on",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor h in 0..5:\n  w = load W[h]\n  s <- add(s, w) over h\nfor j in 0..12:\n  y = load Y[j]\n  z = y * s\n  P[j] = z",
        read: "for 0..12:\n  O\n  P\nfor 0..5:\n  s <-",
        another_key: false,
    },
    Held {
        what: "the same names in two nests are two loops and two values",
        given: "for i in 0..4:\n  for k in 0..12:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\nfor i in 0..4:\n  for k in 0..12:\n    x = load Y[i, k]\n    s <- add(s, x) over k\n  P[i] = s",
        read: "for 0..4:\n  O\n  P\n  for 0..12:\n    s <-\n    s_1 <-",
        another_key: false,
    },
    Held {
        what: "a loop written in two parts",
        given: "for i in 0..5:\n  x = load X[i]\n  O[i] = x\nfor j in 0..7:\n  y = load X[j + 5]\n  O[j + 5] = y",
        read: "for 0..12:\n  O",
        another_key: false,
    },
    Held {
        what: "a loop written in ranges, and its last trip written out",
        given: "for i in 0..5 of 12:\n  x = load X[i]\n  O[i] = x\nfor j in 5..11 of 12:\n  y = load X[j]\n  O[j] = y\nz = load X[11]\nO[11] = z",
        read: "for 0..12:\n  O",
        another_key: false,
    },
    Held {
        what: "every trip written out",
        given: "x = load X[0]\nO[0] = x\ny = load X[1]\nO[1] = y\nz = load X[2]\nO[2] = z",
        read: "for 0..3:\n  O",
        another_key: false,
    },
    Held {
        what: "interleaved parts with a fold in each",
        given: "for i in 0..6:\n  for k in 0..5:\n    x = load X[2 * i, k]\n    s <- add(s, x) over k\n  O[2 * i] = s\nfor j in 0..6:\n  for m in 0..5:\n    y = load X[2 * j + 1, m]\n    t <- add(t, y) over m\n  O[2 * j + 1] = t",
        read: "for 0..12:\n  O\n  for 0..5:\n    s <-",
        another_key: false,
    },
    Held {
        what: "parts along the inner coordinate, under a loop each has of its own",
        given: "for i in 0..4:\n  for j in 0..5:\n    x = load X[i, j]\n    O[i, j] = x\nfor p in 0..4:\n  for q in 0..7:\n    y = load X[p, q + 5]\n    O[p, q + 5] = y",
        read: "for 0..4:\n  for 0..12:\n    O",
        another_key: false,
    },
    Held {
        what: "the loop of the parts is shared like any other",
        given: "for i in 0..5:\n  x = load X[i]\n  O[i] = x\nfor h in 0..12:\n  z = load Z[h]\n  P[h] = z\nfor j in 0..7:\n  y = load X[j + 5]\n  O[j + 5] = y",
        read: "for 0..12:\n  O\n  P",
        another_key: false,
    },
];

const APART: &[Held] = &[
    Held {
        what: "a loop that reads the total of the one ahead: the sum, then the division by it",
        given: "for k in 0..12:\n  x = load X[k]\n  s <- add(s, x) over k\nfor i in 0..12:\n  y = load X[i]\n  z = y / s\n  O[i] = z",
        read: "for 0..12:\n  O\nfor 0..12:\n  s <-",
        another_key: false,
    },
    Held {
        what: "a fold that reads the total of the one ahead",
        given: "for k in 0..12:\n  x = load X[k]\n  s <- maximum(s, x) over k\nfor m in 0..12:\n  y = load X[m]\n  z = y - s\n  t <- add(t, z) over m\nO[0] = t",
        read: "O\nfor 0..12:\n  s <-\nfor 0..12:\n  t <-",
        another_key: false,
    },
    Held {
        what: "a total read through a value between the two loops",
        given: "for k in 0..12:\n  x = load X[k]\n  s <- add(s, x) over k\nr = rsqrt(s)\nfor i in 0..12:\n  y = load X[i]\n  z = y * r\n  O[i] = z",
        read: "for 0..12:\n  O\nfor 0..12:\n  s <-",
        another_key: false,
    },
    Held {
        what: "a load of the cell a later trip stores",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor i in 0..12:\n  y = load O[11 - i]\n  P[i] = y",
        read: "for 0..12:\n  O\nfor 0..12:\n  P",
        another_key: false,
    },
    Held {
        what: "a store over the cell a later trip of the loop ahead loads",
        given: "for i in 0..11:\n  x = load B[i + 1]\n  O[i] = x\nfor j in 0..11:\n  y = load Y[j]\n  B[j] = y",
        read: "for 0..11:\n  B\nfor 0..11:\n  O",
        another_key: false,
    },
    Held {
        what: "loops of two extents",
        given: "for i in 0..12:\n  x = load X[i]\n  O[i] = x\nfor j in 0..13:\n  y = load Y[j]\n  P[j] = y",
        read: "for 0..12:\n  O\nfor 0..13:\n  P",
        another_key: false,
    },
    Held {
        what: "parts that leave a gap: the cover has more points than the parts",
        given: "for i in 0..4:\n  x = load X[2 * i]\n  O[2 * i] = x\ny = load X[11]\nO[11] = y",
        read: "O\nfor 0..4:\n  O",
        another_key: false,
    },
    Held {
        what: "all or nothing: a row with a stray store beside it stays in its parts",
        given: "for i in 0..4:\n  x = load X[i]\n  O[i] = x\nfor j in 4..9:\n  y = load X[j]\n  O[j] = y\nz = load X[11]\nO[11] = z",
        read: "O\nfor 0..4:\n  O\nfor 4..9:\n  O",
        another_key: false,
    },
    Held {
        what: "parts that overlap, with as many trips as their cover has points",
        given: "x = load X[0]\nO[0] = x\ny = load X[1]\nO[1] = y\nz = load X[1]\nO[1] = z\nu = load X[3]\nO[3] = u",
        read: "O\nO\nO\nO",
        another_key: false,
    },
    Held {
        what: "parts of two computations",
        given: "for i in 0..5:\n  x = load X[i]\n  O[i] = x\nfor j in 5..11:\n  y = load Y[j]\n  O[j] = y",
        read: "for 0..5:\n  O\nfor 5..11:\n  O",
        another_key: false,
    },
];

/// Each body of `held` that is not read as it says, or whose key does what it does not say.
fn failures(held: &[Held]) -> Vec<String> {
    let mut out = Vec::new();
    for Held {
        what,
        given,
        read,
        another_key,
    } in held
    {
        let given = body(given);
        let seen = guarded(&given);
        if tree(&seen) != *read {
            out.push(format!("{what}\n{}\n--- as\n{}", text(&seen), tree(&seen)));
        }
        let of = |body: &Body| key(body, 1_000_000).map(|found| found.key).ok();
        let (before, after) = (of(&given), of(&seen));
        if (before != after) != *another_key {
            out.push(format!("{what}: the keys are {before:?} and {after:?}"));
        }
    }
    out
}

#[test]
fn every_loop_that_may_be_shared_is() {
    let found = failures(SHARED);
    assert!(
        found.is_empty(),
        "{} of {}:\n{}",
        found.len(),
        SHARED.len(),
        found.join("\n\n")
    );
}

#[test]
fn a_loop_that_may_not_be_shared_is_not() {
    let found = failures(APART);
    assert!(
        found.is_empty(),
        "{} of {}:\n{}",
        found.len(),
        APART.len(),
        found.join("\n\n")
    );
}
