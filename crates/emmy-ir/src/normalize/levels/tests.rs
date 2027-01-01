//! What the reading shares and what it leaves apart. Every body it returns is held to the same guards ([`guarded`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::{as_written, loops_shared};
use crate::Name;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::Expression;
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
                        .map(|(at, name)| (*name, Expression::var(&format!("d{at}"))))
                        .collect();
                    let walk = l.walk();
                    let end = |e: &Expression| e.substitute(&names).text();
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

/// A run of the statements in the order written, on whole numbers: what each buffer holds behind it, how
/// often it was stored to, which cells were loaded, and how many terms its folds took. A load reads what
/// was stored last at its cell, and a number of the cell where nothing was.
struct Written {
    held: HashMap<Name, i64>,
    cells: BTreeMap<(Name, Vec<i64>), i64>,
    loads: BTreeSet<(Name, Vec<i64>)>,
    stores: BTreeMap<Name, usize>,
    summed: usize,
}

impl Written {
    fn number(words: impl Iterator<Item = i64>) -> i64 {
        let mixed = words.fold(0x243f_6a88_85a3_08d3u64, |held, word| {
            (held ^ word as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left(29)
        });
        (mixed % 1009) as i64 - 504
    }

    fn eval(&self, e: &Expression) -> i64 {
        if let Some(name) = e.as_var() {
            return *self
                .held
                .get(name)
                .unwrap_or_else(|| panic!("no value: {name}"));
        }
        if let Some(number) = e.as_literal() {
            return number.value.as_f64() as i64;
        }
        if let Some((test, [yes, no])) = e.choice() {
            return self.eval(if self.eval(test) != 0 { yes } else { no });
        }
        let (op, args) = e.operation().unwrap_or_else(|| panic!("{}", e.text()));
        let args: Vec<i64> = args.iter().map(|arg| self.eval(arg)).collect();
        match (op, &args[..]) {
            (Operation::Add, [x, y]) => x.wrapping_add(*y),
            (Operation::Subtract, [x, y]) => x.wrapping_sub(*y),
            (Operation::Multiply, [x, y]) => x.wrapping_mul(*y),
            (Operation::Divide, [x, y]) => x.div_euclid(*y),
            _ => op.on_whole(&args).ok().flatten().unwrap_or_else(|| {
                let name = op.text().bytes().map(i64::from);
                Self::number(name.chain(args.iter().copied()))
            }),
        }
    }

    fn cell(&self, buffer: Name, index: &[Expression]) -> (Name, Vec<i64>) {
        (buffer, index.iter().map(|entry| self.eval(entry)).collect())
    }

    fn body(&mut self, body: &Body) {
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Loop(l) => {
                    let states = l.body.escaping_states();
                    for stmt in l.body.iter_stmts().iter().filter(|_| l.seed) {
                        if let Statement::Accum(accum) = &**stmt
                            && states.contains(&accum.name)
                        {
                            let start = accum.op.seed().unwrap().max(-1e15) as i64;
                            self.held.insert(accum.name, start);
                        }
                    }
                    let walk = l.walk();
                    for trip in self.eval(&walk.start)..self.eval(&walk.end) {
                        self.held.insert(l.axis.name, trip);
                        self.scope(&l.body);
                    }
                }
                Statement::Cond(cond) => match self.eval(&cond.cond) {
                    0 => self.scope(&cond.else_body),
                    _ => self.scope(&cond.body),
                },
                Statement::Load(load) => {
                    let cell = self.cell(load.input, &load.index);
                    let drawn = || {
                        let buffer = cell.0.as_str().bytes().map(i64::from);
                        Self::number(buffer.chain(cell.1.iter().copied()))
                    };
                    let value = self.cells.get(&cell).copied().unwrap_or_else(drawn);
                    self.loads.insert(cell);
                    self.held.insert(load.names[0], value);
                }
                Statement::Assign(assign) => {
                    let value = self.eval(&assign.value);
                    self.held.insert(assign.name, value);
                }
                Statement::Accum(accum) => {
                    self.summed += 1;
                    let (term, held) = (self.eval(&accum.value), self.held[&accum.name]);
                    let value = match accum.op.known() {
                        Some(Operation::Add) => held.wrapping_add(term),
                        Some(Operation::Multiply) => held.wrapping_mul(term),
                        _ => held.max(term),
                    };
                    self.held.insert(accum.name, value);
                }
                Statement::Write(write) => {
                    let cell = self.cell(write.output, &write.index);
                    self.cells.insert(cell, self.held[&write.values[0]]);
                    *self.stores.entry(write.output).or_default() += 1;
                }
                other => panic!("{}", other.ty()),
            }
        }
    }

    /// The statements of a scope: what they bind ends with it, but for its folds.
    fn scope(&mut self, body: &Body) {
        let before = self.held.clone();
        self.body(body);
        let states = body.escaping_states();
        let held = std::mem::replace(&mut self.held, before);
        self.held
            .extend(held.into_iter().filter(|(name, _)| states.contains(name)));
    }

    /// The run with every size of the kernel at `size`: each name in the ends of a loop, a loop around it aside.
    fn run(body: &Body, size: i64) -> Written {
        let mut held: HashMap<Name, i64> = HashMap::new();
        for stmt in body.iter_stmts() {
            if let Statement::Loop(l) = &*stmt {
                let walk = l.walk();
                let ends = [walk.start.free_vars(), walk.end.free_vars()];
                held.extend(ends.into_iter().flatten().map(|name| (name, size)));
            }
        }
        held.retain(|name, _| !body.axis_names().contains(name));
        let mut run = Written {
            held,
            cells: BTreeMap::new(),
            loads: BTreeSet::new(),
            stores: BTreeMap::new(),
            summed: 0,
        };
        run.body(body);
        run
    }
}

/// The reading of `given`, held to what every reading owes: each name is bound where it is read (the reading answers
/// an error where one is not), the cells stored are as many for each buffer, every cell holds the value it held, by
/// the run over every cell and by runs in the order written at each size, no cell is loaded that `given` does not
/// load, no more terms are summed than in the kernel shared as it is written, no name is two loops of two extents, and
/// a second reading finds nothing more to share.
fn guarded(given: &Body) -> Body {
    let out = loops_shared(given).unwrap_or_else(|why| panic!("{why}\n{}", text(given)));
    let shown = || format!("{}\n--- read as\n{}", text(given), text(&out));
    let run = |body: &Body| {
        let buffers = Buffers::new();
        fingerprint_of(
            Kernel::of(body, &buffers, 1_000_000, Cells::Every),
            &by_name,
        )
        .map(|found| (found.key, found.cells))
        .ok()
    };
    assert_eq!(run(given), run(&out), "{}", shown());
    for size in [0, 1, 4] {
        let (before, after) = (Written::run(given, size), Written::run(&out, size));
        assert_eq!(before.stores, after.stores, "{size}: {}", shown());
        assert_eq!(before.cells, after.cells, "{size}: {}", shown());
        let more: Vec<_> = after.loads.difference(&before.loads).collect();
        assert!(more.is_empty(), "{size}: loads {more:?}: {}", shown());
    }
    let summed = |body: &Body| Written::run(body, 4).summed;
    let (read, written) = (summed(&out), summed(&as_written(given).unwrap()));
    assert!(
        read <= written,
        "{read} terms summed, {written} as written: {}",
        shown()
    );
    let mut extents: HashMap<Name, String> = HashMap::new();
    for stmt in out.iter_stmts() {
        if let Statement::Loop(l) = &*stmt {
            let own = l.axis.extent.expression.text();
            let held = extents.entry(l.axis.name).or_insert(own.clone());
            assert_eq!(*held, own, "{}: {}", l.axis.name, shown());
        }
    }
    let again = loops_shared(&out).unwrap();
    assert!(
        again.ptr_eq(&out),
        "{}\n--- and then as\n{}",
        shown(),
        text(&again)
    );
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
        read: "for 0..12:\n  P\n  for 0..3:\n    O\n    for 0..5:\n      s <-",
        another_key: false,
    },
    Held {
        what: "of two loops of a nest the one no sum has to be computed again in is shared first",
        given: "for h in 0..12:\n  w = load W[h]\n  n <- add(n, w) over h\nfor a in 0..4:\n  for i in 0..12:\n    x = load X[a, i]\n    u = x * n\n    O[a, i] = u\nfor b in 0..4:\n  for k in 0..5:\n    y = load Y[b, k]\n    s <- add(s, y) over k\n  for j in 0..12:\n    z = load Z[b, j]\n    v = z * s\n    r = v * n\n    P[b, j] = r",
        read: "for 0..12:\n  n <-\nfor 0..4:\n  for 0..12:\n    O\n    P\n  for 0..5:\n    s <-",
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
        what: "the inner loops, where the outer ones may not be and nothing ties the inner",
        given: "for i in 0..12:\n  for j in 0..12:\n    x = load X[i, j]\n    O[i, j] = x\nfor p in 0..12:\n  for q in 0..12:\n    y = load O[11 - p, q / 2]\n    Q[p, q] = y",
        read: "for 0..12:\n  for 0..12:\n    O\n  for 0..12:\n    Q",
        another_key: false,
    },
    Held {
        what: "a store over the cell an earlier trip loads",
        given: "for i in 0..12:\n  x = load B[i + 1]\n  O[i] = x\nfor j in 0..12:\n  y = load Y[j]\n  B[j] = y",
        read: "for 0..12:\n  B\n  O",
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
        what: "a store over blocks and one over the values in them, which reads its block: the blocks are one loop",
        given: "for i in 0..3:\n  for b in 0..4:\n    for k in 0..5:\n      x = load X[i, 5 * b + k]\n      s <- maximum(s, x) over k\n    O[i, b] = s\nfor i in 0..3:\n  for c in 0..20:\n    for k in 0..5:\n      x = load X[i, 5 * (c / 5) + k]\n      t <- maximum(t, x) over k\n    y = load X[i, c]\n    v = y / t\n    P[i, c] = v",
        read: "for 0..3:\n  for 0..4:\n    O\n    for 0..5:\n      P\n    for 0..5:\n      s <-\n      t <-",
        another_key: false,
    },
    Held {
        what: "blocks of blocks: the shorter block is taken first, and its loop is read by the longer",
        given: "for a in 0..2:\n  for i in 0..2:\n    x = load Z[2 * a + i]\n    s <- add(s, x) over i\n  O[a] = s\nfor b in 0..4:\n  z = load Z[b]\n  for j in 0..3:\n    y = load Y[3 * b + j]\n    t <- add(t, y) over j\n  p = z * t\n  P[b] = p\nfor c in 0..12:\n  u = load U[c / 6]\n  w = load V[c / 3]\n  y = load Y[c]\n  v = u * w\n  q = v * y\n  Q[c] = q",
        read: "for 0..2:\n  O\n  for 0..2:\n    P\n    for 0..3:\n      Q\n      t <-\n    s <-",
        another_key: false,
    },
    Held {
        what: "a loop written in two parts",
        given: "for i in 0..5:\n  x = load X[i]\n  O[i] = x\nfor j in 0..7:\n  y = load X[j + 5]\n  O[j + 5] = y",
        read: "for 0..12:\n  O",
        another_key: true,
    },
    Held {
        what: "a loop written in ranges, and its last trip written out",
        given: "for i in 0..5 of 12:\n  x = load X[i]\n  O[i] = x\nfor j in 5..11 of 12:\n  y = load X[j]\n  O[j] = y\nz = load X[11]\nO[11] = z",
        read: "for 0..12:\n  O",
        another_key: true,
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
        another_key: true,
    },
    Held {
        what: "parts along the inner coordinate, under a loop each has of its own",
        given: "for i in 0..4:\n  for j in 0..5:\n    x = load X[i, j]\n    O[i, j] = x\nfor p in 0..4:\n  for q in 0..7:\n    y = load X[p, q + 5]\n    O[p, q + 5] = y",
        read: "for 0..4:\n  for 0..12:\n    O",
        another_key: true,
    },
    Held {
        what: "the loop of the parts is shared like any other",
        given: "for i in 0..5:\n  x = load X[i]\n  O[i] = x\nfor h in 0..12:\n  z = load Z[h]\n  P[h] = z\nfor j in 0..7:\n  y = load X[j + 5]\n  O[j + 5] = y",
        read: "for 0..12:\n  O\n  P",
        another_key: true,
    },
    Held {
        what: "two nests that compute one value share the loop it is computed in: its store and the sum that reads it",
        given: "for h in 0..4:\n  for k in 0..12:\n    for v in 0..16:\n      f32 s1 = load S[h, k, v]\n      f32 g1 = load G[h, 0]\n      gs = s1 * g1\n      f32 k1 = load K[h, k]\n      f32 b1 = load B[h, 0]\n      f32 v1 = load V[h, v]\n      for j in 0..12:\n        f32 s2 = load S[h, j, v]\n        f32 g2 = load G[h, 0]\n        gs2 = s2 * g2\n        f32 k2 = load K[h, j]\n        p = gs2 * k2\n        r <- add(r, p) over j\n      d = v1 - r\n      bd = b1 * d\n      kbd = k1 * bd\n      new = gs + kbd\n      N[h, k, v] = new\nfor a in 0..4:\n  for c in 0..16:\n    for b in 0..12:\n      f32 t1 = load S[a, b, c]\n      f32 h1 = load G[a, 0]\n      ht = t1 * h1\n      f32 l1 = load K[a, b]\n      f32 c1 = load B[a, 0]\n      f32 w1 = load V[a, c]\n      for i in 0..12:\n        f32 t2 = load S[a, i, c]\n        f32 h2 = load G[a, 0]\n        ht2 = t2 * h2\n        f32 l2 = load K[a, i]\n        q2 = ht2 * l2\n        r2 <- add(r2, q2) over i\n      e = w1 - r2\n      ce = c1 * e\n      lce = l1 * ce\n      new2 = ht + lce\n      f32 q1 = load Q[a, b]\n      nq = new2 * q1\n      o <- add(o, nq) over b\n    O[a, c] = o",
        read: "for 0..4:\n  for 0..16:\n    O\n    for 0..12:\n      N\n      o <-\n    for 0..12:\n      v2__c9 <-",
        another_key: false,
    },
    Held {
        what: "the norm of a head stands outside the loop of its values, beside the projections that share both loops",
        given: "for a1 in 0..4:\n  for b1 in 0..5:\n    n1 = load M[b1]\n    for k1 in 0..6:\n      x1 = load X[a1, k1]\n      w1 = load W[k1, b1]\n      p1 = x1 * w1\n      s1 <- add(s1, p1) over k1\n    for c1 in 0..5:\n      for l1 in 0..6:\n        y1 = load X[a1, l1]\n        u1 = load W[l1, c1]\n        q1 = y1 * u1\n        t1 <- add(t1, q1) over l1\n      r1 = t1 * t1\n      m1 <- add(m1, r1) over c1\n    d1 = s1 * m1\n    e1 = n1 * d1\n    Q[a1, b1] = e1\nfor a2 in 0..4:\n  for b2 in 0..5:\n    n2 = load N[b2]\n    for k2 in 0..6:\n      x2 = load X[a2, k2]\n      w2 = load U[k2, b2]\n      p2 = x2 * w2\n      s2 <- add(s2, p2) over k2\n    for c2 in 0..5:\n      for l2 in 0..6:\n        y2 = load X[a2, l2]\n        u2 = load U[l2, c2]\n        q2 = y2 * u2\n        t2 <- add(t2, q2) over l2\n      r2 = t2 * t2\n      m2 <- add(m2, r2) over c2\n    d2 = s2 * m2\n    e2 = n2 * d2\n    K[a2, b2] = e2\nfor a3 in 0..4:\n  for b3 in 0..5:\n    for k3 in 0..6:\n      x3 = load X[a3, k3]\n      w3 = load V[k3, b3]\n      p3 = x3 * w3\n      s3 <- add(s3, p3) over k3\n    O[a3, b3] = s3",
        read: "for 0..4:\n  for 0..5:\n    K\n    O\n    Q\n    for 0..6:\n      s1 <-\n      s2 <-\n      s3 <-\n  for 0..5:\n    for 0..6:\n      t1 <-\n      t2 <-\n    m1 <-\n    m2 <-",
        another_key: false,
    },
    Held {
        what: "a sum over a row that reads what each value of the row loads stands once a row",
        given: "for h in 0..3:\n  for c in 0..n:\n    x = load X[h, c]\n    p = load P[0]\n    q = x * p\n    e = exp(q)\n    for d in 0..n:\n      y = load X[h, d]\n      r = y * p\n      f = exp(r)\n      s <- add(s, f) over d\n    v = e / s\n    O[h, c] = v",
        read: "for 0..3:\n  for 0..n:\n    O\n  for 0..n:\n    s <-",
        another_key: false,
    },
    Held {
        what: "the norm of a stream that two sums over the streams read is summed once for both",
        given: "for a in 0..3:\n  for v in 0..5:\n    for s1 in 0..4:\n      for k1 in 0..6:\n        x1 = load X[a, s1, k1]\n        q1 = x1 * x1\n        n1 <- add(n1, q1) over k1\n      y1 = load X[a, s1, v]\n      z1 = y1 * n1\n      w1 = load W[s1]\n      p1 = z1 * w1\n      t1 <- add(t1, p1) over s1\n    WO[a, v] = t1\n    for s2 in 0..4:\n      for k2 in 0..6:\n        x2 = load X[a, s2, k2]\n        q2 = x2 * x2\n        n2 <- add(n2, q2) over k2\n      y2 = load X[a, s2, v]\n      z2 = y2 * n2\n      w2 = load U[s2]\n      p2 = z2 * w2\n      t2 <- add(t2, p2) over s2\n    UO[a, v] = t2",
        read: "for 0..3:\n  for 0..5:\n    UO\n    WO\n    for 0..4:\n      for 0..6:\n        v0__c1 <-\n      t1 <-\n      t2 <-",
        another_key: false,
    },
    Held {
        what: "a value computed twice, where both readings share as much",
        given: "for h in 0..3:\n  for c in 0..7:\n    x = load X[h, c]\n    y = x * x\n    O[h, c] = y\nfor g in 0..3:\n  for d in 0..7:\n    z = load X[g, d]\n    w = z * z\n    P[g, d] = w",
        read: "for 0..3:\n  for 0..7:\n    O\n    P",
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
        given: "for i in 0..11:\n  x = load B[i]\n  O[i] = x\nfor j in 0..11:\n  y = load Y[j]\n  B[j + 1] = y",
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
        what: "a loop as long as a part of another that reads no such part of its trip",
        given: "for b in 0..4:\n  x = load X[b]\n  O[b] = x\nfor c in 0..12:\n  y = load Y[c]\n  P[c] = y",
        read: "for 0..12:\n  P\nfor 0..4:\n  O",
        another_key: false,
    },
    Held {
        what: "a loop over as many blocks as another reads in it, where no buffer is walked by both",
        given: "for b in 0..4:\n  x = load X[b]\n  O[b] = x\nfor c in 0..12:\n  y = load Y[c / 3]\n  z = load Z[c]\n  v = y * z\n  P[c] = v",
        read: "for 0..12:\n  P\nfor 0..4:\n  O",
        another_key: false,
    },
    Held {
        what: "a loop over blocks nothing shares stays the one loop it is",
        given: "for b in 0..5:\n  x = load X[b]\n  O[b] = x\nfor c in 0..12:\n  y = load Y[c / 3]\n  z = load Z[c]\n  v = y * z\n  P[c] = v",
        read: "for 0..12:\n  P\nfor 0..5:\n  O",
        another_key: false,
    },
    Held {
        what: "the blocks of a fold beside a store over as many",
        given: "for b in 0..4:\n  x = load X[b]\n  O[b] = x\nfor k in 0..12:\n  y = load Y[k / 3]\n  z = load Z[k]\n  v = y * z\n  s <- add(s, v) over k\nP[0] = s",
        read: "P\nfor 0..12:\n  s <-\nfor 0..4:\n  O",
        another_key: false,
    },
    Held {
        what: "blocks whose store a later block of the other loop loads ahead of it",
        given: "for b in 0..4:\n  x = load X[b]\n  O[b] = x\nfor c in 0..12:\n  y = load O[3 - c / 3]\n  z = load Z[c]\n  v = y * z\n  P[c] = v",
        read: "for 0..12:\n  P\nfor 0..4:\n  O",
        another_key: false,
    },
    Held {
        what: "loops that end at one bound and start at two",
        given: "for i in 0..3:\n  for j in 0..minimum(i + 1, 3) of 3:\n    x = load X[i, j]\n    O[i, j] = x\n  for q in 1..minimum(i + 1, 3) of 3:\n    y = load Y[i, q]\n    P[i, q] = y",
        read: "for 0..3:\n  for 0..minimum(d0 + 1, 3):\n    O\n  for 1..minimum(d0 + 1, 3):\n    P",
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
    Held {
        what: "a value written out where it is read is not taken where that leaves more loops",
        given: "for i1 in 0..4:\n  for k in 0..i1 + 1 of 5:\n    v3 = load X[0, 2 * i1 + 1]\n    s2 <- add(s2, v3) over k\n  for i5 in i1..4:\n    for k6 in 0..minimum(i5 + 1, 4) of 4:\n      v7 = s2 * s2\n      s6 <- maximum(s6, v7) over k6\n    v8 = exp(s2)\n    P[i5, i1] = v8\n    Q[i5, i1] = s6",
        read: "for 0..4:\n  for 0..d0 + 1:\n    s2 <-\n  for d0..4:\n    P\n    Q\n    for 0..minimum(d1 + 1, 4):\n      s6 <-",
        another_key: false,
    },
];

const OF_A_KIND: &[Held] = &[
    Held {
        what: "a store that may stand with a fold or with a store stands with the store",
        given: "for b in 0..7:\n  x = load X[b]\n  P[b] = x\nfor k in 0..7:\n  z = load Z[k]\n  s <- add(s, z) over k\nfor d in 0..7:\n  y = load Y[d]\n  v = y * s\n  O[d] = v",
        read: "for 0..7:\n  O\n  P\nfor 0..7:\n  s <-",
        another_key: false,
    },
    Held {
        what: "a fold that may stand with a store or with a fold stands with the fold",
        given: "for b in 0..7:\n  z = load Z[b]\n  s <- add(s, z) over b\nfor c in 0..7:\n  y = load Y[c]\n  v = y * s\n  O[c] = v\nfor k in 0..7:\n  x = load X[k]\n  t <- add(t, x) over k\nQ[0] = t",
        read: "Q\nfor 0..7:\n  O\nfor 0..7:\n  s <-\n  t <-",
        another_key: false,
    },
    Held {
        what: "with no choice a store and a fold share",
        given: "for b in 0..7:\n  x = load X[b]\n  P[b] = x\nfor k in 0..7:\n  z = load Z[k]\n  s <- add(s, z) over k\nO[0] = s",
        read: "O\nfor 0..7:\n  P\n  s <-",
        another_key: false,
    },
];

const MOVED: &[Held] = &[
    Held {
        what: "a sum in a loop it does not read stands ahead of it, with what is computed from it alone",
        given: "for r in 0..5:\n  for c in 0..7:\n    x = load X[r, c]\n    for k in 0..7:\n      y = load X[r, k]\n      z = y * y\n      s <- add(s, z) over k\n    m = s / 7.0\n    v = x * m\n    O[r, c] = v",
        read: "for 0..5:\n  for 0..7:\n    O\n  for 0..7:\n    s <-",
        another_key: false,
    },
    Held {
        what: "one that reads neither loop leaves both",
        given: "for r in 0..5:\n  for c in 0..7:\n    for k in 0..3:\n      y = load Y[k]\n      s <- add(s, y) over k\n    O[r, c] = s",
        read: "for 0..3:\n  s <-\nfor 0..5:\n  for 0..7:\n    O",
        another_key: false,
    },
    Held {
        what: "a fold over sums leaves a loop with the sums in it",
        given: "for r in 0..5:\n  for c in 0..7:\n    x = load X[r, c]\n    for m in 0..3:\n      for k in 0..4:\n        y = load Y[r, m, k]\n        s <- add(s, y) over k\n      t <- maximum(t, s) over m\n    v = x / t\n    O[r, c] = v",
        read: "for 0..5:\n  for 0..3:\n    for 0..4:\n      s <-\n    t <-\n  for 0..7:\n    O",
        another_key: false,
    },
    Held {
        what: "a sum that loads stays in a loop that may take no trip",
        given: "for r in 0..5:\n  for c in 0..r:\n    for k in 0..7:\n      y = load X[r, k]\n      s <- add(s, y) over k\n    O[r, c] = s",
        read: "for 0..5:\n  for 0..d0:\n    O\n    for 0..7:\n      s <-",
        another_key: false,
    },
    Held {
        what: "a sum of a row of n cells leaves the loop over the n cells: with no cell it loads nothing",
        given: "for r in 0..5:\n  for c in 0..n:\n    for k in 0..n:\n      y = load X[r, k]\n      s <- add(s, y) over k\n    O[r, c] = s",
        read: "for 0..5:\n  for 0..n:\n    O\n  for 0..n:\n    s <-",
        another_key: false,
    },
    Held {
        what: "a fold over sums of a row of n cells leaves the loop over the n cells with the sums in it",
        given: "for r in 0..5:\n  for c in 0..n:\n    for m in 0..3:\n      for k in 0..n:\n        y = load Y[r, m, k]\n        s <- add(s, y) over k\n      t <- maximum(t, s) over m\n    O[r, c] = t",
        read: "for 0..5:\n  for 0..3:\n    for 0..n:\n      s <-\n    t <-\n  for 0..n:\n    O",
        another_key: false,
    },
    Held {
        what: "a fold of n sums of three cells leaves it too: with no cell there is no sum",
        given: "for r in 0..5:\n  for c in 0..n:\n    for m in 0..n:\n      for k in 0..3:\n        y = load Y[r, m, k]\n        s <- add(s, y) over k\n      t <- maximum(t, s) over m\n    O[r, c] = t",
        read: "for 0..5:\n  for 0..n:\n    O\n  for 0..n:\n    for 0..3:\n      s <-\n    t <-",
        another_key: false,
    },
    Held {
        what: "a fold over sums that loads beside them stays in a loop that may take no trip",
        given: "for r in 0..5:\n  for c in 0..n:\n    for m in 0..3:\n      z = load Z[r, m]\n      for k in 0..n:\n        y = load Y[r, m, k]\n        s <- add(s, y) over k\n      u = s * z\n      t <- maximum(t, u) over m\n    O[r, c] = t",
        read: "for 0..5:\n  for 0..n:\n    O\n    for 0..3:\n      for 0..n:\n        s <-\n      t <-",
        another_key: false,
    },
    Held {
        what: "a sum of n + 1 cells stays in a loop over n: it would load where the loop takes no trip",
        given: "for r in 0..5:\n  for c in 0..n:\n    for k in 0..n + 1:\n      y = load X[r, k]\n      s <- add(s, y) over k\n    O[r, c] = s",
        read: "for 0..5:\n  for 0..n:\n    O\n    for 0..n + 1:\n      s <-",
        another_key: false,
    },
    Held {
        what: "a sum of what the loop around it stores stays",
        given: "for c in 0..7:\n  x = load X[c]\n  S[c] = x\n  for k in 0..c + 1:\n    y = load S[k]\n    s <- add(s, y) over k\n  O[c] = s",
        read: "for 0..7:\n  O\n  S\n  for 0..d0 + 1:\n    s <-",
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

/// A constant and a name for a coordinate stay where they are read: they cost nothing there, and a reader of the body
/// finds a test of coordinates and the prefix of a sum with what they are made of.
#[test]
fn a_value_that_costs_nothing_leaves_a_loop_only_with_one_that_reads_it() {
    let read = |given: &str| text(&guarded(&body(given)));
    let mask = "for r in 0..5:\n  for k in 0..7:\n    x = load X[r, k]\n    low = 0.0\n    row = r\n    apart = k - row\n    test = apart <= 2\n    m = where(test, x, low)\n    s <- add(s, m) over k\n  O[r] = s";
    assert_eq!(read(mask), text(&body(mask)));
    let prefix = "for k in 0..7:\n  x = load X[k]\n  s <- add(s, x) over k\n  one = 1.0\n  v = s - one\n  O[k] = v";
    assert_eq!(read(prefix), text(&body(prefix)));
    // The mean takes the count along, and the column keeps the one it reads.
    let mean = "for r in 0..5:\n  for c in 0..7:\n    n = 7.0\n    for k in 0..7:\n      y = load X[r, k]\n      s <- add(s, y) over k\n    m = s / n\n    x = load X[r, c]\n    v = x * m\n    w = v + n\n    O[r, c] = w";
    let seen = guarded(&body(mean));
    assert_eq!(
        tree(&seen),
        "for 0..5:\n  for 0..7:\n    O\n  for 0..7:\n    s <-"
    );
    let shown = text(&seen);
    assert_eq!(shown.matches("= 7.0").count(), 2, "{shown}");
    let (mean_at, column_at) = (
        shown.find("m = s / ").unwrap(),
        shown.find("for c in").unwrap(),
    );
    assert!(mean_at < column_at, "{shown}");
}

#[test]
fn a_loop_stands_with_one_of_its_own_kind_where_it_may_stand_with_either() {
    let found = failures(OF_A_KIND);
    assert!(found.is_empty(), "{}", found.join("\n\n"));
}

#[test]
fn a_value_stands_outside_every_loop_it_does_not_read() {
    let found = failures(MOVED);
    assert!(found.is_empty(), "{}", found.join("\n\n"));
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

/// Kernels of several nests drawn at random: folds and stores under one loop or two, values ahead of a loop, totals
/// and buffers of one nest read by another, two stores of one buffer, tests, ranges that read a loop, names used
/// again, and nests turned round.
struct Drawn {
    state: u64,
    out: String,
    totals: Vec<String>,
    names: usize,
}

impl Drawn {
    fn below(&mut self, count: usize) -> usize {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 33) as usize % count
    }

    fn of<'a>(&mut self, all: &[&'a str]) -> &'a str {
        all[self.below(all.len())]
    }

    fn line(&mut self, depth: usize, text: &str) {
        self.out += &format!("{}{text}\n", "  ".repeat(depth));
    }

    /// A name of its own, or one other nests use too.
    fn name(&mut self, letter: &str) -> String {
        self.names += 1;
        match self.below(3) {
            0 => letter.to_string(),
            _ => format!("{letter}{}", self.names),
        }
    }

    fn entry(&mut self, trips: &[String]) -> String {
        if trips.is_empty() {
            return self.of(&["0", "1", "2"]).to_string();
        }
        let (a, b) = (self.below(trips.len()), self.below(trips.len()));
        let (a, b) = (&trips[a], &trips[b]);
        match self.below(16) {
            0 => format!("{a} + 1"),
            1 => format!("3 - {a}"),
            2 => format!("2 * {a}"),
            3 => format!("2 * {a} + 1"),
            4 => format!("{a} + {b}"),
            5 => format!("{a} / 2"),
            6 => format!("{a} + 4"),
            7 => "0".into(),
            8 => format!("4 * {a} + {b}"),
            9 => format!("minimum({a}, 2)"),
            _ => a.clone(),
        }
    }

    fn place(&mut self, buffer: &str, trips: &[String]) -> String {
        match buffer {
            "P" | "X" => {
                let (one, other) = (self.entry(trips), self.entry(trips));
                format!("{buffer}[{one}, {other}]")
            }
            _ => format!("{buffer}[{}]", self.entry(trips)),
        }
    }

    fn value(&mut self, depth: usize, trips: &[String], values: &mut Vec<String>) {
        let name = format!("v{}", self.names);
        self.names += 1;
        let known: Vec<String> = values.iter().chain(&self.totals).cloned().collect();
        let of = |at: usize| known[at % known.len()].clone();
        let text = match (known.is_empty(), self.below(6)) {
            (false, 0) => format!("{} * {}", of(self.below(9)), of(self.below(9))),
            (false, 1) => format!("exp({})", of(self.below(9))),
            (_, 2) => {
                let buffer = self.of(&["O", "P", "Q"]);
                format!("load {}", self.place(buffer, trips))
            }
            _ => {
                let buffer = self.of(&["X", "Y"]);
                format!("load {}", self.place(buffer, trips))
            }
        };
        self.line(depth, &format!("{name} = {text}"));
        values.push(name);
    }

    fn range(&mut self, trips: &[String]) -> String {
        match (trips.last(), self.below(10)) {
            (Some(around), 0) => format!("0..{around} + 1 of 5"),
            (Some(around), 1) => format!("{around}..4"),
            (Some(around), 5) => {
                let first = self.of(&["0", "1"]);
                format!("{first}..minimum({around} + 1, 4) of 4")
            }
            (_, 2) => "1..5".into(),
            (_, 3) => "0..3".into(),
            (_, 4) => "0..2".into(),
            _ => "0..4".into(),
        }
    }

    fn fold(&mut self, depth: usize, trips: &[String], values: &[String]) -> String {
        let (k, s) = (self.name("k"), format!("s{}", self.names));
        self.names += 1;
        let range = self.range(trips);
        self.line(depth, &format!("for {k} in {range}:"));
        let (mut trips, mut values, mut depth) = (trips.to_vec(), values.to_vec(), depth + 1);
        let mut over = k.clone();
        trips.push(k);
        if self.below(4) == 0 {
            if self.below(2) == 0 {
                self.value(depth, &trips, &mut values);
            }
            let m = format!("m{}", self.names);
            self.names += 1;
            let range = self.range(&trips);
            self.line(depth, &format!("for {m} in {range} seed=false:"));
            over += &format!(", {m}");
            trips.push(m);
            depth += 1;
        }
        self.value(depth, &trips, &mut values);
        if self.below(8) == 0 {
            // A trip that reads what the ones before it left.
            self.line(depth, &format!("r{} = {s} * 3", self.names));
            values.push(format!("r{}", self.names));
            self.names += 1;
            self.value(depth, &trips, &mut values);
        }
        let last = values.last().unwrap().clone();
        let op = self.of(&["add", "maximum"]);
        self.line(depth, &format!("{s} <- {op}({s}, {last}) over {over}"));
        if self.below(6) == 0 {
            self.store(depth, &trips, &last);
        }
        s
    }

    fn store(&mut self, mut depth: usize, trips: &[String], value: &str) {
        if self.below(8) == 0 && !trips.is_empty() {
            let test = self.entry(trips);
            self.line(depth, &format!("if {test} < 2:"));
            depth += 1;
        }
        let buffer = self.of(&["O", "P", "Q", "O", "R", "S"]);
        let place = match (trips, self.below(3)) {
            ([one], 0 | 1) if buffer != "P" => format!("{buffer}[{one}]"),
            ([one, other], 0) => format!("P[{one}, {other}]"),
            ([one, other], 1) => format!("P[{other}, {one}]"),
            _ => self.place(buffer, trips),
        };
        self.line(depth, &format!("{place} = {value}"));
    }

    fn drawn(seed: u64) -> String {
        let mut d = Drawn {
            state: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55,
            out: String::new(),
            totals: Vec::new(),
            names: 0,
        };
        for _ in 0..2 + d.below(4) {
            let (mut trips, mut values) = (Vec::new(), Vec::new());
            for _ in 0..d.below(3) {
                let (range, trip) = (d.range(&trips), d.name("i"));
                if trips.contains(&trip) {
                    continue;
                }
                d.line(trips.len(), &format!("for {trip} in {range}:"));
                trips.push(trip);
                match d.below(6) {
                    0 => d.value(trips.len(), &trips, &mut values),
                    1 => values.push(d.fold(trips.len(), &trips, &values.clone())),
                    _ => {}
                }
            }
            if trips.is_empty() || d.below(3) == 0 {
                let total = d.fold(trips.len(), &trips, &values);
                match trips.is_empty() {
                    true => d.totals.push(total.clone()),
                    false => values.push(total),
                }
            }
            d.value(trips.len(), &trips, &mut values);
            for _ in 0..1 + d.below(3) / 2 {
                let value = values[d.below(values.len())].clone();
                d.store(trips.len(), &trips, &value);
            }
            // A fold nothing reads is in no kernel, and a reading may leave it out.
            for total in values.iter().filter(|value| value.starts_with('s')) {
                d.store(trips.len(), &trips, total);
            }
        }
        for total in std::mem::take(&mut d.totals) {
            d.store(0, &[], &total);
        }
        d.out
    }
}

/// Every kernel drawn stores what it stored once its loops are shared. `LOOPS_SEARCH` is how many are drawn, for a
/// longer run by hand.
#[test]
fn a_kernel_drawn_at_random_stores_what_it_stored() {
    let asked = std::env::var("LOOPS_SEARCH").ok();
    let count = asked.map_or(1_000, |said| said.parse().unwrap());
    let mut shared = 0;
    for seed in 0..count {
        // As every kernel is made; one that is refused there is read as it was drawn.
        let drawn = body(&Drawn::drawn(seed));
        let drawn = crate::normalize::written_out(&drawn).unwrap_or(drawn);
        let out = guarded(&drawn);
        shared += usize::from(tree(&out) != tree(&drawn));
    }
    println!("{shared} of {count} share a loop");
    assert!(
        shared * 3 > count as usize,
        "{shared} of {count} share a loop"
    );
}
