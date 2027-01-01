//! The function each statement of a kernel computes, by the key's run.
//!
//! The run with every trip free logs the value each statement leaves in its name. Each value is closed over the trips
//! it reads: they are replaced by parameters and the value is put in its one form again through the table
//! ([`symbol::Renamed`]). Two statements with one closed form compute one function, each at the loops its parameters
//! are. Nothing here changes a key, and nothing of it is part of one.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use super::model::Value;
use super::symbol::{self, CELLS, Free, Node, OPEN, Renamed};
use super::{Buffers, Cells, Kernel, by_name, run};
use crate::body::Body;
use crate::statement::Statement;
use crate::{Name, Result};

/// A logged value: the statement's place in memory, the name, the value and its type, and the value of the variable of
/// each loop open around it.
type Logged = (usize, Name, Value, u64, Vec<(Name, Value)>);

thread_local! {
    static LOG: RefCell<Option<Vec<Logged>>> = const { RefCell::new(None) };
    static AXES: RefCell<Vec<Name>> = const { RefCell::new(Vec::new()) };
}

/// The names of the loops of the kernel that is run.
pub(super) fn axes<T>(read: impl FnOnce(&[Name]) -> T) -> T {
    AXES.with_borrow(|axes| read(axes))
}

/// Whether the run logs its values.
pub(super) fn on() -> bool {
    LOG.with_borrow(|log| log.is_some())
}

/// The statement at `stmt` left `value` in `name`, at the type `ty`.
pub(super) fn seen(stmt: usize, name: Name, value: &Value, ty: u64, open: Vec<(Name, Value)>) {
    LOG.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.push((stmt, name, *value, ty, open));
        }
    });
}

/// The first number a parameter takes as a trip. No loop of a kernel read here is open that deep.
const PARAM: u64 = 88;
/// The most parameters whose every order is tried.
const WIDE: usize = 5;

/// The numbers of loops a value holds, in the order a walk meets them, whether a trip or what a fold binds, and whether
/// it reads anything else that is free. `free` gives those of them it reads from outside: a fold binds its own.
#[derive(Default)]
struct Walk {
    sums: HashMap<u32, BTreeSet<u64>>,
    terms: HashMap<u32, BTreeSet<u64>>,
    nodes: HashMap<u32, BTreeSet<u64>>,
    met: Vec<u64>,
    other: bool,
}

impl Walk {
    fn meet(&mut self, level: u64) {
        if !self.met.contains(&level) {
            self.met.push(level);
        }
    }

    /// The trips `sum` reads that nothing in it binds.
    fn sum(&mut self, sum: u32) -> BTreeSet<u64> {
        if let Some(held) = self.sums.get(&sum) {
            return held.clone();
        }
        let terms: Vec<u32> = symbol::table(|t| {
            let held = &t.sum_of(sum).0;
            held.terms.iter().map(|(term, _)| *term).collect()
        });
        let mut free = BTreeSet::new();
        for term in terms {
            free.extend(self.term(term));
        }
        self.sums.insert(sum, free.clone());
        free
    }

    fn term(&mut self, term: u32) -> BTreeSet<u64> {
        if let Some(held) = self.terms.get(&term) {
            return held.clone();
        }
        let nodes: Vec<u32> =
            symbol::table(|t| t.term_of(term).0.iter().map(|(node, _)| *node).collect());
        let mut free = BTreeSet::new();
        for node in nodes {
            free.extend(self.node(node));
        }
        self.terms.insert(term, free.clone());
        free
    }

    fn node(&mut self, node: u32) -> BTreeSet<u64> {
        if let Some(held) = self.nodes.get(&node) {
            return held.clone();
        }
        let mut free = BTreeSet::new();
        match symbol::table(|t| t.node_of(node).0.clone()) {
            Node::Free(Free::Trip(level)) if (OPEN..PARAM).contains(&level) => {
                self.meet(level);
                free.insert(level);
            }
            // A coordinate of the stored cell, which a loop around a store is told by.
            Node::Free(Free::Cell(at)) => {
                self.meet(CELLS + at);
                free.insert(CELLS + at);
            }
            Node::Free(Free::Size(_) | Free::Endless) => {}
            Node::Free(Free::Trip(_)) => {}
            Node::Free(_) => self.other = true,
            Node::Load(_, place) => place.iter().for_each(|sum| free.extend(self.sum(*sum))),
            Node::Op(_, operands) => operands.iter().for_each(|sum| free.extend(self.sum(*sum))),
            Node::Fold(_, level, operands) => {
                operands.iter().for_each(|sum| free.extend(self.sum(*sum)));
                // A fold that gave its trip a number of its own keeps it: no loop around the value has that number.
                if (OPEN..PARAM).contains(&level) {
                    self.meet(level);
                }
                free.remove(&level);
            }
            Node::Most(operands, literal) => {
                (operands.iter().chain(&literal)).for_each(|sum| free.extend(self.sum(*sum)));
            }
            Node::Sum(sum) => free.extend(self.sum(sum)),
            Node::Whole(factors) => factors
                .iter()
                .for_each(|(term, _)| free.extend(self.term(*term))),
        }
        self.nodes.insert(node, free.clone());
        free
    }
}

/// `value` with the trips of `order` replaced by parameters, the first by the first.
fn closed(value: &Value, order: &[u64]) -> Value {
    let map = |free: Free| match free {
        Free::Trip(level) if (OPEN..PARAM).contains(&level) => {
            match order.iter().position(|held| *held == level) {
                Some(at) => Free::Trip(PARAM + at as u64),
                None => free,
            }
        }
        Free::Cell(at) => match order.iter().position(|held| *held == CELLS + at) {
            Some(at) => Free::Trip(PARAM + at as u64),
            None => free,
        },
        other => other,
    };
    Renamed::by(&map, None).value(value)
}

/// Every order of `of`.
fn orders(of: &[u64]) -> Vec<Vec<u64>> {
    if of.len() <= 1 {
        return vec![of.to_vec()];
    }
    let mut out = Vec::new();
    for at in 0..of.len() {
        let mut rest = of.to_vec();
        let first = rest.remove(at);
        for mut order in orders(&rest) {
            order.insert(0, first);
            out.push(order);
        }
    }
    out
}

/// The loops around each statement of `body`, its own kernel's statements alone, and where the statement stands: by the
/// statement's place in memory.
fn around(
    body: &Body,
    stack: &mut Vec<Name>,
    path: &str,
    out: &mut HashMap<usize, (Vec<Name>, String)>,
) {
    for (at, stmt) in body.stmts().iter().enumerate() {
        let here = if path.is_empty() {
            at.to_string()
        } else {
            format!("{path}.{at}")
        };
        if let Statement::Loop(l) = &**stmt {
            stack.push(l.axis.name);
            around(&l.body, stack, &here, out);
            stack.pop();
        }
        out.insert(&**stmt as *const Statement as usize, (stack.clone(), here));
    }
}

/// A function, and the order of the symbols it is closed over.
type Closed = (String, Vec<u64>);

/// The most symbols a function is closed over: a parameter takes a number between those of the trips and of the cells.
const MOST: usize = (CELLS - PARAM) as usize;

/// Where a statement stands in its kernel, its name, the function it computes, and for each loop open around it what
/// the loop's variable is as a function of the same parameters: two statements with one function read it at loops
/// whose variables are one function each.
pub type Computed = (String, Name, String, Vec<(Name, String)>);

/// The kernel with its loops as they were given, its names distinct and its loads typed, and the function each of its
/// own statements computes with every trip free. A fold is told where its loop ends, under the fold's name. A statement the run took
/// more than once is listed once for each function it left, and one whose value reads a running fold is left out.
pub fn functions(body: &Body, limit: u64) -> Result<(Body, Vec<Computed>)> {
    let none = Buffers::new();
    let mut kernel = Kernel::of(body, &none, limit, Cells::Free);
    kernel.whole = 0;
    let known = kernel.read_as_given()?;
    let kernel = kernel.with(&known);
    let mut loops = HashMap::new();
    around(kernel.body, &mut Vec::new(), "", &mut loops);
    let mut names: Vec<Name> = loops
        .values()
        .flat_map(|(open, _)| open.iter().copied())
        .collect();
    names.sort();
    names.dedup();
    symbol::with(&symbol::Colours::default(), || {
        LOG.set(Some(Vec::new()));
        AXES.set(names);
        let ran = run::Run::of(kernel, &by_name, 0, true).map(|_| ());
        let log = LOG.take().unwrap_or_default();
        AXES.take();
        ran?;
        let mut found: Vec<Computed> = Vec::new();
        // Of a table entry at a type: the function, and the order of the symbols it is closed over.
        let mut closed_of: HashMap<(u32, u64), Option<Closed>> = HashMap::new();
        for (stmt, name, value, ty, held) in log {
            let Some((open, path)) = loops.get(&stmt) else {
                continue;
            };
            let (function, order) = if symbol::is_literal(&value) {
                (
                    format!("n{:x}_{:x}_{ty}", value.word[0], value.word[1]),
                    Vec::new(),
                )
            } else {
                let entry = symbol::at(&value);
                let told = closed_of.entry((entry, ty)).or_insert_with(|| {
                    let mut walk = Walk::default();
                    walk.sum(entry);
                    if walk.other || walk.met.len() > MOST {
                        return None;
                    }
                    let hash = |order: &[u64]| {
                        let value = closed(&value, order);
                        [value.word[0], value.word[1]]
                    };
                    let order = match walk.met.len() <= WIDE {
                        true => orders(&walk.met)
                            .into_iter()
                            .min_by_key(|order| hash(order))
                            .expect("an order"),
                        false => walk.met.clone(),
                    };
                    let [high, low] = hash(&order);
                    Some((format!("f{high:x}_{low:x}_{ty}"), order))
                });
                match told {
                    Some(told) => told.clone(),
                    None => continue,
                }
            };
            let variables = (open.iter())
                .filter_map(|axis| {
                    let (_, at) = held.iter().find(|(name, _)| name == axis)?;
                    let at = closed(at, &order);
                    Some((*axis, format!("h{:x}_{:x}", at.word[0], at.word[1])))
                })
                .collect();
            let entry = (path.clone(), name, function, variables);
            if !found.contains(&entry) {
                found.push(entry);
            }
        }
        Ok((kernel.body.clone(), found))
    })
}
