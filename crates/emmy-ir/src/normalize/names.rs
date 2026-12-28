//! The names of a kernel's values, read off what it computes.
//!
//! A value is named where it stands at two places: one computation that serves several. In the kernel written out
//! each equal value stands once in its scope, so a value stands at two places where two statements read it
//! (`shared`), or where a reader's own coordinates give a loop that the value's leave open, so that the value is
//! the same at every trip of that loop (`name`). A reader that is itself read once and not named passes its places
//! on to what it reads, and the update of a reduction stands where its total stands. A load alone and a number are
//! never named, and neither is the value a store writes: its buffer is its name.
//!
//! The coordinates of a value are what it reads of the loops around it, each entry of an index and each test taken as
//! the sum of those loops in it, in the order of the innermost place each has in an index. One that is a sum of
//! those ahead of it is none. Every value of one kind is a cell of one name, and the name stands over their
//! coordinates' ranges ([`solve`]).
//!
//! No step of the normal form calls it. It is read beside the subroutines of the normal form
//! ([`subroutines_of_form`]), on the same kernels.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::stores::{StoreNest, Stores, in_rows, kind_at, solve, sum};
use super::{loops_in_their_digits, written_out};
use crate::body::{Body, Seed, Subroutine};
use crate::expr::{Expression, affine_form};
use crate::statement::*;
use crate::{Name, Result};

/// One statement of the kernel that reads values: a value, a store, or the update of a reduction.
struct Node {
    stmt: Arc<Statement>,
    around: Vec<Loop>,
    /// The statements of its scope and the scopes around it that store nothing: what its value is computed from.
    values: Arc<Vec<Arc<Statement>>>,
    defines: Vec<Name>,
    reads: Vec<Name>,
    /// For the update of a reduction, the loop and the total it folds into: it stands where that total stands.
    total: Option<(usize, Name)>,
}

/// The statements of `scope` as nodes, in the order they stand, those of a loop after what stands ahead of it: a
/// reader stands behind what it reads. A loop that folds is a value, its totals, and is walked too: what it folds
/// are values of its trips. `folded` are the totals of the loops around, each with the node of its loop.
fn nodes(
    scope: &Body,
    around: &mut Vec<Loop>,
    outer: &Arc<Vec<Arc<Statement>>>,
    folded: &HashMap<Name, usize>,
    found: &mut Vec<Node>,
) {
    let stores = |stmt: &Arc<Statement>| !Body::new(vec![stmt.clone()]).writes().is_empty();
    let update = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Accum(_));
    let mut values = (**outer).clone();
    values.extend(
        (scope.stmts().iter())
            .filter(|stmt| !stores(stmt) && !update(stmt))
            .cloned(),
    );
    let values = Arc::new(values);
    for stmt in scope.stmts() {
        let alone = Body::new(vec![stmt.clone()]);
        let node = |defines: Vec<Name>, reads: Vec<Name>, total: Option<(usize, Name)>| Node {
            stmt: stmt.clone(),
            around: around.clone(),
            values: values.clone(),
            defines,
            reads,
            total,
        };
        match &**stmt {
            Statement::Loop(l) if stores(stmt) => {
                around.push(l.clone());
                nodes(&l.body, around, &values, folded, found);
                around.pop();
            }
            Statement::Loop(l) => {
                // The totals this loop is the first to fold are its value; what it reads, its statements read.
                // A total a loop inside folds over its own trips alone is that loop's.
                let mut own: Vec<Name> = Vec::new();
                for held in l.body.accums() {
                    if let Statement::Accum(accum) = &**held.stmt()
                        && (accum.axes.is_empty() || accum.axes.contains(&l.axis.name))
                        && !folded.contains_key(&accum.name)
                        && !own.contains(&accum.name)
                    {
                        own.push(accum.name);
                    }
                }
                let mut folded = folded.clone();
                folded.extend(own.iter().map(|name| (*name, found.len())));
                found.push(node(own, Vec::new(), None));
                let without: Vec<Arc<Statement>> = (values.iter())
                    .filter(|held| !Arc::ptr_eq(held, stmt))
                    .cloned()
                    .collect();
                around.push(l.clone());
                nodes(&l.body, around, &Arc::new(without), &folded, found);
                around.pop();
            }
            Statement::Accum(accum) => {
                let total = folded.get(&accum.name).map(|at| (*at, accum.name));
                found.push(node(Vec::new(), alone.free().to_vec(), total));
            }
            Statement::Write(_) => found.push(node(Vec::new(), alone.free().to_vec(), None)),
            _ if stores(stmt) => {
                for inner in stmt.nested() {
                    nodes(&inner, around, &values, folded, found);
                }
            }
            _ => found.push(node(alone.defined().to_vec(), alone.free().to_vec(), None)),
        }
    }
}

fn gcd(one: i64, other: i64) -> i64 {
    if other == 0 {
        one
    } else {
        gcd(other, one % other)
    }
}

/// Whether `l` may take more than one trip.
fn takes_trips(l: &Loop) -> bool {
    match &l.range {
        Some(_) => l.walk().trips() != Some(1),
        None => l.axis.extent.as_static() != Some(1),
    }
}

/// What `node` reads of the loops around it, as coordinates: the sum of those loops in each entry of an index and
/// in each other expression its value is computed from, each once, in the order of the innermost place it has in
/// an index.
fn coordinates(node: &Node) -> Result<Vec<Expression>> {
    let outside = |name: Name| node.around.iter().any(|l| l.axis.name == name);
    // A node that defines nothing, the update of a reduction, is told by what it reads.
    let roots = match node.defines.is_empty() {
        true => (node.reads.iter().copied())
            .filter(|name| !outside(*name))
            .collect(),
        false => node.defines.clone(),
    };
    let cone = Body::new((*node.values).clone()).cone(&roots)?;
    let mut found: Vec<(String, usize, Expression)> = Vec::new();
    let mut take = |entry: &Expression, place: usize| {
        let read: Vec<Expression> = match affine_form(entry, &outside) {
            Some((_, taken)) if taken.is_empty() => Vec::new(),
            Some((_, taken)) => {
                // The sum with no common factor, its first loop taken forward: `64 * i` reads the loop `i`.
                let common = taken.values().fold(0i64, |held, by| gcd(held, by.abs()));
                let turn = taken.values().next().map_or(1, |by| by.signum());
                let terms: Vec<String> = (taken.iter())
                    .map(|(name, by)| format!("{} * {name}", by / common * turn))
                    .collect();
                vec![sum(&terms.join(" + "))]
            }
            // No sum of the loops: each loop it reads is a coordinate of its own.
            None => (entry.free_vars().into_iter())
                .filter(|name| outside(*name))
                .map(|name| Expression::var(name.as_ref()))
                .collect(),
        };
        for coordinate in read {
            let text = coordinate.text();
            match found.iter_mut().find(|held| held.0 == text) {
                Some(held) => held.1 = held.1.max(place),
                None => found.push((text, place, coordinate)),
            }
        }
    };
    if node.defines.is_empty() {
        for entry in node.stmt.own_expressions() {
            take(&entry, 0);
        }
    }
    cone.walk(&mut |here| match &**here.stmt() {
        Statement::Load(load) => {
            for (place, entry) in load.index.iter().enumerate() {
                take(entry, place);
            }
        }
        other => {
            for entry in other.own_expressions() {
                take(&entry, 0);
            }
        }
    });
    found.sort_by_key(|held| held.1);
    Ok(found.into_iter().map(|held| held.2).collect())
}

/// How many places a value stands at, read off its readers.
struct Places<'a> {
    held: &'a [Node],
    readers: &'a [Vec<(usize, Name)>],
    gives: &'a [HashSet<Name>],
    computes: &'a dyn Fn(&Node) -> bool,
    memo: HashMap<(usize, Option<Name>), (u8, bool)>,
}

impl Places<'_> {
    /// How many places the value `name` of the node `at` stands at, two for two or more, every value of the node
    /// where no name is given, and whether a reader takes it across trips of a loop: the reader's own coordinates
    /// give a loop the value's leave open, so the value is the same at every trip of it. A reader that is not
    /// named passes its own places on, a store and a named reader are one place, and the update of a reduction
    /// stands where its total stands.
    fn stands(&mut self, at: usize, name: Option<Name>) -> (u8, bool) {
        if let Some(known) = self.memo.get(&(at, name)) {
            return *known;
        }
        // A value that reads the running total it is folded into is read by itself: it stands once on that way.
        self.memo.insert((at, name), (1, false));
        let (mut stands, mut across) = (0u8, false);
        for (reader, read) in self.readers[at].clone() {
            if name.is_some_and(|name| name != read) {
                continue;
            }
            let by = &self.held[reader];
            let further = (by.around.iter())
                .filter(|l| {
                    let name = &l.axis.name;
                    self.gives[reader].contains(name) && !self.gives[at].contains(name)
                })
                .any(takes_trips);
            let own = match &*by.stmt {
                Statement::Write(_) => 1,
                _ => {
                    let (stood, total) = match by.total {
                        Some((stood, total)) => (stood, Some(total)),
                        None => (reader, None),
                    };
                    let (own, _) = self.stands(stood, total);
                    let named = (self.computes)(&self.held[stood])
                        && !self.held[stood].defines.is_empty()
                        && own >= 2;
                    if named { 1 } else { own }
                }
            };
            across |= further && own > 0;
            stands = stands.saturating_add(if further { own.saturating_mul(2) } else { own });
        }
        let told = (stands.min(2), across);
        self.memo.insert((at, name), told);
        told
    }
}

/// The names of the values of `body`: for each kind of value that stands at two places, the ranges of its
/// coordinates, the values of one kind in a row along one coordinate one name.
pub fn names_of_values(body: &Body) -> Result<Stores> {
    let written = loops_in_their_digits(&written_out(body)?)?;
    let mut held = Vec::new();
    let none = HashMap::new();
    nodes(
        &written,
        &mut Vec::new(),
        &Arc::new(Vec::new()),
        &none,
        &mut held,
    );
    // Each node's readers, with the name each reads. A name bound again, a sum a later loop goes on with, is read
    // where it was last bound.
    let mut readers: Vec<Vec<(usize, Name)>> = vec![Vec::new(); held.len()];
    let mut bound: HashMap<Name, usize> = HashMap::new();
    for (at, node) in held.iter().enumerate() {
        for name in &node.reads {
            if let Some(by) = bound.get(name) {
                readers[*by].push((at, *name));
            }
        }
        for name in &node.defines {
            bound.insert(*name, at);
        }
    }
    let computes = |node: &Node| match &*node.stmt {
        Statement::Assign(_) | Statement::Select(_) | Statement::Call(_) | Statement::Recur(_) => {
            true
        }
        Statement::Loop(l) => !l.body.accums().is_empty(),
        _ => false,
    };
    // What each node reads of its loops, and which of them that gives. A store reads its cell.
    let mut out = Stores::default();
    let label = Name::new("name");
    let mut rows: Vec<Vec<Expression>> = Vec::with_capacity(held.len());
    let mut gives: Vec<HashSet<Name>> = Vec::with_capacity(held.len());
    for node in &held {
        let row = match &*node.stmt {
            Statement::Write(write) => write.index.to_vec(),
            _ => {
                // Where the sums of loops a value reads are no coordinates, the loops themselves are: a flat index
                // whose parts leave gaps says only which loops the value follows.
                let row = coordinates(node)?;
                match solve(&row, &node.around) {
                    Ok(_) => row,
                    Err(_) => {
                        let outside =
                            |name: &Name| node.around.iter().any(|l| l.axis.name == *name);
                        let mut apart: Vec<Expression> = Vec::new();
                        for name in row.iter().flat_map(Expression::free_vars) {
                            let alone = Expression::var(name.as_ref());
                            if outside(&name) && !apart.contains(&alone) {
                                apart.push(alone);
                            }
                        }
                        apart
                    }
                }
            }
        };
        let all = || node.around.iter().map(|l| l.axis.name).collect();
        gives.push(match solve(&row, &node.around) {
            Ok(solved) => (node.around.iter().map(|l| l.axis.name))
                .filter(|name| !solved.open.contains(name))
                .collect(),
            Err(_) => all(),
        });
        rows.push(row);
    }
    // Each value over its coordinates, where it stands at a place at all, and whether it is named.
    let mut told = Places {
        held: &held,
        readers: &readers,
        gives: &gives,
        computes: &computes,
        memo: HashMap::new(),
    };
    type Read = (Name, Vec<(Expression, Expression)>, String);
    let mut read: Vec<(bool, Read)> = Vec::new();
    let (serves, shared) = (Name::new("name"), Name::new("shared"));
    for (at, node) in held.iter().enumerate() {
        if !computes(node) {
            continue;
        }
        for name in &node.defines {
            let (stands, across) = told.stands(at, Some(*name));
            if stands == 0 {
                continue;
            }
            // Coordinates that are a sum of the ones ahead are dropped, and the rest solved again so that they are
            // numbered in a row.
            let first = match solve(&rows[at], &node.around) {
                Ok(first) => first,
                Err(why) => {
                    out.untold.push((label, why));
                    continue;
                }
            };
            let kept: Vec<Expression> = (rows[at].iter().zip(&first.ranges))
                .filter(|(_, range)| range.is_some())
                .map(|(entry, _)| entry.clone())
                .collect();
            let solved =
                solve(&kept, &node.around).expect("the coordinates kept solve as they did");
            let store = Write {
                output: label,
                index: kept.clone().into(),
                values: Arc::from([*name]),
                value_dtype: None,
                atomic: false,
                swizzle: Name::from("NONE"),
            };
            match kind_at(&node.values, &solved, &store)? {
                Ok(kind) => {
                    let ranges = solved.ranges.iter().flatten().cloned().collect();
                    // A value two statements read at its own trips is shared; one that serves several trips is a
                    // name.
                    let how = if across { serves } else { shared };
                    read.push((stands >= 2, (how, ranges, kind)));
                }
                Err(why) if stands >= 2 => out.untold.push((label, why)),
                Err(_) => {}
            }
        }
    }
    // Every value of a kind that is named is a cell of the name, and the kind serves several trips where one of
    // its values does.
    let mut kinds: HashMap<&String, Name> = HashMap::new();
    for (named, (how, _, kind)) in &read {
        if *named {
            let said = kinds.entry(kind).or_insert(*how);
            if *how == serves {
                *said = serves;
            }
        }
    }
    let mut seen: HashSet<(String, Vec<(Expression, Expression)>)> = HashSet::new();
    let mut nests = Vec::new();
    for (_, (_, ranges, kind)) in &read {
        if let Some(how) = kinds.get(kind)
            && seen.insert((kind.clone(), ranges.clone()))
        {
            nests.push(StoreNest::of(*how, ranges.clone(), kind.clone()));
        }
    }
    out.nests = in_rows(nests);
    Ok(out)
}

/// The subroutines of `body`, a normal form, as names: each over its parameters' ranges, a recurrence said to be
/// one. The subroutine of what a store writes is left out where its arguments tell every trip of the store apart:
/// it is the stored value at its cell, whose name is its buffer.
pub fn subroutines_of_form(body: &Body) -> Result<Stores> {
    fn within(body: &Body, found: &mut BTreeMap<Name, Arc<Subroutine>>) {
        body.walk(&mut |here| {
            if let Statement::Call(call) = &**here.stmt() {
                for target in std::iter::once(&call.target).chain(&call.recur) {
                    take(&target.0, found);
                }
            }
        });
    }
    fn take(target: &Arc<Subroutine>, found: &mut BTreeMap<Name, Arc<Subroutine>>) {
        if found.insert(target.name, target.clone()).is_none() {
            within(&target.body, found);
            if let Some(Seed::Value(seed)) = &target.seed {
                take(seed, found);
            }
        }
    }
    /// The subroutines of `scope` that are what a store writes at its own cell, with what they call.
    fn stored(
        scope: &Body,
        around: &mut Vec<Loop>,
        own: &mut HashSet<Name>,
        found: &mut BTreeMap<Name, Arc<Subroutine>>,
    ) {
        let calls: HashMap<Name, &Call> = (scope.stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Call(call) => Some((call.name, call)),
                _ => None,
            })
            .collect();
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) => {
                    let call = write.values.first().and_then(|value| calls.get(value));
                    // Where the arguments are no sums of the loops, the count says it: as many cells as trips.
                    let cells = |extents: Vec<Option<i64>>| {
                        (extents.into_iter())
                            .try_fold(1i64, |cells, extent| cells.checked_mul(extent?))
                    };
                    let told_apart = |call: &Call| match solve(&call.args, around) {
                        Ok(solved) => solved.open.is_empty(),
                        Err(_) => {
                            let over = call.target.axes.iter();
                            let held = cells(over.map(|axis| axis.extent.as_static()).collect());
                            let trips = |l: &Loop| match &l.range {
                                Some(_) => l.walk().trips(),
                                None => l.axis.extent.as_static(),
                            };
                            held.is_some() && held == cells(around.iter().map(trips).collect())
                        }
                    };
                    if let Some(call) = call
                        && call.target.seed.is_none()
                        && told_apart(call)
                    {
                        own.insert(call.target.name);
                        within(&call.target.body, found);
                    }
                }
                Statement::Loop(l) => {
                    around.push(l.clone());
                    stored(&l.body, around, own, found);
                    around.pop();
                }
                _ => {}
            }
        }
    }
    let mut found = BTreeMap::new();
    let mut own = HashSet::new();
    let body = &loops_in_their_digits(body)?;
    stored(body, &mut Vec::new(), &mut own, &mut found);
    within(body, &mut found);
    let mut out = Stores::default();
    for held in found.values().filter(|held| !own.contains(&held.name)) {
        let ranges = (held.axes.iter())
            .map(|axis| (Expression::int(0), axis.extent.expression.clone()))
            .collect();
        let label = match held.seed {
            Some(_) => Name::new("state"),
            None => Name::new("name"),
        };
        out.nests
            .push(StoreNest::of(label, ranges, held.name.to_string()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    fn read(text: &str) -> String {
        names_of_values(&parse_body(text).unwrap()).unwrap().text()
    }

    #[test]
    fn a_value_read_inside_a_loop_it_does_not_stand_in_is_named() {
        // The total of a row is read at every column: one computation that serves the columns.
        let row = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  for j in 0..8:\n    y = load X[i, j]\n    v = y * s\n    O[i, j] = v\n";
        assert_eq!(read(row), "name: c0 in 0..4");
    }

    #[test]
    fn a_value_read_once_where_it_stands_is_not_named() {
        let sum = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        assert_eq!(read(sum), "");
        let chain = "for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  z = tanh(y)\n  O[i] = z\n";
        assert_eq!(read(chain), "");
    }

    #[test]
    fn a_value_two_statements_read_is_named() {
        let both = "for i in 0..4:\n  x = load X[i]\n  y = exp(x)\n  z = tanh(y)\n  O[i] = z\n  P[i] = y\n";
        assert_eq!(read(both), "shared: c0 in 0..4");
    }

    #[test]
    fn a_value_inside_a_sum_that_two_sums_read_is_named() {
        // A score of a row and a column is folded into the row's greatest and into the row's total.
        let scores = "for i in 0..4:\n  for j in 0..8:\n    for d in 0..16:\n      q = load Q[i, d]\n      k = load K[j, d]\n      p = q * k\n      s <- add(s, p) over d\n    e = exp(s)\n    m <- maximum(m, s) over j\n    t <- add(t, e) over j\n  O[i] = m\n  P[i] = t\n";
        assert_eq!(read(scores), "shared: c0 in 0..4, c1 in 0..8");
    }
}
