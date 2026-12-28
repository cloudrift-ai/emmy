//! The nests of a kernel's stores, read off what it stores.
//!
//! A store fills cells of a buffer. Which cells, and what each holds as a value of its cell, is the same however the
//! kernel was written: under one loop or a nest, in parts or whole, from the first trip or the last. This reading
//! takes the kernel written out and gives, for each buffer, its nests: the cells of one kind of value, with a loop
//! for each coordinate of the buffer and the range of each read level by level, a range over the coordinates ahead
//! of it.
//!
//! No step of the normal form calls it. It is read beside the normal form, on the same kernels, to count where the
//! two say the same loops around the same stores.
//!
//! What it does not tell is said, with the reason: a store under a test, an index that is no whole-number sum of the
//! loops around it, a coordinate the loops leave gaps in, a range that follows a loop the store does not name, and a
//! store a loop repeats at one cell.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::{loops_in_their_digits, operations, written_out};
use crate::body::Body;
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx, affine_form, parse};
use crate::solver::digits::{cut, divisors_in};
use crate::statement::*;
use crate::text::print::body_text;
use crate::{Name, Result};

/// One nest of the stores of a buffer: the range of each coordinate, a start and an end it stops short of, over the
/// coordinates ahead of it (`c0`, `c1`, …), and how many stores of the kernel are its parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoreNest {
    pub buffer: Name,
    pub ranges: Vec<(Expression, Expression)>,
    pub parts: usize,
    /// What a cell holds, as the text of its computation at the cell: two stores are one kind where this is one text.
    kind: String,
    /// The cells its value loads, each a buffer and its index over the coordinates of this nest.
    pub(super) loads: Vec<(Name, Vec<Expression>)>,
    /// The digits of each coordinate its value reads apart: a load that divides a coordinate by a number cuts it.
    pub(super) digits: Vec<Option<Digits>>,
    /// How far apart the values of each coordinate stand, where that is not one: a name's coordinate is the index
    /// of the cell it loads, and `X[2 * i]` is loaded at every second cell.
    pub(super) steps: Vec<i64>,
}

impl StoreNest {
    pub(super) fn of(
        buffer: Name,
        ranges: Vec<(Expression, Expression)>,
        kind: String,
    ) -> StoreNest {
        StoreNest {
            buffer,
            ranges,
            parts: 1,
            kind,
            loads: Vec::new(),
            digits: Vec::new(),
            steps: Vec::new(),
        }
    }
}

/// The nests of a kernel's stores, and each store that is not read with why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stores {
    pub nests: Vec<StoreNest>,
    pub untold: Vec<(Name, String)>,
    /// What is read and left as it is written, with why: a kind of value whose cells are no nest is given no name.
    pub refused: Vec<String>,
}

impl Stores {
    /// One line a nest, `buffer: c0 in 0..4, c1 in 0..c0 + 1`, and one a store that is not read, in the order of
    /// their text: what two readings of one kernel are compared by.
    pub fn text(&self) -> String {
        let nest = |held: &StoreNest| {
            let ranges: Vec<String> = (held.ranges.iter().enumerate())
                .map(|(at, (start, end))| {
                    let range = format!("c{at} in {}..{}", start.text(), end.text());
                    match held.steps.get(at) {
                        Some(by) if *by != 1 => format!("{range} by {by}"),
                        _ => range,
                    }
                })
                .collect();
            match ranges.is_empty() {
                true => format!("{}: one cell", held.buffer),
                false => format!("{}: {}", held.buffer, ranges.join(", ")),
            }
        };
        let mut lines: Vec<String> = self.nests.iter().map(nest).collect();
        lines
            .extend((self.untold.iter()).map(|(buffer, why)| format!("{buffer}: not read, {why}")));
        lines.extend(self.refused.iter().map(|why| format!("refused: {why}")));
        lines.sort();
        lines.join("\n")
    }
}

/// The nests of the stores of `body`. `joined` says whether the stores of one buffer that hold one kind of value
/// and stand in a row along one coordinate are one nest; without it each store is a nest, as it stands.
pub fn nests_of_stores(body: &Body, joined: bool) -> Result<Stores> {
    let written = loops_in_their_digits(&written_out(body)?)?;
    let mut found = Stores::default();
    parts(
        &written,
        &mut Vec::new(),
        &mut Vec::new(),
        false,
        &mut found,
    )?;
    if joined {
        found.nests = in_rows(found.nests);
    }
    Ok(found)
}

/// The stores of `scope`, each read as a nest: `around` are the loops around the scope, `values` the statements of
/// the scopes around it that store nothing, and `tested` whether a test stands around it.
fn parts(
    scope: &Body,
    around: &mut Vec<Loop>,
    values: &mut Vec<Arc<Statement>>,
    tested: bool,
    found: &mut Stores,
) -> Result<()> {
    let stores = |stmt: &Arc<Statement>| !Body::new(vec![stmt.clone()]).writes().is_empty();
    let held = values.len();
    values.extend(scope.stmts().iter().filter(|stmt| !stores(stmt)).cloned());
    for stmt in scope.stmts() {
        match &**stmt {
            Statement::Write(write) if tested => {
                let why = "it stands under a test".to_string();
                found.untold.push((write.output, why));
            }
            Statement::Write(write) => match nest(write, around, values)? {
                Ok(read) => found.nests.push(read),
                Err(why) => found.untold.push((write.output, why)),
            },
            Statement::Loop(l) if stores(stmt) => {
                around.push(l.clone());
                parts(&l.body, around, values, tested, found)?;
                around.pop();
            }
            _ if stores(stmt) => {
                for inner in stmt.nested() {
                    parts(&inner, around, values, true, found)?;
                }
            }
            _ => {}
        }
    }
    values.truncate(held);
    Ok(())
}

/// `text` read as an integer expression and simplified.
pub(super) fn sum(text: &str) -> Expression {
    let read = parse(text).unwrap_or_else(|_| Expression::var(text));
    let simple = read.simplify_as(&SimplifyCtx::empty(), ExprClass::Index);
    simple.unwrap_or(read)
}

/// A sum of whole multiples of names and what is left of it, written out.
#[derive(Clone)]
struct Sum {
    by: BTreeMap<Name, i64>,
    rest: String,
}

impl Sum {
    /// The sum and `times` of `other`.
    fn plus(&mut self, other: &Sum, times: i64) {
        for (name, by) in &other.by {
            let held = self.by.entry(*name).or_insert(0);
            *held += times * by;
            if *held == 0 {
                self.by.remove(name);
            }
        }
        self.rest = format!("{} + {times} * ({})", self.rest, other.rest);
    }

    fn text(&self) -> String {
        let terms = self.by.iter().map(|(name, by)| format!(" + {by} * {name}"));
        format!("({}){}", self.rest, terms.collect::<String>())
    }
}

/// What a row of whole-number sums says of the loops around it, the sums taken as coordinates in their order.
pub(super) struct Solved {
    /// The range of each coordinate, over the coordinates ahead of it; `None` for one that is a sum of those ahead
    /// of it and so no coordinate of its own.
    pub ranges: Vec<Option<(Expression, Expression)>>,
    /// Each loop the coordinates give, as what it is of them (`c0`, `c1`, …). A loop they leave open reads as its
    /// first trip.
    pub loops: HashMap<Name, Expression>,
    /// The loops the coordinates leave open: two trips of one stand at one row.
    pub open: Vec<Name>,
}

/// The digits of one coordinate, the one that steps furthest first: each one's step and how many values it takes.
pub(super) type Digits = Vec<(i64, i64)>;

/// The loops `around` solved from the coordinates `row`, each entry a sum of them, or why they are not.
///
/// The entries are taken in order. Each is a sum of loops: those an entry ahead has already given stand in it as
/// what they are of the coordinates, and what is left says the range. One loop left, taken once, gives its own
/// range moved by the rest of the sum. Several left that are the digits of one number, each taking as many trips as
/// the one above it steps by, are one coordinate over that number. Several left taken once each are one coordinate
/// over their sum, and stay open until an entry behind gives them. No loop left is one cell of a store, and no
/// coordinate of a value.
pub(super) fn solve(row: &[Expression], around: &[Loop]) -> std::result::Result<Solved, String> {
    let range = |l: &Loop| match &l.range {
        Some((start, end)) => (start.clone(), end.clone()),
        None => (Expression::int(0), l.axis.extent.expression.clone()),
    };
    let looped = |name: Name| around.iter().any(|l| l.axis.name == name);
    let held = |name: &Name| around.iter().find(|l| l.axis.name == *name);
    let mut solved: HashMap<Name, Sum> = HashMap::new();
    let mut ranges = Vec::with_capacity(row.len());
    for (at, entry) in row.iter().enumerate() {
        let Some((anchor, taken)) = affine_form(entry, &looped) else {
            return Err(format!("`{}` is no sum of its loops", entry.text()));
        };
        let cell = Name::new(&format!("c{at}"));
        let mut left = Sum {
            by: BTreeMap::new(),
            rest: anchor.text(),
        };
        for (name, by) in &taken {
            match solved.get(name) {
                Some(given) => left.plus(&given.clone(), *by),
                None => left.plus(
                    &Sum {
                        by: BTreeMap::from([(*name, 1)]),
                        rest: "0".into(),
                    },
                    *by,
                ),
            }
        }
        // The loops left, the one that steps furthest first, and the sum without them.
        let mut open: Vec<(i64, &Loop)> = (left.by.iter())
            .filter_map(|(name, by)| Some((*by, held(name)?)))
            .collect();
        open.sort_by_key(|(by, _)| std::cmp::Reverse(by.abs()));
        let mut base = left.clone();
        base.by.retain(|name, _| !looped(*name));
        let base = base.text();
        // A bound over the coordinates, where it reads no loop that is still open.
        // A bound over the coordinates. Where it follows a loop no coordinate gives, it is the furthest that loop
        // takes it: the row is the same at every trip of that loop, and stands over all of them.
        let placed = |bound: &Expression, solved: &HashMap<Name, Sum>, end: bool| {
            let given: HashMap<Name, Expression> = (solved.iter())
                .map(|(name, given)| (*name, sum(&given.text())))
                .collect();
            let mut placed = bound.substitute(&given);
            for _ in 0..around.len() {
                let Some(open) = placed.free_vars().into_iter().find(|name| looped(*name)) else {
                    break;
                };
                let (_, taken) = affine_form(&placed, &|name| name == open)?;
                let (from, to) = range(held(&open)?);
                let rises = taken.get(&open).copied().unwrap_or(0) > 0;
                let furthest = match rises == end {
                    true => sum(&format!("({}) - 1", to.text())),
                    false => from,
                };
                placed = placed.substitute(&HashMap::from([(open, furthest)]));
            }
            let follows = placed.free_vars().iter().any(|name| looped(*name));
            (!follows).then(|| placed.text())
        };
        let follows = || "a range follows a loop the row does not name".to_string();
        let gaps = || format!("the loops leave gaps along coordinate {at}");
        // A loop is `times` of the coordinate less the rest of the sum.
        let given = |times: i64, less: &Sum| {
            let mut given = Sum {
                by: BTreeMap::from([(cell, times)]),
                rest: "0".into(),
            };
            given.plus(less, -times);
            given
        };
        let bounds = match &open[..] {
            [] => None,
            [(by, l)] if by.abs() == 1 => {
                let (from, to) = range(l);
                let from = placed(&from, &solved, false).ok_or_else(follows)?;
                let to = placed(&to, &solved, true).ok_or_else(follows)?;
                let mut rest = left.clone();
                rest.by.remove(&l.axis.name);
                solved.insert(l.axis.name, given(*by, &rest));
                Some(match *by {
                    1 => (format!("{base} + ({from})"), format!("{base} + ({to})")),
                    _ => (
                        format!("{base} - ({to}) + 1"),
                        format!("{base} - ({from}) + 1"),
                    ),
                })
            }
            [(first, outer), rest @ ..] if *first > 1 => {
                // Digits: each loop under the first takes as many trips, from nought, as the one above it steps
                // by, and the last steps by one.
                let mut above = *first;
                for (by, l) in rest {
                    let trips = l.axis.extent.as_static().filter(|_| l.range.is_none());
                    if *by < 1 || trips.and_then(|trips| by.checked_mul(trips)) != Some(above) {
                        return Err(gaps());
                    }
                    let digit = format!("({cell} - ({base})) / {by} % {}", above / by);
                    let digit = Sum {
                        by: BTreeMap::new(),
                        rest: digit,
                    };
                    solved.insert(l.axis.name, digit);
                    above = *by;
                }
                if above != 1 {
                    return Err(gaps());
                }
                let (from, to) = range(outer);
                let from = placed(&from, &solved, false).ok_or_else(follows)?;
                let to = placed(&to, &solved, true).ok_or_else(follows)?;
                let digit = Sum {
                    by: BTreeMap::new(),
                    rest: format!("({cell} - ({base})) / {first}"),
                };
                solved.insert(outer.axis.name, digit);
                Some((
                    format!("{base} + {first} * ({from})"),
                    format!("{base} + {first} * ({to})"),
                ))
            }
            several if several.iter().all(|(by, _)| *by == 1) => {
                // Loops taken once each: the coordinate is their sum, and the first of them is the coordinate
                // less the others, which stay open.
                let (mut start, mut end) = (base.clone(), base.clone());
                for (_, l) in several {
                    let (from, to) = range(l);
                    let from = placed(&from, &solved, false).ok_or_else(follows)?;
                    let to = placed(&to, &solved, true).ok_or_else(follows)?;
                    start.push_str(&format!(" + ({from})"));
                    end.push_str(&format!(" + ({to}) - 1"));
                }
                let pivot = several[0].1.axis.name;
                let mut rest = left.clone();
                rest.by.remove(&pivot);
                solved.insert(pivot, given(1, &rest));
                Some((start, format!("{end} + 1")))
            }
            _ => return Err(gaps()),
        };
        // With every loop of the entry given, it is one value of the coordinates ahead and no range of its own.
        ranges.push(bounds.map(|(start, end)| (sum(&start), sum(&end))));
    }
    // What a loop is of the coordinates once every loop given behind it stands in: one left open reads as nought.
    let open: Vec<Name> = (around.iter().map(|l| l.axis.name))
        .filter(|name| !solved.contains_key(name))
        .collect();
    let mut loops: HashMap<Name, Expression> = HashMap::new();
    for l in around {
        let name = l.axis.name;
        let mut given = match solved.get(&name) {
            Some(given) => given.clone(),
            None => {
                loops.insert(name, range(l).0);
                continue;
            }
        };
        for _ in 0..around.len() {
            let Some(inner) = given.by.keys().copied().find(|inner| looped(*inner)) else {
                break;
            };
            let by = given.by.remove(&inner).unwrap_or(0);
            if let Some(of) = solved.get(&inner) {
                given.plus(&of.clone(), by);
            }
        }
        given.by.retain(|inner, _| !looped(*inner));
        loops.insert(name, sum(&given.text()));
    }
    Ok(Solved {
        ranges,
        loops,
        open,
    })
}

/// [`solve`], with what it gives checked on the way back: a range is a guess until every trip of the loops stands at a
/// cell of the nest, every cell of the nest at a trip of the loops, and each way undoes the other. A bound that
/// follows a loop the coordinates do not give in that order (a triangle with its loops the other way round, a
/// coordinate that is a sum of two loops) fails the check and is refused. So is a loop the coordinates leave open:
/// two trips of it stand at one cell.
pub(crate) fn solved(row: &[Expression], around: &[Loop]) -> std::result::Result<Solved, String> {
    use crate::elementwise::Operation as O;
    use crate::expr::presburger::decided_where;
    let found = solve(row, around)?;
    if let Some(open) = found.open.first() {
        return Err(format!("the loop {open} is no part of the cell"));
    }
    let range = |l: &Loop| match &l.range {
        Some((start, end)) => (start.clone(), end.clone()),
        None => (Expression::int(0), l.axis.extent.expression.clone()),
    };
    let coordinate = |at: usize| Name::new(&format!("c{at}"));
    // No interval is given: every bound is a test that must not fail.
    let wide = Interval::new(-(1 << 40), 1 << 40);
    let mut ctx = SimplifyCtx::default();
    for name in (around.iter().map(|l| l.axis.name)).chain((0..row.len()).map(coordinate)) {
        ctx = ctx.extend(&name, wide, None);
    }
    let outside = |at: Expression, (start, end): &(Expression, Expression)| {
        [
            Expression::binary(O::Less, at.clone(), start.clone()),
            Expression::binary(O::GreaterEqual, at, end.clone()),
        ]
    };
    // Where a trip is no trip of the loops, and where a cell is no cell of the nest.
    let no_trip: Vec<Expression> = (around.iter())
        .flat_map(|l| outside(Expression::var(&l.axis.name), &range(l)))
        .collect();
    let no_cell: Vec<Expression> = (found.ranges.iter().enumerate())
        .filter_map(|(at, range)| Some(outside(Expression::var(&coordinate(at)), range.as_ref()?)))
        .flatten()
        .collect();
    let forth: HashMap<Name, Expression> = (row.iter().enumerate())
        .map(|(at, entry)| (coordinate(at), entry.clone()))
        .collect();
    let back = &found.loops;
    let holds =
        |test: Expression, failed: &[Expression]| decided_where(&test, failed, &ctx) == Some(true);
    let inside = |at: &Expression,
                  (start, end): &(Expression, Expression),
                  by: &HashMap<Name, Expression>,
                  failed: &[Expression]| {
        holds(
            Expression::binary(O::LessEqual, start.substitute(by), at.clone()),
            failed,
        ) && holds(
            Expression::binary(O::Less, at.clone(), end.substitute(by)),
            failed,
        )
    };
    for (at, range) in found.ranges.iter().enumerate() {
        let Some(range) = range else { continue };
        if !inside(&row[at], range, &forth, &no_trip) {
            return Err(format!("a trip stands outside the range of c{at}"));
        }
        let again = row[at].substitute(back);
        if !holds(
            Expression::binary(O::Equal, again, Expression::var(&coordinate(at))),
            &no_cell,
        ) {
            return Err(format!("c{at} is not what its cell gives back"));
        }
    }
    for l in around {
        let (name, at) = (l.axis.name, &back[&l.axis.name]);
        if !inside(at, &range(l), back, &no_cell) {
            return Err(format!("a cell of the nest stands at no trip of {name}"));
        }
        if !holds(
            Expression::binary(O::Equal, at.substitute(&forth), Expression::var(&name)),
            &no_trip,
        ) {
            return Err(format!("{name} is not what its trip gives back"));
        }
    }
    Ok(found)
}

/// The loops of `body` as its cells say them, read off the body as it is given: a line for each store, with the nest
/// of the cells it stores, and a line for each sum, with the nest of the cells its operands load. Each is a guess
/// checked on the way back ([`solved`]), and a line says why where nothing is read.
///
/// The loops around a store are the coordinates of the buffer it stores. The loops of a sum are read the same way
/// off the indices of the loads under them, one load after another in the order given, the loops around the sum
/// standing in them as numbers.
pub fn loops_read(body: &Body) -> Result<String> {
    fn line(what: String, row: &[Expression], around: &[Loop]) -> String {
        match solved(row, around) {
            Ok(found) => {
                let ranges: Vec<String> = (found.ranges.iter().enumerate())
                    .filter_map(|(at, range)| {
                        let (start, end) = range.as_ref()?;
                        Some(format!("c{at} in {}..{}", start.text(), end.text()))
                    })
                    .collect();
                format!("{what}: {}", ranges.join(", "))
            }
            Err(why) => format!("{what}: refused: {why}"),
        }
    }
    fn loads(scope: &Body, out: &mut Vec<Expression>) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Load(load) => out.extend(load.index.iter().cloned()),
                other => other.nested().iter().for_each(|inner| loads(inner, out)),
            }
        }
    }
    fn read(
        scope: &Body,
        around: &mut Vec<Loop>,
        seen: &mut Vec<(Name, Name)>,
        out: &mut Vec<String>,
    ) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) => {
                    out.push(line(
                        format!("store {}", write.output),
                        &write.index,
                        around,
                    ));
                }
                Statement::Accum(accum) => {
                    // The loops it folds over: those it names, or the one it stands in.
                    let folded: Vec<Loop> = match accum.axes.is_empty() {
                        true => around.last().cloned().into_iter().collect(),
                        false => (around.iter())
                            .filter(|l| accum.axes.contains(&l.axis.name))
                            .cloned()
                            .collect(),
                    };
                    let Some(outer) = folded.first() else {
                        continue;
                    };
                    if seen.contains(&(accum.name, outer.axis.name)) {
                        continue;
                    }
                    seen.push((accum.name, outer.axis.name));
                    let mut row = Vec::new();
                    loads(&outer.body, &mut row);
                    let reads = |entry: &Expression| {
                        (entry.free_vars().iter())
                            .any(|name| folded.iter().any(|l| l.axis.name == *name))
                    };
                    row.retain(reads);
                    let over: Vec<String> =
                        folded.iter().map(|l| l.axis.name.to_string()).collect();
                    out.push(line(
                        format!("sum {} over {}", accum.name, over.join(", ")),
                        &row,
                        &folded,
                    ));
                }
                Statement::Loop(l) => {
                    around.push(l.clone());
                    read(&l.body, around, seen, out);
                    around.pop();
                }
                other => {
                    for inner in other.nested() {
                        read(&inner, around, seen, out);
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    read(body, &mut Vec::new(), &mut Vec::new(), &mut out);
    Ok(out.join("\n"))
}

/// What a store holds at its cell: its text, the cells it loads, each a buffer and its index over the coordinates,
/// and the statements themselves.
type Value = (String, Vec<(Name, Vec<Expression>)>, Body);

/// The statements `values` at the loops `solved` gives, cut to what the store of `write` at the cell `c0`, `c1`, …
/// reads.
fn at_the_cell(values: &[Arc<Statement>], solved: &Solved, write: &Write) -> Result<Body> {
    let cell: Vec<Expression> = (0..write.index.len())
        .map(|at| Expression::var(&format!("c{at}")))
        .collect();
    let mut held = values.to_vec();
    held.push(Arc::new(Statement::Write(Write {
        index: cell.into(),
        ..write.clone()
    })));
    let at_the_cell = Body::new(held).substitute(&solved.loops).pruned(&[])?;
    Ok(at_the_cell)
}

/// What a value holds at its cell with the numbers of its indexes apart: the text with each number a load adds to an entry of its index
/// left out, and those numbers in the order they stand. Two values with one such text are one kind at cells that
/// lie those numbers apart: the sum of row `64 * c0` and of row `64 * c0 + 1`.
pub(super) fn kind_apart(
    values: &[Arc<Statement>],
    solved: &Solved,
    write: &Write,
) -> Result<std::result::Result<(String, Vec<i64>), String>> {
    let at_the_cell = at_the_cell(values, solved, write)?;
    let mut numbers: Vec<i64> = Vec::new();
    let apart = at_the_cell.map_stmts(&mut |stmt| {
        let Statement::Load(load) = &**stmt else {
            return Some(stmt.clone());
        };
        let index: Vec<Expression> = (load.index.iter())
            .map(|entry| {
                let number = affine_form(entry, &|_| true).and_then(|(rest, _)| rest.int_literal());
                let Some(number) = number else {
                    return entry.clone();
                };
                let place = format!("_n{}", numbers.len());
                numbers.push(number);
                sum(&format!("({}) - {number} + {place}", entry.text()))
            })
            .collect();
        Some(Arc::new(Statement::Load(Load {
            index: index.into(),
            ..load.clone()
        })))
    });
    Ok(
        match operations(&apart).and_then(|formed| body_text(&formed)) {
            Ok(text) => Ok((text, numbers)),
            Err(error) => Err(format!("its value has no form at the cell: {error}")),
        },
    )
}

/// What the store of `write` holds at its cell `c0`, `c1`, …: the statements `values` at the loops `solved` gives,
/// in the one form of their operations, with the cells the value loads.
fn value_at(
    values: &[Arc<Statement>],
    solved: &Solved,
    write: &Write,
) -> Result<std::result::Result<Value, String>> {
    let at_the_cell = at_the_cell(values, solved, write)?;
    let mut loads = Vec::new();
    at_the_cell.walk(&mut |here| {
        if let Statement::Load(load) = &**here.stmt() {
            loads.push((load.input, load.index.to_vec()));
        }
    });
    Ok(
        match operations(&at_the_cell).and_then(|formed| body_text(&formed)) {
            Ok(text) => Ok((text, loads, at_the_cell)),
            Err(error) => Err(format!("its value has no form at the cell: {error}")),
        },
    )
}

/// The digits of each coordinate of `ranges` that `at_the_cell`, a value over the coordinates, reads apart: a
/// coordinate over a number of values from nought that a load divides by a number.
fn digits_read(at_the_cell: &Body, ranges: &[(Expression, Expression)]) -> Vec<Option<Digits>> {
    let whole = |(start, end): &(Expression, Expression)| {
        end.int_literal().filter(|_| start.int_literal() == Some(0))
    };
    let mut ctx = SimplifyCtx::empty();
    for (at, range) in ranges.iter().enumerate() {
        if let Some(extent) = whole(range) {
            let held = Interval::new(0, i128::from(extent) - 1);
            ctx = ctx.extend(&format!("c{at}"), held, Some(Expression::int(extent)));
        }
    }
    (ranges.iter().enumerate())
        .map(|(at, range)| {
            let name = Name::new(&format!("c{at}"));
            let by = divisors(at_the_cell, name, &ctx);
            let cut = cut(name, whole(range)?, &by, false)?;
            Some(
                cut.iter()
                    .rev()
                    .map(|digit| (digit.by, digit.extent))
                    .collect(),
            )
        })
        .collect()
}

/// The store `write` under the loops `around` as a nest over the coordinates of its buffer, or why it is none.
fn nest(
    write: &Write,
    around: &[Loop],
    values: &[Arc<Statement>],
) -> Result<std::result::Result<StoreNest, String>> {
    if write.values.len() != 1 {
        return Ok(Err("it stores several values".into()));
    }
    let solved = match solve(&write.index, around) {
        Ok(solved) => solved,
        Err(why) => return Ok(Err(why)),
    };
    if !solved.open.is_empty() {
        return Ok(Err("a loop repeats it at one cell".into()));
    }
    let (kind, loads, at_the_cell) = match value_at(values, &solved, write)? {
        Ok(read) => read,
        Err(why) => return Ok(Err(why)),
    };
    // A coordinate that is one value of those ahead is the cell there alone.
    let ranges: Vec<(Expression, Expression)> = (solved.ranges.iter().zip(write.index.iter()))
        .map(|(range, entry)| match range {
            Some(range) => range.clone(),
            None => {
                let at = entry.substitute(&solved.loops);
                (sum(&at.text()), sum(&format!("{} + 1", at.text())))
            }
        })
        .collect();
    let digits = digits_read(&at_the_cell, &ranges);
    Ok(Ok(StoreNest {
        buffer: write.output,
        ranges,
        parts: 1,
        kind,
        loads,
        digits,
        steps: Vec::new(),
    }))
}

/// `nests` with those of one buffer and one kind that stand in a row along one coordinate one nest: every other
/// range is theirs alike, and along that one each starts where another ends. Taken again until none is left, so a
/// grid of parts is one nest whichever coordinate is joined first.
pub(super) fn in_rows(nests: Vec<StoreNest>) -> Vec<StoreNest> {
    let mut groups: BTreeMap<(Name, String), Vec<StoreNest>> = BTreeMap::new();
    for held in nests {
        let key = (held.buffer, held.kind.clone());
        groups.entry(key).or_default().push(held);
    }
    let mut out = Vec::new();
    for mut group in groups.into_values() {
        while let Some((first, second, joined)) = pair_in_a_row(&group) {
            group.remove(first.max(second));
            group.remove(first.min(second));
            group.push(joined);
        }
        out.extend(group);
    }
    out
}

/// Two of `group` that differ in the range of one coordinate alone, the second starting where the first ends, and
/// the nest they make.
fn pair_in_a_row(group: &[StoreNest]) -> Option<(usize, usize, StoreNest)> {
    for (first, one) in group.iter().enumerate() {
        for (second, other) in group.iter().enumerate() {
            if first == second || one.ranges.len() != other.ranges.len() {
                continue;
            }
            let apart: Vec<usize> = (0..one.ranges.len())
                .filter(|at| one.ranges[*at] != other.ranges[*at])
                .collect();
            if let [at] = apart[..]
                && one.ranges[at].1 == other.ranges[at].0
            {
                let mut joined = one.clone();
                joined.ranges[at].1 = other.ranges[at].1.clone();
                if let Some(held) = joined.digits.get_mut(at) {
                    *held = None;
                }
                joined.parts += other.parts;
                return Some((first, second, joined));
            }
        }
    }
    None
}

/// The numbers the statements of `body` divide the coordinate `name` by, or take its remainder by.
fn divisors(body: &Body, name: Name, ctx: &SimplifyCtx) -> BTreeSet<i64> {
    let mut out = BTreeSet::new();
    for stmt in body.iter_stmts() {
        for e in stmt.own_expressions() {
            divisors_in(&e, name, ctx, &mut out);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    fn read(text: &str, joined: bool) -> String {
        nests_of_stores(&parse_body(text).unwrap(), joined)
            .unwrap()
            .text()
    }

    #[test]
    fn a_nest_is_read_off_the_cells_however_its_loops_are_written() {
        let nest = "for i in 0..2:\n  for d in 0..4:\n    x = load X[i, d]\n    O[i, d] = x\n";
        let one = "for h in 0..8:\n  x = load X[h / 4, h % 4]\n  O[h / 4, h % 4] = x\n";
        let turned = "for d in 0..4:\n  for i in 0..2:\n    x = load X[i, d]\n    O[i, d] = x\n";
        let back =
            "for i in 0..2:\n  for d in 0..4:\n    x = load X[1 - i, d]\n    O[1 - i, d] = x\n";
        let told = "O: c0 in 0..2, c1 in 0..4";
        for text in [nest, one, turned, back] {
            assert_eq!(read(text, true), told, "{text}");
        }
    }

    #[test]
    fn a_range_is_read_level_by_level() {
        let triangle =
            "for i in 0..4:\n  for j in 0..i + 1 of 4:\n    x = load X[i, j]\n    O[i, j] = x\n";
        assert_eq!(read(triangle, true), "O: c0 in 0..4, c1 in 0..c0 + 1");
        let diagonal = "for i in 0..4:\n  x = load X[i]\n  O[i, i] = x\n";
        assert_eq!(read(diagonal, true), "O: c0 in 0..4, c1 in c0..c0 + 1");
    }

    #[test]
    fn parts_of_one_kind_in_a_row_are_one_nest_and_another_kind_stays_apart() {
        let parts = "for i in 0..3 of 7:\n  x = load X[i]\n  O[i] = x\nfor i in 3..7 of 7:\n  x = load X[i]\n  O[i] = x\n";
        assert_eq!(read(parts, true), "O: c0 in 0..7");
        let cells = "x = load X[0]\nO[0] = x\nfor i in 1..7 of 7:\n  x = load X[i]\n  O[i] = x\n";
        assert_eq!(read(cells, true), "O: c0 in 0..7");
        let kinds = "for i in 0..3 of 7:\n  x = load X[i]\n  O[i] = x\nfor i in 3..7 of 7:\n  x = load Y[i]\n  O[i] = x\n";
        assert_eq!(read(kinds, true), "O: c0 in 0..3\nO: c0 in 3..7");
    }

    /// A range is a guess until it is checked on the way back.
    #[test]
    fn a_range_that_does_not_hold_on_the_way_back_is_refused() {
        let of = |text: &str| {
            let body = parse_body(text).unwrap();
            let mut around = Vec::new();
            let mut scope = body.clone();
            loop {
                let stmts = scope.stmts().to_vec();
                match &*stmts[0] {
                    Statement::Loop(l) => {
                        around.push(l.clone());
                        scope = l.body.clone();
                    }
                    Statement::Write(write) => {
                        return solved(&write.index, &around).map(|found| {
                            let ranges: Vec<String> = (found.ranges.iter())
                                .map(|range| match range {
                                    Some((start, end)) => {
                                        format!("{}..{}", start.text(), end.text())
                                    }
                                    None => "-".into(),
                                })
                                .collect();
                            ranges.join(", ")
                        });
                    }
                    _ => scope = Body::new(stmts[1..].to_vec()),
                }
            }
        };
        assert_eq!(
            of("for i in 0..4:\n  for j in 0..3:\n    O[i, j] = z\n").unwrap(),
            "0..4, 0..3"
        );
        assert_eq!(
            of("for j in 0..3:\n  for i in 0..4:\n    O[3 - i, j + 1] = z\n").unwrap(),
            "0..4, 1..4"
        );
        // A flat index is read by its digits only once the loop is a nest of them: that step is not built.
        assert!(of("for a in 0..12:\n  O[a / 3, a % 3] = z\n").is_err());
        // A triangle with its loops in the order of its coordinates is read, and the other way round refused.
        assert_eq!(
            of("for i in 0..4:\n  for j in 0..i + 1:\n    O[i, j] = z\n").unwrap(),
            "0..4, 0..c0 + 1"
        );
        assert!(of("for j in 0..4:\n  for i in j..4:\n    O[i, j] = z\n").is_err());
        assert!(of("for i in 0..4:\n  for j in 0..3:\n    O[i + j, j] = z\n").is_err());
        // A loop that is no part of the cell stores it again.
        assert!(of("for i in 0..4:\n  for j in 0..3:\n    O[i] = z\n").is_err());
    }

    /// The loops of a sum are read off the cells its operands load.
    #[test]
    fn the_loops_of_a_sum_are_read_off_its_loads() {
        let of = |text: &str| loops_read(&parse_body(text).unwrap()).unwrap();
        let product = "for i in 0..4:\n  for j in 0..5:\n    for k in 0..8:\n      x = load X[i, k]\n      w = load W[k, j]\n      p = x * w\n      s <- add(s, p) over k\n    O[i, j] = s\n";
        assert_eq!(
            of(product),
            "sum s over k: c0 in 0..8\nstore O: c0 in 0..4, c1 in 0..5"
        );
        let backwards = "for i in 0..4:\n  for k in 0..8:\n    x = load X[i, 7 - k]\n    s <- add(s, x) over k\n  O[i] = s\n";
        assert_eq!(
            of(backwards),
            "sum s over k: c0 in 0..8\nstore O: c0 in 0..4"
        );
        let two = "for k in 0..8:\n  for m in 0..3 seed=false:\n    x = load X[m, k]\n    s <- add(s, x) over k, m\nO[0] = s\n";
        assert_eq!(
            of(two),
            "sum s over k, m: c0 in 0..3, c1 in 0..8\nstore O: "
        );
        // A sum whose operand does not read its loop, and one whose loads change places half way, are refused.
        let counted = "for k in 0..8:\n  x = load X[0]\n  s <- add(s, x) over k\nO[0] = s\n";
        assert!(of(counted).starts_with("sum s over k: refused"));
    }

    #[test]
    fn what_is_not_read_is_said() {
        let gaps = "for i in 0..4:\n  x = load X[i]\n  O[2 * i] = x\n";
        assert_eq!(
            read(gaps, true),
            "O: not read, the loops leave gaps along coordinate 0"
        );
        let repeated = "for i in 0..4:\n  for j in 0..2:\n    x = load X[i, j]\n    O[i] = x\n";
        assert_eq!(
            read(repeated, true),
            "O: not read, a loop repeats it at one cell"
        );
    }
}
