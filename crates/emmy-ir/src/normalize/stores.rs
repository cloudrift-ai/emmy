//! The loops of a store and of a sum, read off the cells and checked on the way back.
//!
//! A store fills cells of a buffer, and a sum takes the cells its operands load. Which cells is the same however
//! the kernel was written: under one loop or a nest, from the first trip or the last. [`solve`] reads a row of
//! indices as loops over the coordinates, each range over the coordinates ahead of it, and [`solved`] holds that
//! guess to the way back: every trip of the loops read has to be a trip of the loops written. [`loops_read`]
//! says, as text, what is read of each store and each sum of a kernel, or why none is.
//!
//! No step of the writer calls it yet. What it does not tell is said, with the reason.

use std::collections::{BTreeMap, HashMap};

use crate::body::Body;
use crate::expr::{ExprClass, Expression, Interval, SimplifyCtx, affine_form, parse};
use crate::statement::*;
use crate::{Name, Result};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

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
}
