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

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use super::{loops_in_their_digits, operations, written_out};
use crate::body::Body;
use crate::expr::{ExprClass, Expression, SimplifyCtx, affine_form, parse};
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
}

/// The nests of a kernel's stores, and each store that is not read with why.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stores {
    pub nests: Vec<StoreNest>,
    pub untold: Vec<(Name, String)>,
}

impl Stores {
    /// One line a nest, `buffer: c0 in 0..4, c1 in 0..c0 + 1`, and one a store that is not read, in the order of
    /// their text: what two readings of one kernel are compared by.
    pub fn text(&self) -> String {
        let nest = |held: &StoreNest| {
            let ranges: Vec<String> = (held.ranges.iter().enumerate())
                .map(|(at, (start, end))| format!("c{at} in {}..{}", start.text(), end.text()))
                .collect();
            format!("{}: {}", held.buffer, ranges.join(", "))
        };
        let mut lines: Vec<String> = self.nests.iter().map(nest).collect();
        lines
            .extend((self.untold.iter()).map(|(buffer, why)| format!("{buffer}: not read, {why}")));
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
fn sum(text: &str) -> Expression {
    let read = parse(text).unwrap_or_else(|_| Expression::var(text));
    let simple = read.simplify_as(&SimplifyCtx::empty(), ExprClass::Index);
    simple.unwrap_or(read)
}

/// The store `write` under the loops `around` as a nest over the coordinates of its buffer, or why it is none.
///
/// The coordinates are taken in the order of the buffer. Each is a sum of loops: those a coordinate ahead has already
/// given stand in it as what they are of those coordinates, and what is left says the range. One loop left, taken
/// once, gives its own range moved by the rest of the sum. Several left are one coordinate where they are its
/// digits: each takes as many trips as the one above it steps by. No loop left is one cell.
fn nest(
    write: &Write,
    around: &[Loop],
    values: &[Arc<Statement>],
) -> Result<std::result::Result<StoreNest, String>> {
    let [value] = &write.values[..] else {
        return Ok(Err("it stores several values".into()));
    };
    let range = |l: &Loop| match &l.range {
        Some((start, end)) => (start.clone(), end.clone()),
        None => (Expression::int(0), l.axis.extent.expression.clone()),
    };
    let looped = |name: Name| around.iter().any(|l| l.axis.name == name);
    let mut solved: HashMap<Name, Expression> = HashMap::new();
    let mut ranges = Vec::with_capacity(write.index.len());
    for (at, entry) in write.index.iter().enumerate() {
        let Some((anchor, taken)) = affine_form(entry, &looped) else {
            return Ok(Err(format!("`{}` is no sum of its loops", entry.text())));
        };
        let cell = format!("c{at}");
        let mut base = format!("({})", anchor.text());
        let mut open: Vec<(i64, &Loop)> = Vec::new();
        for (name, by) in &taken {
            match solved.get(name) {
                Some(given) => base.push_str(&format!(" + {by} * ({})", given.text())),
                None => {
                    let held = around.iter().find(|l| l.axis.name == *name);
                    open.push((*by, held.expect("a loop around the store")));
                }
            }
        }
        // The loops left, the one that steps furthest first.
        open.sort_by_key(|(by, _)| std::cmp::Reverse(by.abs()));
        let follows = |bound: &Expression, solved: &HashMap<Name, Expression>| {
            bound
                .free_vars()
                .iter()
                .any(|name| looped(*name) && !solved.contains_key(name))
        };
        let placed = |bound: &Expression, solved: &HashMap<Name, Expression>| {
            bound.substitute(solved).text()
        };
        let (start, end) = match &open[..] {
            [] => (base.clone(), format!("{base} + 1")),
            [(by, l)] if by.abs() == 1 => {
                let (from, to) = range(l);
                if follows(&from, &solved) || follows(&to, &solved) {
                    return Ok(Err("a range follows a loop the store does not name".into()));
                }
                let (from, to) = (placed(&from, &solved), placed(&to, &solved));
                match *by {
                    1 => {
                        solved.insert(l.axis.name, sum(&format!("{cell} - ({base})")));
                        (format!("{base} + ({from})"), format!("{base} + ({to})"))
                    }
                    _ => {
                        solved.insert(l.axis.name, sum(&format!("{base} - {cell}")));
                        (
                            format!("{base} - ({to}) + 1"),
                            format!("{base} - ({from}) + 1"),
                        )
                    }
                }
            }
            [(first, outer), rest @ ..] if *first > 0 => {
                // Digits: each loop under the first takes as many trips, from nought, as the one above it steps
                // by, and the last steps by one.
                let mut above = *first;
                for (by, l) in rest {
                    let trips = l.axis.extent.as_static().filter(|_| l.range.is_none());
                    if *by < 1 || trips.and_then(|trips| by.checked_mul(trips)) != Some(above) {
                        return Ok(Err(format!("the loops leave gaps along coordinate {at}")));
                    }
                    let digit = format!("({cell} - ({base})) / {by} % {}", above / by);
                    solved.insert(l.axis.name, sum(&digit));
                    above = *by;
                }
                if above != 1 {
                    return Ok(Err(format!("the loops leave gaps along coordinate {at}")));
                }
                let (from, to) = range(outer);
                if follows(&from, &solved) || follows(&to, &solved) {
                    return Ok(Err("a range follows a loop the store does not name".into()));
                }
                let (from, to) = (placed(&from, &solved), placed(&to, &solved));
                solved.insert(
                    outer.axis.name,
                    sum(&format!("({cell} - ({base})) / {first}")),
                );
                (
                    format!("{base} + {first} * ({from})"),
                    format!("{base} + {first} * ({to})"),
                )
            }
            _ => return Ok(Err(format!("the loops leave gaps along coordinate {at}"))),
        };
        ranges.push((sum(&start), sum(&end)));
    }
    if around.iter().any(|l| !solved.contains_key(&l.axis.name)) {
        return Ok(Err("a loop repeats it at one cell".into()));
    }
    // What a cell holds: the values around the store at the cell, in the one form of their operations.
    let cell: Vec<Expression> = (0..write.index.len())
        .map(|at| Expression::var(&format!("c{at}")))
        .collect();
    let mut held = values.to_vec();
    held.push(Arc::new(Statement::Write(Write {
        index: cell.into(),
        values: Arc::from([*value]),
        ..write.clone()
    })));
    let at_the_cell = Body::new(held).substitute(&solved).pruned(&[])?;
    let kind = match operations(&at_the_cell).and_then(|formed| body_text(&formed)) {
        Ok(text) => text,
        Err(error) => return Ok(Err(format!("its value has no form at the cell: {error}"))),
    };
    Ok(Ok(StoreNest {
        buffer: write.output,
        ranges,
        parts: 1,
        kind,
    }))
}

/// `nests` with those of one buffer and one kind that stand in a row along one coordinate one nest: every other
/// range is theirs alike, and along that one each starts where another ends. Taken again until none is left, so a
/// grid of parts is one nest whichever coordinate is joined first.
fn in_rows(nests: Vec<StoreNest>) -> Vec<StoreNest> {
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
                joined.parts += other.parts;
                return Some((first, second, joined));
            }
        }
    }
    None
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
