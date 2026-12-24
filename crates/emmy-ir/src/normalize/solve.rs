//! The parameters of one computation that stands at several places, found as the relationships between them.
//!
//! Each place passes an integer expression of its own coordinates for each parameter of the computation as it was
//! read: a table, a row a place and a column a parameter. A place reads its coordinates in their digits
//! ([`in_its_digits`]): one it reads through a quotient or a remainder by a number is the sum of its digits there, so
//! what a place holds is a sum of them, or a choice between sums, and no quotient. A column that is a sum of other
//! columns, each taken some whole times, and a number, the same at every place, is no parameter: the body computes
//! it from them. So is a column that is one expression of the others at every place, a clamp of another. Every other
//! column is a parameter, over the values the places pass for it between them, and a place passes what it holds
//! there. No place is chosen, and no shape of relationship is looked for one by one.
//!
//! A column that holds a number in digits at every place, a block and a row in it, is read as its digits first:
//! two columns that share a block are then told to, where the sums alone say only that they differ. Digits that
//! tie to nothing, and fill no smaller a box than their sum, are one column again.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::digits::{digits_of, divisors_in};
use super::outline::summed;
use crate::Name;
use crate::axis::SYMBOLIC_AXIS_HI;
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, SimplifyCtx};

/// A ratio of two integers, in lowest terms, the divisor above zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ratio(i128, i128);

impl Ratio {
    fn of(value: i128) -> Ratio {
        Ratio(value, 1)
    }

    fn new(over: i128, under: i128) -> Ratio {
        fn common(a: i128, b: i128) -> i128 {
            match b {
                0 => a.abs(),
                _ => common(b, a % b),
            }
        }
        let by = common(over, under).max(1) * under.signum();
        Ratio(over / by, under / by)
    }

    fn times(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.0, self.1 * other.1)
    }

    fn less(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.1 - other.0 * self.1, self.1 * other.1)
    }

    fn over(self, other: Ratio) -> Ratio {
        Ratio::new(self.0 * other.1, self.1 * other.0)
    }

    fn is_zero(self) -> bool {
        self.0 == 0
    }

    fn whole(self) -> Option<i128> {
        (self.1 == 1).then_some(self.0)
    }
}

/// An integer expression as a sum: what it reads, each by the number it takes it by, and the number it adds. What
/// is no sum, no multiple by a number and no coordinate is read whole, told by its text: a quotient that was left.
#[derive(Clone, Debug, Default)]
struct Row {
    terms: BTreeMap<String, (i64, Expression)>,
    number: i64,
}

fn read(e: &Expression, by: i64, row: &mut Row) {
    if let Some(value) = e.int_literal() {
        row.number += by * value;
        return;
    }
    match e.operation() {
        Some((Operation::Add, [a, b])) => {
            read(a, by, row);
            read(b, by, row);
        }
        Some((Operation::Subtract, [a, b])) => {
            read(a, by, row);
            read(b, -by, row);
        }
        Some((Operation::Negative, [a])) => read(a, -by, row),
        Some((Operation::Multiply, [a, b])) if a.int_literal().is_some() => {
            read(b, by * a.int_literal().unwrap_or(0), row)
        }
        Some((Operation::Multiply, [a, b])) if b.int_literal().is_some() => {
            read(a, by * b.int_literal().unwrap_or(0), row)
        }
        _ => {
            let held = row.terms.entry(e.text()).or_insert((0, e.clone()));
            held.0 += by;
            if held.0 == 0 {
                row.terms.remove(&e.text());
            }
        }
    }
}

impl Row {
    fn of(e: &Expression) -> Row {
        let mut row = Row::default();
        read(e, 1, &mut row);
        row
    }

    /// The row less `least`, a `step`th of it, as an expression.
    fn expression(&self, least: i128, step: i128) -> Expression {
        let number = Expression::int(((i128::from(self.number) - least) / step) as i64);
        self.terms.values().fold(number, |sum, (by, read)| {
            let by = Expression::int((i128::from(*by) / step) as i64);
            let term = Expression::binary(Operation::Multiply, by, read.clone());
            Expression::binary(Operation::Add, sum, term)
        })
    }

    /// The least and the greatest value it takes under the ranges `ctx`.
    fn range(&self, ctx: &SimplifyCtx) -> Option<Interval> {
        let span: Option<Vec<(i128, Interval)>> = (self.terms.values())
            .map(|(by, read)| Some(((*by).into(), read.range(ctx)?)))
            .collect();
        Some(spans(&span?, self.number.into()))
    }

    /// `by` of this row and one of `low`: a digit and the digit under it as one number.
    fn over(&self, by: i64, low: &Row) -> Row {
        let mut sum = low.clone();
        sum.number += by * self.number;
        for (text, (taken, read)) in &self.terms {
            let held = sum.terms.entry(text.clone()).or_insert((0, read.clone()));
            held.0 += by * taken;
        }
        sum.terms.retain(|_, (taken, _)| *taken != 0);
        sum
    }
}

/// A solution of `a * x = b` in whole numbers over `unknowns` unknowns, `a` given by its rows, an unknown the rows
/// leave free at zero: `None` where there is none, or it is not whole.
fn whole(a: &[Vec<Ratio>], b: &[Ratio], unknowns: usize) -> Option<Vec<i128>> {
    let mut rows: Vec<Vec<Ratio>> = (a.iter().zip(b))
        .map(|(row, right)| row.iter().copied().chain([*right]).collect())
        .collect();
    let mut pivots: Vec<usize> = Vec::with_capacity(unknowns);
    for column in 0..unknowns {
        let at = pivots.len();
        let Some(found) = (at..rows.len()).find(|row| !rows[*row][column].is_zero()) else {
            continue;
        };
        rows.swap(at, found);
        let pivot = rows[at][column];
        for value in rows[at].iter_mut() {
            *value = value.over(pivot);
        }
        for other in (0..rows.len()).filter(|other| *other != at) {
            let by = rows[other][column];
            if by.is_zero() {
                continue;
            }
            let from = rows[at].clone();
            for (value, held) in rows[other].iter_mut().zip(&from) {
                *value = value.less(by.times(*held));
            }
        }
        pivots.push(column);
    }
    // A row past the pivots that still asks for something has no solution.
    if rows[pivots.len()..]
        .iter()
        .any(|row| !row[unknowns].is_zero())
    {
        return None;
    }
    let mut found = vec![Some(0); unknowns];
    for (at, column) in pivots.into_iter().enumerate() {
        found[column] = rows[at][unknowns].whole();
    }
    found.into_iter().collect()
}

/// What the table of one computation at several places comes to: how many values each parameter takes, the sides
/// of the box; what each hole is of the parameters; and what each place passes for each parameter.
#[derive(Debug, Clone)]
pub(super) struct Solved {
    pub sides: Vec<u128>,
    pub stands: Vec<Expression>,
    pub passed: Vec<Vec<Expression>>,
}

/// The range of the sum of `terms` and `number`, each term over its own range.
fn spans(terms: &[(i128, Interval)], number: i128) -> Interval {
    terms
        .iter()
        .fold(Interval::new(number, number), |sum, (by, range)| {
            let (one, other) = (by * range.lo, by * range.hi);
            Interval::new(sum.lo + one.min(other), sum.hi + one.max(other))
        })
}

/// One column of the table: a parameter of the computation as it was read, the `hole`th, or a digit of one, with the
/// number `weight` the parameter takes it by, and what each place holds there.
#[derive(Clone)]
struct Column {
    hole: usize,
    weight: i64,
    rows: Vec<Row>,
}

impl Column {
    /// The least value the places hold there, how far apart the values lie, and how many there are from the least
    /// to the greatest. `None` where a place reads something of no known range.
    fn side(&self, given: &[&SimplifyCtx]) -> Option<(i128, i128, u128)> {
        let mut read: Option<Interval> = None;
        for (row, ctx) in self.rows.iter().zip(given) {
            let held = row.range(ctx)?;
            read = Some(read.map_or(held, |read| read.hull(held)));
        }
        let (read, first) = (read?, i128::from(self.rows.first()?.number));
        let step = self.rows.iter().fold(0, |step, row| {
            let step = common(step, i128::from(row.number) - first);
            (row.terms.values()).fold(step, |step, (by, _)| common(step, (*by).into()))
        });
        let step = step.max(1);
        Some((read.lo, step, ((read.hi - read.lo) / step + 1) as u128))
    }
}

/// What the relationships between the columns come to: how many values each parameter takes, what each column is of
/// the parameters, what each place passes for each parameter, and which parameter a column is, where it is one.
struct Related {
    sides: Vec<u128>,
    stands: Vec<Expression>,
    passed: Vec<Vec<Expression>>,
    of: Vec<Option<usize>>,
}

/// The relationships between `columns`, each place under its ranges `given`. A column of a hole of `alone` is a
/// parameter whatever it is of the others. `None` where a place reads something of no known range.
fn related(
    columns: &[Column],
    alone: &[bool],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
) -> Option<Related> {
    let places = given.len();
    let (binary, kept) = (Expression::binary, |param: usize| {
        Expression::var(&named(param))
    });
    // What each place reads, by its text. A column is a row of numbers: for each place how far it takes each thing
    // the place reads, and the number it adds there.
    let mut read: Vec<BTreeMap<String, Expression>> = vec![BTreeMap::new(); places];
    for column in columns {
        for (row, read) in column.rows.iter().zip(read.iter_mut()) {
            for (text, (_, held)) in &row.terms {
                read.entry(text.clone()).or_insert_with(|| held.clone());
            }
        }
    }
    let mut starts = Vec::with_capacity(places);
    let width = read.iter().fold(0, |width, read| {
        starts.push(width);
        width + read.len() + 1
    });
    let added = |place: usize| starts[place] + read[place].len();
    let numbers = |rows: &[Row]| -> Vec<Ratio> {
        let mut out = vec![Ratio::of(0); width];
        for (place, row) in rows.iter().enumerate() {
            for (at, text) in read[place].keys().enumerate() {
                let by = row.terms.get(text).map_or(0, |held| held.0);
                out[starts[place] + at] = Ratio::of(by.into());
            }
            out[added(place)] = Ratio::of(row.number.into());
        }
        out
    };
    // The rows every other is asked of: the number one at every place, then each parameter as what a place passes.
    let mut one = vec![Ratio::of(0); width];
    for place in 0..places {
        one[added(place)] = Ratio::of(1);
    }
    let mut basis: Vec<Vec<Ratio>> = vec![one];
    let mut found = Related {
        sides: Vec::new(),
        stands: vec![Expression::int(0); columns.len()],
        passed: vec![Vec::new(); places],
        of: vec![None; columns.len()],
    };
    let mut under = SimplifyCtx::empty();
    // The columns are read each of those ahead of it. What a column reads says its place: a coordinate ahead of a
    // quotient of one, and that ahead of a quotient of the quotient. Of those that read alike the one of the fewest
    // values stands first, so the box is the least: a coordinate ahead of a sum of two.
    let sides: Vec<(i128, i128, u128)> = (columns.iter())
        .map(|column| column.side(given))
        .collect::<Option<_>>()?;
    let plainness = |at: &usize| {
        let terms = columns[*at].rows.iter().flat_map(|row| row.terms.values());
        (
            terms.map(|(_, held)| held.height()).max(),
            sides[*at].2,
            *at,
        )
    };
    let mut order: Vec<usize> = (0..columns.len()).collect();
    order.sort_by_key(plainness);
    for at in order {
        let column = &columns[at];
        let (least, step, count) = sides[at];
        let most = least + step * (count as i128 - 1);
        let row = numbers(&column.rows);
        let params = basis.len() - 1;
        // A sum of the parameters, each taken some whole times, and a number, the same at every place.
        let sum = || -> Option<Expression> {
            let rows: Vec<Vec<Ratio>> = (0..width)
                .map(|dim| basis.iter().map(|held| held[dim]).collect())
                .collect();
            let by = whole(&rows, &row, basis.len())?;
            let terms = by[1..].iter().enumerate().filter(|(_, by)| **by != 0);
            Some(
                terms.fold(Expression::int(by[0] as i64), |sum, (param, by)| {
                    let term = binary(
                        Operation::Multiply,
                        Expression::int(*by as i64),
                        kept(param),
                    );
                    binary(Operation::Add, sum, term)
                }),
            )
        };
        // Each thing a place reads as the sum of the parameters it is there, where it is one.
        let known = |place: usize| -> Vec<(Expression, Expression)> {
            let things: Vec<&Expression> = read[place].values().collect();
            let rows: Vec<Vec<Ratio>> = (0..things.len())
                .map(|dim| {
                    basis[1..]
                        .iter()
                        .map(|held| held[starts[place] + dim])
                        .collect()
                })
                .collect();
            let mut out = Vec::new();
            for (dim, thing) in things.iter().enumerate() {
                let unit: Vec<Ratio> = (0..things.len())
                    .map(|other| Ratio::of((other == dim).into()))
                    .collect();
                let Some(by) = whole(&rows, &unit, params) else {
                    continue;
                };
                let terms = by.iter().enumerate().filter(|(_, by)| **by != 0);
                let sum = terms.fold(Expression::int(0), |sum, (param, by)| {
                    let more = basis[param + 1][added(place)].whole().unwrap_or(0);
                    let past = binary(
                        Operation::Subtract,
                        kept(param),
                        Expression::int(more as i64),
                    );
                    let term = binary(Operation::Multiply, Expression::int(*by as i64), past);
                    binary(Operation::Add, sum, term)
                });
                out.push(((*thing).clone(), sum));
            }
            out
        };
        // Or one expression of the parameters: what a place holds there, with each thing it reads the parameters it
        // is, where every place that passes what it passes then reads what it holds.
        let expression = || -> Option<Expression> {
            let mut tried: Vec<String> = Vec::new();
            for place in 0..places {
                let mut known = known(place);
                // What is no coordinate first, the longest first: a quotient ahead of the coordinate it divides.
                known.sort_by_key(|(thing, _)| {
                    (thing.as_var().is_some(), std::cmp::Reverse(thing.height()))
                });
                let mut held = column.rows[place].expression(0, 1);
                let mut bare: HashMap<Name, Expression> = HashMap::new();
                for (thing, of) in &known {
                    match thing.as_var() {
                        Some(name) => drop(bare.insert(*name, of.clone())),
                        None => held = held.replacing(thing, of),
                    }
                }
                let held = held.substitute(&bare);
                let held = held.simplify(&under).unwrap_or(held);
                let of_them = |name: &Name| (0..params).any(|param| named(param) == *name);
                if !held.free_vars().iter().all(of_them) || tried.contains(&held.text()) {
                    continue;
                }
                tried.push(held.text());
                let holds = (0..places).all(|other| {
                    let at: HashMap<Name, Expression> = (found.passed[other].iter().enumerate())
                        .map(|(param, passed)| (named(param), passed.clone()))
                        .collect();
                    let spelled = |e: &Expression| summed(e, given[other]).text();
                    spelled(&held.substitute(&at)) == spelled(&column.rows[other].expression(0, 1))
                });
                if holds {
                    return Some(held);
                }
            }
            None
        };
        // The body computes it only where that stays, over the whole box, among the values the places read there:
        // a sum of two parameters that the places read up to 12 is no sum of them where the box takes it to 13.
        let inside = |held: &Expression| {
            let read = held.range(&under);
            read.is_some_and(|read| least <= read.lo && read.hi <= most)
        };
        let computed = match alone[column.hole] {
            true => None,
            false => sum().or_else(expression).map(|held| summed(&held, &under)),
        };
        if let Some(held) = computed.filter(inside) {
            found.stands[at] = held;
            continue;
        }
        // A parameter: over the values the places hold there between them, and each passes what it holds.
        let param = found.sides.len();
        under = under.extend(&named(param), Interval::new(0, count as i128 - 1), None);
        for (place, held) in column.rows.iter().enumerate() {
            let passed = held.expression(least, step);
            found.passed[place].push(passed.simplify(given[place]).unwrap_or(passed));
        }
        let (least, step) = (Ratio::of(least), Ratio::of(step));
        let passed = row.iter().zip(&basis[0]);
        basis.push(
            passed
                .map(|(held, one)| held.less(one.times(least)).over(step))
                .collect(),
        );
        let stands = binary(
            Operation::Multiply,
            Expression::int(step.0 as i64),
            kept(param),
        );
        let stands = binary(Operation::Add, Expression::int(least.0 as i64), stands);
        found.stands[at] = summed(&stands, &under);
        found.sides.push(count);
        found.of[at] = Some(param);
    }
    Some(found)
}

/// The parameters of the computation whose places hold `table[place][hole]`, each place under its ranges `given`.
/// `None` where a place reads something of no known range.
pub(super) fn solve(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
) -> Option<Solved> {
    let stated = table.first()?.len();
    // Each place reads its coordinates in their digits: the places as stated are kept for what they read and pass.
    let cut: Vec<_> = (table.iter().zip(given))
        .map(|(place, ctx)| in_its_digits(place, ctx))
        .collect();
    let (whole, own) = (table, given);
    let table: Vec<&Vec<Expression>> = cut.iter().map(|cut| &cut.0).collect();
    let given: &[&SimplifyCtx] = &cut.iter().map(|cut| &cut.1).collect::<Vec<_>>();
    let rows: Vec<Vec<Row>> = (table.iter())
        .map(|place| place.iter().map(Row::of).collect())
        .collect();
    // A hole at which the answer does not hold is a parameter as it stands, and the rest is found again.
    let mut alone = vec![false; stated];
    loop {
        let mut columns: Vec<Column> = Vec::new();
        for hole in 0..stated {
            let held: Vec<Row> = rows.iter().map(|place| place[hole].clone()).collect();
            let digits = match alone[hole] {
                true => vec![(1, held)],
                false => in_digits(held, given, 1)?,
            };
            columns.extend(
                digits
                    .into_iter()
                    .map(|(weight, rows)| Column { hole, weight, rows }),
            );
        }
        let mut found = related(&columns, &alone, given, named)?;
        // Digits of one hole that tie to nothing, no column computed from them and none of them computed, and that
        // fill no smaller a box than their sum, are one column again: the two columns of a pair are the column.
        let tied = |at: usize| match found.of[at] {
            Some(param) => (0..columns.len())
                .any(|other| other != at && found.stands[other].reads(named(param))),
            None => true,
        };
        let mut joined: Vec<(Column, bool)> = Vec::with_capacity(columns.len());
        for (at, column) in columns.iter().enumerate() {
            let free = !tied(at);
            if let Some((high, true)) = joined
                .last()
                .filter(|last| last.0.hole == column.hole && free)
            {
                let rows = high.rows.iter().zip(&column.rows);
                let rows = rows.map(|(held, low)| held.over(high.weight / column.weight, low));
                let one = Column {
                    rows: rows.collect(),
                    ..column.clone()
                };
                if one.side(given)?.2 <= high.side(given)?.2 * column.side(given)?.2 {
                    joined.pop();
                    joined.push((one, true));
                    continue;
                }
            }
            joined.push((column.clone(), free));
        }
        if joined.len() < columns.len() {
            columns = joined.into_iter().map(|held| held.0).collect();
            found = related(&columns, &alone, given, named)?;
        }
        let under =
            (found.sides.iter().enumerate()).fold(SimplifyCtx::empty(), |ctx, (param, side)| {
                ctx.extend(&named(param), Interval::new(0, *side as i128 - 1), None)
            });
        // What each hole is of the parameters: its digits, each by the number the hole takes it by.
        let mut stands = vec![Expression::int(0); stated];
        for (column, held) in columns.iter().zip(&found.stands) {
            let term = Expression::binary(
                Operation::Multiply,
                Expression::int(column.weight),
                held.clone(),
            );
            stands[column.hole] =
                Expression::binary(Operation::Add, stands[column.hole].clone(), term);
        }
        let stands: Vec<Expression> = stands.iter().map(|held| summed(held, &under)).collect();
        // The answer holds at a hole where every place, passing what it passes, reads there what the table says
        // it reads, both in the one spelling of a sum: `16 * (a + 4)` is `16 * a + 64`.
        let holds = |hole: &usize| {
            (0..table.len()).all(|place| {
                let at: HashMap<Name, Expression> = (found.passed[place].iter().enumerate())
                    .map(|(param, held)| (named(param), held.clone()))
                    .collect();
                let spelled = |e: &Expression| summed(e, given[place]).text();
                spelled(&stands[*hole].substitute(&at)) == spelled(&table[place][*hole])
            })
        };
        let failed: Vec<usize> = (0..stated).filter(|hole| !holds(hole)).collect();
        if failed.is_empty() {
            // A place passes each digit as what it is of the coordinate it was cut from.
            let passed = (found.passed.iter().zip(&cut).zip(own)).map(|((held, cut), ctx)| {
                let own = held.iter().map(|held| held.substitute(&cut.2));
                own.map(|held| held.simplify(ctx).unwrap_or(held)).collect()
            });
            // A coordinate the greatest divisor does not divide is cut all the same, so its last block is short. A
            // hole its digits take past what the places read there is held to that: the cells past the end read
            // the last row.
            let held = stands.into_iter().enumerate().map(|(hole, held)| {
                // For each place where it reads to, and where its digits take it to.
                let ends = (0..whole.len()).map(|place| {
                    let read = whole[place][hole].range(own[place])?.hi;
                    Some((read, table[place][hole].range(given[place])?.hi))
                });
                let ends: Option<Vec<(i128, i128)>> = ends.collect();
                let short = |ends: &Vec<(i128, i128)>| ends.iter().any(|(read, cut)| cut > read);
                let end = ends
                    .filter(short)
                    .and_then(|ends| ends.into_iter().map(|held| held.0).max());
                let past = |end: &i128| held.range(&under).is_some_and(|taken| taken.hi > *end);
                match end.filter(past) {
                    Some(end) => {
                        Expression::binary(Operation::Minimum, held, Expression::int(end as i64))
                    }
                    None => held,
                }
            });
            return Some(Solved {
                sides: found.sides,
                stands: held.collect(),
                passed: passed.collect(),
            });
        }
        if failed.iter().all(|hole| alone[*hole]) {
            return None;
        }
        for hole in failed {
            alone[hole] = true;
        }
    }
}

/// What `place` holds at each hole, with each coordinate it reads through a quotient or a remainder by a number in
/// its digits, as the loops of a nest are ([`digits_of`]): it is then a sum of them and no quotient, `x / 8` the
/// block and `x / 4` twice the block and the half of it. A coordinate the divisor does not divide is cut all the
/// same, its last block short. With it the ranges of the place over the digits, and what each digit is of the
/// coordinate it was cut from.
fn in_its_digits(
    place: &[Expression],
    ctx: &SimplifyCtx,
) -> (Vec<Expression>, SimplifyCtx, HashMap<Name, Expression>) {
    let (binary, int) = (Expression::binary, Expression::int);
    let (mut ctx, mut at, mut back) = (ctx.clone(), HashMap::new(), HashMap::new());
    let read: BTreeSet<Name> = place.iter().flat_map(|held| held.free_vars()).collect();
    for name in read {
        let mut by = BTreeSet::new();
        (place.iter()).for_each(|held| divisors_in(held, name, &mut by));
        // A coordinate of a symbolic axis has no digits: its range ends at no number.
        let counted = |range: &&Interval| range.lo == 0 && range.hi < SYMBOLIC_AXIS_HI;
        let Some(range) = ctx.ranges.get(&name).filter(counted) else {
            continue;
        };
        let digits = digits_of(range.hi as i64 + 1, &by, true);
        if digits.len() == 1 {
            continue;
        }
        let (mut weight, mut sum) = (digits.iter().product::<i64>(), int(0));
        for (place, side) in digits.iter().enumerate() {
            weight /= side;
            let digit = Name::new(&format!("{name}_d{place}"));
            ctx = ctx.extend(&digit, Interval::new(0, i128::from(*side) - 1), None);
            let term = binary(Operation::Multiply, int(weight), Expression::var(&digit));
            sum = binary(Operation::Add, sum, term);
            let over = binary(Operation::Divide, Expression::var(&name), int(weight));
            back.insert(digit, binary(Operation::Remainder, over, int(*side)));
        }
        at.insert(name, sum);
    }
    let held = place.iter().map(|held| {
        let made = held.substitute(&at);
        made.simplify(&ctx).unwrap_or(made)
    });
    (held.collect(), ctx, back)
}

/// The hole that holds `held` at each place as its digits, the most significant first, each with the number the hole
/// takes it by, `taken` for the whole: it is cut at the greatest number that, at every place, leaves below it a sum
/// that stays under it. `None` where a place reads something of no known range.
fn in_digits(held: Vec<Row>, ranges: &[&SimplifyCtx], taken: i64) -> Option<Vec<(i64, Vec<Row>)>> {
    let mut weights: Vec<i64> = (held.iter())
        .flat_map(|row| row.terms.values().map(|(by, _)| by.abs()))
        .filter(|by| *by > 1)
        .collect();
    weights.sort_unstable_by(|a, b| b.cmp(a));
    weights.dedup();
    'weights: for weight in weights {
        let (mut high, mut low) = (Vec::new(), Vec::new());
        for (row, ctx) in held.iter().zip(ranges) {
            let (mut above, mut below) = (Row::default(), Row::default());
            let mut span: Vec<(i128, Interval)> = Vec::new();
            for (name, (by, read)) in &row.terms {
                match by % weight == 0 {
                    true => above
                        .terms
                        .insert(name.clone(), (by / weight, read.clone())),
                    false => {
                        span.push(((*by).into(), read.range(ctx)?));
                        below.terms.insert(name.clone(), (*by, read.clone()))
                    }
                };
            }
            above.number = row.number.div_euclid(weight);
            below.number = row.number.rem_euclid(weight);
            let side = spans(&span, below.number.into());
            if side.lo < 0 || side.hi >= i128::from(weight) {
                continue 'weights;
            }
            high.push(above);
            low.push(below);
        }
        // A digit is one where some place reads something there, or two places hold two numbers.
        let split = |rows: &[Row]| {
            rows.iter().any(|row| !row.terms.is_empty())
                || rows.iter().any(|row| row.number != rows[0].number)
        };
        if !split(&high) || !split(&low) {
            continue;
        }
        // The low digits stand on a circle of `weight` values: row 63 of a block is the row before the next one.
        // They are read from where the places leave the widest gap, so the digit takes the fewest values.
        let mut sides: Vec<(i128, i128)> = Vec::with_capacity(low.len());
        for (row, ctx) in low.iter().zip(ranges) {
            let span: Option<Vec<(i128, Interval)>> = (row.terms.values())
                .map(|(by, read)| Some(((*by).into(), read.range(ctx)?)))
                .collect();
            let side = spans(&span?, row.number.into());
            sides.push((side.lo, side.hi));
        }
        let all = |from: i128| -> i128 {
            let moved = sides.iter().map(|(lo, hi)| match *lo >= from {
                true => (lo - i128::from(weight), hi - i128::from(weight)),
                false => (*lo, *hi),
            });
            let (least, most) = moved.fold((i128::MAX, i128::MIN), |held, side| {
                (held.0.min(side.0), held.1.max(side.1))
            });
            most - least
        };
        let from = (sides.iter().map(|side| side.0))
            .min_by_key(|from| (all(*from), std::cmp::Reverse(*from)))
            .filter(|from| all(*from) < all(i128::MAX));
        if let Some(from) = from {
            for ((above, below), side) in high.iter_mut().zip(low.iter_mut()).zip(&sides) {
                if side.0 >= from {
                    above.number += 1;
                    below.number -= weight;
                }
            }
        }
        let mut digits = in_digits(high, ranges, taken * weight)?;
        match from {
            Some(_) => digits.push((taken, low)),
            None => digits.extend(in_digits(low, ranges, taken)?),
        }
        return Some(digits);
    }
    Some(vec![(taken, held)])
}

fn common(a: i128, b: i128) -> i128 {
    match b {
        0 => a.abs(),
        _ => common(b, a % b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::Expr;

    fn var(name: &str) -> Expression {
        Expression::var(name)
    }

    fn sum(a: Expression, b: Expression) -> Expression {
        Expression::binary(Operation::Add, a, b)
    }

    fn times(by: i64, of: Expression) -> Expression {
        Expression::binary(Operation::Multiply, Expression::int(by), of)
    }

    fn named(at: usize) -> Name {
        Name::new(&format!("_k{at}"))
    }

    fn under(ranges: &[(&str, i128)]) -> SimplifyCtx {
        ranges
            .iter()
            .fold(SimplifyCtx::empty(), |ctx, (name, extent)| {
                ctx.extend(name, Interval::new(0, extent - 1), None)
            })
    }

    /// Two rows of a block and the same two swapped: the columns are one parameter and what it adds, and the rows
    /// are the block and each row in it, so the box is the cells the two calls read. Paired the other way the columns
    /// swap between the places: each is a parameter over the eight values the two places pass for it, and the rows
    /// share their block still.
    #[test]
    fn two_rows_of_a_block_swapped_fill_the_box_of_the_block_and_its_rows() {
        let ctx = under(&[("b", 4), ("c", 4), ("i", 8), ("j", 8)]);
        let row = |of: &str| sum(times(8, var("b")), var(of));
        let column = |more: i64| sum(var("c"), Expression::int(more));
        // The holes: the column and the row of the first load, then of the second.
        let table = vec![
            vec![column(4), row("i"), column(0), row("j")],
            vec![column(4), row("j"), column(0), row("i")],
        ];
        let found = solve(&table, &[&ctx, &ctx], &named).unwrap();
        assert_eq!(found.sides, [4, 4, 8, 8]);
        // Each hole is of the block, the column and the two rows, and the second place passes its rows swapped.
        let (stands, passed) = (found.stands, found.passed);
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(
            spelled(&stands),
            ["_k0 + 4", "8 * _k1 + _k2", "_k0", "8 * _k1 + _k3"]
        );
        assert_eq!(spelled(&passed[0]), ["c", "b", "i", "j"]);
        assert_eq!(spelled(&passed[1]), ["c", "b", "j", "i"]);
        // Paired the other way the columns swap between the places, and neither is a sum of the other there.
        let table = vec![
            vec![column(4), row("i"), column(0), row("j")],
            vec![column(0), row("i"), column(4), row("j")],
        ];
        assert_eq!(sides(&table, &[&ctx, &ctx]), Some(vec![4, 8, 8, 8, 8]));
    }

    fn sides(table: &[Vec<Expression>], ranges: &[&SimplifyCtx]) -> Option<Vec<u128>> {
        solve(table, ranges, &named).map(|found| found.sides)
    }

    /// Three rows of every 64, a block's first two and its last: the last is the row before the next block, so the
    /// box is nine blocks and three rows, not the 512 rows from the first to the last.
    #[test]
    fn three_rows_across_blocks_stand_over_the_blocks_and_three_rows() {
        let ctx = under(&[("b", 8)]);
        let row = |more: i64| sum(times(64, var("b")), Expression::int(more));
        let table = vec![vec![row(0)], vec![row(1)], vec![row(63)]];
        assert_eq!(sides(&table, &[&ctx, &ctx, &ctx]), Some(vec![3, 9]));
    }

    /// A row of `X` and a row of `Y`, beside a row of `X` in two digits that reads the low one as the row of `Y`:
    /// the box is the 64 rows and the eight, and the second place passes `8 * i + j` and `j`.
    #[test]
    fn a_row_in_two_digits_beside_any_row_stands_over_the_rows() {
        let (first, second) = (under(&[("r", 64), ("s", 8)]), under(&[("i", 8), ("j", 8)]));
        let table = vec![
            vec![var("r"), var("s")],
            vec![sum(times(8, var("i")), var("j")), var("j")],
        ];
        assert_eq!(sides(&table, &[&first, &second]), Some(vec![8, 64]));
    }

    /// The same where the first place reads the rows of the first block alone: the row is one parameter, over the
    /// 64 rows the second place reads of it.
    #[test]
    fn a_row_in_two_digits_beside_a_row_of_the_first_block_stands_over_the_rows() {
        let ctx = under(&[("i", 8), ("j", 8)]);
        let table = vec![
            vec![var("i"), var("j")],
            vec![sum(times(8, var("i")), var("j")), var("j")],
        ];
        let found = solve(&table, &[&ctx, &ctx], &named).unwrap();
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(found.sides, [8, 64]);
        assert_eq!(spelled(&found.stands), ["_k1", "_k0"]);
        assert_eq!(spelled(&found.passed[0]), ["j", "i"]);
        assert_eq!(spelled(&found.passed[1]), ["j", "8 * i + j"]);
    }

    /// A row and a column at one place, a flat index and its quotient at another: the flat index is read in its
    /// digits, the row and the column, so the parameters are those two and the body divides nothing. It is so
    /// whether or not the flat index stands over whole rows: its last row is then short.
    #[test]
    fn a_flat_index_read_beside_its_quotient_is_a_row_and_a_column() {
        let flat = |cells: i128| under(&[("f", cells)]);
        let quotient = Expression::binary(Operation::Divide, var("f"), Expression::int(8));
        let index = sum(times(8, var("r")), var("c"));
        let table = vec![vec![var("r"), index], vec![quotient, var("f")]];
        let three = under(&[("r", 3), ("c", 8)]);
        assert_eq!(sides(&table, &[&three, &flat(31)]), Some(vec![4, 8]));
        let four = under(&[("r", 4), ("c", 8)]);
        assert_eq!(sides(&table, &[&four, &flat(32)]), Some(vec![4, 8]));
    }

    /// A flat index of 31 cells read beside its quotient by eight, at one place: the last row is one cell short,
    /// and the cell past it reads the last one, 30.
    #[test]
    fn a_short_last_block_is_held_to_the_last_cell() {
        let ctx = under(&[("f", 31)]);
        let quotient = Expression::binary(Operation::Divide, var("f"), Expression::int(8));
        let found = solve(&[vec![quotient, var("f")]], &[&ctx], &named).unwrap();
        assert_eq!(found.sides, vec![4, 8]);
        let stands: Vec<String> = found.stands.iter().map(Expression::text).collect();
        assert_eq!(stands, ["_k0", "minimum(8 * _k0 + _k1, 30)"]);
        let passed: Vec<String> = found.passed[0].iter().map(Expression::text).collect();
        assert_eq!(passed, ["f / 8", "f % 8"]);
    }

    /// Rows eight, sixteen and twenty-four on, beside the numbers 1, 2 and 3: the row is the plain row and eight
    /// times the number, so the box is the eight rows and the three numbers, not the 24 rows from the first to the
    /// last.
    #[test]
    fn a_row_that_moves_with_a_number_is_computed_from_it() {
        let ctx = under(&[("i", 8)]);
        let place = |at: i64| {
            vec![
                sum(var("i"), Expression::int(8 * at)),
                var("i"),
                Expression::int(at),
            ]
        };
        let table = vec![place(1), place(2), place(3)];
        let found = solve(&table, &[&ctx, &ctx, &ctx], &named).unwrap();
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(found.sides, [3, 8]);
        assert_eq!(
            spelled(&found.stands),
            ["8 * _k0 + _k1 + 8", "_k1", "_k0 + 1"]
        );
        assert_eq!(spelled(&found.passed[2]), ["2", "i"]);
    }

    /// A choice each place makes its own way, beside a row every place reads alike: the choice is no expression of
    /// the row that holds at both places, so it is a parameter, over the values the places read of it.
    #[test]
    fn a_choice_each_place_makes_its_own_way_is_a_parameter() {
        let ctx = under(&[("i", 8)]);
        let test = Expression::binary(Operation::Less, var("i"), Expression::int(7));
        let choice = |other: i64| {
            Expression::new(Expr::Ternary(
                test.clone(),
                Expression::int(0),
                Expression::int(other),
            ))
        };
        let table = vec![vec![var("i"), choice(1)], vec![var("i"), choice(3)]];
        let found = solve(&table, &[&ctx, &ctx], &named).unwrap();
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(found.sides, [8, 4]);
        assert_eq!(spelled(&found.stands), ["_k0", "_k1"]);
        assert_eq!(spelled(&found.passed[1]), ["i", "i < 7 ? 0 : 3"]);
    }

    /// A number that differs between two places is a parameter like any column, over its values by their stride.
    #[test]
    fn a_number_two_places_differ_in_is_a_parameter_over_its_two_values() {
        let ctx = under(&[("k", 8)]);
        let table = vec![
            vec![Expression::int(0), var("k")],
            vec![Expression::int(3), var("k")],
        ];
        let found = solve(&table, &[&ctx, &ctx], &named).unwrap();
        assert_eq!(found.sides, [2, 8]);
        let (stands, passed) = (found.stands, found.passed);
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(spelled(&stands), ["3 * _k0", "_k1"]);
        assert_eq!(spelled(&passed[0]), ["0", "k"]);
        assert_eq!(spelled(&passed[1]), ["1", "k"]);
    }

    /// A head scaled by the norm of its own group, and one scaled by the norm of another: one place ties the group
    /// to the head and the other does not, so the group is a parameter beside the head. The two columns that are
    /// equal at both places are one.
    #[test]
    fn a_tie_one_place_holds_and_another_does_not_is_no_tie() {
        let first = under(&[("i", 3), ("q", 4), ("r", 6)]);
        let second = under(&[("q", 2), ("a", 6)]);
        let head = |group: Expression, row: &str, more: i64| {
            sum(sum(times(6, group), var(row)), Expression::int(more))
        };
        // The holes: the row and the column of X, the row and the column of W.
        let table = vec![
            vec![head(var("q"), "r", 0), var("i"), var("i"), var("q")],
            vec![
                head(var("q"), "a", 12),
                Expression::int(0),
                Expression::int(0),
                sum(var("q"), Expression::int(1)),
            ],
        ];
        assert_eq!(sides(&table, &[&first, &second]), Some(vec![3, 4, 24]));
    }
}
