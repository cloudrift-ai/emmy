//! The parameters of one computation that stands at several places, solved as one problem.
//!
//! Each place holds an integer expression at each hole of the skeleton, over its own coordinates. Read as rows of
//! numbers, how far each takes each coordinate and what it adds, the table is a linear system, and the parameters
//! of the subroutine are a solution of it: no shape of relation between two holes is looked for one by one.
//!
//! What is asked for is the smallest box the calls fill, not the fewest parameters: a subroutine is a value over a
//! box of cells, and a parameter that holds a whole row where two places share its block makes a box most of whose
//! cells no call reads. So the parameters are the coordinates of one place, the one that reads the most, and every
//! other place is solved for the expression of its own coordinates each of those is there. A number that differs
//! between two places and is no coordinate of either is a count of its own, which every hole that moves with it
//! reads. A hole at which the answer does not hold, one each place computes its own way, is a parameter alone, over
//! every integer the places read there; where nothing is solved, every hole is one.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::digits::digits_of;
use super::outline::summed;
use crate::Name;
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, SimplifyCtx, affine_form};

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

/// The solution of `a * x = b` in ratios, `a` given by its rows: `None` where there is none, or more than one.
fn solved(a: &[Vec<Ratio>], b: &[Ratio]) -> Option<Vec<Ratio>> {
    let unknowns = a.first().map_or(0, Vec::len);
    let mut rows: Vec<Vec<Ratio>> = (a.iter().zip(b))
        .map(|(row, right)| row.iter().copied().chain([*right]).collect())
        .collect();
    let mut pivots: Vec<usize> = Vec::with_capacity(unknowns);
    for column in 0..unknowns {
        let at = pivots.len();
        let Some(found) = (at..rows.len()).find(|row| !rows[*row][column].is_zero()) else {
            return None;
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
    if rows[unknowns.min(rows.len())..]
        .iter()
        .any(|row| !row[unknowns].is_zero())
    {
        return None;
    }
    Some((0..unknowns).map(|at| rows[at][unknowns]).collect())
}

/// How many of `rows` are no sum of the others, and the number alone where `ones` is counted among them.
fn rank(rows: &[Vec<Ratio>]) -> usize {
    let mut rows: Vec<Vec<Ratio>> = rows.to_vec();
    let width = rows.first().map_or(0, Vec::len);
    let mut found = 0;
    for column in 0..width {
        let Some(at) = (found..rows.len()).find(|row| !rows[*row][column].is_zero()) else {
            continue;
        };
        rows.swap(found, at);
        let pivot = rows[found][column];
        for other in found + 1..rows.len() {
            let by = rows[other][column].over(pivot);
            if by.is_zero() {
                continue;
            }
            let from = rows[found].clone();
            for (value, held) in rows[other].iter_mut().zip(&from) {
                *value = value.less(by.times(*held));
            }
        }
        found += 1;
    }
    found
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

/// The parameters of the computation whose places hold `table[place][hole]`, each place under its ranges `given`.
/// `None` where a place reads something of no known range.
pub(super) fn solve(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
) -> Option<Solved> {
    // A coordinate of no whole number of blocks is read as it is, and as the digits of the blocks it reaches into:
    // a flat index of 31 cells is the parameter where a row and a column of it would read a cell past them, and
    // the row and the column are where another place reads all 32. Of the answers that hold, the one of the fewest
    // cells is taken, and of those the one of the most parameters.
    let found = [false, true].into_iter();
    fewest(
        found
            .filter_map(|reaching| solved_as(table, given, named, reaching))
            .collect(),
    )
}

/// Of the answers `found`, the one of the fewest cells, of those the one of the most parameters, and of those the
/// first.
fn fewest(found: Vec<Solved>) -> Option<Solved> {
    let cells = |found: &Solved| {
        (found.sides.iter()).fold(1u128, |cells, side| cells.saturating_mul(*side))
    };
    let best = |found: &Solved| (cells(found), std::cmp::Reverse(found.sides.len()));
    let least = found.iter().map(best).min()?;
    found.into_iter().find(|found| best(found) == least)
}

/// [`solve`] with a coordinate of no whole number of blocks read as it is, or, with `reaching`, as the digits of
/// the blocks it reaches into.
fn solved_as(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
    reaching: bool,
) -> Option<Solved> {
    let ranges = given;
    let stated = table.first()?.len();
    // A coordinate a place reads through a quotient or a remainder is read as its digits, as a loop is cut into
    // them: what was a quotient is then a sum of digits like any other.
    let mut cut: Vec<Cut> = (table.iter().zip(ranges))
        .map(|(place, ctx)| over_digits(place, ctx, reaching))
        .collect();
    numbers_counted(&mut cut);
    let ranges: Vec<&SimplifyCtx> = cut.iter().map(|held| &held.1).collect();
    let ranges = &ranges[..];
    let whole: Vec<(Vec<Row>, Vec<bool>)> = (cut.iter())
        .map(|(place, ..)| {
            let read = |e: &Expression| {
                let mut row = Row::default();
                read(e, 1, &mut row);
                row
            };
            let mut rows: Vec<Row> = place.iter().map(read).collect();
            // What is computed from the other things the place reads, a choice between two coordinates or the
            // quotient of one, is no coordinate of its own: the body computes it. The least things stand first,
            // so the quotient of a quotient is computed from that quotient.
            let mut read: Vec<Expression> = (rows.iter().flat_map(|row| row.terms.values()))
                .map(|(_, held)| held.clone())
                .collect();
            read.sort_by_key(|held| (held.height(), held.text()));
            read.dedup();
            let mut kept: Vec<Expression> = Vec::new();
            for held in read {
                let none = Expression::int(0);
                let left = kept
                    .iter()
                    .fold(held.clone(), |left, of| left.replacing(of, &none));
                if held.as_var().is_some() || !left.free_vars().is_empty() {
                    kept.push(held);
                }
            }
            // A hole that held such a thing is one the body computes there: its row says nothing of it.
            let mut computed = Vec::with_capacity(rows.len());
            for row in rows.iter_mut() {
                let held = row.terms.len();
                row.terms.retain(|_, (_, held)| kept.contains(held));
                computed.push(row.terms.len() < held);
            }
            (rows, computed)
        })
        .collect();
    let computed: Vec<Vec<bool>> = whole.iter().map(|held| held.1.clone()).collect();
    let whole: Vec<Vec<Row>> = whole.into_iter().map(|held| held.0).collect();
    // A hole that holds a number in digits at every place, `8 * b + i` with `i` below 8, is its digits: two holes
    // that share a block are then told to, where the sum alone says only that they differ.
    let mut rows: Vec<Vec<Row>> = vec![Vec::new(); whole.len()];
    // Which hole each digit is of, and the number it is taken by there.
    let mut digit_of: Vec<(usize, i64)> = Vec::new();
    for hole in 0..stated {
        let held: Vec<Row> = whole.iter().map(|place| place[hole].clone()).collect();
        // A hole some place computes is not cut: what is left of its row there is no number in digits.
        let digits = match computed.iter().any(|place| place[hole]) {
            true => vec![(1, held)],
            false => in_digits(held, ranges, 1)?,
        };
        for (weight, digit) in digits {
            digit_of.push((hole, weight));
            for (place, row) in digit.into_iter().enumerate() {
                rows[place].push(row);
            }
        }
    }
    let holes = digit_of.len();
    // What each place reads in `rows`, in the order of its text, each with its range, and each as it is read.
    type Read = (Vec<Vec<(String, Interval)>>, Vec<Vec<Expression>>);
    let read_in = |rows: &[Vec<Row>]| -> Option<Read> {
        let mut reads: Vec<Vec<(String, Interval)>> = Vec::with_capacity(rows.len());
        let mut read_as: Vec<Vec<Expression>> = Vec::with_capacity(rows.len());
        for (place, ctx) in rows.iter().zip(ranges) {
            let mut held: BTreeMap<String, (Interval, Expression)> = BTreeMap::new();
            for (name, (_, read)) in place.iter().flat_map(|row| row.terms.iter()) {
                held.insert(name.clone(), (read.range(ctx)?, read.clone()));
            }
            read_as.push(held.values().map(|held| held.1.clone()).collect());
            reads.push(
                held.into_iter()
                    .map(|(name, held)| (name, held.0))
                    .collect(),
            );
        }
        Some((reads, read_as))
    };
    let reads = read_in(&rows)?.0;
    // The place that reads the most says the parameters: its coordinates.
    // Of those, the one that reads its coordinates as they are: the fewest taken backwards, the least numbers.
    let plain = |place: usize| {
        let terms = rows[place].iter().flat_map(|row| row.terms.values());
        let backwards = terms.filter(|(by, _)| *by < 0).count();
        let numbers: i64 = rows[place].iter().map(|row| row.number.abs()).sum();
        (backwards, numbers, place)
    };
    // Any place may be the one whose coordinates the others are solved for: a flat index is the parameter where
    // a row and a column of it would read past what is read. Each is tried in that order, and of the answers that
    // hold the one of the fewest cells is taken, the first of those.
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|place| (std::cmp::Reverse(reads[*place].len()), plain(*place)));
    // The answer from the coordinates of the place `first`, with each hole of `alone` a parameter alone, and the
    // holes at which it does not hold.
    let from = |first: usize, alone: &[bool]| -> Option<(Solved, Vec<usize>)> {
        // The digits of a hole that is a parameter alone say nothing of the others.
        let rows: Vec<Vec<Row>> = (rows.iter())
            .map(|place| {
                let said = place
                    .iter()
                    .zip(&digit_of)
                    .map(|(row, (hole, _))| match alone[*hole] {
                        true => Row::default(),
                        false => row.clone(),
                    });
                said.collect()
            })
            .collect();
        let (reads, read_as) = read_in(&rows)?;
        let taken = |place: usize, hole: usize, name: &str| -> Ratio {
            let by = rows[place][hole].terms.get(name).map_or(0, |held| held.0);
            Ratio::of(by.into())
        };
        let own: Vec<Vec<Ratio>> = (0..holes)
            .map(|hole| {
                let names = reads[first].iter();
                names.map(|(name, _)| taken(first, hole, name)).collect()
            })
            .collect();
        let count = reads[first].len();
        // A hole no coordinate of the first place reaches holds a number there. Where another place reads something
        // there it is a parameter of its own, over the values that takes: the block of a row the first place reads
        // in the first block alone.
        let mut numbers: Vec<u128> = Vec::new();
        // For each such parameter: the digit it is and the least number it holds.
        let mut own_numbers: Vec<(usize, i128)> = Vec::new();
        let mut reached: Vec<usize> = Vec::new();
        for hole in 0..holes {
            // What the first place computes at a hole it does not pass: the hole is the body's.
            if alone[digit_of[hole].0] || computed[first][digit_of[hole].0] {
                continue;
            }
            if own[hole].iter().any(|by| !by.is_zero()) {
                reached.push(hole);
                continue;
            }
            let mut held: Vec<Interval> = Vec::with_capacity(rows.len());
            for (place, ctx) in rows.iter().zip(ranges) {
                let terms = place[hole].terms.values();
                let span: Option<Vec<(i128, Interval)>> = terms
                    .map(|(by, read)| Some(((*by).into(), read.range(ctx)?)))
                    .collect();
                held.push(spans(&span?, place[hole].number.into()));
            }
            let (least, most) = held.iter().fold((i128::MAX, i128::MIN), |ends, held| {
                (ends.0.min(held.lo), ends.1.max(held.hi))
            });
            if most > least {
                numbers.push((most - least + 1) as u128);
                own_numbers.push((hole, least));
            }
        }
        let own: Vec<Vec<Ratio>> = reached.iter().map(|hole| own[*hole].clone()).collect();
        if rank(&own) != count {
            return None;
        }
        // For each place, which expression of its own coordinates each coordinate of the first one is there.
        let mut boxes: Vec<Vec<Interval>> = Vec::with_capacity(rows.len());
        // For each place and parameter: the coordinates of the place it is a sum of, each by a number, and the
        // number it adds.
        let mut sums: Vec<Vec<(Vec<(i128, usize)>, i128)>> = Vec::with_capacity(rows.len());
        let reached_own = own;
        for place in 0..rows.len() {
            // The holes that say what the place passes: those it does not compute itself.
            let said: Vec<usize> = (reached.iter().copied())
                .filter(|hole| !computed[place][digit_of[*hole].0])
                .collect();
            let own: Vec<Vec<Ratio>> = (reached.iter().zip(&reached_own))
                .filter(|(hole, _)| said.contains(hole))
                .map(|(_, row)| row.clone())
                .collect();
            if rank(&own) != count {
                return None;
            }
            let mut at: Vec<Vec<(i128, Interval)>> = vec![Vec::new(); count];
            let mut used: Vec<Vec<usize>> = vec![Vec::new(); count];
            for (column, (name, range)) in reads[place].iter().enumerate() {
                let right: Vec<Ratio> = said.iter().map(|hole| taken(place, *hole, name)).collect();
                let by = solved(&own, &right)?;
                for (to, by) in by.iter().enumerate() {
                    let by = by.whole()?;
                    if by != 0 {
                        at[to].push((by, *range));
                        used[to].push(column);
                    }
                }
            }
            let apart = said.iter().map(|hole| {
                Ratio::of((rows[place][*hole].number - rows[first][*hole].number).into())
            });
            let more = solved(&own, &apart.collect::<Vec<_>>())?;
            let mut sides = Vec::with_capacity(count);
            let mut sum = Vec::with_capacity(count);
            for (to, more) in more.iter().enumerate() {
                let more = more.whole()?;
                sides.push(spans(&at[to], more));
                let terms = at[to]
                    .iter()
                    .zip(&used[to])
                    .map(|((by, _), column)| (*by, *column));
                sum.push((terms.collect(), more));
            }
            sums.push(sum);
            boxes.push(sides);
        }
        let hull: Vec<Interval> = (0..count)
            .map(|to| {
                let sides = boxes.iter().map(|sides| sides[to]);
                sides.reduce(Interval::hull).unwrap_or(Interval::new(0, 0))
            })
            .collect();
        let mut sides: Vec<u128> = (hull.iter())
            .map(|side| (side.hi - side.lo + 1) as u128)
            .collect();
        sides.extend(numbers.iter().copied());
        // A hole that is a parameter alone: every integer from the least to the greatest the places read there.
        let mut holes_alone: Vec<(usize, i128)> = Vec::new();
        for hole in (0..stated).filter(|hole| alone[*hole]) {
            let read = (0..table.len()).map(|place| table[place][hole].range(given[place]));
            let read = read.collect::<Option<Vec<Interval>>>()?;
            let read = read.into_iter().reduce(Interval::hull)?;
            sides.push((read.hi - read.lo + 1) as u128);
            holes_alone.push((hole, read.lo));
        }
        let first_alone = count + numbers.len();
        // What each hole is of the parameters: what the first place holds there, each of its coordinates the
        // parameter that counts it from its least, and a number of its own the parameter that counts its values.
        let kept = |at: usize| Expression::var(&named(at));
        let plus = |a: Expression, b: Expression| Expression::binary(Operation::Add, a, b);
        let times = |by: i128, of: Expression| {
            Expression::binary(Operation::Multiply, Expression::int(by as i64), of)
        };
        let counted = |at: usize| plus(Expression::int(hull[at].lo as i64), kept(at));
        let mut under = SimplifyCtx::empty();
        for (at, side) in sides.iter().enumerate() {
            under = under.extend(&named(at), Interval::new(0, *side as i128 - 1), None);
        }
        let mut stands: Vec<Expression> = Vec::with_capacity(stated);
        for hole in 0..stated {
            if let Some(at) = holes_alone.iter().position(|held| held.0 == hole) {
                let least = Expression::int(holes_alone[at].1 as i64);
                stands.push(summed(&plus(least, kept(first_alone + at)), &under));
                continue;
            }
            let mut held = cut[first].0[hole].clone();
            let mut bare: HashMap<Name, Expression> = HashMap::new();
            for (at, read) in read_as[first].iter().enumerate() {
                match read.as_var() {
                    Some(name) => {
                        bare.insert(*name, counted(at));
                    }
                    None => held = held.replacing(read, &counted(at)),
                }
            }
            held = held.substitute(&bare);
            for (number, (digit, least)) in own_numbers.iter().enumerate() {
                let (of, weight) = digit_of[*digit];
                if of != hole {
                    continue;
                }
                let own = Expression::int((*least - i128::from(rows[first][*digit].number)) as i64);
                held = plus(held, times(weight.into(), plus(own, kept(count + number))));
            }
            stands.push(summed(&held, &under));
        }
        // What each place passes: each parameter as the sum of its own coordinates it is there.
        let mut passed: Vec<Vec<Expression>> = Vec::with_capacity(rows.len());
        for place in 0..rows.len() {
            let mut held: Vec<Expression> = Vec::with_capacity(sides.len());
            for (at, (terms, more)) in sums[place].iter().enumerate() {
                let mut sum = Expression::int((more - hull[at].lo) as i64);
                for (by, column) in terms {
                    let read = read_as[place][*column].substitute(&cut[place].2);
                    sum = plus(sum, times(*by, read));
                }
                held.push(sum.simplify(given[place]).unwrap_or(sum));
            }
            for (digit, least) in &own_numbers {
                let row = &rows[place][*digit];
                let mut sum = Expression::int((i128::from(row.number) - least) as i64);
                for (by, read) in row.terms.values() {
                    sum = plus(sum, times((*by).into(), read.substitute(&cut[place].2)));
                }
                held.push(sum.simplify(given[place]).unwrap_or(sum));
            }
            for (hole, least) in &holes_alone {
                let past = plus(table[place][*hole].clone(), Expression::int(-*least as i64));
                held.push(summed(&past, given[place]));
            }
            passed.push(held);
        }
        // Two parameters every hole reads together, one at the other's count of values times what it takes the
        // other at, are one parameter: the block and the row in it where no hole reads the block alone, and the two
        // columns of a pair, `2 * j` and `2 * j + 1`, which are the column.
        'together: loop {
            for with in 0..sides.len() {
                for other in (0..sides.len()).filter(|other| *other != with) {
                    let names = [named(with), named(other)];
                    let read = |held: &Expression| {
                        let form = affine_form(held, &|name| names.contains(&name))?;
                        let by = |name: &Name| form.1.get(name).copied().unwrap_or(0);
                        Some((form.0, by(&names[0]), by(&names[1])))
                    };
                    let Ok(side) = i64::try_from(sides[other]) else {
                        continue;
                    };
                    let together = |held: &Expression| match read(held) {
                        Some((_, 0, 0)) => true,
                        Some((_, high, low)) => low != 0 && high == low * side,
                        None => !held.reads(names[0]) && !held.reads(names[1]),
                    };
                    let reads = stands.iter().any(|held| held.reads(names[1]));
                    if !reads || !stands.iter().all(together) {
                        continue;
                    }
                    // The one parameter takes the place of the first, and those after the second move up.
                    let moved: HashMap<Name, Expression> = (other + 1..sides.len())
                        .map(|at| (named(at), kept(at - 1)))
                        .collect();
                    let to = with - usize::from(other < with);
                    for held in stands.iter_mut() {
                        let mut made = held.clone();
                        if let Some((rest, _, low)) = read(held).filter(|read| read.2 != 0) {
                            made = plus(rest, times(low.into(), kept(with)));
                        }
                        // Both moves at once: the first parameter may itself stand past the second.
                        let mut at = moved.clone();
                        at.insert(named(with), kept(to));
                        // The ranges of the parameters are those of before the move, and are not read here.
                        made = made.substitute(&at);
                        *held = made.simplify(&SimplifyCtx::empty()).unwrap_or(made);
                    }
                    for (place, held) in passed.iter_mut().enumerate() {
                        let one = plus(times(side.into(), held[with].clone()), held[other].clone());
                        held[with] = one.simplify(given[place]).unwrap_or(one);
                        held.remove(other);
                    }
                    sides[with] *= sides[other];
                    sides.remove(other);
                    continue 'together;
                }
            }
            break;
        }
        // No hole reads, anywhere in the box, a value no place reads there: a sum of two parameters that the
        // places read up to 12 is no sum of them where the box takes it to 13, past the rows that are read.
        // A hole whose parameters are its own alone, the digits of one row, is not asked: three rows across a
        // block stand over the blocks and the rows from the row before one.
        let shared = |hole: usize| {
            (0..sides.len()).any(|at| {
                let reads = |other: usize| stands[other].reads(named(at));
                reads(hole) && (0..stated).any(|other| other != hole && reads(other))
            })
        };
        let inside = (0..stated).filter(|hole| shared(*hole)).all(|hole| {
            let over = |held: Interval, place: usize| {
                let read = table[place][hole].range(given[place])?;
                Some(held.hull(read))
            };
            let read = table[0][hole].range(given[0]);
            let read = read.and_then(|read| (1..rows.len()).try_fold(read, over));
            let mut under = SimplifyCtx::empty();
            for (at, side) in sides.iter().enumerate() {
                under = under.extend(&named(at), Interval::new(0, *side as i128 - 1), None);
            }
            match (stands[hole].range(&under), read) {
                (Some(held), Some(read)) => read.lo <= held.lo && held.hi <= read.hi,
                _ => false,
            }
        });
        // The answer holds at a hole where every place, passing what it passes, reads there what the table says
        // it reads.
        let holds = |hole: &usize| {
            (0..rows.len()).all(|place| {
                let at: HashMap<Name, Expression> = (passed[place].iter().enumerate())
                    .map(|(at, held)| (named(at), held.clone()))
                    .collect();
                // Both in the one spelling of a sum: `16 * (a + 4)` is `16 * a + 64`.
                let there = stands[*hole].substitute(&at);
                let read = |e: &Expression| summed(e, given[place]).text();
                read(&there) == read(&table[place][*hole])
            })
        };
        let failed: Vec<usize> = (0..stated)
            .filter(|hole| !alone[*hole] && !holds(hole))
            .collect();
        let found = Solved {
            sides,
            stands,
            passed,
        };
        inside.then_some((found, failed))
    };
    // A hole that does not hold, one a place computes its own way, is a parameter alone, and the rest is solved
    // again without it. Where nothing is solved every hole is one: the parameters are then the holes.
    let answer = |first: usize| -> Option<Solved> {
        let mut alone = vec![false; stated];
        loop {
            let (found, failed) = from(first, &alone)?;
            if failed.is_empty() {
                return Some(found);
            }
            for hole in failed {
                alone[hole] = true;
            }
        }
    };
    let found: Vec<Solved> = order.into_iter().filter_map(answer).collect();
    fewest(found).or_else(|| Some(from(0, &vec![true; stated])?.0))
}

/// What one place holds at each hole, read over its digits and its counts: the ranges with those in them, and each
/// as the expression of the place's own coordinates it is.
type Cut = (Vec<Expression>, SimplifyCtx, HashMap<Name, Expression>);

/// A number that differs between the places and is no coordinate of any is counted. The first hole that holds such
/// numbers alone says the count, from the least of them by their stride, and every hole whose numbers are a sum of
/// the counts reads them: rows at `i + 8`, `i + 16` and `i + 24` beside the numbers 1, 2 and 3 are the row
/// `i + 8 + 8 * t` beside `1 + t`. A place reads its count as a coordinate that takes the one value.
fn numbers_counted(cut: &mut [Cut]) {
    let stated = cut.first().map_or(0, |held| held.0.len());
    let number = |e: &Expression| -> (i128, bool) {
        let mut row = Row::default();
        read(e, 1, &mut row);
        (row.number.into(), row.terms.is_empty())
    };
    let held: Vec<Vec<(i128, bool)>> = (0..stated)
        .map(|hole| cut.iter().map(|place| number(&place.0[hole])).collect())
        .collect();
    let alone = |hole: &usize| held[*hole].iter().all(|held| held.1);
    let order = (0..stated)
        .filter(alone)
        .chain((0..stated).filter(|hole| !alone(hole)));
    let mut counts: Vec<Vec<i128>> = Vec::new();
    for hole in order.collect::<Vec<_>>() {
        let held: Vec<i128> = held[hole].iter().map(|held| held.0).collect();
        if held.iter().all(|number| *number == held[0]) {
            continue;
        }
        // The numbers as one number and so many of each count.
        let rows: Vec<Vec<Ratio>> = (0..cut.len())
            .map(|place| {
                let counts = counts.iter().map(|count| Ratio::of(count[place]));
                [Ratio::of(1)].into_iter().chain(counts).collect()
            })
            .collect();
        let right: Vec<Ratio> = held.iter().map(|number| Ratio::of(*number)).collect();
        let by = solved(&rows, &right).and_then(|by| by.iter().map(|by| by.whole()).collect());
        let by: Vec<i128> = match by {
            Some(by) => by,
            None if alone(&hole) => {
                let least = held.iter().copied().min().unwrap_or(0);
                let stride = held
                    .iter()
                    .fold(0, |stride, number| common(stride, number - least));
                counts.push(
                    held.iter()
                        .map(|number| (number - least) / stride.max(1))
                        .collect(),
                );
                let mut by = vec![0; counts.len()];
                by[0] = least;
                by.push(stride.max(1));
                by
            }
            None => continue,
        };
        for (place, number) in cut.iter_mut().zip(&held) {
            let mut sum = Expression::int((by[0] - number) as i64);
            for (count, by) in by[1..].iter().enumerate().filter(|(_, by)| **by != 0) {
                let count = Expression::var(&format!("#{count}"));
                let term =
                    Expression::binary(Operation::Multiply, Expression::int(*by as i64), count);
                sum = Expression::binary(Operation::Add, sum, term);
            }
            place.0[hole] = Expression::binary(Operation::Add, place.0[hole].clone(), sum);
        }
    }
    for (count, values) in counts.iter().enumerate() {
        let name = format!("#{count}");
        for (place, value) in cut.iter_mut().zip(values) {
            place.1 = place.1.extend(&name, Interval::new(*value, *value), None);
            place
                .2
                .insert(Name::new(&name), Expression::int(*value as i64));
        }
    }
}

/// `place`, what one place holds at each hole, with every coordinate it reads through a quotient or a remainder by
/// a number read as its digits, and the ranges with those digits in them.
fn over_digits(place: &[Expression], ctx: &SimplifyCtx, reaching: bool) -> Cut {
    fn divisors(e: &Expression, out: &mut BTreeMap<Name, BTreeSet<i64>>) {
        if let Some((Operation::Divide | Operation::Remainder, [of, by])) = e.operation()
            && let Some(name) = of.as_var()
            && let Some(by) = by.int_literal().filter(|by| *by > 1)
        {
            out.entry(*name).or_default().insert(by);
        }
        for child in e.children() {
            divisors(&child, out);
        }
    }
    let mut read: BTreeMap<Name, BTreeSet<i64>> = BTreeMap::new();
    for e in place {
        divisors(e, &mut read);
    }
    let mut at: HashMap<Name, Expression> = HashMap::new();
    // Each digit as the expression of its coordinate it is.
    let mut back: HashMap<Name, Expression> = HashMap::new();
    let mut uncut: BTreeMap<Name, BTreeSet<i64>> = BTreeMap::new();
    let mut under = ctx.clone();
    for (name, by) in read {
        let range = Expression::var(&name)
            .range(ctx)
            .filter(|range| range.lo == 0);
        let extent = range.and_then(|range| i64::try_from(range.hi + 1).ok());
        // A coordinate whose values are no whole number of blocks is read over the blocks it reaches into: its
        // digits then take values the coordinate does not, which the box of the others says nothing of.
        let whole = extent.map(|extent| {
            let nests = by
                .iter()
                .fold(1, |last, by| match by % last == 0 && *by < extent {
                    true => *by,
                    false => last,
                });
            match reaching {
                true => (extent + nests - 1) / nests * nests,
                false => extent,
            }
        });
        let digits = whole.map_or(Vec::new(), |extent| digits_of(extent, &by));
        let Some(extent) = whole.filter(|_| digits.len() > 1) else {
            uncut.insert(name, by);
            continue;
        };
        let (mut weight, mut sum) = (extent, None);
        for (place, side) in digits.iter().enumerate() {
            let digit = format!("{name}.{place}");
            weight /= side;
            let term = Expression::binary(
                Operation::Multiply,
                Expression::int(weight),
                Expression::var(&digit),
            );
            sum = Some(match sum {
                Some(sum) => Expression::binary(Operation::Add, sum, term),
                None => term,
            });
            under = under.extend(&digit, Interval::new(0, i128::from(*side) - 1), None);
            let over = Expression::binary(
                Operation::Divide,
                Expression::var(&name),
                Expression::int(weight),
            );
            let of = match place {
                0 => over,
                _ => Expression::binary(Operation::Remainder, over, Expression::int(*side)),
            };
            back.insert(Name::new(&digit), of);
        }
        at.extend(sum.map(|sum| (name, sum)));
    }
    // A coordinate that is not cut and is read by two quotients, one divisor a multiple of the other, is read by
    // the lesser alone: `x / 8` is `(x / 4) / 2`, a quotient of the quotient the place reads anyway.
    let least: HashMap<Name, i64> = (uncut.iter())
        .filter_map(|(name, by)| Some((*name, *by.iter().next()?)))
        .collect();
    fn by_the_least(e: &Expression, least: &HashMap<Name, i64>) -> Expression {
        if let Some((Operation::Divide, [of, by])) = e.operation()
            && let Some(name) = of.as_var()
            && let (Some(by), Some(first)) = (by.int_literal(), least.get(name))
            && by > *first
            && by % first == 0
        {
            let lesser = Expression::binary(Operation::Divide, of.clone(), Expression::int(*first));
            return Expression::binary(Operation::Divide, lesser, Expression::int(by / first));
        }
        e.map_children(&mut |child| by_the_least(child, least))
    }
    let cut = place.iter().map(|e| {
        let made = by_the_least(e, &least).substitute(&at);
        match at.is_empty() {
            true => made,
            false => made.simplify(&under).unwrap_or(made),
        }
    });
    (cut.collect(), under, back)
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
    /// swap between the places, nothing is solved, and the parameters are the holes.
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
            ["_k1 + 4", "8 * _k0 + _k2", "_k1", "8 * _k0 + _k3"]
        );
        assert_eq!(spelled(&passed[0]), ["b", "c", "i", "j"]);
        assert_eq!(spelled(&passed[1]), ["b", "c", "j", "i"]);
        // Paired the other way the columns swap between the places, and no coordinate of one is the other's: each
        // hole stands over every integer the two places read there.
        let table = vec![
            vec![column(4), row("i"), column(0), row("j")],
            vec![column(0), row("i"), column(4), row("j")],
        ];
        assert_eq!(sides(&table, &[&ctx, &ctx]), Some(vec![8, 32, 8, 32]));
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
        assert_eq!(sides(&table, &[&ctx, &ctx, &ctx]), Some(vec![9, 3]));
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
        assert_eq!(sides(&table, &[&first, &second]), Some(vec![64, 8]));
    }

    /// The same where the first place reads the rows of the first block alone: the block is a parameter of its own
    /// that the first place passes none of, and with the row in it the one parameter over the 64 rows.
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

    /// A row and a column at one place, a flat index and its quotient at another. Where the flat index reads 31
    /// cells, a box of rows and columns would read a cell past them, so the flat index is the parameter; where the
    /// first place reads all 32, the row and the column are.
    #[test]
    fn a_flat_index_is_the_parameter_where_rows_and_columns_would_read_past_it() {
        let flat = |cells: i128| under(&[("f", cells)]);
        let quotient = Expression::binary(Operation::Divide, var("f"), Expression::int(8));
        let index = sum(times(8, var("r")), var("c"));
        let table = vec![vec![var("r"), index], vec![quotient, var("f")]];
        let three = under(&[("r", 3), ("c", 8)]);
        assert_eq!(sides(&table, &[&three, &flat(31)]), Some(vec![31]));
        let four = under(&[("r", 4), ("c", 8)]);
        assert_eq!(sides(&table, &[&four, &flat(31)]), Some(vec![8, 4]));
    }

    /// Rows eight, sixteen and twenty-four on, beside the numbers 1, 2 and 3: the numbers are one count, and the row
    /// reads it, so the box is the eight rows and the three counts, not the 24 rows from the first to the last.
    #[test]
    fn numbers_that_move_together_are_one_count() {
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

    /// A choice each place makes its own way, beside a row every place reads alike: the choice is a parameter alone,
    /// over the values the places read of it, and the row is solved without it.
    #[test]
    fn a_hole_each_place_computes_its_own_way_is_a_parameter_alone() {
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

    /// A number that differs between two places and is no coordinate of either is a parameter of its own.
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
    /// to the head and the other does not, so the second is no expression of the first one's coordinates, and the
    /// parameters are the holes.
    #[test]
    fn a_tie_one_place_holds_and_another_does_not_stands_over_the_holes() {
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
        assert_eq!(sides(&table, &[&first, &second]), Some(vec![24, 3, 3, 4]));
    }
}
