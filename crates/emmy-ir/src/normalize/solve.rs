//! The parameters of one computation that stands at several places, solved as one problem.
//!
//! Each place holds an integer expression at each hole of the skeleton, over its own coordinates. Read as rows of
//! numbers, how far each takes each coordinate and what it adds, the table is a linear system, and the parameters
//! of the subroutine are a solution of it: no shape of relation between two holes is looked for one by one.
//!
//! What is asked for is the smallest box the calls fill, not the fewest parameters: a subroutine is a value over a
//! box of cells, and a parameter that holds a whole row where two places share its block makes a box most of whose
//! cells no call reads. So the parameters are the coordinates of one place, the one that reads the most, and every
//! other place is solved for the expression of its own coordinates each of those is there. Where a place is no such
//! expression of that one (a number that differs between two places and is no coordinate of either), the holes
//! themselves are the parameters: as many as the table has rows that are no sum of the others.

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

/// What the table of one computation at several places comes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Solved {
    /// How many values each parameter takes: the sides of the box.
    pub sides: Vec<u128>,
    /// Whether the places between them read every cell of the box: `None` where it was not counted.
    pub filled: Option<bool>,
    /// Whether the parameters are the coordinates of one place, or the holes themselves.
    pub coordinates: bool,
    /// What each hole is of the parameters, and what each place passes for each parameter: given where the
    /// parameters are coordinates and each place, passed so, holds at every hole what the table says it holds.
    pub written: Option<(Vec<Expression>, Vec<Vec<Expression>>)>,
}

impl Solved {
    #[cfg(test)]
    fn cells(&self) -> u128 {
        self.sides.iter().product()
    }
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

/// The parameters of the computation whose places hold `table[place][hole]`, each place under its ranges `ranges`.
/// `None` where a place reads something of no known range.
pub(super) fn solve(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    named: &dyn Fn(usize) -> Name,
) -> Option<Solved> {
    let ranges = given;
    let stated = table.first()?.len();
    // A coordinate a place reads through a quotient or a remainder is read as its digits, as a loop is cut into
    // them: what was a quotient is then a sum of digits like any other.
    let cut: Vec<(Vec<Expression>, SimplifyCtx, HashMap<Name, Expression>)> = (table.iter().zip(ranges))
        .map(|(place, ctx)| over_digits(place, ctx))
        .collect();
    let ranges: Vec<&SimplifyCtx> = cut.iter().map(|held| &held.1).collect();
    let ranges = &ranges[..];
    let whole: Vec<Vec<Row>> = (cut.iter())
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
                let left = kept.iter().fold(held.clone(), |left, of| left.replacing(of, &none));
                if held.as_var().is_some() || !left.free_vars().is_empty() {
                    kept.push(held);
                }
            }
            for row in rows.iter_mut() {
                row.terms.retain(|_, (_, held)| kept.contains(held));
            }
            rows
        })
        .collect();
    // A hole that holds a number in digits at every place, `8 * b + i` with `i` below 8, is its digits: two holes
    // that share a block are then told to, where the sum alone says only that they differ.
    let mut rows: Vec<Vec<Row>> = vec![Vec::new(); whole.len()];
    // Which hole each digit is of, and the number it is taken by there.
    let mut digit_of: Vec<(usize, i64)> = Vec::new();
    for hole in 0..stated {
        let held: Vec<Row> = whole.iter().map(|place| place[hole].clone()).collect();
        for (weight, digit) in in_digits(held, ranges, 1)? {
            digit_of.push((hole, weight));
            for (place, row) in digit.into_iter().enumerate() {
                rows[place].push(row);
            }
        }
    }
    let holes = digit_of.len();
    // What each place reads, in the order of its text, each with its range.
    let mut reads: Vec<Vec<(String, Interval)>> = Vec::with_capacity(rows.len());
    let mut read_as: Vec<Vec<Expression>> = Vec::with_capacity(rows.len());
    for (place, ctx) in rows.iter().zip(ranges) {
        let mut held: BTreeMap<String, (Interval, Expression)> = BTreeMap::new();
        for (name, (_, read)) in place.iter().flat_map(|row| row.terms.iter()) {
            held.insert(name.clone(), (read.range(ctx)?, read.clone()));
        }
        read_as.push(held.values().map(|held| held.1.clone()).collect());
        reads.push(held.into_iter().map(|(name, held)| (name, held.0)).collect());
    }
    let taken = |place: usize, hole: usize, name: &str| -> Ratio {
        let by = rows[place][hole].terms.get(name).map_or(0, |held| held.0);
        Ratio::of(by.into())
    };
    // The place that reads the most says the parameters: its coordinates.
    // Of those, the one that reads its coordinates as they are: the fewest taken backwards, the least numbers.
    let plain = |place: usize| {
        let terms = rows[place].iter().flat_map(|row| row.terms.values());
        let backwards = terms.filter(|(by, _)| *by < 0).count();
        let numbers: i64 = rows[place].iter().map(|row| row.number.abs()).sum();
        (backwards, numbers, place)
    };
    let first = (0..rows.len())
        .max_by_key(|place| (reads[*place].len(), std::cmp::Reverse(plain(*place))))?;
    let own: Vec<Vec<Ratio>> = (0..holes)
        .map(|hole| {
            let names = reads[first].iter();
            names.map(|(name, _)| taken(first, hole, name)).collect()
        })
        .collect();
    let by_coordinates = || -> Option<Solved> {
        let count = reads[first].len();
        // A hole no coordinate of the first place reaches holds a number at every place: where the numbers differ
        // it is a parameter of its own, over the values it takes.
        let mut numbers: Vec<u128> = Vec::new();
        // For each such parameter: the digit it is, the least number it holds and the stride of the others.
        let mut own_numbers: Vec<(usize, i128, i128)> = Vec::new();
        let mut reached: Vec<usize> = Vec::new();
        for hole in 0..holes {
            if own[hole].iter().any(|by| !by.is_zero()) {
                reached.push(hole);
                continue;
            }
            if rows.iter().any(|place| !place[hole].terms.is_empty()) {
                return None;
            }
            let held: Vec<i128> = rows.iter().map(|place| place[hole].number.into()).collect();
            let (least, most) = (*held.iter().min()?, *held.iter().max()?);
            let stride = held.iter().fold(0, |stride, value| common(stride, value - least));
            if most > least {
                numbers.push(((most - least) / stride.max(1) + 1) as u128);
                own_numbers.push((hole, least, stride.max(1)));
            }
        }
        let own: Vec<Vec<Ratio>> = reached.iter().map(|hole| own[*hole].clone()).collect();
        let holes = reached.len();
        let taken = |place: usize, hole: usize, name: &str| taken(place, reached[hole], name);
        let number = |place: usize, hole: usize| rows[place][reached[hole]].number;
        if rank(&own) != count {
            return None;
        }
        // For each place, which expression of its own coordinates each coordinate of the first one is there.
        let mut boxes: Vec<Vec<Interval>> = Vec::with_capacity(rows.len());
        // For each place and parameter: the coordinates of the place it is a sum of, each by a number, and the
        // number it adds.
        let mut sums: Vec<Vec<(Vec<(i128, usize)>, i128)>> = Vec::with_capacity(rows.len());
        let mut straight = true;
        for place in 0..rows.len() {
            let mut at: Vec<Vec<(i128, Interval)>> = vec![Vec::new(); count];
            let mut used: Vec<Vec<usize>> = vec![Vec::new(); count];
            for (column, (name, range)) in reads[place].iter().enumerate() {
                let right: Vec<Ratio> = (0..holes).map(|hole| taken(place, hole, name)).collect();
                let by = solved(&own, &right)?;
                for (to, by) in by.iter().enumerate() {
                    let by = by.whole()?;
                    if by != 0 {
                        at[to].push((by, *range));
                        used[to].push(column);
                    }
                }
            }
            let apart: Vec<Ratio> = (0..holes)
                .map(|hole| Ratio::of((number(place, hole) - number(first, hole)).into()))
                .collect();
            let more = solved(&own, &apart)?;
            let mut sides = Vec::with_capacity(count);
            let mut sum = Vec::with_capacity(count);
            for (to, more) in more.iter().enumerate() {
                let more = more.whole()?;
                sides.push(spans(&at[to], more));
                let terms = at[to].iter().zip(&used[to]).map(|((by, _), column)| (*by, *column));
                sum.push((terms.collect(), more));
            }
            sums.push(sum);
            // A place fills a box of its own where each parameter is one coordinate of it, taken once, or a number,
            // and no coordinate is two parameters.
            let once = |to: usize| at[to].iter().all(|(by, _)| by.abs() == 1) && at[to].len() <= 1;
            let mut columns: Vec<usize> = used.iter().flatten().copied().collect();
            columns.sort_unstable();
            let shared = columns.windows(2).any(|pair| pair[0] == pair[1]);
            straight &= (0..count).all(once) && !shared;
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
        // A number of its own is read at every value it takes by some place, whatever the coordinates are: the
        // places fill the box where they fill it at each such value, which is counted only with none.
        let alone = numbers.is_empty();
        sides.extend(numbers.iter().copied());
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
            for (number, (digit, least, stride)) in own_numbers.iter().enumerate() {
                let (of, weight) = digit_of[*digit];
                if of != hole {
                    continue;
                }
                let value = plus(Expression::int(*least as i64), times(*stride, kept(count + number)));
                let own = Expression::int(-rows[first][*digit].number);
                held = plus(held, times(weight.into(), plus(value, own)));
            }
            stands.push(held.simplify(&under).unwrap_or(held));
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
            for (digit, least, stride) in &own_numbers {
                let value = (i128::from(rows[place][*digit].number) - least) / stride;
                held.push(Expression::int(value as i64));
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
        let inside = (0..stated).all(|hole| {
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
        // The answer is kept only where it holds: every place, passing what it passes, reads at every hole what
        // the table says it reads.
        let holds = (0..rows.len()).all(|place| {
            let at: HashMap<Name, Expression> = (passed[place].iter().enumerate())
                .map(|(at, held)| (named(at), held.clone()))
                .collect();
            (0..stated).all(|hole| {
                // Both in the one spelling of a sum: `16 * (a + 4)` is `16 * a + 64`.
                let there = stands[hole].substitute(&at);
                let read = |e: &Expression| summed(e, given[place]).text();
                read(&there) == read(&table[place][hole])
            })
        });
        Some(Solved {
            filled: (straight && alone).then(|| covered(&hull, &boxes)).flatten(),
            sides,
            coordinates: true,
            written: (holds && inside).then_some((stands, passed)),
        })
    };
    by_coordinates().or_else(|| {
        // The holes themselves: each row over every place's coordinates and every place's number, and the row of
        // ones that a number added at every place alike is.
        let width: usize = reads.iter().map(|held| held.len() + 1).sum();
        let row_of = |hole: usize| -> Vec<Ratio> {
            let mut row = Vec::with_capacity(width);
            for place in 0..rows.len() {
                row.extend((reads[place].iter()).map(|(name, _)| taken(place, hole, name)));
                row.push(Ratio::of(rows[place][hole].number.into()));
            }
            row
        };
        let mut ones = Vec::with_capacity(width);
        for held in &reads {
            ones.extend(std::iter::repeat_n(Ratio::of(0), held.len()));
            ones.push(Ratio::of(1));
        }
        let mut kept: Vec<Vec<Ratio>> = vec![ones];
        let mut sides: Vec<u128> = Vec::new();
        for hole in 0..holes {
            let row = row_of(hole);
            let mut with = kept.clone();
            with.push(row);
            if rank(&with) == kept.len() {
                continue;
            }
            kept = with;
            // The values the hole takes over every place, at the stride they stand at.
            let mut hull: Option<Interval> = None;
            let mut stride: i128 = 0;
            let mut least: Option<i128> = None;
            for place in 0..rows.len() {
                let held = &rows[place][hole];
                let terms: Vec<(i128, Interval)> = (reads[place].iter())
                    .filter_map(|(name, range)| {
                        let by = held.terms.get(name)?.0;
                        Some((i128::from(by), *range))
                    })
                    .collect();
                let moving = terms.iter().filter(|(_, range)| range.lo != range.hi);
                for (by, _) in moving {
                    stride = common(stride, *by);
                }
                let side = spans(&terms, held.number.into());
                if let Some(least) = least {
                    stride = common(stride, side.lo - least);
                }
                least = Some(least.map_or(side.lo, |least: i128| least.min(side.lo)));
                hull = Some(hull.map_or(side, |hull| hull.hull(side)));
            }
            let hull = hull.unwrap_or(Interval::new(0, 0));
            sides.push(((hull.hi - hull.lo) / stride.max(1) + 1) as u128);
        }
        Some(Solved {
            sides,
            filled: None,
            coordinates: false,
            written: None,
        })
    })
}

/// `place`, what one place holds at each hole, with every coordinate it reads through a quotient or a remainder by
/// a number read as its digits, and the ranges with those digits in them.
fn over_digits(
    place: &[Expression],
    ctx: &SimplifyCtx,
) -> (Vec<Expression>, SimplifyCtx, HashMap<Name, Expression>) {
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
        let range = Expression::var(&name).range(ctx).filter(|range| range.lo == 0);
        let extent = range.and_then(|range| i64::try_from(range.hi + 1).ok());
        let digits = extent.map_or(Vec::new(), |extent| digits_of(extent, &by));
        let Some(extent) = extent.filter(|_| digits.len() > 1) else {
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
fn in_digits(
    held: Vec<Row>,
    ranges: &[&SimplifyCtx],
    taken: i64,
) -> Option<Vec<(i64, Vec<Row>)>> {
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
                    true => above.terms.insert(name.clone(), (by / weight, read.clone())),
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

/// Whether the boxes `places` cover `hull` between them: `None` where there are too many pieces to count.
fn covered(hull: &[Interval], places: &[Vec<Interval>]) -> Option<bool> {
    // Each side is cut where a place starts or ends on it: a piece is then inside a place or outside it whole.
    let mut cuts: Vec<Vec<i128>> = Vec::with_capacity(hull.len());
    for (side, hull) in hull.iter().enumerate() {
        let mut held: Vec<i128> = vec![hull.lo, hull.hi + 1];
        for place in places {
            held.extend([place[side].lo, place[side].hi + 1]);
        }
        held.sort_unstable();
        held.dedup();
        cuts.push(held);
    }
    let pieces: usize = cuts.iter().map(|held| held.len() - 1).product();
    if pieces > 4096 {
        return None;
    }
    let mut at = vec![0usize; hull.len()];
    loop {
        let inside = |place: &Vec<Interval>| {
            (0..hull.len()).all(|side| {
                let from = cuts[side][at[side]];
                place[side].lo <= from && from <= place[side].hi
            })
        };
        if !places.iter().any(inside) {
            return Some(false);
        }
        let mut side = 0;
        loop {
            if side == hull.len() {
                return Some(true);
            }
            at[side] += 1;
            if at[side] + 1 < cuts[side].len() {
                break;
            }
            at[side] = 0;
            side += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        ranges.iter().fold(SimplifyCtx::empty(), |ctx, (name, extent)| {
            ctx.extend(name, Interval::new(0, extent - 1), None)
        })
    }

    /// Two rows of a block and the same two swapped: the columns are one parameter and what it adds, and the rows
    /// are the block and each row in it, so the box is the cells the two calls read.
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
        assert!(found.coordinates);
        assert_eq!(found.sides, [4, 4, 8, 8]);
        assert_eq!(found.filled, Some(true));
        // Each hole is of the block, the column and the two rows, and the second place passes its rows swapped.
        let (stands, passed) = found.written.unwrap();
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(
            spelled(&stands),
            ["_k1 + 4", "8 * _k0 + _k2", "_k1", "8 * _k0 + _k3"]
        );
        assert_eq!(spelled(&passed[0]), ["b", "c", "i", "j"]);
        assert_eq!(spelled(&passed[1]), ["b", "c", "j", "i"]);
        // Paired the other way the columns swap between the places, and no coordinate of one is the other's.
        let table = vec![
            vec![column(4), row("i"), column(0), row("j")],
            vec![column(0), row("i"), column(4), row("j")],
        ];
        let found = solve(&table, &[&ctx, &ctx], &named).unwrap();
        assert!(!found.coordinates);
        assert!(found.cells() > 1024);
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
        assert_eq!(found.sides, [8, 2]);
        let (stands, passed) = found.written.unwrap();
        let spelled = |held: &[Expression]| held.iter().map(Expression::text).collect::<Vec<_>>();
        assert_eq!(spelled(&stands), ["3 * _k1", "_k0"]);
        assert_eq!(spelled(&passed[0]), ["k", "0"]);
        assert_eq!(spelled(&passed[1]), ["k", "1"]);
    }

    /// A head scaled by the norm of its own group, and one scaled by the norm of another: one place ties the group
    /// to the head and the other does not, so the box of both holds cells neither reads.
    #[test]
    fn a_tie_one_place_holds_and_another_does_not_leaves_the_box_unfilled() {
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
        let found = solve(&table, &[&first, &second], &named).unwrap();
        assert_ne!(found.filled, Some(true));
    }
}
