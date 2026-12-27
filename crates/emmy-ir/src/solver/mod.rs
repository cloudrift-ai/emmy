//! The parameters of one computation that stands at several places: the smallest box every place is a cell of.
//!
//! The solver stands apart from the normal form: it reads expressions and ranges and no body. Every step that asks
//! whether several things are one computation at several places gives it their table and reads its answer, the rule
//! for what is a subroutine and the steps that share loops, go on from one nest to the next and fold copies alike. It
//! spells a sum the way the normal form does ([`crate::normalize::summed`]), the one thing it takes from there.
//!
//! Each place passes an integer expression of its own coordinates for each argument of the computation as it was
//! read: a table, a row a place and a column an argument. A place reads its coordinates in their digits
//! ([`in_their_digits`]): one it reads through a quotient or a remainder by a number is the sum of its digits there, so
//! what a place holds is a sum of them, or a choice between sums, and no quotient.
//!
//! The parameters are chosen among the arguments and their digits ([`in_digits`]: the things a place reads there,
//! each group of them every argument takes alike a digit, and each run of digits side by side as one number, and
//! each digit less the number a place adds to it, which another argument may hold). An argument is computed from a set of them where it is a sum of them, each taken some whole times, and a number, the
//! same at every place, or one expression of them at every place, a clamp of another; and where that stays, over
//! the whole box, among the values the places read there. Of the sets every argument is computed from, the one of
//! the smallest box is the parameters ([`related`]): the product of how many values each takes, the cells the
//! computation stands over. Of two boxes alike the one of fewer parameters, and of those the one of the columns
//! that take the fewest values, stated first. No order of the columns decides, and no shape of relationship is
//! looked for one by one.
//!
//! A parameter is an argument or a digit of one, and never a direction no argument takes alone: of two taps a step
//! apart the row and the tap are the parameters, over one row more than either reads, and not the row of the first
//! tap and how far on the other is, though that box holds no cell no call reads.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::convert::Infallible;
use std::sync::OnceLock;

use self::digits::in_their_digits;
use crate::Name;
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, QuasiAffine, SimplifyCtx, Term, presburger};
use crate::memo::Memo;
use crate::normalize::summed;

pub(crate) mod digits;
pub(crate) mod dump;
#[cfg(test)]
mod exact;
mod placed;

pub(crate) use placed::Placed;

/// A ratio of two integers, in lowest terms, the divisor above zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ratio(i128, i128);

impl Ratio {
    fn of(value: i128) -> Ratio {
        Ratio(value, 1)
    }

    fn new(over: i128, under: i128) -> Ratio {
        if under == 1 {
            return Ratio(over, 1);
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

/// An integer expression as a sum: what it reads, each by the number it takes it by, and the number it adds. It is
/// the quasi-affine sum of the expression, so a quotient that was left is a term, a remainder the sum less its
/// quotient, and what is no sum a term told by its text.
type Row = QuasiAffine;

/// `row` less `least`, a `step`th of it, as an expression: its number, then each term as often as it is taken.
fn stepped(row: &Row, least: i128, step: i128) -> Expression {
    let number = Expression::int(((i128::from(row.constant) - least) / step) as i64);
    row.terms.iter().fold(number, |sum, (read, by)| {
        let by = Expression::int((i128::from(*by) / step) as i64);
        let term = Expression::binary(Operation::Multiply, by, read.expression());
        Expression::binary(Operation::Add, sum, term)
    })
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
pub(crate) struct Solved {
    pub sides: Vec<u128>,
    pub stands: Vec<Expression>,
    pub passed: Vec<Vec<Expression>>,
}

/// One column the parameters are chosen among: an argument of the computation as it was read, the `hole`th, a
/// digit of one or a run of its digits as one number, and what each place holds there.
#[derive(Clone)]
struct Column {
    hole: usize,
    rows: Vec<Row>,
}

/// The least value the places hold in `rows`, how far apart the values lie, and how many there are from the least to
/// the greatest. `None` where a place reads something of no known range.
fn side(rows: &[Row], given: &[&SimplifyCtx]) -> Option<(i128, i128, u128)> {
    let mut read: Option<Interval> = None;
    for (row, ctx) in rows.iter().zip(given) {
        let held = row.range(ctx)?;
        read = Some(read.map_or(held, |read| read.hull(held)));
    }
    let (read, first) = (read?, i128::from(rows.first()?.constant));
    let step = rows.iter().fold(0, |step, row| {
        let step = common(step, i128::from(row.constant) - first);
        (row.terms.values()).fold(step, |step, by| common(step, (*by).into()))
    });
    let step = step.max(1);
    Some((read.lo, step, ((read.hi - read.lo) / step + 1) as u128))
}

/// The sets of columns a search for the smallest box walks: the columns in the order it takes them, how many values
/// each takes, whether a set computes every argument, and whether it computes a column already.
struct Search<'a> {
    order: &'a [usize],
    count: &'a dyn Fn(usize) -> u128,
    least: &'a dyn Fn(&[usize], usize) -> Option<u128>,
    covers: &'a dyn Fn(&[usize]) -> bool,
    spans: &'a dyn Fn(&[usize], usize) -> bool,
}

impl Search<'_> {
    /// The sets that hold `picked` and columns from `from` on, each tried where its box, `volume` so far, may still
    /// be smaller than the best, or as small with fewer columns. A set that computes every argument is taken and
    /// none larger than it is tried; a column the set computes already adds nothing to it.
    fn from(
        &self,
        from: usize,
        picked: &mut Vec<usize>,
        volume: u128,
        best: &mut Option<(u128, Vec<usize>)>,
    ) {
        let worse = |volume: u128, columns: usize, best: &Option<(u128, Vec<usize>)>| {
            (best.as_ref()).is_some_and(|(least, with)| (volume, columns) >= (*least, with.len()))
        };
        if worse(volume, picked.len(), best) {
            return;
        }
        // The least column the set must still take, where it must take one: none later takes what it needs, or
        // the box with it is no smaller than the best.
        match (self.least)(picked, from) {
            None => return,
            Some(least) if least > 1 => {
                let with = volume.checked_mul(least);
                if with.is_none_or(|with| worse(with, picked.len() + 1, best)) {
                    return;
                }
            }
            Some(_) => {}
        }
        if (self.covers)(picked) {
            *best = Some((volume, picked.clone()));
            return;
        }
        for at in from..self.order.len() {
            let column = self.order[at];
            let Some(next) = volume.checked_mul((self.count)(column)) else {
                break;
            };
            // The columns stand by how many values they take, so no later one makes a smaller box.
            if worse(next, picked.len() + 1, best) {
                break;
            }
            if (self.spans)(picked, column) {
                continue;
            }
            picked.push(column);
            self.from(at + 1, picked, next, best);
            picked.pop();
        }
    }
}

/// The parameters of the table whose arguments hold `held[hole][place]`, chosen among `columns`, each place under
/// its ranges `given`: the set of the smallest box every argument is computed from. `None` where a place reads
/// something of no known range.
fn related(
    held: &[Vec<Row>],
    columns: &[Column],
    given: &[&SimplifyCtx],
    tests: &[bool],
) -> Option<Solved> {
    let places = given.len();
    let (binary, kept) = (Expression::binary, |param: usize| {
        Expression::var(&kept_name(param))
    });
    // What each place reads, term by term. A column is a row of numbers: for each place how far it takes each thing
    // the place reads, and the number it adds there.
    let mut read: Vec<BTreeMap<Term, Expression>> = vec![BTreeMap::new(); places];
    for rows in held {
        for (row, read) in rows.iter().zip(read.iter_mut()) {
            for term in row.terms.keys() {
                read.entry(term.clone())
                    .or_insert_with(|| term.expression());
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
            for (at, term) in read[place].keys().enumerate() {
                let by = row.terms.get(term).copied().unwrap_or(0);
                out[starts[place] + at] = Ratio::of(by.into());
            }
            out[added(place)] = Ratio::of(row.constant.into());
        }
        out
    };
    // The number one at every place, and each column as what a place passes for it: from nought, a step at a time.
    let mut one = vec![Ratio::of(0); width];
    for place in 0..places {
        one[added(place)] = Ratio::of(1);
    }
    let sides: Vec<(i128, i128, u128)> = (columns.iter())
        .map(|column| side(&column.rows, given))
        .collect::<Option<_>>()?;
    let units: Vec<Vec<Ratio>> = (columns.iter().zip(&sides))
        .map(|(column, (least, step, _))| {
            let (least, step) = (Ratio::of(*least), Ratio::of(*step));
            let passed = numbers(&column.rows);
            let passed = passed.iter().zip(&one);
            passed
                .map(|(held, one)| held.less(one.times(least)).over(step))
                .collect()
        })
        .collect();
    let asked: Vec<Vec<Ratio>> = held.iter().map(|rows| numbers(rows)).collect();
    let reaches: Vec<(i128, i128)> = (held.iter())
        .map(|rows| {
            let (least, step, count) = side(rows, given)?;
            Some((least, least + step * (count as i128 - 1)))
        })
        .collect::<Option<_>>()?;
    // An argument a place holds as more than a sum of names may be one expression of the parameters.
    let more: Vec<bool> = (held.iter())
        .map(|rows| {
            let mut terms = rows.iter().flat_map(|row| row.terms.keys());
            terms.any(|term| !matches!(term, Term::Name(_)))
        })
        .collect();
    let basis = |picked: &[usize]| -> Vec<&Vec<Ratio>> {
        let picked = picked.iter().map(|column| &units[*column]);
        std::iter::once(&one).chain(picked).collect()
    };
    // How often each parameter of `picked` is taken in `asked`, and the number added, where it is such a sum.
    let taken = |picked: &[usize], asked: &[Ratio]| -> Option<Vec<i128>> {
        let basis = basis(picked);
        // What none of the set moves with asks nothing, or for something the set has none of.
        let moved = |dim: &usize| basis.iter().any(|held| !held[*dim].is_zero());
        let (moved, still): (Vec<usize>, Vec<usize>) = (0..width).partition(moved);
        if still.iter().any(|dim| !asked[*dim].is_zero()) {
            return None;
        }
        let rows: Vec<Vec<Ratio>> = (moved.iter())
            .map(|dim| basis.iter().map(|held| held[*dim]).collect())
            .collect();
        let asked: Vec<Ratio> = moved.iter().map(|dim| asked[*dim]).collect();
        whole(&rows, &asked, basis.len())
    };
    let under = |picked: &[usize]| {
        let sides = picked.iter().map(|column| sides[*column].2).enumerate();
        let over = |(param, side)| (kept_name(param), Interval::new(0, side as i128 - 1));
        SimplifyCtx {
            ranges: sides.map(over).collect(),
            bounds: HashMap::new(),
        }
    };
    let passed = |picked: &[usize], place: usize| -> Vec<Expression> {
        let passed = picked.iter().map(|column| {
            let (least, step, _) = sides[*column];
            let passed = stepped(&columns[*column].rows[place], least, step);
            passed.simplify(given[place]).unwrap_or(passed)
        });
        passed.collect()
    };
    // A sum of the parameters, each taken some whole times, and a number, the same at every place.
    let sum = |picked: &[usize], asked: &[Ratio]| -> Option<Expression> {
        let by = taken(picked, asked)?;
        let terms = by[1..].iter().enumerate().filter(|(_, by)| **by != 0);
        Some(
            terms.fold(Expression::int(by[0] as i64), |sum, (param, by)| {
                let by = Expression::int(*by as i64);
                binary(
                    Operation::Add,
                    sum,
                    binary(Operation::Multiply, by, kept(param)),
                )
            }),
        )
    };
    // Each thing a place reads as the sum of the parameters it is there, where it is one.
    let known = |picked: &[usize], place: usize| -> Vec<(Expression, Expression)> {
        let basis = basis(picked);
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
            let Some(by) = whole(&rows, &unit, picked.len()) else {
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
    // In the one spelling of a sum, then under the ranges of the place: the simplifier reads a test by its bound once
    // the sum beside it is spelled, and a side of a choice under that bound.
    let spelled = |e: &Expression, place: usize| {
        let read = summed(e, given[place]);
        let read = read.simplify(given[place]).unwrap_or(read);
        summed(&read, given[place]).text()
    };
    let spelled_as_held: Vec<Vec<OnceCell<String>>> =
        vec![vec![OnceCell::new(); places]; held.len()];
    // Or one expression of the parameters: what a place holds there, with each thing it reads the parameters it
    // is, where every place that passes what it passes then reads what it holds.
    let expression = |picked: &[usize], hole: usize| -> Option<Expression> {
        let (under, mut tried) = (under(picked), Vec::<String>::new());
        let passes = |place: usize| -> HashMap<Name, Expression> {
            let passed = passed(picked, place).into_iter().enumerate();
            passed
                .map(|(param, passed)| (kept_name(param), passed))
                .collect()
        };
        for place in 0..places {
            let mut known = known(picked, place);
            // What is no coordinate first, the longest first: a quotient ahead of the coordinate it divides.
            known.sort_by_key(|(thing, _)| {
                (thing.as_var().is_some(), std::cmp::Reverse(thing.height()))
            });
            let mut read = stepped(&held[hole][place], 0, 1);
            let mut bare: HashMap<Name, Expression> = HashMap::new();
            for (thing, of) in &known {
                match thing.as_var() {
                    Some(name) => drop(bare.insert(*name, of.clone())),
                    None => read = read.replacing(thing, of),
                }
            }
            let read = read.substitute(&bare);
            let read = read.simplify(&under).unwrap_or(read);
            let of_them = |name: &Name| (0..picked.len()).any(|param| kept_name(param) == *name);
            if !read.free_vars().iter().all(of_them) || tried.contains(&read.text()) {
                continue;
            }
            tried.push(read.text());
            let holds = (0..places).all(|other| {
                let stated = spelled_as_held[hole][other]
                    .get_or_init(|| spelled(&stepped(&held[hole][other], 0, 1), other));
                spelled(&read.substitute(&passes(other)), other) == *stated
            });
            if holds {
                return Some(read);
            }
        }
        None
    };
    // What the argument `hole` is of the parameters `picked`, where it is computed from them. The body computes it
    // only where that stays, over the whole box, among the values the places read there: a sum of two parameters
    // that the places read up to 12 is no sum of them where the box takes it to 13. `guessed` says whether an
    // expression is tried.
    let stands = |picked: &[usize], hole: usize, guessed: bool| -> Option<Expression> {
        // A parameter that is the argument as it stands is the argument, whatever sum of the others it is too.
        let own = (picked.iter()).position(|column| columns[*column].rows == held[hole]);
        let own = own.map(|param| {
            let (least, step, _) = sides[picked[param]];
            let moved = binary(
                Operation::Multiply,
                Expression::int(step as i64),
                kept(param),
            );
            binary(Operation::Add, Expression::int(least as i64), moved)
        });
        let computed = own
            .or_else(|| sum(picked, &asked[hole]))
            .or_else(|| (guessed && more[hole]).then(|| expression(picked, hole))?);
        let (computed, under) = (computed?, under(picked));
        let computed = summed(&computed, &under);
        let (least, most) = reaches[hole];
        let inside = |held: &Expression| {
            let read = held.range(&under);
            read.is_some_and(|read| least <= read.lo && read.hi <= most)
        };
        // The loops of one place are the cells it reads: what it holds at a cell of that box is what it reads
        // there, whatever the range of a clamp or a choice comes to. A parameter is such a loop, or a sum of loops
        // no other parameter reads.
        let loops = |column: &usize| -> Option<Vec<&Term>> {
            let mut terms = columns[*column].rows[0].terms.iter();
            let plain = |(term, by): (&Term, &i64)| matches!(term, Term::Name(_)) && by.abs() == 1;
            terms
                .clone()
                .all(plain)
                .then(|| terms.by_ref().map(|(term, _)| term).collect())
        };
        let read: Option<Vec<Vec<&Term>>> = picked.iter().map(loops).collect();
        let apart = |read: &Vec<Vec<&Term>>| {
            let all: Vec<&&Term> = read.iter().flatten().collect();
            (0..all.len()).all(|at| !all[..at].contains(&all[at]))
        };
        let own_loops = places == 1 && read.is_some_and(|read| apart(&read));
        // How far apart the sides of a test are is read at no cell of a buffer: it may be anything over the box.
        let test = tests.get(hole).copied().unwrap_or(false);
        (own_loops || test || inside(&computed)).then_some(computed)
    };
    // The columns by how many values each takes, the ones stated first ahead: one that is one number at every place
    // is no parameter, and of two that pass the same at every place the first stands for both. A column that reads
    // a coordinate is none of the first, though the coordinate take one value or none: a loop of no trips.
    let number = |column: usize| units[column].iter().all(|held| held.is_zero());
    // Of two columns of as many values, the one that takes nothing it reads the other way round stands first: a
    // parameter that is a coordinate walks the way the coordinate does, and what reads it backwards says so.
    let back = |column: &usize| {
        let mut rows = columns[*column].rows.iter();
        rows.any(|row| row.terms.values().any(|by| *by < 0))
    };
    let mut order: Vec<usize> = Vec::new();
    let mut by_side: Vec<usize> = (0..columns.len()).collect();
    by_side.sort_by_key(|column| (sides[*column].2, back(column), *column));
    for column in by_side {
        let passed_already = order.iter().any(|other| units[*other] == units[column]);
        if !number(column) && !passed_already {
            order.push(column);
        }
    }
    // The arguments fall into groups that read nothing in common: what the columns of one group pass says nothing
    // of another's, and the box of all is the product of theirs. So each group is searched alone, and arguments
    // that read coordinates of their own cost what each costs, not every set of them. A group is told by what its
    // columns move with, each as what a place passes for it: the things the places read, and the numbers they add.
    let own: Vec<Option<usize>> = (0..held.len())
        .map(|hole| (0..columns.len()).find(|column| columns[*column].rows == held[hole]))
        .collect();
    let mut joined: Vec<usize> = (0..width).collect();
    fn root(joined: &mut [usize], mut at: usize) -> usize {
        while joined[at] != at {
            joined[at] = joined[joined[at]];
            at = joined[at];
        }
        at
    }
    let adds: Vec<usize> = (0..places).map(added).collect();
    let moves = |column: usize| -> Vec<usize> {
        // The number a column adds is no number of its own where it adds the same at every place: every set holds
        // the number one, so that joins the column to no other.
        let unit = &units[column];
        let own = adds.iter().any(|dim| unit[*dim] != unit[adds[0]]);
        let mut read_at: Vec<usize> = (0..width)
            .filter(|dim| match adds.contains(dim) {
                true => own,
                false => !unit[*dim].is_zero(),
            })
            .collect();
        // What is more than a name reads names of its own: a clamp of a coordinate goes with the coordinate, which
        // it may be one expression of.
        for (place, row) in columns[column].rows.iter().enumerate() {
            let inside = row
                .terms
                .keys()
                .filter(|term| !matches!(term, Term::Name(_)));
            for name in inside.flat_map(|term| term.expression().free_vars()) {
                let named = |term: &Term| matches!(term, Term::Name(held) if *held == name);
                read_at.extend(
                    read[place]
                        .keys()
                        .position(named)
                        .map(|at| starts[place] + at),
                );
            }
        }
        read_at
    };
    for column in order.iter().copied().chain(own.iter().flatten().copied()) {
        let read = moves(column);
        if let Some(first) = read.first() {
            let first = root(&mut joined, *first);
            for other in &read[1..] {
                let other = root(&mut joined, *other);
                joined[other] = first;
            }
        }
    }
    let of_column: Vec<Option<usize>> = (0..columns.len())
        .map(|column| moves(column).first().map(|dim| root(&mut joined, *dim)))
        .collect();
    let of_hole: Vec<Option<usize>> = (own.iter())
        .map(|own| own.and_then(|column| of_column[column]))
        .collect();
    let groups: BTreeSet<usize> = order
        .iter()
        .filter_map(|column| of_column[*column])
        .collect();
    // The things a row of numbers moves with: where it takes one a place reads.
    let things = |numbers: &[Ratio]| -> Vec<usize> {
        let added: Vec<usize> = (0..places).map(added).collect();
        let moved = |dim: &usize| !numbers[*dim].is_zero() && !added.contains(dim);
        (0..width).filter(moved).collect()
    };
    let moved_by: Vec<Vec<usize>> = units.iter().map(|unit| things(unit)).collect();
    let mut picked: Vec<usize> = Vec::new();
    for group in groups {
        let order: Vec<usize> = (order.iter().copied())
            .filter(|column| of_column[*column] == Some(group))
            .collect();
        let holes: Vec<usize> = (0..held.len())
            .filter(|hole| of_hole[*hole] == Some(group))
            .collect();
        // The sums first: an expression is asked for only where every sum holds. And of either the argument the last
        // set did not compute: the next set, one column from it, most often does not compute it too.
        let (rest, sums): (Vec<usize>, Vec<usize>) = holes.iter().partition(|hole| more[**hole]);
        let asked_first = [(sums, false), (rest, true)].map(|(holes, guessed)| {
            let holes = RefCell::new(holes);
            (holes, guessed)
        });
        let covers = |picked: &[usize]| {
            asked_first.iter().all(|(holes, guessed)| {
                let mut holes = holes.borrow_mut();
                let not = |hole: &usize| stands(picked, *hole, *guessed).is_none();
                let lacks = holes.iter().position(not);
                lacks.inspect(|at| holes[..=*at].rotate_right(1)).is_none()
            })
        };
        // A sum of names is a sum of the set, so the set takes every thing the sum takes: a thing none of the set
        // takes yet comes with a later column that takes it, and the least such column says how far the box grows.
        let summed: BTreeSet<usize> = (holes.iter().filter(|hole| !more[**hole]))
            .flat_map(|hole| things(&asked[*hole]))
            .collect();
        let least = |picked: &[usize], from: usize| -> Option<u128> {
            let taken = |thing: &usize, column: &usize| moved_by[*column].contains(thing);
            let missing = summed
                .iter()
                .filter(|thing| !picked.iter().any(|column| taken(thing, column)));
            let later = |thing: &usize| order[from..].iter().find(|column| taken(thing, column));
            missing
                .map(|thing| later(thing).map(|column| sides[*column].2))
                .try_fold(1, |least, next| Some(least.max(next?)))
        };
        let search = Search {
            order: &order,
            count: &|column| sides[column].2,
            least: &least,
            covers: &covers,
            // A column that is an argument as it stands adds to a set that does not compute that argument yet,
            // though it is a sum of the set: the sum may leave the values the places read, and the column does
            // not.
            spans: &|picked, column| {
                let hole = columns[column].hole;
                let stated = columns[column].rows == held[hole];
                match stated {
                    true => stands(picked, hole, false).is_some(),
                    false => taken(picked, &units[column]).is_some(),
                }
            },
        };
        let mut best = None;
        search.from(0, &mut Vec::new(), 1, &mut best);
        picked.extend(best?.1);
    }
    // The parameters stand by what each reads, a coordinate ahead of what is no sum of them, then by how many
    // values each takes: the order the search took them in is no part of the answer.
    picked.sort_by_key(|column| {
        let terms = columns[*column]
            .rows
            .iter()
            .flat_map(|row| row.terms.keys());
        let height = terms.map(|held| held.expression().height()).max();
        (height, sides[*column].2, *column)
    });
    // What each argument is of the parameters of its own group, each named by where it stands among them all.
    let stands = |hole: usize| -> Option<Expression> {
        let among: Vec<usize> = (0..picked.len())
            .filter(|at| of_hole[hole].is_some() && of_column[picked[*at]] == of_hole[hole])
            .collect();
        let own: Vec<usize> = among.iter().map(|at| picked[*at]).collect();
        let named: HashMap<Name, Expression> = (among.iter().enumerate())
            .map(|(local, at)| (kept_name(local), kept(*at)))
            .collect();
        Some(stands(&own, hole, true)?.substitute(&named))
    };
    Some(Solved {
        sides: picked.iter().map(|column| sides[*column].2).collect(),
        stands: (0..held.len()).map(stands).collect::<Option<_>>()?,
        passed: (0..places).map(|place| passed(&picked, place)).collect(),
    })
}

/// The name of the `position`th parameter of a solved table.
pub(crate) fn kept_name(position: usize) -> Name {
    // The search for a box names them again for every set of columns, and interning takes a global lock.
    static NAMES: OnceLock<Vec<Name>> = OnceLock::new();
    let named = |position: usize| Name::new(&format!("_k{position}"));
    let names = NAMES.get_or_init(|| (0..64).map(named).collect());
    names
        .get(position)
        .copied()
        .unwrap_or_else(|| named(position))
}

/// The tables solved in this process, each by what the solver reads of it: the rule asks for the box of every value
/// of a body each time it reads the body, and the values of one nest read their coordinates alike.
fn solutions() -> &'static Memo<String, Option<Solved>> {
    static SOLUTIONS: OnceLock<Memo<String, Option<Solved>>> = OnceLock::new();
    SOLUTIONS.get_or_init(|| Memo::weighted(64_000_000, |key, _| key.len() as u64 + 64))
}

/// Forget every solved table.
pub(crate) fn clear_solutions() {
    solutions().clear();
}

/// The parameters of the computation whose places hold `table[place][hole]`, each place under its ranges `given`.
/// `None` where a place reads something of no known range.
#[track_caller]
pub(crate) fn solve(table: &[Vec<Expression>], given: &[&SimplifyCtx]) -> Option<Solved> {
    solve_with_tests(table, given, &[])
}

/// [`solve`], where `tests` says of each hole whether it is how far apart the two sides of a test are: such a hole
/// is read at no cell of a buffer, so what it is computed from may take it anywhere over the box.
#[track_caller]
pub(crate) fn solve_with_tests(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    tests: &[bool],
) -> Option<Solved> {
    // The answer is a function of what the places read and not of what their coordinates are called: each
    // coordinate, and each that bounds one, takes the name of where it is first read, and the table is solved once
    // for every place that reads its coordinates alike.
    let mut read: Vec<Name> = Vec::new();
    let add = |names: Vec<Name>, read: &mut Vec<Name>| {
        for name in names {
            if !read.contains(&name) {
                read.push(name);
            }
        }
    };
    for held in table.iter().flatten() {
        add(held.free_vars(), &mut read);
    }
    let mut at = 0;
    while at < read.len() {
        let name = read[at];
        for bound in given.iter().filter_map(|ctx| ctx.bounds.get(&name)) {
            add(bound.free_vars(), &mut read);
        }
        at += 1;
    }
    let named = |at: usize| Name::new(&format!("_c{at}"));
    let places = || read.iter().enumerate();
    let to: HashMap<Name, Expression> = places()
        .map(|(at, name)| (*name, Expression::var(&named(at))))
        .collect();
    let back: HashMap<Name, Expression> = places()
        .map(|(at, name)| (named(at), Expression::var(name)))
        .collect();
    let table: Vec<Vec<Expression>> = (table.iter())
        .map(|place| place.iter().map(|held| held.substitute(&to)).collect())
        .collect();
    let range =
        |ctx: &SimplifyCtx, at: usize, name: &Name| Some((named(at), *ctx.ranges.get(name)?));
    let bound = |ctx: &SimplifyCtx, at: usize, name: &Name| {
        Some((named(at), ctx.bounds.get(name)?.substitute(&to)))
    };
    let under: Vec<SimplifyCtx> = (given.iter())
        .map(|ctx| SimplifyCtx {
            ranges: places()
                .filter_map(|(at, name)| range(ctx, at, name))
                .collect(),
            bounds: places()
                .filter_map(|(at, name)| bound(ctx, at, name))
                .collect(),
        })
        .collect();
    let given: Vec<&SimplifyCtx> = under.iter().collect();
    // What the answer is a function of: every hole of every place as it is written, and the ranges and the bounds
    // each place stands under.
    let mut key = String::new();
    for (place, ctx) in table.iter().zip(&given) {
        for held in place {
            key.push_str(&held.text());
            key.push(';');
        }
        let mut under: Vec<String> = (ctx.ranges.iter())
            .map(|(name, range)| format!("{name} in {range:?}"))
            .chain((ctx.bounds.iter()).map(|(name, bound)| format!("{name} to {}", bound.text())))
            .collect();
        under.sort();
        key.push_str(&under.join(","));
        key.push('|');
    }
    let stated = table.first().map_or(0, Vec::len);
    let tests: Vec<bool> = (0..stated)
        .map(|hole| tests.get(hole).copied().unwrap_or(false))
        .collect();
    if tests.contains(&true) {
        key.extend(tests.iter().map(|test| if *test { 't' } else { '-' }));
    }
    let found =
        solutions().get_or_try_insert(&key, || Ok::<_, Infallible>(unkept(&table, &given, &tests)));
    let found = found.unwrap_or_else(|never| match never {});
    dump::asked(
        &table,
        &given,
        found.as_ref(),
        std::panic::Location::caller(),
    );
    let found = found?;
    // Under test every answer may be held to the cells its places read, as far as they are listed.
    #[cfg(test)]
    exact::note(&key, &table, &given, &found);
    let passed = found.passed.iter();
    Some(Solved {
        passed: passed
            .map(|place| place.iter().map(|held| held.substitute(&back)).collect())
            .collect(),
        ..found
    })
}

/// [`solve`], asked of nothing kept.
fn unkept(table: &[Vec<Expression>], given: &[&SimplifyCtx], tests: &[bool]) -> Option<Solved> {
    // Holes that hold one thing at every place are one hole: a value passes a row for each place it reads it at.
    // The table is solved for one of them, and the others stand as it does.
    let stated = table.first()?.len();
    let held =
        |hole: usize| -> Vec<String> { table.iter().map(|place| place[hole].text()).collect() };
    let mut one: Vec<(Vec<String>, Vec<usize>)> = Vec::new();
    let mut of: Vec<usize> = Vec::with_capacity(stated);
    for hole in 0..stated {
        let held = held(hole);
        let at = one.iter().position(|(other, _)| *other == held);
        of.push(at.unwrap_or(one.len()));
        match at {
            Some(at) => one[at].1.push(hole),
            None => one.push((held, vec![hole])),
        }
    }
    let apart: Vec<Vec<Expression>> = (table.iter())
        .map(|place| {
            one.iter()
                .map(|(_, holes)| place[holes[0]].clone())
                .collect()
        })
        .collect();
    // A hole that is also read at a cell is held to the cells.
    let tests: Vec<bool> = (one.iter())
        .map(|(_, holes)| holes.iter().all(|hole| tests[*hole]))
        .collect();
    let found = solved(&apart, given, &tests)?;
    Some(Solved {
        stands: of.iter().map(|at| found.stands[*at].clone()).collect(),
        ..found
    })
}

/// [`solve`] for a table no two holes of which hold one thing at every place.
fn solved(table: &[Vec<Expression>], given: &[&SimplifyCtx], tests: &[bool]) -> Option<Solved> {
    let stated = table.first()?.len();
    // Each place reads its coordinates in their digits: the places as stated are kept for what they read and pass.
    let cut: Vec<_> = (table.iter().zip(given))
        .map(|(place, ctx)| in_their_digits(place, ctx, true))
        .collect();
    let (whole, own) = (table, given);
    let table: Vec<&Vec<Expression>> = cut.iter().map(|cut| &cut.held).collect();
    let given: &[&SimplifyCtx] = &cut.iter().map(|cut| &cut.ctx).collect::<Vec<_>>();
    let rows: Option<Vec<Vec<Row>>> = (table.iter().zip(given))
        .map(|(place, ctx)| {
            place
                .iter()
                .map(|held| Row::with_others(held, ctx))
                .collect()
        })
        .collect();
    let rows = rows?;
    let mut columns: Vec<Column> = Vec::new();
    // What a thing a place reads is to every hole: how far each takes it.
    let moves = |place: usize, thing: &Term| -> Vec<i64> {
        let by = |hole: usize| rows[place][hole].terms.get(thing).copied().unwrap_or(0);
        (0..stated).map(by).collect()
    };
    let held: Vec<Vec<Row>> = (0..stated)
        .map(|hole| rows.iter().map(|place| place[hole].clone()).collect())
        .collect();
    for (hole, held) in held.iter().enumerate() {
        let digits = in_digits(hole, held.clone(), &moves);
        // The digits, each run of them side by side as one number, and the hole as it stands.
        let mut runs: Vec<Vec<Row>> = Vec::new();
        for first in 0..digits.len() {
            for last in first..digits.len() {
                let (low, run) = (digits[last].0, &digits[first..=last]);
                if run.iter().any(|(weight, _)| weight % low != 0) {
                    continue;
                }
                let at = |place: usize| {
                    run.iter().try_fold(Row::default(), |sum, (weight, rows)| {
                        sum.plus(&rows[place], weight / low)
                    })
                };
                runs.push((0..held.len()).map(at).collect::<Option<_>>()?);
            }
        }
        // Of each digit, and of the hole as it stands: it less the number a place adds to it, and that number
        // alone, which place it is, where no other argument holds that.
        let less = |row: &Row| Row {
            constant: 0,
            ..row.clone()
        };
        let added = |row: &Row| Row {
            constant: row.constant,
            ..Row::default()
        };
        for rows in digits.iter().map(|(_, rows)| rows).chain([held]) {
            for part in [
                rows.iter().map(less).collect(),
                rows.iter().map(added).collect(),
            ] {
                if !runs.contains(&part) {
                    runs.push(part);
                }
            }
        }
        if !runs.contains(held) {
            runs.push(held.clone());
        }
        columns.extend(runs.into_iter().map(|rows| Column { hole, rows }));
    }
    let found = related(&held, &columns, given, tests)?;
    let under =
        (found.sides.iter().enumerate()).fold(SimplifyCtx::empty(), |ctx, (param, side)| {
            ctx.extend(&kept_name(param), Interval::new(0, *side as i128 - 1), None)
        });
    let stands = found.stands.clone();
    // The answer holds at a hole where every place, passing what it passes, reads there what the table says
    // it reads, both in the one spelling of a sum: `16 * (a + 4)` is `16 * a + 64`.
    let holds = |hole: &usize| {
        (0..table.len()).all(|place| {
            let at: HashMap<Name, Expression> = (found.passed[place].iter().enumerate())
                .map(|(param, held)| (kept_name(param), held.clone()))
                .collect();
            let read = summed(&stands[*hole].substitute(&at), given[place]);
            let stated = summed(&table[place][*hole], given[place]);
            // A test has more than one spelling (`a < 1` and `0 == a` of a coordinate from 0), so two choices that
            // are spelled apart are one where the decision of whole-number sums says they are equal at every point.
            let same = || Expression::binary(Operation::Equal, read.clone(), stated.clone());
            read.text() == stated.text() || presburger::decided(&same(), given[place]) == Some(true)
        })
    };
    // An answer that does not hold at an argument is none.
    if !(0..stated).all(|hole| holds(&hole)) {
        return None;
    }
    // A place passes each digit as what it is of the coordinate it was cut from.
    let passed = (found.passed.iter().zip(&cut).zip(own)).map(|((held, cut), ctx)| {
        let back = cut.back();
        let own = held.iter().map(|held| held.substitute(&back));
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
            Some(end) => Expression::binary(Operation::Minimum, held, Expression::int(end as i64)),
            None => held,
        }
    });
    Some(Solved {
        sides: found.sides,
        stands: held.collect(),
        passed: passed.collect(),
    })
}

/// The hole `hole`, which holds `held` at each place, as its digits, each with the number the hole takes it by. A
/// digit is the things a place reads that are one thing to every hole: `moves` says how far each hole takes a thing,
/// and two things all the holes take alike are read together. So two holes that share a block hold it as one digit
/// each, whatever the rows beside it are, and a sum of two coordinates another hole reads apart is two digits. The
/// hole is cut only where one place holds every digit, and a digit another place does not hold is nought there: the
/// row `2 * a` is the block `2 * a + b` at `b` nought. The number a place adds goes to the digits from the one taken
/// farthest, as many whole times as each is taken, and what is left is a digit of its own.
fn in_digits(
    hole: usize,
    held: Vec<Row>,
    moves: &dyn Fn(usize, &Term) -> Vec<i64>,
) -> Vec<(i64, Vec<Row>)> {
    let digits: Vec<BTreeMap<Vec<i64>, Row>> = (held.iter().enumerate())
        .map(|(place, row)| {
            let mut digits: BTreeMap<Vec<i64>, Row> = BTreeMap::new();
            for thing in row.terms.keys() {
                let digit = digits.entry(moves(place, thing)).or_default();
                digit.terms.insert(thing.clone(), 1);
            }
            digits
        })
        .collect();
    // The hole is cut where one place holds every digit any place holds: the others are that place with some digit
    // at nought.
    let all: BTreeSet<&Vec<i64>> = digits.iter().flat_map(BTreeMap::keys).collect();
    if !digits.iter().any(|held| held.len() == all.len()) {
        return vec![(1, held)];
    }
    let mut order: Vec<Vec<i64>> = all.into_iter().cloned().collect();
    order.sort_by_key(|digit| (std::cmp::Reverse(digit[hole].abs()), digit.clone()));
    let mut left: Vec<i64> = held.iter().map(|row| row.constant).collect();
    let mut cut: Vec<(i64, Vec<Row>)> = Vec::with_capacity(order.len() + 1);
    for digit in &order {
        let by = digit[hole];
        let rows = digits.iter().zip(left.iter_mut()).map(|(digits, left)| {
            let whole = left.div_euclid(by.abs());
            *left -= whole * by.abs();
            Row {
                constant: whole * by.signum(),
                ..digits.get(digit).cloned().unwrap_or_default()
            }
        });
        cut.push((by, rows.collect()));
    }
    if left.iter().any(|left| *left != 0) {
        let rows = left.into_iter().map(|constant| Row {
            constant,
            ..Row::default()
        });
        cut.push((1, rows.collect()));
    }
    // One digit that takes the whole number is the hole as it stands.
    match cut.len() {
        0 | 1 => vec![(1, held)],
        _ => cut,
    }
}

/// The greatest common divisor.
fn common(a: i128, b: i128) -> i128 {
    match b {
        0 => a.abs(),
        _ => common(b, a % b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::parse;

    fn under(ranges: &[(&str, i128)]) -> SimplifyCtx {
        ranges
            .iter()
            .fold(SimplifyCtx::empty(), |ctx, (name, extent)| {
                ctx.extend(name, Interval::new(0, extent - 1), None)
            })
    }

    /// Arguments that read coordinates of their own are groups of their own, each solved alone: 64 of them are 64
    /// parameters, found one by one, and the one that is a sum of two of them is computed. Searched as one group
    /// they are every set of 64 columns, which does not end.
    #[test]
    fn arguments_that_read_nothing_in_common_are_solved_one_by_one() {
        let names: Vec<String> = (0..64).map(|at| format!("x{at}")).collect();
        let ranges: Vec<(&str, i128)> = names.iter().map(|name| (name.as_str(), 4)).collect();
        let ctx = under(&ranges);
        let mut place: Vec<Expression> = names.iter().map(|name| Expression::var(name)).collect();
        place.push(parse("x0 + x1").unwrap());
        let found = solve(&[place], &[&ctx]).unwrap();
        assert_eq!(found.sides, vec![4; 64]);
        assert_eq!(found.stands[64].text(), "_k0 + _k1");
    }

    /// A coordinate read backwards adds a number, the same at every place, and every set of parameters holds the
    /// number one: so it joins that coordinate to no other. 24 coordinates read both ways are 24 parameters, found
    /// one by one; joined by the numbers they add they were one group, every set of 24 columns.
    #[test]
    fn a_coordinate_read_backwards_joins_no_other() {
        let names: Vec<String> = (0..24).map(|at| format!("x{at}")).collect();
        let ranges: Vec<(&str, i128)> = names.iter().map(|name| (name.as_str(), 4)).collect();
        let ctx = under(&ranges);
        let both = |name: &String| [name.clone(), format!("0 - {name}")];
        let place: Vec<Expression> = (names.iter().flat_map(both))
            .map(|read| parse(&read).unwrap())
            .collect();
        let found = solve(&[place], &[&ctx]).unwrap();
        assert_eq!(found.sides, vec![4; 24]);
        assert_eq!(found.stands[0].text(), "_k0");
        assert_eq!(found.stands[1].text(), "-_k0");
    }

    /// Every table the solver answers while the bodies of the form cases take their normal form, held to the cells its
    /// places read. No answer is wrong: what a place passes lies in the box and gives what the place reads. And the
    /// tables whose cells are an exact box the answer is not are the ones listed, each to strike off when it is found.
    #[test]
    fn the_tables_of_the_form_cases_are_held_to_their_cells() {
        // `divisors_that_do_not_nest`: two quotients of one loop of 6 read 4 cells, a box along (1, 0) and (1, 1).
        const MISSED: &[&str] = &["_c0 / 2;_c0 / 3;_c0 in Interval { lo: 0, hi: 5 },_c0 to 6|"];
        let cases = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/compiler/forms/cases"
        );
        let mut bodies: Vec<String> = Vec::new();
        for file in std::fs::read_dir(cases).unwrap() {
            let text = std::fs::read_to_string(file.unwrap().path()).unwrap();
            // A section is a header of the kinds it is read as, and the text under it up to the next header.
            let kinds = |line: &str| -> Option<Vec<String>> {
                let header = line.strip_prefix("# ")?;
                let header = header.split(" xfail: ").next()?;
                let kinds: Vec<&str> = header.split(", ").collect();
                let known = kinds
                    .iter()
                    .all(|kind| ["body", "kernels", "form"].contains(kind));
                known.then(|| kinds.iter().map(|kind| kind.to_string()).collect())
            };
            let mut reading = false;
            for line in text.lines() {
                match kinds(line) {
                    Some(kinds) => {
                        reading = kinds.iter().any(|kind| kind == "body");
                        bodies.extend(reading.then(String::new));
                    }
                    None if reading => {
                        let body = bodies.last_mut().unwrap();
                        body.push_str(line);
                        body.push('\n');
                    }
                    None => {}
                }
            }
        }
        assert!(bodies.len() > 300, "{} bodies", bodies.len());
        let ((), noted) = exact::noting(|| {
            for body in &bodies {
                // A body the normal form refuses says nothing here: the tables asked on the way are held all the same.
                let _ = crate::text::parse_body(body)
                    .and_then(|body| crate::normalize::normalize_body(&body));
            }
        });
        let listed = noted
            .values()
            .filter(|told| matches!(told, Ok(Some(_))))
            .count();
        assert!(listed > 500, "{listed} tables listed of {}", noted.len());
        let wrong: Vec<_> = (noted.iter())
            .filter(|(_, told)| matches!(told, Err(exact::Fault::Wrong(_))))
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
        let missed: Vec<&str> = (noted.iter())
            .filter(|(_, told)| matches!(told, Err(exact::Fault::Missed(_))))
            .map(|(table, _)| table.as_str())
            .collect();
        assert_eq!(missed, MISSED);
    }

    /// What the places of a value read, solved: the box of the parameters, what the value reads at each hole computed
    /// from them, and what each place passes. A `_` is not asked.
    #[test]
    fn the_parameters_are_the_smallest_box_every_argument_is_computed_from() {
        type Place<'a> = (&'a [(&'a str, i128)], &'a str);
        type Row<'a> = (&'a [Place<'a>], &'a [u128], &'a str, &'a [&'a str]);
        const BLOCK: &[(&str, i128)] = &[("b", 4), ("c", 4), ("i", 8), ("j", 8)];
        const HEAD: &[(&str, i128)] = &[("h", 2), ("d", 8)];
        const TWO: &[(&str, i128)] = &[("i", 8), ("j", 8)];
        const ROW: &[(&str, i128)] = &[("i", 8)];
        const K: &[(&str, i128)] = &[("k", 8)];
        let rows: &[Row] = &[
            // Two rows of a block and the same two swapped: one column and what it adds, the block, and each row in it.
            (
                &[
                    (BLOCK, "c + 4 | 8 * b + i | c + 0 | 8 * b + j"),
                    (BLOCK, "c + 4 | 8 * b + j | c + 0 | 8 * b + i"),
                ],
                &[4, 4, 8, 8],
                "_k0 + 4 | 8 * _k1 + _k2 | _k0 | 8 * _k1 + _k3",
                &["c | b | i | j", "c | b | j | i"],
            ),
            // Paired the other way the columns swap: which of the two places it is is a parameter, over two values,
            // and each column is the one coordinate and four times that, added or not. The rows share their block
            // still, and every cell of the box is read.
            (
                &[
                    (BLOCK, "c + 4 | 8 * b + i | c + 0 | 8 * b + j"),
                    (BLOCK, "c + 0 | 8 * b + i | c + 4 | 8 * b + j"),
                ],
                &[2, 4, 4, 8, 8],
                "_",
                &["_", "_"],
            ),
            // A row read at a coordinate and a tap past it, beside the coordinate alone: the eight rows and the four
            // taps, not the eight rows and the eleven the sum runs over.
            (
                &[(&[("i", 8), ("t", 4)], "i + t | i")],
                &[4, 8],
                "_k0 + _k1 | _k1",
                &["_"],
            ),
            // The two halves of a head of 16 rows, each beside the number of its half, which moves the first hole by 8
            // and the second by one: the four halves and the eight rows of one.
            (
                &[
                    (HEAD, "16 * h + d + 0 | 2 * h + 0"),
                    (HEAD, "16 * h + d + 8 | 2 * h + 1"),
                ],
                &[4, 8],
                "8 * _k0 + _k1 | _k0",
                &["_", "_"],
            ),
            // A row in two digits that reads the low one at the second hole, beside any row and any low digit.
            (
                &[(&[("r", 64), ("s", 8)], "r | s"), (TWO, "8 * i + j | j")],
                &[8, 64],
                "_",
                &["_", "_"],
            ),
            // The same where the first place reads the rows of the first block alone.
            (
                &[(TWO, "i | j"), (TWO, "8 * i + j | j")],
                &[8, 64],
                "_k1 | _k0",
                &["j | i", "j | 8 * i + j"],
            ),
            // A row and a column at one place, a flat index and its quotient at another: the row and the column,
            // whether or not the flat index stands over whole rows.
            (
                &[
                    (&[("r", 3), ("c", 8)], "r | 8 * r + c"),
                    (&[("f", 31)], "f / 8 | f"),
                ],
                &[4, 8],
                "_",
                &["_", "_"],
            ),
            (
                &[
                    (&[("r", 4), ("c", 8)], "r | 8 * r + c"),
                    (&[("f", 32)], "f / 8 | f"),
                ],
                &[4, 8],
                "_",
                &["_", "_"],
            ),
            // At one place alone the last row is one cell short, and the cell past it reads the last one, 30.
            (
                &[(&[("f", 31)], "f / 8 | f")],
                &[4, 8],
                "_k0 | minimum(8 * _k0 + _k1, 30)",
                &["f / 8 | f % 8"],
            ),
            // Rows eight, sixteen and twenty-four on, beside the numbers 1, 2 and 3: the row is the plain row and
            // eight times the number.
            (
                &[
                    (ROW, "i + 8 | i | 1"),
                    (ROW, "i + 16 | i | 2"),
                    (ROW, "i + 24 | i | 3"),
                ],
                &[3, 8],
                "8 * _k0 + _k1 + 8 | _k1 | _k0 + 1",
                &["_", "_", "2 | i"],
            ),
            // A choice each place makes its own way is no expression of the row that holds at both places.
            (
                &[(ROW, "i | i < 7 ? 0 : 1"), (ROW, "i | i < 7 ? 0 : 3")],
                &[8, 4],
                "_k0 | _k1",
                &["_", "i | i < 7 ? 0 : 3"],
            ),
            // A number that differs between two places is a parameter over its values, by their stride.
            (
                &[(K, "0 | k"), (K, "3 | k")],
                &[2, 8],
                "3 * _k0 | _k1",
                &["0 | k", "1 | k"],
            ),
            // The row and the column of a head, and of the norm that scales it: its own group's at one place, another's
            // at the other. The group is no expression of the head, and the two columns are one.
            (
                &[
                    (&[("i", 3), ("q", 4), ("r", 6)], "6 * q + r + 0 | i | i | q"),
                    (&[("q", 2), ("a", 6)], "6 * q + a + 12 | 0 | 0 | q + 1"),
                ],
                &[3, 4, 24],
                "_",
                &["_", "_"],
            ),
            // A place that is one row of another: the block `2 * a + b` and its row at `b` nought. The digit the row
            // does not write is nought there, and the cells of both are the six of the block.
            (
                &[
                    (&[("a", 3)], "2 * a | a"),
                    (&[("a", 3), ("b", 2)], "2 * a + b | a"),
                ],
                &[2, 3],
                "_k0 + 2 * _k1 | _k1",
                &["0 | a", "b | a"],
            ),
        ];
        for (places, sides, stands, passed) in rows {
            let ranges: Vec<SimplifyCtx> = places.iter().map(|(ranges, _)| under(ranges)).collect();
            let table: Vec<Vec<Expression>> = (places.iter())
                .map(|(_, holes)| {
                    holes
                        .split(" | ")
                        .map(|hole| parse(hole).unwrap())
                        .collect()
                })
                .collect();
            let given: Vec<&str> = places.iter().map(|(_, holes)| *holes).collect();
            let under: Vec<&SimplifyCtx> = ranges.iter().collect();
            let found = solve(&table, &under).unwrap();
            assert_eq!(found.sides, *sides, "{given:?}");
            // And the answer is held to the cells the places read, each listed: what a place passes gives what it
            // reads, and where the cells are an exact box the parameters are its edges.
            let held = exact::held(&table, &under, &found);
            let held = held.unwrap_or_else(|fault| panic!("{given:?}: {fault:?}"));
            let held = held.unwrap_or_else(|| panic!("{given:?}: its cells are not listed"));
            assert!(held.cells as u128 <= held.solved, "{given:?}: {held:?}");
            assert!(
                held.exact.is_none() || held.cells as u128 == held.solved,
                "{given:?}: {held:?}"
            );
            let same = |held: &[Expression], said: &str| {
                let held: Vec<String> = held.iter().map(Expression::text).collect();
                assert!(
                    said == "_" || held.join(" | ") == said,
                    "{given:?}: {held:?}"
                );
            };
            same(&found.stands, stands);
            assert_eq!(found.passed.len(), passed.len());
            for (held, said) in found.passed.iter().zip(*passed) {
                same(held, said);
            }
        }
    }
}
