//! The parameters of one computation that stands at several places: the smallest box every place is a cell of.
//!
//! Each place passes an integer expression of its own coordinates for each argument of the computation as it was
//! read: a table, a row a place and a column an argument. A place reads its coordinates in their digits
//! ([`in_its_digits`]): one it reads through a quotient or a remainder by a number is the sum of its digits there, so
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

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::convert::Infallible;
use std::sync::OnceLock;

use super::digits::{digits_of, divisors_in, spelled};
use super::outline::summed;
use crate::Name;
use crate::axis::SYMBOLIC_AXIS_HI;
use crate::elementwise::Operation;
use crate::expr::{Expression, Interval, QuasiAffine, SimplifyCtx, Term};
use crate::memo::Memo;

/// A ratio of two integers, in lowest terms, the divisor above zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ratio(i128, i128);

impl Ratio {
    fn of(value: i128) -> Ratio {
        Ratio(value, 1)
    }

    fn new(over: i128, under: i128) -> Ratio {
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
pub(super) struct Solved {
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
/// its ranges `given`: the set of the smallest box every argument is computed from. An argument `tested` says is
/// only the bound of a test is computed wherever the box takes it. `None` where a place reads something of no known
/// range.
fn related(
    held: &[Vec<Row>],
    columns: &[Column],
    given: &[&SimplifyCtx],
    tested: &dyn Fn(usize) -> bool,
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
        let rows: Vec<Vec<Ratio>> = (0..width)
            .map(|dim| basis.iter().map(|held| held[dim]).collect())
            .collect();
        whole(&rows, asked, basis.len())
    };
    let under = |picked: &[usize]| {
        let sides = picked.iter().map(|column| sides[*column].2).enumerate();
        sides.fold(SimplifyCtx::empty(), |ctx, (param, side)| {
            ctx.extend(&kept_name(param), Interval::new(0, side as i128 - 1), None)
        })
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
    // Or one expression of the parameters: what a place holds there, with each thing it reads the parameters it
    // is, where every place that passes what it passes then reads what it holds.
    let expression = |picked: &[usize], hole: usize| -> Option<Expression> {
        let (under, mut tried) = (under(picked), Vec::<String>::new());
        let passes: Vec<HashMap<Name, Expression>> = (0..places)
            .map(|place| {
                let passed = passed(picked, place).into_iter().enumerate();
                passed
                    .map(|(param, passed)| (kept_name(param), passed))
                    .collect()
            })
            .collect();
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
                // In the one spelling of a sum, then under the ranges of the place: the simplifier reads a test by
                // its bound once the sum beside it is spelled, and a side of a choice under that bound.
                let spelled = |e: &Expression| {
                    let read = summed(e, given[other]);
                    let read = read.simplify(given[other]).unwrap_or(read);
                    summed(&read, given[other]).text()
                };
                spelled(&read.substitute(&passes[other]))
                    == spelled(&stepped(&held[hole][other], 0, 1))
            });
            if holds {
                return Some(read);
            }
        }
        None
    };
    // What the argument `hole` is of the parameters `picked`, where it is computed from them. The body computes it
    // only where that stays, over the whole box, among the values the places read there: a sum of two parameters
    // that the places read up to 12 is no sum of them where the box takes it to 13. The bound of a test reads no
    // buffer, and is computed wherever the box takes it. `guessed` says whether an expression is tried.
    let stands = |picked: &[usize], hole: usize, guessed: bool| -> Option<Expression> {
        let under = under(picked);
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
        let computed = summed(&computed?, &under);
        let (least, most) = reaches[hole];
        let inside = |held: &Expression| {
            let read = held.range(&under);
            read.is_some_and(|read| least <= read.lo && read.hi <= most)
        };
        (tested(hole) || inside(&computed)).then_some(computed)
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
    let moves = |column: usize| -> Vec<usize> {
        let mut read_at: Vec<usize> = (0..width)
            .filter(|dim| !units[column][*dim].is_zero())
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
        let covers = |picked: &[usize]| {
            // The sums first: an expression is asked for only where every sum holds.
            let sums = |hole: &usize| more[*hole] || stands(picked, *hole, false).is_some();
            let rest = |hole: &usize| !more[*hole] || stands(picked, *hole, true).is_some();
            holes.iter().all(sums) && holes.iter().all(rest)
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
pub(super) fn kept_name(position: usize) -> Name {
    Name::new(&format!("_k{position}"))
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
/// `tested` says which holes the computation reads only as the bound of a test, and at no place of a buffer. `None`
/// where a place reads something of no known range.
pub(super) fn solve(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    tested: &dyn Fn(usize) -> bool,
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
    // What the answer is a function of: every hole of every place as it is written, the ranges and the bounds each
    // place stands under, and which holes are tested.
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
    key.extend((0..table.first()?.len()).map(|hole| if tested(hole) { 't' } else { 'f' }));
    let found =
        solutions().get_or_try_insert(&key, || Ok::<_, Infallible>(unkept(&table, &given, tested)));
    let found = found.unwrap_or_else(|never| match never {})?;
    let passed = found.passed.iter();
    Some(Solved {
        passed: passed
            .map(|place| place.iter().map(|held| held.substitute(&back)).collect())
            .collect(),
        ..found
    })
}

/// [`solve`], asked of nothing kept.
fn unkept(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    tested: &dyn Fn(usize) -> bool,
) -> Option<Solved> {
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
    let tested = |hole: usize| one[hole].1.iter().all(|hole| tested(*hole));
    let found = solved(&apart, given, &tested)?;
    Some(Solved {
        stands: of.iter().map(|at| found.stands[*at].clone()).collect(),
        ..found
    })
}

/// [`solve`] for a table no two holes of which hold one thing at every place.
fn solved(
    table: &[Vec<Expression>],
    given: &[&SimplifyCtx],
    tested: &dyn Fn(usize) -> bool,
) -> Option<Solved> {
    let stated = table.first()?.len();
    // Each place reads its coordinates in their digits: the places as stated are kept for what they read and pass.
    let cut: Vec<_> = (table.iter().zip(given))
        .map(|(place, ctx)| in_its_digits(place, ctx))
        .collect();
    let (whole, own) = (table, given);
    let table: Vec<&Vec<Expression>> = cut.iter().map(|cut| &cut.0).collect();
    let given: &[&SimplifyCtx] = &cut.iter().map(|cut| &cut.1).collect::<Vec<_>>();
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
        // The digits, each run of them side by side as one number, each digit less the number a place adds to it,
        // and the hole as it stands.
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
        for (_, rows) in &digits {
            let less = |row: &Row| Row {
                constant: 0,
                ..row.clone()
            };
            let less: Vec<Row> = rows.iter().map(less).collect();
            if !runs.contains(&less) {
                runs.push(less);
            }
        }
        if !runs.contains(held) {
            runs.push(held.clone());
        }
        columns.extend(runs.into_iter().map(|rows| Column { hole, rows }));
    }
    let found = related(&held, &columns, given, tested)?;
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
            // are spelled apart are one where their difference is nought in every case of their tests.
            let apart = || Expression::binary(Operation::Subtract, read.clone(), stated.clone());
            read.text() == stated.text() || apart().range(given[place]) == Some(Interval::new(0, 0))
        })
    };
    // An answer that does not hold at an argument is none.
    if !(0..stated).all(|hole| holds(&hole)) {
        return None;
    }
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
        (place.iter()).for_each(|held| divisors_in(held, name, &ctx, &mut by));
        // A coordinate of a symbolic axis has no digits: its range ends at no number.
        let counted = |range: &&Interval| range.lo == 0 && range.hi < SYMBOLIC_AXIS_HI;
        let Some(range) = ctx.ranges.get(&name).filter(counted) else {
            continue;
        };
        let digits = digits_of(range.hi as i64 + 1, &by, true);
        if digits.len() == 1 {
            continue;
        }
        let Some(cut) = spelled(name, &digits) else {
            continue;
        };
        for digit in cut.iter() {
            ctx = ctx.extend(
                &digit.name,
                Interval::new(0, i128::from(digit.extent) - 1),
                None,
            );
            let over = binary(Operation::Divide, Expression::var(&name), int(digit.by));
            back.insert(
                digit.name,
                binary(Operation::Remainder, over, int(digit.extent)),
            );
        }
        at.insert(name, cut.sum().expression());
    }
    let held = place.iter().map(|held| {
        let made = held.substitute(&at);
        made.simplify(&ctx).unwrap_or(made)
    });
    (held.collect(), ctx, back)
}

/// The hole `hole`, which holds `held` at each place, as its digits, each with the number the hole takes it by. A
/// digit is the things a place reads that are one thing to every hole: `moves` says how far each hole takes a thing,
/// and two things all the holes take alike are read together. So two holes that share a block hold it as one digit
/// each, whatever the rows beside it are, and a sum of two coordinates another hole reads apart is two digits. The
/// hole is cut only where every place holds the same digits. The number a place adds goes to the digits from the
/// one taken farthest, as many whole times as each is taken, and what is left is a digit of its own.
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
    let alike = (digits.iter()).all(|other| other.keys().eq(digits[0].keys()));
    if !alike {
        return vec![(1, held)];
    }
    let mut order: Vec<Vec<i64>> = digits[0].keys().cloned().collect();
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
                ..digits[digit].clone()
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
        let mut place: Vec<Expression> = names.iter().map(|name| var(name)).collect();
        place.push(sum(var(&names[0]), var(&names[1])));
        let found = solve(&[place], &[&ctx], &|_| false).unwrap();
        assert_eq!(found.sides, vec![4; 64]);
        assert_eq!(found.stands[64].text(), "_k0 + _k1");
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
        let found = solve(&table, &[&ctx, &ctx], &|_| false).unwrap();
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
        solve(table, ranges, &|_| false).map(|found| found.sides)
    }

    /// A row read at a coordinate and a tap past it, beside the coordinate alone: the two holes take the tap unlike,
    /// so the sum is the coordinate and the tap, and the box is the eight rows and the four taps, not the eight rows
    /// and the eleven the sum runs over.
    #[test]
    fn a_sum_of_a_coordinate_another_hole_reads_alone_is_its_two_parts() {
        let ctx = under(&[("i", 8), ("t", 4)]);
        let table = vec![vec![sum(var("i"), var("t")), var("i")]];
        let found = solve(&table, &[&ctx], &|_| false).unwrap();
        assert_eq!(found.sides, vec![4, 8]);
        let stands: Vec<String> = found.stands.iter().map(Expression::text).collect();
        assert_eq!(stands, ["_k0 + _k1", "_k1"]);
    }

    /// The two halves of a head of 16 rows, each beside the row of its half: the half moves the first hole by 8 and the
    /// second by one, so the box is the four halves and the eight rows of one, and not the 16 rows of a head beside
    /// the half that says which 8 of them.
    #[test]
    fn a_number_two_holes_add_unlike_is_a_part_of_neither_digit() {
        let ctx = under(&[("h", 2), ("d", 8)]);
        let half = |at: i64| {
            let head = sum(times(16, var("h")), var("d"));
            let more = |by: i64| Expression::int(by * at);
            vec![sum(head, more(8)), sum(times(2, var("h")), more(1))]
        };
        let found = solve(&[half(0), half(1)], &[&ctx, &ctx], &|_| false).unwrap();
        assert_eq!(found.sides, [4, 8]);
        let stands: Vec<String> = found.stands.iter().map(Expression::text).collect();
        assert_eq!(stands, ["8 * _k0 + _k1", "_k0"]);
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
        let found = solve(&table, &[&ctx, &ctx], &|_| false).unwrap();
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
        let found = solve(&[vec![quotient, var("f")]], &[&ctx], &|_| false).unwrap();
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
        let found = solve(&table, &[&ctx, &ctx, &ctx], &|_| false).unwrap();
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
        let found = solve(&table, &[&ctx, &ctx], &|_| false).unwrap();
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
        let found = solve(&table, &[&ctx, &ctx], &|_| false).unwrap();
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
