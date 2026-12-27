//! Decide a test over loop coordinates by its values, for `questions.py`: at every point of the ranges, or at the points
//! below the proved bound (`Formula.shape`, `Several.lean`): in each coordinate the threshold plus one period of the
//! whole test, or two where it holds an equality of two sums over several coordinates.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::time::Instant;

mod parts;

#[derive(Clone, Debug, PartialEq)]
enum Term {
    Number(i128),
    Read(usize),
    Add(Box<Term>, Box<Term>, i128),
    Times(i128, Box<Term>),
    Quotient(Box<Term>, i128),
    Remainder(Box<Term>, i128),
    Least(Box<Term>, Box<Term>, bool),
    Choice(Box<Test>, Box<Term>, Box<Term>),
}

#[derive(Clone, Debug, PartialEq)]
enum Test {
    Holds(bool),
    /// The comparison of two terms by its operation, and whether it is an equality that reads two coordinates or more.
    Compared(u8, Term, Term, bool),
    Both(Box<Test>, Box<Test>),
    Either(Box<Test>, Box<Test>),
    Choice(Box<Test>, Box<Test>, Box<Test>),
}

type Shape = (i128, i128);

/// The largest period and the farthest threshold read.
const MOST: i128 = 1 << 22;

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn join(a: Shape, b: Shape) -> Option<Shape> {
    let period = a.1 / gcd(a.1, b.1) * b.1;
    (period <= MOST).then_some((a.0.max(b.0), period))
}

impl Term {
    fn at(&self, x: &[i128]) -> i128 {
        match self {
            Term::Number(n) => *n,
            Term::Read(at) => x[*at],
            Term::Add(a, b, by) => a.at(x) + by * b.at(x),
            Term::Times(n, a) => n * a.at(x),
            Term::Quotient(a, n) => a.at(x).div_euclid(*n),
            Term::Remainder(a, n) => a.at(x).rem_euclid(*n),
            Term::Least(a, b, least) => match least {
                true => a.at(x).min(b.at(x)),
                false => a.at(x).max(b.at(x)),
            },
            Term::Choice(t, a, b) => if t.at(x) { a.at(x) } else { b.at(x) },
        }
    }

    fn reads(&self, out: &mut Vec<usize>) {
        match self {
            Term::Number(_) => {}
            Term::Read(at) => out.push(*at),
            Term::Add(a, b, _) | Term::Least(a, b, _) => {
                a.reads(out);
                b.reads(out);
            }
            Term::Times(_, a) | Term::Quotient(a, _) | Term::Remainder(a, _) => a.reads(out),
            Term::Choice(t, a, b) => {
                t.reads(out);
                a.reads(out);
                b.reads(out);
            }
        }
    }

    /// The shape along `line`, which gives the point at each step.
    fn shape(&self, line: &dyn Fn(i128) -> Vec<i128>) -> Option<Shape> {
        match self {
            Term::Number(_) | Term::Read(_) => Some((0, 1)),
            Term::Add(a, b, _) => join(a.shape(line)?, b.shape(line)?),
            Term::Times(_, a) => a.shape(line),
            Term::Quotient(a, n) | Term::Remainder(a, n) => {
                let (past, period) = a.shape(line)?;
                (period * n <= MOST).then_some((past, period * n))
            }
            Term::Least(a, b, _) => {
                settle(join(a.shape(line)?, b.shape(line)?)?, &|x| a.at(x) - b.at(x), line)
            }
            Term::Choice(t, a, b) => join(t.shape(line)?, join(a.shape(line)?, b.shape(line)?)?),
        }
    }
}

fn settle((past, period): Shape, g: &dyn Fn(&[i128]) -> i128, line: &dyn Fn(i128) -> Vec<i128>) -> Option<Shape> {
    if past > MOST {
        return None;
    }
    let mut most = 0;
    for i in 0..period {
        let here = g(&line(past + i));
        let slope = (g(&line(past + i + period)) - here).abs();
        // A line that does not move keeps its sign: `Formula.shape` divides by nought there, which gives nought.
        most = most.max(1 + if slope == 0 { 0 } else { here.abs() / slope });
    }
    Some((past + period * most, period))
}

impl Test {
    fn at(&self, x: &[i128]) -> bool {
        match self {
            Test::Holds(held) => *held,
            Test::Compared(op, a, b, _) => {
                let (a, b) = (a.at(x), b.at(x));
                match op {
                    0 => a < b,
                    1 => a <= b,
                    2 => a > b,
                    3 => a >= b,
                    4 => a == b,
                    _ => a != b,
                }
            }
            Test::Both(a, b) => a.at(x) && b.at(x),
            Test::Either(a, b) => a.at(x) || b.at(x),
            Test::Choice(t, a, b) => if t.at(x) { a.at(x) } else { b.at(x) },
        }
    }

    fn reads(&self, out: &mut Vec<usize>) {
        match self {
            Test::Holds(_) => {}
            Test::Compared(_, a, b, _) => {
                a.reads(out);
                b.reads(out);
            }
            Test::Both(a, b) | Test::Either(a, b) => {
                a.reads(out);
                b.reads(out);
            }
            Test::Choice(t, a, b) => {
                t.reads(out);
                a.reads(out);
                b.reads(out);
            }
        }
    }

    fn shape(&self, line: &dyn Fn(i128) -> Vec<i128>) -> Option<Shape> {
        match self {
            Test::Holds(_) => Some((0, 1)),
            // An equality over several coordinates is asked of its two sides, which are straight.
            Test::Compared(_, a, b, true) => join(a.shape(line)?, b.shape(line)?),
            Test::Compared(_, a, b, false) => {
                settle(join(a.shape(line)?, b.shape(line)?)?, &|x| a.at(x) - b.at(x), line)
            }
            Test::Both(a, b) | Test::Either(a, b) => join(a.shape(line)?, b.shape(line)?),
            Test::Choice(t, a, b) => join(t.shape(line)?, join(a.shape(line)?, b.shape(line)?)?),
        }
    }

    fn several(&self) -> bool {
        match self {
            Test::Holds(_) => false,
            Test::Compared(_, _, _, several) => *several,
            Test::Both(a, b) | Test::Either(a, b) => a.several() || b.several(),
            Test::Choice(t, a, b) => t.several() || a.several() || b.several(),
        }
    }
}

struct Reader<'a> {
    words: std::str::SplitWhitespace<'a>,
    names: &'a HashMap<&'a str, usize>,
}

impl Reader<'_> {
    fn number(&mut self) -> Option<i128> {
        match self.term()? {
            Term::Number(n) => Some(n),
            _ => None,
        }
    }

    fn pair(&mut self) -> Option<(Box<Term>, Box<Term>)> {
        Some((Box::new(self.term()?), Box::new(self.term()?)))
    }

    fn term(&mut self) -> Option<Term> {
        let word = self.words.next()?;
        if let Some(name) = word.strip_prefix('$') {
            return Some(Term::Read(*self.names.get(name)?));
        }
        if let Ok(n) = word.parse() {
            return Some(Term::Number(n));
        }
        Some(match word {
            "?" => {
                let test = Box::new(self.test()?);
                let (a, b) = self.pair()?;
                Term::Choice(test, a, b)
            }
            "negative/1" => Term::Times(-1, Box::new(self.term()?)),
            "add/2" | "subtract/2" => {
                let (a, b) = self.pair()?;
                Term::Add(a, b, if word == "add/2" { 1 } else { -1 })
            }
            "multiply/2" => match self.pair()? {
                (a, b) if matches!(*a, Term::Number(_)) => match *a {
                    Term::Number(n) => Term::Times(n, b),
                    _ => return None,
                },
                (a, b) => match *b {
                    Term::Number(n) => Term::Times(n, a),
                    _ => return None,
                },
            },
            "divide/2" | "floordivide/2" | "remainder/2" => {
                let of = Box::new(self.term()?);
                let by = self.number().filter(|by| *by > 0)?;
                match word {
                    "remainder/2" => Term::Remainder(of, by),
                    _ => Term::Quotient(of, by),
                }
            }
            "minimum/2" | "maximum/2" => {
                let (a, b) = self.pair()?;
                Term::Least(a, b, word == "minimum/2")
            }
            _ => return None,
        })
    }

    fn test(&mut self) -> Option<Test> {
        let word = self.words.next()?;
        if let Ok(n) = word.parse::<i128>() {
            return Some(Test::Holds(n != 0));
        }
        let boxed = |reader: &mut Self| reader.test().map(Box::new);
        let op = ["less/2", "lessequal/2", "greater/2", "greaterequal/2", "equal/2", "notequal/2", "greater_equal/2"];
        if let Some(op) = op.iter().position(|held| *held == word) {
            let op = if op == 6 { 3 } else { op };
            let (a, b) = self.pair()?;
            let mut read = Vec::new();
            a.reads(&mut read);
            b.reads(&mut read);
            read.sort();
            read.dedup();
            return Some(Test::Compared(op as u8, *a, *b, op >= 4 && read.len() > 1));
        }
        Some(match word {
            "true" => Test::Holds(true),
            "false" => Test::Holds(false),
            "logicaland/2" => Test::Both(boxed(self)?, boxed(self)?),
            "logicalor/2" => Test::Either(boxed(self)?, boxed(self)?),
            "?" => Test::Choice(boxed(self)?, boxed(self)?, boxed(self)?),
            _ => return None,
        })
    }
}

/// `text` is the ranges, a line `name low high bound` each (`-` for no end, and for no bound), an empty line, and the
/// tests, a line each: the first is asked where every other fails. With `whole` every point of the ranges is tried,
/// otherwise the points below the bound. `most` is the most points tried. `out` is the status (0 answered, 1 a test that
/// is not read, 2 too many points or too large a period), whether the test holds somewhere, whether it fails somewhere,
/// the points in all, those tried, and the nanoseconds.
///
/// # Safety
/// `text` is a string that ends in nought and `out` holds six numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn decide(text: *const c_char, whole: bool, most: i64, out: *mut i64) {
    let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap();
    let told = answer(text, whole, most.into());
    let told = told.unwrap_or_else(|status| [status, 0, 0, 0, 0, 0]);
    unsafe { std::slice::from_raw_parts_mut(out, 6) }.copy_from_slice(&told);
}

fn answer(text: &str, whole: bool, most: i128) -> Result<[i64; 6], i64> {
    let (ranges, tests) = text.split_once("\n\n").ok_or(1)?;
    let ranges: Vec<Vec<&str>> = ranges.lines().map(|line| line.splitn(4, ' ').collect()).collect();
    let names: HashMap<&str, usize> = ranges.iter().enumerate().map(|(at, held)| (held[0], at)).collect();
    let read = |line: &str| Reader { words: line.split_whitespace(), names: &names }.test();
    let tests: Vec<Test> = tests.lines().map(read).collect::<Option<_>>().ok_or(1)?;
    let bounds: Vec<(usize, Term)> = (ranges.iter().enumerate())
        .filter(|(_, held)| held[3] != "-")
        .map(|(at, held)| Some((at, Reader { words: held[3].split_whitespace(), names: &names }.term()?)))
        .collect::<Option<_>>()
        .ok_or(1)?;
    let start = Instant::now();
    // Each coordinate as the pieces of its range, from where, which way and how far; one with no range goes both ways.
    let pieces: Vec<Vec<(i128, i128, Option<i128>)>> = (ranges.iter())
        .map(|held| match (held[1].parse::<i128>(), held[2].parse::<i128>()) {
            (Ok(low), Ok(high)) => vec![(low, 1, Some((high - low + 1).max(0)))],
            _ => vec![(0, 1, None), (-1, -1, None)],
        })
        .collect();
    let (mut holds, mut fails, mut all, mut tried) = (false, false, 0i128, 0i64);
    let mut taken = vec![0; pieces.len()];
    'parts: loop {
        let part: Vec<_> = taken.iter().zip(&pieces).map(|(at, held)| held[*at]).collect();
        let point = |steps: &[i128]| -> Vec<i128> {
            steps.iter().zip(&part).map(|(step, (from, way, _))| from + way * step).collect()
        };
        let mut far = Vec::new();
        for at in 0..part.len() {
            let full = part[at].2;
            let bounded = || {
                let line = |step: i128| {
                    let mut steps = vec![0; part.len()];
                    steps[at] = step;
                    point(&steps)
                };
                let mut shape = (0, 1);
                for test in &tests {
                    shape = join(shape, test.shape(&line)?)?;
                }
                let periods = if tests.iter().any(Test::several) { 2 } else { 1 };
                Some(shape.0 + periods * shape.1)
            };
            far.push(match (whole, full) {
                (true, None) => return Err(2),
                (true, Some(full)) => full,
                (false, Some(full)) if full <= 1 => full,
                (false, full) => {
                    let bound = bounded().ok_or(2)?;
                    full.map_or(bound, |full| full.min(bound))
                }
            });
        }
        let points = far.iter().try_fold(1i128, |all, far| all.checked_mul(*far)).ok_or(2)?;
        all += points;
        if all > most {
            return Err(2);
        }
        if points > 0 {
            let mut steps = vec![0i128; far.len()];
            'points: loop {
                let x = point(&steps);
                tried += 1;
                if bounds.iter().all(|(at, bound)| x[*at] < bound.at(&x)) && !tests[1..].iter().any(|test| test.at(&x)) {
                    match tests[0].at(&x) {
                        true => holds = true,
                        false => fails = true,
                    }
                    if holds && fails {
                        break 'parts;
                    }
                }
                for at in 0..far.len() {
                    steps[at] += 1;
                    if steps[at] < far[at] {
                        continue 'points;
                    }
                    steps[at] = 0;
                }
                break;
            }
        }
        for at in 0..pieces.len() {
            taken[at] += 1;
            if taken[at] < pieces[at].len() {
                continue 'parts;
            }
            taken[at] = 0;
        }
        break;
    }
    let took = start.elapsed().as_nanos() as i64;
    Ok([0, holds.into(), fails.into(), all.min(i64::MAX.into()) as i64, tried, took])
}
