//! Random small kernels, run as they are given and in their normal form: one answer, and a form that is final. They
//! read rows twice, at places that move together, under tests, masks and through windows, fold, and walk over rows.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::normalize_body;
use super::testing::{body, text};
use crate::Name;
use crate::body::{Body, Subroutine};
use crate::elementwise::{ElementwiseOp, Eval, Operation};
use crate::expr::{Expr, Expression, LitType, Num};
use crate::statement::{Loop, Statement};

// --- a kernel, run -------------------------------------------------------------------------------------

type Values = HashMap<Name, Num>;

/// A kernel run over made-up buffers: the cell of one that is loaded is a number its name and its place decide.
#[derive(Default)]
struct Run {
    stored: HashMap<(Name, Vec<i64>), f64>,
    /// The values of the subroutines called so far, by the subroutine, the recurrence it reads, and the place.
    called: HashMap<(usize, usize, Vec<i64>), Num>,
}

fn object(sub: Option<&Arc<Subroutine>>) -> usize {
    sub.map_or(0, |sub| Arc::as_ptr(sub) as usize)
}

fn evaluated(e: &Expression, at: &Values) -> Num {
    let literal = |value: Num| match value.int() {
        Some(_) => Expression::literal(value, LitType::Int),
        None => Expression::literal(value, LitType::Float),
    };
    match &**e {
        Expr::Var(name) => *at
            .get(name)
            .unwrap_or_else(|| panic!("{name} has no value")),
        Expr::Apply(ElementwiseOp::Known(op), args) => {
            let args: Vec<Num> = args.iter().map(|arg| evaluated(arg, at)).collect();
            let float = args.iter().any(|arg| arg.int().is_none());
            match (op, &args[..]) {
                // Arithmetic as a card does it: the simplifier's takes zero times an infinity for zero.
                (Operation::Add, [a, b]) if float => Num::Float(a.as_f64() + b.as_f64()),
                (Operation::Subtract, [a, b]) if float => Num::Float(a.as_f64() - b.as_f64()),
                (Operation::Multiply, [a, b]) if float => Num::Float(a.as_f64() * b.as_f64()),
                (Operation::Negative, [x]) => evaluated(
                    &Expression::binary(Operation::Subtract, Expression::int(0), literal(*x)),
                    at,
                ),
                (op, [a, b]) if op.infix().is_some() => {
                    Expression::binary(*op, literal(*a), literal(*b))
                        .eval(at)
                        .unwrap()
                }
                _ => {
                    let args: Vec<f32> = args.iter().map(|arg| arg.as_f64() as f32).collect();
                    Num::Float(f64::from(match (op.info().eval, &args[..]) {
                        (Eval::Unary(f), [x]) => f(*x),
                        (Eval::Binary(f), [a, b]) => f(*a, *b),
                        _ => panic!("{} is not run here", op.text()),
                    }))
                }
            }
        }
        Expr::Ternary(test, yes, no) => match evaluated(test, at).truthy() {
            true => evaluated(yes, at),
            false => evaluated(no, at),
        },
        _ => e.eval(at).unwrap(),
    }
}

impl Run {
    fn of(kernel: &Body) -> Run {
        let mut run = Run::default();
        run.body(kernel, &mut Values::new(), &mut Vec::new(), None);
        run
    }

    fn place(index: &[Expression], at: &Values) -> Vec<i64> {
        index
            .iter()
            .map(|e| evaluated(e, at).as_int().unwrap())
            .collect()
    }

    /// The value of `sub` at `place`, where `walk` is the recurrence it reads if it is a value of a step.
    fn call(
        &mut self,
        sub: &Arc<Subroutine>,
        place: &[i64],
        walk: Option<&Arc<Subroutine>>,
    ) -> Num {
        if let Some(seed) = &sub.seed
            && place[0] < 0
        {
            return self.call(seed, &place[1..], None);
        }
        let walk = if sub.is_recurrence() { Some(sub) } else { walk };
        let key = (object(Some(sub)), object(walk), place.to_vec());
        if let Some(held) = self.called.get(&key) {
            return *held;
        }
        let axes = sub.axes.iter().map(|axis| axis.name);
        let mut at: Values = axes.zip(place.iter().map(|at| Num::Int(*at))).collect();
        self.body(&sub.body, &mut at, &mut Vec::new(), walk);
        self.called.insert(key, at[&sub.result]);
        at[&sub.result]
    }

    /// Runs `kernel` under the loops `open`, its values in `at`.
    fn body(
        &mut self,
        kernel: &Body,
        at: &mut Values,
        open: &mut Vec<Name>,
        walk: Option<&Arc<Subroutine>>,
    ) {
        for stmt in kernel.stmts() {
            match &**stmt {
                Statement::Loop(l) => self.trips(l, at, open, walk),
                Statement::Load(load) => {
                    let place = (load.input, Self::place(&load.index, at));
                    let mut hasher = DefaultHasher::new();
                    (place.0.as_str(), &place.1).hash(&mut hasher);
                    at.insert(
                        load.names[0],
                        Num::Float((hasher.finish() % 4001) as f64 / 2000.0 - 1.0),
                    );
                }
                Statement::Assign(assign) => {
                    at.insert(assign.name, evaluated(&assign.value, at));
                }
                Statement::Let(held) => {
                    at.insert(held.name, evaluated(&held.value, at));
                }
                Statement::Select(select) => {
                    let taken = select
                        .branches
                        .iter()
                        .find(|branch| evaluated(&branch.select, at).truthy());
                    at.insert(select.name, at[&taken.unwrap().value]);
                }
                Statement::Accum(accum) => {
                    let term = evaluated(&accum.value, at);
                    let held = at[&accum.name];
                    // An extremum keeps a NaN whichever of its terms comes first.
                    let total = match held.as_f64().is_nan() || term.as_f64().is_nan() {
                        true => Num::Float(f64::NAN),
                        false => {
                            let both = [held, term].map(|value| Expression::float(value.as_f64()));
                            evaluated(
                                &Expression::apply(accum.op.known().unwrap(), both.to_vec()),
                                at,
                            )
                        }
                    };
                    at.insert(accum.name, total);
                }
                Statement::Write(write) => {
                    let value = at[&write.values[0]].as_f64();
                    self.stored
                        .insert((write.output, Self::place(&write.index, at)), value);
                }
                Statement::Call(call) => {
                    let place = Self::place(&call.args, at);
                    let walk = call.recur.as_ref().map(|recur| &recur.0).or(walk);
                    let value = self.call(&call.target.0, &place, walk);
                    at.insert(call.name, value);
                }
                Statement::Recur(recur) => {
                    let place = Self::place(&recur.args, at);
                    let value = self.call(walk.expect("a step reads a recurrence"), &place, None);
                    at.insert(recur.name, value);
                }
                other => panic!("{} is not run here", other.ty()),
            }
        }
    }

    fn trips(
        &mut self,
        l: &Loop,
        at: &mut Values,
        open: &mut Vec<Name>,
        walk: Option<&Arc<Subroutine>>,
    ) {
        // The reductions whose outermost axis this is start again, each from what folding nothing gives.
        for stmt in l.body.iter_stmts() {
            if let Statement::Accum(accum) = &*stmt
                && accum.axes.contains(&l.axis.name)
                && !accum.axes.iter().any(|axis| open.contains(axis))
            {
                let nothing = accum.op.known().unwrap().info().neutral.unwrap();
                at.insert(accum.name, Num::Float(nothing));
            }
        }
        let (from, to) = match &l.range {
            Some((from, to)) => (evaluated(from, at), evaluated(to, at)),
            None => (Num::Int(0), Num::Int(l.axis.extent.as_static().unwrap())),
        };
        open.push(l.axis.name);
        for trip in from.as_int().unwrap()..to.as_int().unwrap() {
            at.insert(l.axis.name, Num::Int(trip));
            self.body(&l.body, at, open, walk);
        }
        open.pop();
    }
}

// --- a kernel, made ------------------------------------------------------------------------------------

struct Made {
    state: u64,
    text: String,
    names: usize,
    /// What a load says of its type, as the loads of a joined kernel do: the rules that read a type need it.
    typed: &'static str,
}

impl Made {
    fn from(seed: u64) -> Made {
        Made {
            state: (seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            text: String::new(),
            names: 0,
            typed: "",
        }
    }

    /// One of `count` numbers (an xorshift generator).
    fn pick(&mut self, count: usize) -> usize {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state % count as u64) as usize
    }

    fn of<'a>(&mut self, choices: &[&'a str]) -> &'a str {
        choices[self.pick(choices.len())]
    }

    fn line(&mut self, depth: usize, line: &str) {
        writeln!(self.text, "{}{line}", "  ".repeat(depth)).unwrap();
    }

    /// A value `spelled`, named.
    fn named(&mut self, depth: usize, spelled: &str) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        self.line(depth, &format!("{name} = {spelled}"));
        name
    }

    fn index(&mut self, axes: &[&str]) -> String {
        let (axis, other) = (self.of(axes), self.of(axes));
        let form = self.of(&[
            "@",
            "@",
            "@",
            "@ + 1",
            "@ + 2",
            "2 * @",
            "2 * @ + 2",
            "@ / 2",
            "@ % 2",
            "5 - @",
            "1",
            "1 <= @ ? @ - 1 : 0",
            "@ < 2 ? 0 : @ - 2",
            "(# + 3 * @) / 3",
            "2 * ((1 <= # ? @ : 0) / 2) + # % 2",
            "(0 == @ ? # + 2 * @ : 0) / 2",
        ]);
        form.replace('@', axis).replace('#', other)
    }

    fn load(&mut self, depth: usize, axes: &[&str]) -> String {
        let (row, column) = (self.index(axes), self.index(axes));
        let buffer = self.of(&["X", "X", "Y"]);
        self.loaded(depth, &format!("{buffer}[{row}, {column}]"))
    }

    fn loaded(&mut self, depth: usize, cell: &str) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        self.line(depth, &format!("{}{name} = load {cell}", self.typed));
        name
    }

    /// What a mask puts in the place of a value, or adds to it.
    fn masking(&mut self, depth: usize) -> String {
        self.names += 1;
        let name = format!("v{}", self.names);
        let literal = self.of(&["-inf", "-inf", "0.0", "inf"]);
        self.line(depth, &format!("let f32 {name} = {literal}"));
        name
    }

    fn value(&mut self, depth: usize, axes: &[&str], left: usize) -> String {
        if left == 0 {
            return self.load(depth, axes);
        }
        match self.pick(6) {
            0 => {
                let value = self.value(depth, axes, left - 1);
                let function = self.of(&["exp", "tanh", "-"]);
                self.named(depth, &format!("{function}({value})"))
            }
            1 => {
                let one = self.value(depth, axes, left - 1);
                let other = self.value(depth, axes, left - 1);
                let op = self.of(&["+", "-", "*"]);
                self.named(depth, &format!("{one} {op} {other}"))
            }
            2 | 3 => {
                let axis = ["k", "l", "m"][3 - left.min(3)];
                let (total, trips) = (format!("t{}", self.names), self.of(&["2", "3", "4"]));
                self.names += 1;
                self.line(depth, &format!("for {axis} in 0..{trips}:"));
                let value = self.value(depth + 1, &[axes, &[axis]].concat(), left - 1);
                let weight = self.load(depth + 1, &[axes[0], axis]);
                let term = self.named(depth + 1, &format!("{value} * {weight}"));
                let op = self.of(&["add", "add", "maximum"]);
                let update = format!("{total} <- {op}({total}, {term}) over {axis}");
                let way = self.pick(6);
                if way != 1 {
                    self.line(depth + 1, &update);
                }
                if way > 1 {
                    return total;
                }
                // Another reduction reads the total while it runs, behind its update or ahead of it.
                let weight = self.load(depth + 1, &[axis]);
                let term = self.named(depth + 1, &format!("{total} * {weight}"));
                self.line(
                    depth + 1,
                    &format!("{total}r <- add({total}r, {term}) over {axis}"),
                );
                if way == 1 {
                    self.line(depth + 1, &update);
                }
                if self.pick(2) == 0 {
                    return format!("{total}r");
                }
                // The total itself is read too, under a test.
                let other = self.load(depth, axes);
                let chosen = self.named(depth, "select:");
                let test = self.of(axes);
                self.line(depth + 1, &format!("{total} when {test} < 2"));
                self.line(depth + 1, &format!("{other} when true"));
                self.named(depth, &format!("{chosen} * {total}r"))
            }
            4 => {
                let one = self.value(depth, axes, left - 1);
                let other = match self.pick(3) {
                    0 => self.value(depth, axes, left - 1),
                    _ => self.masking(depth),
                };
                let (axis, other_axis) = (self.of(axes), self.of(axes));
                let test = match self.pick(3) {
                    0 => format!("{axis} < {other_axis} + 1"),
                    1 => format!("1 <= {axis}"),
                    _ => format!("{axis} < 2"),
                };
                let chosen = self.named(depth, "select:");
                self.line(depth + 1, &format!("{one} when {test}"));
                self.line(depth + 1, &format!("{other} when true"));
                chosen
            }
            _ => {
                // The taps of a window, each written out.
                let (row, column) = (self.of(axes), self.index(axes));
                let taps = (0..2 + self.pick(3)).map(|tap| {
                    let read = self.loaded(depth, &format!("X[{row} + {tap}, {column}]"));
                    let weight = self.loaded(depth, &format!("W[{tap}]"));
                    self.named(depth, &format!("{read} * {weight}"))
                });
                let taps: Vec<String> = taps.collect();
                self.named(depth, &taps.join(" + "))
            }
        }
    }

    /// A walk over two to five rows, each step a statement, of which some states are stored.
    fn walk(&mut self, output: &str) {
        self.line(0, "for j in 0..3:");
        let mut state = self.loaded(1, "S[j]");
        let steps = 2 + self.pick(4);
        let (function, every) = (self.of(&["", "tanh"]), 1 + self.pick(3));
        for step in 0..steps {
            let by = self.loaded(1, &format!("A[{step}, j]"));
            let add = self.loaded(1, &format!("B[{}, j]", 2 * step));
            let moved = self.named(1, &format!("{function}({by} * {state})"));
            state = self.named(1, &format!("{moved} + {add}"));
            if (steps - 1 - step).is_multiple_of(every) {
                self.line(1, &format!("{output}[{step}, j] = {state}"));
            }
        }
    }

    /// A sum, quotient or remainder of the coordinates `i` and `j`.
    fn integer(&mut self, left: usize) -> String {
        let axis = self.of(&["i", "j"]);
        let by = self.of(&["2", "3", "4"]);
        if left == 0 {
            let offset = self.of(&["1", "3", "5"]);
            return match self.pick(4) {
                0 => format!("({axis} + {offset})"),
                1 => format!("({offset} - {axis})"),
                _ => axis.to_string(),
            };
        }
        let (one, other) = (self.integer(left - 1), self.integer(left - 1));
        match self.pick(6) {
            0 => format!("({one} / {by})"),
            1 => format!("({one} % {by})"),
            2 => format!("({by} * {one})"),
            3 => format!("({one} + {by} * {axis} / 4)"),
            4 => format!("({one} - {other})"),
            _ => format!("({one} + {other})"),
        }
    }

    /// A choice by a test of two such integers.
    fn test(seed: u64) -> String {
        let mut made = Made::from(seed);
        let (one, other) = (made.integer(3), made.integer(3));
        let op = made.of(&["==", "!=", "<", "<="]);
        format!(
            "for i in 0..5:\n  for j in 0..3:\n    x = load X[i, j]\n    y = load Y[i, j]\n    v = select:\n      y when {one} {op} {other}\n      x when true\n    O[i, j] = v"
        )
    }

    fn kernel(seed: u64) -> String {
        let mut made = Made::from(seed);
        made.typed = ["", "f32 "][made.pick(2)];
        for output in ["O", "P"].iter().take(1 + made.pick(2)) {
            if made.pick(4) == 0 {
                made.walk(output);
                continue;
            }
            let (rows, columns) = (made.of(&["2", "3", "4", "6"]), made.of(&["2", "4"]));
            made.line(0, &format!("for i in 0..{rows}:"));
            made.line(1, &format!("for j in 0..{columns}:"));
            let value = made.value(2, &["i", "j"], 3);
            match made.pick(4) {
                // A total of the row, stored while it runs.
                0 => {
                    made.line(2, &format!("{output}t <- add({output}t, {value}) over j"));
                    made.line(2, &format!("{output}[i, j] = {output}t"));
                }
                _ => made.line(2, &format!("{output}[i, j] = {value}")),
            }
        }
        made.text.trim_end().to_string()
    }
}

/// The normal form of `given`: it stores what `given` stores, and it is its own normal form.
fn checked(given: &str) -> String {
    let normal = normalize_body(&body(given)).unwrap_or_else(|e| panic!("{e}\n{given}"));
    let (want, got) = (Run::of(&body(given)).stored, Run::of(&normal).stored);
    let told = || format!("{given}\n\n{}", text(&normal));
    assert_eq!(want.len(), got.len(), "{}", told());
    for (cell, want) in &want {
        let near = *want == got[cell] || (want - got[cell]).abs() <= 1e-4 * want.abs().max(1.0);
        assert!(
            near || want.is_nan(),
            "{cell:?}: {want}, {}\n{}",
            got[cell],
            told()
        );
    }
    let again = super::normalize_uncached(&body(&text(&normal))).unwrap();
    assert!(again == normal, "{}\nagain:\n{}", told(), text(&again));
    text(&normal)
}

#[test]
fn a_kernel_and_its_normal_form_give_one_answer() {
    let mut held = HashSet::new();
    for seed in 0..120 {
        let spelled = checked(&Made::kernel(seed));
        held.extend(
            [" seed ", " = call ", " = select:", " <- maximum("]
                .into_iter()
                .filter(|part| spelled.contains(part)),
        );
    }
    assert_eq!(
        held.len(),
        4,
        "the kernels hold walks, subroutines, choices and reductions"
    );
}

#[test]
fn a_test_of_sums_quotients_and_remainders_holds_where_it_held() {
    for seed in 0..400 {
        checked(&Made::test(seed));
    }
}
