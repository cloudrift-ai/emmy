//! Random small kernels, run as they are given and in their normal form: one answer, and a form that is final. They
//! read rows twice, at places that move together, under tests, masks and through windows, fold, and walk over rows.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::normalize_body;
use super::testing::{afresh, body, both_orders, permutations, text};
use crate::Name;
use crate::body::{Body, Seed, Subroutine};
use crate::dtype::DType;
use crate::elementwise::{ElementwiseOp, Eval, Operation};
use crate::expr::{Expr, Expression, LitType, Num};
use crate::statement::{Loop, Statement};
use crate::types::{promoted, value_types};

// --- a kernel, run -------------------------------------------------------------------------------------

type Values = HashMap<Name, Num>;

type Types = HashMap<Name, DType>;

/// A kernel run over made-up buffers: the cell of one that is loaded is a number its name and its place decide.
#[derive(Default)]
struct Run {
    /// The least and the last place read of each dimension of each buffer.
    read: HashMap<(Name, usize), (i64, i64)>,
    stored: HashMap<(Name, Vec<i64>), f64>,
    /// The values of the subroutines called so far, by the subroutine, the recurrence it reads, and the place.
    called: HashMap<(usize, usize, Vec<i64>), Num>,
}

fn object(sub: Option<&Arc<Subroutine>>) -> usize {
    sub.map_or(0, |sub| Arc::as_ptr(sub) as usize)
}

/// `value` as a number of `dtype`. A 16-bit float is an infinity past its largest number, and is not rounded: a sum
/// taken in another order rounds another way.
fn converted(value: Num, dtype: DType) -> Num {
    let number = value.as_f64();
    let wrapped = |bits: u32, signed: bool| {
        let whole = value.int().map_or(number as i128, |whole| whole as i128);
        let low = whole.rem_euclid(1 << bits);
        Num::Int(match signed && low >= 1 << (bits - 1) {
            true => low - (1 << bits),
            false => low,
        } as i64)
    };
    match dtype {
        DType::F16 if number.abs() >= 65520.0 => Num::Float(number.signum() * f64::INFINITY),
        dtype if dtype.is_float() => Num::Float(number),
        DType::Bool => Num::Int(i64::from(value.truthy())),
        DType::U8 => wrapped(8, false),
        _ => wrapped(32, true),
    }
}

/// From this size on a number stands for an infinity: a maximum of nothing is what a kernel starts it from.
const STARTED: f64 = 1e25;

/// The sum of two numbers, and no number where two that stand for infinities cancel: what is left is what the order of
/// the sum left.
fn sum(a: f64, b: f64) -> f64 {
    let sum = a + b;
    match a.abs() >= STARTED && sum.abs() < STARTED {
        true => f64::NAN,
        false => sum,
    }
}

/// Whether a reduction's total is read while it runs. A subroutine then computes the total its end is read of, and
/// that copy is turned and cut on its own: the form of such a kernel may differ from its own normal form.
fn read_while_running(kernel: &Body) -> bool {
    kernel.iter_stmts().iter().any(|stmt| {
        let Statement::Loop(l) = &**stmt else {
            return false;
        };
        let stmts = l.body.stmts();
        stmts.iter().any(|total| match &**total {
            Statement::Accum(total) => stmts.iter().any(|reader| match &**reader {
                Statement::Accum(other) if other.name == total.name => false,
                reader => reader.deps().contains(&total.name),
            }),
            _ => false,
        })
    })
}

/// The type `e` computes at: a name of no known type is a coordinate where it holds a whole number, and an `f32`.
fn computed(e: &Expression, at: &Values, types: &Types) -> DType {
    let named = |name: &Name| {
        let whole = at.get(name).is_some_and(|held| held.int().is_some());
        let dtype = if whole { DType::I32 } else { DType::F32 };
        Ok::<_, std::convert::Infallible>(Some(types.get(name).copied().unwrap_or(dtype)))
    };
    let Ok(dtype) = promoted(e, &mut { named });
    dtype
}

/// `e` where the statement that computes it says `stated`, each operation inside it at the type of its operands.
fn evaluated(e: &Expression, at: &Values, types: &Types, stated: Option<DType>) -> Num {
    let literal = |value: Num| match value.int() {
        Some(_) => Expression::literal(value, LitType::Int),
        None => Expression::literal(value, LitType::Float),
    };
    let inner = |e: &Expression| evaluated(e, at, types, None);
    let value = match &**e {
        Expr::Var(name) => *at
            .get(name)
            .unwrap_or_else(|| panic!("{name} has no value")),
        Expr::Apply(ElementwiseOp::Known(op), args) => {
            let args: Vec<Num> = args.iter().map(inner).collect();
            let float = args.iter().any(|arg| arg.int().is_none());
            let value = match (op, &args[..]) {
                // Arithmetic as a card does it: the simplifier's takes zero times an infinity for zero.
                (Operation::Add, [a, b]) if float => Num::Float(sum(a.as_f64(), b.as_f64())),
                (Operation::Subtract, [a, b]) if float => Num::Float(sum(a.as_f64(), -b.as_f64())),
                (Operation::Multiply, [a, b]) if float => Num::Float(a.as_f64() * b.as_f64()),
                (Operation::Negative, [x]) => match x.int() {
                    Some(whole) => Num::Int(-whole),
                    None => Num::Float(0.0 - x.as_f64()),
                },
                (Operation::Where, [test, yes, no]) => {
                    if test.truthy() {
                        *yes
                    } else {
                        *no
                    }
                }
                (Operation::Minimum, [a, b]) if !float => Num::Int(a.int().min(b.int()).unwrap()),
                (Operation::Maximum, [a, b]) if !float => Num::Int(a.int().max(b.int()).unwrap()),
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
            };
            // A place, or a test of one, is whole numbers throughout.
            if !e.free_vars().iter().any(|name| types.contains_key(name)) {
                return stated.map_or(value, |stated| converted(value, stated));
            }
            match computed(e, at, types) {
                // It computes at 32 bits where the statement says so.
                DType::F16 if stated.is_some_and(|stated| stated != DType::F16) => value,
                dtype => converted(value, dtype),
            }
        }
        Expr::Ternary(test, yes, no) => match inner(test).truthy() {
            true => inner(yes),
            false => inner(no),
        },
        _ => e.eval(at).unwrap(),
    };
    stated.map_or(value, |stated| converted(value, stated))
}

impl Run {
    fn of(kernel: &Body) -> Run {
        let mut run = Run::default();
        let types = value_types(kernel);
        run.body(kernel, &mut Values::new(), &types, &mut Vec::new(), None);
        run
    }

    fn place(index: &[Expression], at: &Values) -> Vec<i64> {
        index
            .iter()
            .map(|e| evaluated(e, at, &Types::new(), None).as_int().unwrap())
            .collect()
    }

    /// The value of `sub` at `place`, where `walk` is the recurrence it reads if it is a value of a step.
    fn call(
        &mut self,
        sub: &Arc<Subroutine>,
        place: &[i64],
        walk: Option<&Arc<Subroutine>>,
    ) -> Num {
        match &sub.seed {
            Some(Seed::Value(seed)) if place[0] < 0 => return self.call(seed, &place[1..], None),
            Some(Seed::Number(number)) if place[0] < 0 => return number.value,
            _ => {}
        }
        let walk = if sub.is_recurrence() { Some(sub) } else { walk };
        let key = (object(Some(sub)), object(walk), place.to_vec());
        if let Some(held) = self.called.get(&key) {
            return *held;
        }
        let axes = sub.axes.iter().map(|axis| axis.name);
        let mut at: Values = axes.zip(place.iter().map(|at| Num::Int(*at))).collect();
        let types = value_types(&sub.body);
        self.body(&sub.body, &mut at, &types, &mut Vec::new(), walk);
        self.called.insert(key, at[&sub.result]);
        at[&sub.result]
    }

    /// Runs `kernel` under the loops `open`, its values in `at`.
    fn body(
        &mut self,
        kernel: &Body,
        at: &mut Values,
        types: &Types,
        open: &mut Vec<Name>,
        walk: Option<&Arc<Subroutine>>,
    ) {
        for stmt in kernel.stmts() {
            match &**stmt {
                Statement::Loop(l) => self.trips(l, at, types, open, walk),
                Statement::Cond(c) => {
                    let taken = match evaluated(&c.cond, at, types, None).truthy() {
                        true => &c.body,
                        false => &c.else_body,
                    };
                    self.body(taken, at, types, open, walk);
                }
                Statement::Load(load) => {
                    let place = (load.input, Self::place(&load.index, at));
                    for (dimension, at) in place.1.iter().enumerate() {
                        let read = self.read.entry((place.0, dimension)).or_insert((*at, *at));
                        *read = (read.0.min(*at), read.1.max(*at));
                    }
                    let mut hasher = DefaultHasher::new();
                    (place.0.as_str(), &place.1).hash(&mut hasher);
                    let number = (hasher.finish() % 4001) as i64;
                    let value = match load.dtype {
                        Some(DType::F16) => Num::Float(number as f64 / 160.0 - 12.5),
                        Some(DType::U8) => Num::Int(number % 256),
                        Some(dtype) if dtype.is_whole() => Num::Int(number % 41 - 20),
                        _ => Num::Float(number as f64 / 2000.0 - 1.0),
                    };
                    at.insert(load.names[0], value);
                }
                Statement::Assign(assign) => {
                    let stated = types.get(&assign.name).copied();
                    at.insert(assign.name, evaluated(&assign.value, at, types, stated));
                }
                Statement::Let(held) => {
                    let stated = types.get(&held.name).copied();
                    at.insert(held.name, evaluated(&held.value, at, types, stated));
                }
                Statement::Select(select) => {
                    let taken = select
                        .branches
                        .iter()
                        .find(|branch| evaluated(&branch.select, at, &Types::new(), None).truthy());
                    let taken = at[&taken.unwrap().value];
                    let dtype = types.get(&select.name);
                    at.insert(
                        select.name,
                        dtype.map_or(taken, |dtype| converted(taken, *dtype)),
                    );
                }
                Statement::Accum(accum) => {
                    let term = evaluated(&accum.value, at, types, None);
                    let held = at[&accum.name];
                    // An extremum keeps a NaN whichever of its terms comes first.
                    let total = match held.as_f64().is_nan() || term.as_f64().is_nan() {
                        true => Num::Float(f64::NAN),
                        false => {
                            let both = [held, term].map(|value| Expression::float(value.as_f64()));
                            let fold = Expression::apply(accum.op.known().unwrap(), both.to_vec());
                            evaluated(&fold, at, types, None)
                        }
                    };
                    let dtype = types.get(&accum.name);
                    at.insert(
                        accum.name,
                        dtype.map_or(total, |dtype| converted(total, *dtype)),
                    );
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
                Statement::Init(init) => {
                    at.insert(init.name, Num::Float(init.identity.0));
                }
                other => panic!("{} is not run here", other.ty()),
            }
        }
    }

    fn trips(
        &mut self,
        l: &Loop,
        at: &mut Values,
        types: &Types,
        open: &mut Vec<Name>,
        walk: Option<&Arc<Subroutine>>,
    ) {
        // A loop that seeds starts every reduction that escapes its body, each from what folding nothing gives.
        if l.seed {
            let started = l.body.escaping_states();
            for stmt in l.body.iter_stmts() {
                if let Statement::Accum(accum) = &*stmt
                    && started.contains(&accum.name)
                {
                    let nothing = accum.op.known().unwrap().seed().unwrap();
                    at.insert(accum.name, Num::Float(f64::from(nothing as f32)));
                }
            }
        }
        let (first, last) = match &l.range {
            Some((from, to)) => {
                let place = Self::place(&[from.clone(), to.clone()], at);
                (place[0], place[1])
            }
            None => (0, l.axis.extent.as_static().unwrap()),
        };
        let inside = first >= 0 && last <= l.axis.extent.as_static().unwrap();
        assert!(inside || last <= first, "a range leaves its axis");
        open.push(l.axis.name);
        for trip in first..last {
            at.insert(l.axis.name, Num::Int(trip));
            self.body(&l.body, at, types, open, walk);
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
    /// Whether the kernel reads buffers of other types than `f32`, and states types beside them.
    mixed: bool,
    /// The values that are whole numbers.
    whole: HashSet<String>,
}

impl Made {
    fn from(seed: u64) -> Made {
        Made {
            state: (seed + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            text: String::new(),
            names: 0,
            typed: "",
            mixed: false,
            whole: HashSet::new(),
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

    /// The operation `spelled` of the values `of`, named, with a type of its own now and then. An integer is said of
    /// integers alone: a float may be no number an integer holds.
    fn operation(&mut self, depth: usize, spelled: &str, of: &[&String]) -> String {
        let whole = of.iter().all(|value| self.whole.contains(*value));
        let dtype = match (self.mixed, whole) {
            (false, _) => "",
            (true, true) => self.of(&["", "", "i32 ", "u8 ", "f32 ", "f16 "]),
            (true, false) => self.of(&["", "", "f32 ", "f16 "]),
        };
        self.names += 1;
        let name = format!("v{}", self.names);
        self.line(depth, &format!("{dtype}{name} = {spelled}"));
        if whole && !dtype.starts_with('f') {
            self.whole.insert(name.clone());
        }
        name
    }

    /// The header of a loop over `axis`, over a part of it now and then.
    fn header(&mut self, axes: &[&str], axis: &str) -> String {
        let trips = self.of(&["2", "3", "4"]);
        let around = self.of(axes);
        match self.pick(8) {
            0 => format!("for {axis} in 0..{around} + 1 of 8:"),
            1 => format!("for {axis} in {around}..6 of 6:"),
            2 if trips != "2" => format!("for {axis} in 1..{trips} of 4:"),
            _ => format!("for {axis} in 0..{trips}:"),
        }
    }

    /// `term`, or what folds nothing under one or two tests of `axis`.
    fn guarded(
        &mut self,
        depth: usize,
        axes: &[&str],
        axis: &str,
        op: &str,
        term: String,
    ) -> String {
        if self.whole.contains(&term) || self.pick(4) > 0 {
            return term;
        }
        let nothing = format!("v{}n", self.names);
        let literal = if op == "add" { "0.0" } else { "-inf" };
        self.line(depth, &format!("let f32 {nothing} = {literal}"));
        let mut tests = Vec::new();
        for _ in 0..1 + self.pick(2) {
            let around = self.of(axes);
            let test = self.of(&[
                "@ < # + 1",
                "# <= @",
                "@ < 2",
                "1 <= @",
                "# < 2",
                "# - 3 <= @",
                "@ + # < 3",
            ]);
            tests.push(test.replace('@', axis).replace('#', around));
        }
        let test = tests.join(self.of(&[" && ", " || "]));
        let (one, other) = match self.pick(2) {
            0 => (&term, &nothing),
            _ => (&nothing, &term),
        };
        let chosen = self.named(depth, "select:");
        self.line(depth + 1, &format!("{one} when {test}"));
        self.line(depth + 1, &format!("{other} when true"));
        chosen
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
            "(@ % 2 == 1 && # != #) ? @ : 0",
            "(# % 2 == 1 || @ != 1) ? @ : 0",
        ]);
        form.replace('@', axis).replace('#', other)
    }

    fn load(&mut self, depth: usize, axes: &[&str]) -> String {
        let (row, column) = (self.index(axes), self.index(axes));
        if self.mixed && self.pick(2) == 0 {
            let (dtype, buffer) =
                [("f16", "H"), ("f16", "H"), ("i32", "N"), ("u8", "U")][self.pick(4)];
            self.names += 1;
            let name = format!("v{}", self.names);
            self.line(
                depth,
                &format!("{dtype} {name} = load {buffer}[{row}, {column}]"),
            );
            if dtype != "f16" {
                self.whole.insert(name.clone());
            }
            return name;
        }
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
                self.operation(depth, &format!("{function}({value})"), &[&value])
            }
            1 => {
                let one = self.value(depth, axes, left - 1);
                let other = self.value(depth, axes, left - 1);
                let op = self.of(&["+", "-", "*"]);
                if self.mixed && self.pick(4) == 0 {
                    let by = self.of(&["0.5", "3", "2.5", "200"]);
                    self.operation(depth, &format!("{one} {op} {by}"), &[&one]);
                }
                self.operation(depth, &format!("{one} {op} {other}"), &[&one, &other])
            }
            2 | 3 => {
                let axis = ["k", "l", "m"][3 - left.min(3)];
                let total = format!("t{}", self.names);
                self.names += 1;
                let header = self.header(axes, axis);
                self.line(depth, &header);
                let inside = [axes, &[axis]].concat();
                let value = self.value(depth + 1, &inside, left - 1);
                let weight = self.load(depth + 1, &[axes[0], axis]);
                let term = self.operation(
                    depth + 1,
                    &format!("{value} * {weight}"),
                    &[&value, &weight],
                );
                let op = self.of(&["add", "add", "maximum"]);
                let term = self.guarded(depth + 1, axes, axis, op, term);
                let update = format!("{total} <- {op}({total}, {term}) over {axis}");
                let way = self.pick(8);
                if way != 1 {
                    self.line(depth + 1, &update);
                }
                match way {
                    // The total is stored while it runs.
                    2 => {
                        let cell = inside.join(", ");
                        self.line(depth + 1, &format!("R{total}[{cell}] = {total}"));
                    }
                    // A second statement folds it.
                    3 => {
                        let more = self.load(depth + 1, &inside);
                        let more = self.guarded(depth + 1, axes, axis, op, more);
                        let update = format!("{total} <- {op}({total}, {more}) over {axis}");
                        self.line(depth + 1, &update);
                    }
                    _ => {}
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
                    _ if self.whole.contains(&one) => one.clone(),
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

    /// A walk over two to five rows, each step a statement, of which some states are stored. Its step moves the state
    /// by a row; or reads the state of another walk, whose step is a function of the row it reads; or folds a sum of
    /// rows whose count moves by one or two rows a step, up or down.
    fn walk(&mut self, output: &str) {
        self.line(0, "for j in 0..3:");
        let mut state = self.loaded(1, "S[j]");
        let steps = 2 + self.pick(4);
        let (function, every) = (self.of(&["", "tanh"]), 1 + self.pick(3));
        let kind = self.pick(3);
        let mut other = self.loaded(1, "B[0, j]");
        let by = [-2, -1, 1, 2][self.pick(4)];
        let first = match by < 0 {
            true => 1 + self.pick(2) as i64 - by * (steps as i64 - 1),
            false => 1 + self.pick(3) as i64,
        };
        let op = self.of(&["add", "maximum"]);
        for step in 0..steps {
            state = match kind {
                0 => {
                    let by = self.loaded(1, &format!("A[{step}, j]"));
                    let add = self.loaded(1, &format!("B[{}, j]", 2 * step));
                    let moved = self.named(1, &format!("{function}({by} * {state})"));
                    self.named(1, &format!("{moved} + {add}"))
                }
                1 => {
                    let read = self.loaded(1, &format!("C[{step}, j]"));
                    let term = self.named(1, &format!("{read} * {other}"));
                    let function = self.of(&["exp", "tanh"]);
                    other = self.named(1, &format!("{function}({term})"));
                    self.named(1, &format!("{op}({state}, {term})"))
                }
                _ => {
                    let rows = first + by * step as i64;
                    self.line(1, &format!("for a in 0..{rows}:"));
                    let read = self.loaded(2, &format!("D[{step}, a, j]"));
                    let total = format!("t{}", self.names);
                    self.names += 1;
                    self.line(2, &format!("{total} <- add({total}, {read}) over a"));
                    self.named(1, &format!("{op}({state}, {total})"))
                }
            };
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
        made.mixed = made.pick(3) == 0;
        // A load that says no type beside one that says its own leaves the type of what reads both to the buffers.
        if made.mixed {
            made.typed = "f32 ";
        }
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

/// The normal form of `given`: it stores what `given` stores, and it is its own normal form, but
/// for what [`read_while_running`] says.
fn checked(given: &str) -> String {
    let normal = normalize_body(&body(given)).unwrap_or_else(|e| panic!("{e}\n{given}"));
    let (want, got) = (Run::of(&body(given)), Run::of(&normal));
    let told = || format!("{given}\n\n{}", text(&normal));
    for (buffer, (least, last)) in &got.read {
        let (from, to) = want.read[buffer];
        let inside = *least >= from.min(0) && *last <= to;
        assert!(inside, "{buffer:?} is read at {least}..={last}\n{}", told());
    }
    let (want, got) = (want.stored, got.stored);
    assert_eq!(want.len(), got.len(), "{}", told());
    for (cell, want) in &want {
        let finite = want.is_finite() && got[cell].is_finite();
        let near = (want - got[cell]).abs() <= 1e-4 * want.abs().max(1.0);
        let started = want.abs().max(got[cell].abs()) >= STARTED && finite;
        let near = *want == got[cell] || (finite && near) || started;
        assert!(
            near || want.is_nan(),
            "{cell:?}: {want}, {}\n{}",
            got[cell],
            told()
        );
    }
    let again = afresh(&text(&normal));
    assert!(
        again == normal || read_while_running(&body(given)),
        "{}\nagain:\n{}",
        told(),
        text(&again)
    );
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

/// Kernels whose normal form once computed another answer, read past what they read, or was not final.
const REVIEWED: &[(&str, &str)] = &[
    (
        "a scan stored inside a nested loop after the update beside it, which a total updated twice took apart",
        "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    m <- maximum(m, x) over k
    for j in 0..2 seed=false:
      f32 y = load Y[i, k, j]
      m <- maximum(m, y) over k, j
      S[i, k, j] = m
  O[i] = m",
    ),
    (
        "a guard implied by the ranges of the coordinates it reads (I6 B18 with the index on j)",
        "for i in 0..2:
  for j in i..2:
    for k in j..2:
      f32 x = load X[0 == k ? (0 == j ? 0 : 3) : 1]
      f32 w = load W[k]
      v = select:
        x when 0 == k
        w when true
      t <- add(t, v) over k
    O[i, j] = t",
    ),
    (
        "a reduction whose reads of its axis all stand in a loop that takes no trip (seed 25502222, shrunk)",
        "for i1 in 0..3:
  for k5 in (1 <= i1 ? i1 - 1 : 0)..2:
    for k7 in 0..2:
      for k15 in k7 + 1..1:
        f32 x17 = load W[2 - k15 - k5]
        t16 <- add(t16, x17) over k15
        f32 x21 = load W[k5]
        t20 <- add(t20, x21) over k15
      f32 v24 = t16 + t20
      let f32 z25 = 0.0
      v26 = select:
        v24 when 1 <= k7
        z25 when true
      t14 <- add(t14, v26) over k7
    t6 <- minimum(t6, t14) over k5
  O29[i1] = t6",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 10504156, shrunk)",
        "for i1 in 0..2:
  for k2 in i1 + 1..3:
    for k4 in 0..2:
      f32 x6 = load X[k2, k2 + k4]
      t5 <- add(t5, x6) over k4
    let f32 z9 = 0.0
    v10 = select:
      z9 when (k2 + i1) % 2 == 1
      t5 when true
    t3 <- add(t3, v10) over k2
  O11[i1] = t3",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 8201158, shrunk)",
        "for i1 in 0..2:
  for k2 in i1 + 1..3:
    for k4 in 0..2:
      f32 x6 = load W[k2]
      t5 <- maximum(t5, x6) over k4
      f32 x10 = load W[0, i1]
      t9 <- maximum(t9, x10) over k4
      f32 x12 = load W[k2 + k4]
      t11 <- maximum(t11, x12) over k4
    f32 v13 = t5 * t9
    f32 v14 = v13 - t11
    t3 <- minimum(t3, v14) over k2
  O15[i1] = t3",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 8302795, shrunk)",
        "for i1 in 0..2:
  for k2 in i1 + 1..3:
    for k4 in 0..2:
      f32 x8 = load X[k2]
      t7 <- add(t7, x8) over k4
    f32 x12 = load X[i1 <= k2 ? k2 - i1 : 0]
    f32 v13 = t7 + x12
    t3 <- maximum(t3, v13) over k2
  O14[i1] = t3",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 8305134, shrunk)",
        "for i9 in 0..2:
  for k10 in i9 + 1..3:
    for k12 in 0..1:
      f32 x14 = load Y[k10 + 1 - k12]
      t13 <- add(t13, x14) over k12
      f32 x16 = load X[k10]
      t15 <- minimum(t15, x16) over k12
      f32 x18 = load Y[0]
      let f32 z19 = 0.0
      v20 = select:
        z19 when i9 / 2 < i9
        x18 when true
      t17 <- add(t17, v20) over k12
    f32 v21 = t13 - t15
    f32 v22 = v21 - t17
    t11 <- maximum(t11, v22) over k10
  O27[i9] = t11",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 8402370, shrunk)",
        "for i6 in 0..3:
  for i7 in 0..2:
    for k8 in (1 <= i6 ? i6 - 1 : 0)..4:
      f32 x10 = load X[k8 / 2]
      f32 x11 = load X[k8]
      f32 v12 = x10 + x11
      let f32 z13 = 0.1
      v14 = select:
        z13 when k8 == i7
        v12 when true
      t9 <- maximum(t9, v14) over k8
    O15[i6, i7] = t9",
    ),
    (
        "a ranged loop read at several places past its axis, placed from either end (seed 8801365, shrunk)",
        "for i1 in 0..2:
  for i2 in 0..2:
    for k6 in i2 + 1..3:
      for k8 in 0..1:
        f32 x10 = load X[i1]
        t9 <- maximum(t9, x10) over k8
        f32 x12 = load X[(k6 + i2) / 1, k6]
        t11 <- minimum(t11, x12) over k8
      f32 v13 = t9 - t11
      t7 <- minimum(t7, v13) over k6
    O16[i1, i2] = t7",
    ),
    (
        "a ranged loop read one place past its axis, which a round sized to its range (seed 8801365, shrunk another way)",
        "for i1 in 0..2:
  for i2 in 0..2:
    for k6 in i2 + 1..3:
      for k8 in 0..1:
        f32 x10 = load X[i1]
        t9 <- maximum(t9, x10) over k8
        f32 x12 = load X[k6]
        t11 <- minimum(t11, x12) over k8
      f32 v13 = t9 - t11
      t7 <- minimum(t7, v13) over k6
    O16[i1, i2] = t7",
    ),
    (
        "a ranged maximum beside a store of what it folds, read one place past its axis (seed 21003486, store two)",
        "for i10 in 0..1:
  for i11 in 0..2:
    for k12 in i11 + 1..3:
      f32 x14 = load W[k12]
      f32 v15 = tanh(x14)
      t13 <- maximum(t13, v15) over k12
      B16[i10, i11, k12] = v15
    O17[i10, i11] = t13",
    ),
    (
        "a guarded range counted from 0 keeps the extent it was given (review E1)",
        "for i in 0..3:
  for j in (1 <= i ? i - 1 : 0)..i + 1 of 3:
    let i32 p = j
    f32 x = load X[p]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        "a total updated twice beside a maximum its loop walks the other way",
        "for i in 0..2:
  for k in 0..i + 1 of 2:
    f32 x = load X[4 - k]
    t <- maximum(t, x) over k
    f32 y = load Y[i]
    s <- add(s, y) over k
    f32 w = load X[i]
    s <- add(s, w) over k
  f32 v = t * s
  O[i] = v",
    ),
    (
        "a maximum of a maximum beside a total updated twice, once with zero (seed 21001682, flags store two)",
        "for i1 in 0..2:
  for k2 in 0..i1 + 1 of 2:
    for k4 in i1 + 1..3:
      f32 x6 = load X[4 - k4 - k2]
      f32 x7 = load X[k4]
      f32 v8 = x6 - x7
      t5 <- maximum(t5, v8) over k4
    t3 <- maximum(t3, t5) over k2
    let f32 z16 = 0.0
    t10 <- add(t10, z16) over k2
    f32 x18 = load X[i1]
    t10 <- add(t10, x18) over k2
  f32 v19 = t3 * t10
  O21[i1] = v19",
    ),
    // A maximum or a minimum starts from the stand-in `seed` gives (`-1e30`, `1e30`) wherever it runs: in a kernel,
    // in the Loop IR runner and written out of a loop of one trip. A spelled infinity meets that start, not an
    // infinite one, so these hold the form to the start the compiler runs.
    (
        "a minimum over one trip of a spelled infinity",
        "for i in 0..2:
  for k in 0..1 of 2:
    f32 x = load X[i, k]
    let f32 n = inf
    g = select:
      n when i < 1
      x when true
    t <- minimum(t, g) over k
  O[i] = t",
    ),
    (
        "a maximum of no trip times a choice of zero where it takes none",
        "for i in 0..4:
  for k in i..2 of 2:
    f32 x = load X[k]
    t <- maximum(t, x) over k
  f32 w = load W[i]
  let f32 z = 0.0
  g = select:
    z when 2 <= i
    w when true
  f32 v = t * g
  O[i] = v",
    ),
    (
        "a maximum of no trip less itself",
        "for i in 0..4:
  for k in i..2 of 2:
    f32 x = load X[k]
    t <- maximum(t, x) over k
  f32 v = t - t
  O[i] = v",
    ),
    (
        "a ranged walk read only at the row its guard picks, which main moved past the cells it reads (seed 20303270, shrunk)",
        "for i1 in 0..1:
  for k2 in 0..3:
    for k4 in (1 <= k2 ? k2 - 1 : 0)..2:
      f32 x6 = load W[3 - k4 - k2]
      t5 <- maximum(t5, x6) over k4
    let f32 z17 = 0.0
    v18 = select:
      t5 when k2 == i1
      z17 when true
    t3 <- add(t3, v18) over k2
  O[i1] = t3",
    ),
    (
        "a test pinned by two bounds once a coordinate is read in, under two spellings (seed 21605499, shrunk)",
        "for i1 in 0..2:
  for k8 in 0..4:
    f32 x11 = load X[k8 < i1 ? k8 : i1, 13 - k8 - i1]
    for k14 in (1 <= k8 ? k8 - 1 : 0)..k8 + 1 of 4:
      f32 x16 = load W[1, 0 == k14 ? i1 : 1]
      t15 <- add(t15, x16) over k14
      f32 x18 = load X[2 * k14, 13 - k14 - i1]
      t17 <- add(t17, x18) over k14
    f32 v19 = t15 + t17
    let f32 z20 = 0.0
    v21 = select:
      v19 when 0 == k8
      z20 when true
    t13 <- add(t13, v21) over k8
  O26[i1] = t13",
    ),
    (
        "an index read under its guard where the loop starts at the coordinate it reads",
        "for i in 0..3:
  for k in i..3:
    f32 x = load X[0 == k ? i : 1]
    f32 w = load W[k]
    v = select:
      x when 0 == k
      w when true
    t <- add(t, v) over k
  O[i] = t",
    ),
    (
        "a range read under its guard where it takes no trip",
        "for k in 0..3:
  for j in (1 <= k ? k - 1 : 0)..1:
    f32 x = load W[k]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
      z when k != 0
      s when true
  t <- add(t, v) over k
O[0] = t",
    ),
    (
        "a range read under demand where its loop takes no trip, under a loop the direction step reverses",
        "for i in 0..3:
  for k in (1 <= i ? i - 1 : 0)..i + 1 of 3:
    for j in 0..2:
      f32 x = load W[0]
      let f32 z = 0.0
      v = select:
        x when j - 1 < k - 1
        z when true
      s <- add(s, v) over j
    let f32 y = 0.0
    w = select:
      s when 0 == i
      y when true
    t <- add(t, w) over k
  O[i] = t",
    ),
    (
        "a reduction placed on its own beside one whose read places the loop",
        "for i in 0..4:
  for k in i..5:
    f32 x = load X[(5 - i) / 2, k % 2]
    t <- minimum(t, x) over k
    f32 y = load X[k, i < 2 ? i : 0]
    s <- add(s, y) over k
  f32 v = t + s
  O[i] = v",
    ),
    (
        "a loop whose reductions are taken apart and merged again each round",
        "for i1 in 0..3:
  for k2 in (1 <= i1 ? i1 - 1 : 0)..i1 + 1 of 4:
    f32 x4 = load X[i1, (k2 + i1) / 2]
    t3 <- add(t3, x4) over k2
    f32 x6 = load W[i1 + 5 - k2, 9 - i1 - k2]
    f32 x7 = load Y[9 - k2, k2]
    f32 v8 = x6 * x7
    t5 <- minimum(t5, v8) over k2
    for k10 in k2..5:
      f32 x12 = load W[k10, k10]
      t11 <- minimum(t11, x12) over k10
      f32 x14 = load Y[10 - k10 - k2, k10]
      t13 <- minimum(t13, x14) over k10
      f32 x16 = load W[k10, k10]
      t15 <- add(t15, x16) over k10
    f32 v17 = t11 + t13
    f32 v18 = v17 * t15
    t9 <- minimum(t9, v18) over k2
  f32 v19 = t3 + t5
  f32 v20 = v19 - t9
  O21[i1] = v20",
    ),
    (
        "a nest whose loop the direction step takes apart keeps its store",
        "for i1 in 0..2:
  for k2 in 0..3:
    for k4 in 0..2:
      f32 x10 = load X[k2 + i1]
      t9 <- add(t9, x10) over k4
      f32 x13 = load Y[k2 <= k4 ? k4 - k2 : 0]
      t9 <- add(t9, x13) over k4
    t3 <- maximum(t3, t9) over k2
    f32 x21 = load X[0]
    t20 <- minimum(t20, x21) over k2
  f32 v22 = t3 - t20
  O23[i1] = v22
  for k24 in 0..3:
    f32 x26 = load X[0]
    t25 <- add(t25, x26) over k24
    f32 x27 = load X[0]
    t25 <- add(t25, x27) over k24
  O29[i1] = t25
for i30 in 0..1:
  for i31 in 0..2:
    for k32 in i31..1:
      f32 x34 = load W[0]
      t33 <- add(t33, x34) over k32
    O38[i30, i31] = t33",
    ),
    (
        "a literal less a byte",
        "for i in 0..4:
  u8 x = load U[i]
  f32 v = 0.5 - x
  f32 w = -1.5 - x
  O[i] = v
  P[i] = w",
    ),
    (
        "two bytes a float literal meets first",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    u8 y = load Y[j, i]
    f32 v = 0.5 - x + y
    f32 w = 0.5 - y + x
    f32 u = x - 0.5 - y
    f32 t = x + 0.5 + y
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u
    R[i, j] = t",
    ),
    (
        "a byte sum and a byte product a float literal meets after them",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    u8 y = load Y[j, i]
    f32 v = 0.5 - 2 * x
    f32 w = 2 * x + 0.5
    f32 u = 0.5 * (x - y)
    f32 t = x + y + 0.5
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u
    R[i, j] = t",
    ),
    (
        "two bytes a float value meets first",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    u8 y = load Y[j, i]
    f32 z = load Z[i, j]
    f32 v = z - x - y
    f32 w = z + x + y
    f32 u = 0.5 * (x - y) + z
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u",
    ),
    (
        "integers an f16 value or a float literal meets first",
        "for i in 0..4:
  for j in 0..4:
    i32 n = load N[i, j]
    i32 m = load M[j, i]
    f16 h = load H[i, j]
    v = h - n - m
    f16 w = 0.5 - n + m
    let b = i < j
    f32 u = 0.5 - b + n
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u",
    ),
    (
        "a byte sum in a statement that says a wider integer",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    i32 n = load N[i, j]
    i32 v = x + 2 * x
    i32 w = x + n + x
    i32 u = x * 3
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u",
    ),
    (
        "a byte sum a statement of its own that float sums read",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    u8 y = load Y[j, i]
    u8 s = x + y
    u8 d = x - y
    f32 v = 0.5 - s
    f32 w = 0.5 - d
    f32 u = 1.5 - s + d
    t = x - y
    f32 r = 0.25 - t
    f32 q = 2.0 * t + 0.5
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u
    R[i, j] = r
    S[i, j] = q",
    ),
    (
        "two float sums that share a byte part",
        "for i in 0..4:
  for j in 0..4:
    u8 x = load X[i, j]
    u8 y = load Y[j, i]
    f32 v = 0.5 - x + y
    f32 w = 1.5 - x + y
    f32 u = 0.5 + x + y
    f32 z = 2.5 + x + y
    O[i, j] = v
    P[i, j] = w
    Q[i, j] = u
    R[i, j] = z",
    ),
    (
        "a sum of a total read between two updates, beside a reader of the second",
        "for i in 0..3:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    acc <- add(acc, x) over k
    t = acc + y
    acc <- add(acc, y) over k
    u = t + acc
    w = t - y
    U[i, k] = u
    W[i, k] = w
  O[i] = acc",
    ),
    (
        "a reader of a sum behind an update that a total it updates reads",
        "for i in 0..3:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    acc <- add(acc, x) over k
    t = acc + y
    acc <- add(acc, y) over k
    b <- add(b, acc) over k
    for j in 0..2:
      f32 z = load Z[i, k, j]
      w = t - z
      b <- add(b, w) over k
  O[i] = acc
  B[i] = b",
    ),
    (
        "a guard of two tests over a choice",
        "for i in 0..2:
  for j in 0..2:
    f32 x = load X[i]
    f32 y = load X[i]
    z = x - y
    for k in 0..2:
      let m = j < 1 && k <= i
      v = where(m, 1.0, z)
      a <- add(a, v) over k
    P[i, j] = a",
    ),
    (
        "a total two statements fold",
        "for i in 0..5:
  for k in 0..3:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    m = -x
    s <- add(s, m) over k
    s <- add(s, y) over k
  O[i] = s",
    ),
    (
        "a choice of an f16 value and an infinity",
        "for i in 0..3:
  for j in 0..3:
    f16 x = load X[i, j]
    let m = i < j
    s = where(m, -inf, x)
    f32 v = exp(s)
    O[i, j] = v",
    ),
    (
        "a choice of a stated f32 literal and an f16 value",
        "for i in 0..3:
  for j in 0..3:
    f16 x = load X[i, j]
    f16 y = load Y[i, j]
    let f32 c = 3.0
    s = select:
      c when i < 3
      y when true
    f32 v = x * s
    O[i, j] = v",
    ),
    (
        "an f16 square",
        "for i in 0..3:
  for j in 0..3:
    f16 x = load X[i, j]
    f16 v = x * x
    O[i, j] = v",
    ),
    (
        "a byte sum that wraps",
        "for i in 0..3:
  for j in 0..3:
    u8 x = load X[i, j]
    u8 v = x + 200
    f32 u = v * 0.5
    O[i, j] = u",
    ),
    (
        "an f16 product rounded ahead of its scale",
        "for i in 0..3:
  for j in 0..3:
    f16 x = load X[i, j]
    f16 v = 3.1 * x
    f32 u = 2.7 * v
    O[i, j] = u",
    ),
    (
        "an integer difference scaled by a float",
        "for i in 0..3:
  for j in 0..3:
    i32 x = load X[i, j]
    i32 y = load Y[i, j]
    i32 v = x - y
    f32 w = v * 0.5
    O[i, j] = w",
    ),
    (
        "the negation of a byte",
        "for i in 0..3:
  for j in 0..3:
    u8 x = load X[i, j]
    f32 y = load Y[i, j]
    n = -x
    v = n * y
    O[i, j] = v",
    ),
    (
        "an integer choice of a float literal",
        "for i in 0..3:
  for j in 0..3:
    i32 w = load W[i, j]
    let m = i < 5
    f32 half = 0.5
    i32 v = where(m, half, w)
    e = exp(v)
    O[i, j] = e",
    ),
    (
        "an inner loop that folds and stores, inside a loop that folds its total",
        "for i in 0..2:
  for k in 0..3:
    for j in 0..4:
      x = load X[i, k, j]
      t <- add(t, x) over j
      B[i, k, j] = x
    s <- maximum(s, t) over k
  O[i] = s",
    ),
    (
        "an inner running total that is stored",
        "for i in 0..2:
  for k in 0..3:
    for j in 0..4:
      x = load X[i, k, j]
      t <- add(t, x) over j
      B[i, k, j] = t
    s <- maximum(s, t) over k
  O[i] = s",
    ),
    (
        "a ranged loop that stores",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..k + 1 of 4:
      x = load X[i, k, j]
      t <- add(t, x) over j
      B[i, k, j] = x
    s <- maximum(s, t) over k
  O[i] = s",
    ),
    (
        "a ranged loop that stores its running total",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..k + 1 of 4:
      x = load X[i, k, j]
      t <- add(t, x) over j
      B[i, k, j] = t
    s <- maximum(s, t) over k
  O[i] = s",
    ),
    (
        "a store each trip beside a maximum",
        "for i in 0..4:
  for k in 0..4:
    x = load X[i, k]
    s <- maximum(s, x) over k
    for j in 0..3:
      y = load Y[j, k]
      z = x * y
      B[i, k, j] = z
  O[i] = s",
    ),
    (
        "a total two statements fold, one of them nothing",
        "for i in 0..2:
  for k in 0..3:
    let z = 0.0
    x = load X[i, k]
    s <- add(s, z) over k
    s <- add(s, x) over k
  O[i] = s",
    ),
    (
        "a total two statements fold, one of them the same every trip",
        "for i in 0..2:
  for k in 0..3:
    z = load Z[i]
    x = load X[i, k]
    s <- maximum(s, z) over k
    s <- maximum(s, x) over k
  O[i] = s",
    ),
    (
        "a total two statements fold, both loads",
        "for i in 0..2:
  for k in 0..3:
    z = load Z[i, 2 - k]
    x = load X[i, 2 - k]
    s <- maximum(s, z) over k
    s <- maximum(s, x) over k
  O[i] = s",
    ),
    (
        "a triangle under a guard of the loop around it",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..k + 1 of 4:
      x = load W[k]
      t <- add(t, x) over j
      y = load X[i + 3 - j, j]
      u <- add(u, y) over j
    p = t * u
    let z = 0.0
    v = select:
      p when k <= i
      z when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a triangle under a guard, one total",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..k + 1 of 4:
      y = load X[i + 3 - j, j]
      u <- add(u, y) over j
    let z = 0.0
    v = select:
      u when k <= i
      z when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a guard of the inner loop and one of the outer",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..4:
      x = load Y[j, k]
      y = load X[3 - j + i]
      w = x * y
      let z = 0.0
      v = select:
        z when k < j
        w when true
      t <- add(t, v) over j
    let o = 0.0
    q = select:
      t when k <= i
      o when true
    s <- add(s, q) over k
  O[i] = s",
    ),
    (
        "a minimum over a triangle",
        "for k in 0..4:
  for j in 0..4 - k of 4:
    x = load W[2 * j + k, 4 - j - k]
    t <- add(t, x) over j
  s <- minimum(s, t) over k
O[0] = s",
    ),
    (
        "the value over more rows than the walk",
        "sub value(i in 0..6, j in 0..5) -> r:
  for e in 0..3:
    x = load X[i, e]
    w = load W[e, j]
    p = x * w
    s <- add(s, p) over e
  r = tanh(s)
sub start(a in 0..4, b in 0..3) -> r:
  r = call value[X, W](a, b)
sub walk(t in 0..4, a in 0..4, b in 0..3) -> r seed start[X, W]:
  back = recur(t - 1, a, b)
  k = load K[t]
  m = back * k
  r = sin(m)
for a in 0..4:
  for b in 0..3:
    v = call walk[K, X, W](3, a, b)
    out[a, b] = v
for a in 0..6:
  for g in 0..7:
    for b in 0..5:
      v = call value[X, W](a, b)
      c = load C[g, b]
      m = v * c
      s <- add(s, m) over b
    two[a, g] = s",
    ),
    (
        "the value over more rows than the walk, turned",
        "sub value(i in 0..6, j in 0..5) -> r:
  for e in 0..3:
    x = load X[i, e]
    w = load W[e, j]
    p = x * w
    s <- add(s, p) over e
  r = tanh(s)
sub start(b in 0..3, a in 0..4) -> r:
  r = call value[X, W](a, b)
sub walk(t in 0..4, b in 0..3, a in 0..4) -> r seed start[X, W]:
  back = recur(t - 1, b, a)
  k = load K[t, a]
  m = back * k
  r = sin(m)
for a in 0..4:
  for b in 0..3:
    v = call walk[K, X, W](3, b, a)
    out[a, b] = v
for a in 0..6:
  for g in 0..7:
    for b in 0..5:
      v = call value[X, W](a, b)
      c = load C[g, b]
      m = v * c
      s <- add(s, m) over b
    two[a, g] = s",
    ),
    (
        "two walks from one value, turned differently",
        "sub value(i in 0..4, j in 0..4) -> r:
  for e in 0..3:
    x = load X[i, e]
    w = load W[e, j]
    p = x * w
    s <- add(s, p) over e
  r = tanh(s)
sub start(b in 0..4, a in 0..4) -> r:
  r = call value[X, W](a, b)
sub walk(t in 0..4, b in 0..4, a in 0..4) -> r seed start[X, W]:
  back = recur(t - 1, b, a)
  k = load K[t, a]
  m = back * k
  r = sin(m)
sub begin(a in 0..4, b in 0..4) -> r:
  r = call value[X, W](a, b)
sub other(t in 0..4, a in 0..4, b in 0..4) -> r seed begin[X, W]:
  back = recur(t - 1, a, 3 - b)
  k = load K[t, a]
  m = back * k
  r = cos(m)
for a in 0..4:
  for b in 0..4:
    v = call walk[K, X, W](3, b, a)
    u = call other[K, X, W](3, a, b)
    m = v + u
    out[a, b] = m",
    ),
    (
        "a read moved past the extent",
        "for i in 0..4:
  for k in 0..i + 1 of 4:
    x = load X[9 - k]
    y = load Y[i]
    v = select:
      y when k < 2
      x when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "an inner coordinate in the header, from a mask",
        "for i in 0..4:
  for k in 0..4:
    for j in 0..3:
      x = load X[j + 3 - k]
      t <- maximum(t, x) over j
    let z = 0.0
    v = select:
      t when k <= i
      z when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a fill under two tests",
        "for i in 0..4:
  for k in 0..4:
    x = load X[i, k]
    let z = 0.0
    v = select:
      z when i < k || i < 2
      x when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a guard that leaves no trip",
        "for i in 0..4:
  for k in 0..4:
    x = load X[i, k]
    let z = 0.0
    v = select:
      x when k < i && i < k
      z when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "two updates of one total",
        "for i in 0..4:
  for k in 0..4:
    x = load X[i, k]
    y = load Y[i, k]
    let z = 0.0
    v = select:
      x when k < i
      z when true
    s <- add(s, v) over k
    s <- add(s, y) over k
  O[i] = s",
    ),
    (
        "a negative index read out of a loop of no trips",
        "for i in 0..2:
  for k in 0..4:
    x = load X[(5 - k + i) / 2, (i + k) / 2]
    let z = 0.0
    v = select:
      z when i - 3 <= k
      x when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a quotient read out of a loop of no trips",
        "for i in 0..2:
  for k in 0..2:
    x = load X[(i + k) / 2]
    let z = 0.0
    v = select:
      x when k < i - 3
      z when true
    s <- add(s, v) over k
  O[i] = s",
    ),
    (
        "a test that never holds inside a conjunction",
        "for i in 0..4:
  for j in 0..3:
    for k in 0..5:
      v = load X[(j % 2 == 1 && i != i) ? k : 0]
      w = load Y[k, j]
      m = v * w
      t <- add(t, m) over k
    O[i, j] = t",
    ),
    (
        "a byte a choice of a wider integer picks",
        "u8 x = load U[0]
i32 n = load N[0]
c = select:
  x when 0 < 1
  n when true
v = c * x
P[0, 0] = v",
    ),
    (
        "a negative scale of an f16 value said to be f32",
        "for k in 0..2:
  for l in 0..3:
    f32 x = load X[k, l]
    let f32 m = -inf
    v = select:
      m when l < 2 || k < 2
      x when true
    t <- maximum(t, v) over l
  f16 h = load H[k]
  w = t * h
  sr <- add(sr, s) over k
  s <- add(s, w) over k
P[0, 0] = sr",
    ),
    (
        "a divisor of one copy beside a copy that divides by nothing",
        "for i in 0..2:
  for j in 0..4:
    for l in 0..2:
      x = load X[1, (j % 2 == 1 || l != 1) ? l : 0]
      y = load X[0, l]
      v = select:
        x when 1 <= i
        y when true
      t <- add(t, v) over l
    Ot <- add(Ot, t) over j
    O[i, j] = Ot",
    ),
    (
        "a byte total subtracted from a negated integer",
        "for i in 0..3:
  for j in 0..2:
    i32 n = load N[i, j]
    v = -(n)
    for l in 0..3:
      u8 u = load U[l, j]
      u8 p = u * n
      t <- maximum(t, p) over l
    w = v - t
    P[i, j] = w",
    ),
    (
        "a byte and an integer summed and negated",
        "for i in 0..4:
  for j in 0..2:
    u8 a = load U[i, j]
    i32 b = load N[i, j]
    s = a + b
    i32 n = -(s)
    P[i, j] = n",
    ),
    (
        "a walk whose step reads the state of another walk",
        "for t in 0..3:
  for j in 0..2:
    b2 = load B[j]
    a3 = load A[j]
    x3 = load X[3, j]
    f3 = x3 * b2
    b3 = exp(f3)
    x4 = load X[4, j]
    f4 = x4 * b3
    a4 = maximum(a3, f4)
    b4 = exp(f4)
    x5 = load X[5, j]
    f5 = x5 * b4
    a5 = maximum(a4, f5)
    v = select:
      a3 when 0 == t
      a4 when 1 == t
      a5 when true
    O[t, j] = v",
    ),
    (
        "a walk over sums of fewer rows each step",
        "for t in 0..3:
  for j in 0..2:
    for a in 0..7:
      x0 = load X[0, a, j]
      e0 <- add(e0, x0) over a
    for a in 0..6:
      x1 = load X[1, a, j]
      e1 <- add(e1, x1) over a
    s1 = maximum(e0, e1)
    for a in 0..5:
      x2 = load X[2, a, j]
      e2 <- add(e2, x2) over a
    s2 = maximum(s1, e2)
    v = select:
      e0 when 0 == t
      s1 when 1 == t
      s2 when true
    O[t, j] = v",
    ),
    (
        "a walk read backwards",
        "sub s0(j in 0..3) -> z:
  z = load S[j]
sub s1(j in 0..3) -> v:
  y = call s0[S](0)
  o = call s0[S](j)
  v0 = o * y
  v = select:
    v0 when j < 1
    o when true
sub s2(j in 0..3) -> v:
  y = call s1[S](j < 2 ? j + 1 : 0)
  o = call s1[S](j)
  v0 = o * y
  v = select:
    v0 when j < 2
    o when true
for j in 0..3:
  y = call s2[S](2 - j < 2 ? 2 - j + 1 : 0)
  o = call s2[S](2 - j)
  v = o * y
  O[j] = v",
    ),
    (
        "a range whose extent two analyses bound",
        "for i1 in 0..1:
  for k2 in 0..i1 of 2:
    for k4 in 0..2 - k2 of 2:
      f32 x6 = load X[k4 + 9 - k2, 2 * k4 + k2]
      t5 <- add(t5, x6) over k4
    t3 <- minimum(t3, t5) over k2
  O7[i1] = t3",
    ),
    (
        "a read under the range of the loop it runs in",
        "for i1 in 0..4:
  for i2 in 0..2:
    for k3 in 0..i2 + 1 of 3:
      f32 x5 = load Y[9 - k3, i2 < k3 ? i2 : k3]
      t4 <- add(t4, x5) over k3
      f32 x7 = load X[k3, 2 * k3]
      t6 <- maximum(t6, x7) over k3
    f32 v8 = t4 * t6
    O9[i1, i2] = v8",
    ),
    (
        "a quotient beside the quotient of its low digit",
        "for i1 in 0..4:
  for k2 in 0..i1 of 5:
    f32 x4 = load X[0 == k2 ? i1 : 1, 13 - k2 - i1]
    let f32 z5 = 0.0
    v6 = select:
      z5 when i1 / 2 < k2
      x4 when true
    t3 <- add(t3, v6) over k2
  O7[i1] = t3
for i8 in 0..4:
  for i9 in 0..4:
    for k10 in 0..3 of 4:
      f32 x12 = load X[10 - 2 * k10, i9 % 2]
      let f32 z13 = 0.0
      v14 = select:
        z13 when 3 - k10 < i8
        x12 when true
      t11 <- add(t11, v14) over k10
    for k15 in 0..1 of 3:
      f32 x17 = load W[(k15 + i8) / 2, (5 - k15 + i8) / 2]
      t16 <- add(t16, x17) over k15
    f32 v18 = t11 + t16
    O19[i8, i9] = v18",
    ),
    (
        "a reduction shifted by an outer coordinate",
        "for i1 in 0..4:
  for i2 in 0..2:
    for k3 in i2..2:
      for k5 in (1 <= k3 ? k3 - 1 : 0)..k3 + 1 of 3:
        f32 x7 = load X[6 - k5, 10 - k5 - i2]
        t6 <- minimum(t6, x7) over k5
        f32 x9 = load Y[6 - k5, 13 - k5 - i1]
        t8 <- maximum(t8, x9) over k5
        f32 x11 = load Y[1 <= k5 ? k5 - 1 : 0, i2]
        t10 <- maximum(t10, x11) over k5
      f32 v12 = t6 * t8
      f32 v13 = v12 * t10
      t4 <- add(t4, v13) over k3
    O14[i1, i2] = t4",
    ),
    (
        "a call written out in a loop that may take no trip",
        "for i1 in 0..3:
  for i2 in 0..2:
    for k3 in i2 + 1..2:
      for k5 in (1 <= i2 ? i2 - 1 : 0)..i2 + 1 of 5:
        f32 x7 = load X[1 <= k5 ? k5 - 1 : 0, k3]
        t6 <- maximum(t6, x7) over k5
      f32 x8 = load W[i2 <= k3 ? k3 - i2 : 0, i2 / 2]
      f32 v9 = t6 - x8
      t4 <- maximum(t4, v9) over k3
    O10[i1, i2] = t4",
    ),
    (
        "a constant in a loop that may take no trip",
        "for i1 in 0..3:
  for k2 in i1..4:
    f32 x4 = load X[i1 / 2, 0 == k2 ? i1 : 1]
    t3 <- add(t3, x4) over k2
    f32 x6 = load Y[i1 / 2, (i1 + k2) / 2]
    t5 <- maximum(t5, x6) over k2
    f32 x8 = load Y[6 - i1, k2 / 2]
    t7 <- minimum(t7, x8) over k2
  f32 v9 = t3 * t5
  f32 v10 = v9 * t7
  O11[i1] = v10
for i12 in 0..4:
  for k13 in 0..3:
    for k15 in (1 <= k13 ? k13 - 1 : 0)..k13 + 1 of 3:
      f32 x17 = load Y[(9 - k15 + k13) / 2, (i12 + k15) / 2]
      let f32 z18 = 0.0
      v19 = select:
        x17 when k13 + 1 == k15
        z18 when true
      t16 <- add(t16, v19) over k15
      f32 x21 = load X[(9 - i12 + k15) / 2, i12 <= k15 ? k15 - i12 : 0]
      let f32 z22 = 0.0
      v23 = select:
        z22 when k13 / 2 < k15
        x21 when true
      t20 <- minimum(t20, v23) over k15
    f32 v24 = t16 + t20
    t14 <- maximum(t14, v24) over k13
  O25[i12] = t14",
    ),
    (
        "a reduction that reads through a guard",
        "for i1 in 0..4:
  for i2 in 0..4:
    for k3 in (1 <= i1 ? i1 - 1 : 0)..i1 + 1 of 4:
      for k5 in 0..4 - k3 of 4:
        f32 x7 = load W[i2 + i1, (5 - i2 + k3) / 2]
        let f32 z8 = 0.0
        v9 = select:
          x7 when k5 + 1 < i1 + 2
          z8 when true
        t6 <- add(t6, v9) over k5
        f32 x11 = load W[i2 < k5 ? i2 : k5, i2 < k3 ? i2 : k3]
        t10 <- add(t10, x11) over k5
      f32 v12 = t6 + t10
      t4 <- add(t4, v12) over k3
    O13[i1, i2] = t4
for i14 in 0..4:
  for k15 in 1..2 of 2:
    f32 x17 = load W[2 * i14 + k15, i14]
    f32 x18 = load Y[9 - k15 - i14, 9 - k15 - i14]
    f32 v19 = x17 * x18
    t16 <- minimum(t16, v19) over k15
  O20[i14] = t16
  O21[i14] = t16",
    ),
    (
        // Where `k == 0` the loop from `i` says `i == 0`, so the source never reads `X[3]`.
        "an index read under its guard where the guard's branch sends it to a cell no trip takes",
        "for i in 0..2:
  for k in i..2:
    f32 x = load X[0 == k ? (0 == i ? 0 : 3) : 1]
    f32 w = load W[k]
    v = select:
      x when 0 == k
      w when true
    t <- add(t, v) over k
  O[i] = t",
    ),
    (
        // The walk widens inside its axis, but at `i = 2` and `j = 0` the load reads `X[4]`, past `X[2]`.
        "a range read under its guard that stays inside its axis and reads past the cells a load takes",
        "for i in 0..3:
  for j in (1 <= i ? i - 1 : 0)..i + 1 of 3:
    f32 x = load X[2 * i - 2 * j]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        // A whole number the loop computes is read at the place of the load that reads it: the walk keeps reading it.
        "a range read under its guard whose load reads a whole number of the walked axis",
        "for i in 0..3:
  for j in (1 <= i ? i - 1 : 0)..i + 1 of 3:
    let i32 p = j
    f32 x = load X[p]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        "an index read through a whole number its guard would send to a cell no trip takes",
        "for i in 0..2:
  for k in i..2:
    let i32 p = 0 == k ? (0 == i ? 0 : 3) : 1
    f32 x = load X[p]
    f32 w = load W[k]
    v = select:
      x when 0 == k
      w when true
    t <- add(t, v) over k
  O[i] = t",
    ),
    (
        "a range whose start is a whole number its guard would widen past the cells a load takes",
        "for i in 0..3:
  let i32 n = 1 <= i ? i - 1 : 0
  for j in n..i + 1 of 3:
    f32 x = load X[2 * i - 2 * j]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        "a range whose end is a whole number its guard would widen past the cells a load takes",
        "for i in 0..3:
  let i32 e = 0 == i ? 3 : 1
  for j in 0..e of 3:
    f32 x = load X[3 * i + j]
    s <- add(s, x) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        // A whole number an index reads through another, one loop down, is read at the place too: given the guard,
        // the direction step turned the loop back and forth.
        "a range read under its guard whose load reads a whole number of a whole number of the walked axis",
        "for i in 0..3:
  for j in (1 <= i ? i - 1 : 0)..i + 1 of 3:
    let i32 a = j
    for m in 0..2 of 2:
      let i32 p = a + m
      f32 x = load X[p]
      u <- add(u, x) over m
    s <- add(s, u) over j
  let f32 z = 0.0
  v = select:
    s when 0 == i
    z when true
  O[i] = v",
    ),
    (
        // The kernel's own subroutine holds cells no caller reads: `j < i` takes none of them.
        "an index read under its guard in a subroutine whose box holds cells no caller reads",
        "for i in 0..2:
  for j in i..2:
    for k in j..2:
      f32 x = load X[0 == k ? (0 == i ? 0 : 3) : 1]
      f32 w = load W[k]
      v = select:
        x when 0 == k
        w when true
      t <- add(t, v) over k
    O[i, j] = t",
    ),
];

#[test]
fn the_reviewed_kernels_give_one_answer() {
    let failed: Vec<&str> = (REVIEWED.iter())
        .filter(|(_, kernel)| std::panic::catch_unwind(|| checked(kernel)).is_err())
        .map(|(name, _)| *name)
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Kernels that update one fold twice, written to break the rule that such updates commute: each with its two parts
/// in either order computes what it says, and its normal form is final. Some commute (one maximum, one minimum over
/// infinities); the others must not, for a read or a store of the running value between them, a term that is converted
/// on its way in, or a loop that reads the running value.
const TWO_UPDATES: &[&str] = &[
    "for i in 0..8:
  for k in 0..4:
    x = load X[i, k]
    r = m * 2
    R[i, k] = r
    if k < 2:
{part}
      m <- maximum(m, x) over k
{part}
      for j in 0..2 seed=false:
        y = load Y[i, k, j]
        m <- maximum(m, y) over k, j
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    let f32 p = inf
    let f32 n = -inf
    v = select:
      p when x < 0.0
      n when 0.5 < x
      x when true
    if k < 3:
{part}
      m <- minimum(m, v) over k
{part}
      for j in 0..2 seed=false:
        f32 y = load Y[i, k, j]
        w = select:
          n when y < -0.5
          y when true
        m <- minimum(m, w) over k, j
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- add(m, x) over k
    r = m * 2
    R[i, k] = r
{part}
    m <- add(m, y) over k
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- maximum(m, x) over k
    R[i, k] = m
{part}
    m <- maximum(m, y) over k
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    let f32 z = -inf
    v = select:
      z when k == 1
      x when true
{part}
    m <- add(m, v) over k
{part}
    for j in 0..2 seed=false:
      u8 y = load Y[i, k, j]
      m <- add(m, y) over k, j
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    i32 a = load A[i, k]
{part}
    m <- maximum(m, a) over k
{part}
    for j in 0..2 seed=false:
      u8 y = load Y[i, k, j]
      m <- maximum(m, y) over k, j
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    m <- add(m, x) over k
{part}
    for j in 0..2 seed=false:
      f32 y = load Y[i, k, j]
      z = m * y
      m <- add(m, z) over k, j
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    z = m * y
{part}
    m <- add(m, x) over k
{part}
    m <- add(m, z) over k
{part}
  O[i] = m",
];

#[test]
fn two_updates_of_one_fold_give_one_answer_in_either_order() {
    for kernel in TWO_UPDATES {
        for given in both_orders(kernel) {
            let normal = checked(&given);
            assert_eq!(text(&afresh(&normal)), normal, "{given}");
        }
    }
}

#[test]
fn a_test_of_sums_quotients_and_remainders_holds_where_it_held() {
    for seed in 0..400 {
        checked(&Made::test(seed));
    }
}

/// Kernels that fold one value both in a loop of their own and beside it, or that fold several values in one loop
/// where only some statements fold each once: a loop is taken apart into its reductions only where each value is
/// folded by one statement, at any depth, and no update leaves the loop it is folded over. Each, with its parts in
/// either order where it has two, computes what it says.
const FOLDED_BY_A_LOOP_AND_BESIDE_IT: &[&str] = &[
    // A scan stored inside the inner loop, the other update beside it.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    for j in 0..2 seed=false:
      f32 y = load Y[i, k, j]
      m <- maximum(m, y) over k, j
      S[i, k, j] = m
{part}
    m <- maximum(m, x) over k
{part}
  O[i] = m",
    // The running value read beside the two updates.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    m <- maximum(m, x) over k
{part}
    r = m * 2
    R[i, k] = r
    for j in 0..2 seed=false:
      f32 y = load Y[i, k, j]
      m <- maximum(m, y) over k, j
{part}
  O[i] = m",
    // Two levels down, and a minimum over infinities.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    let f32 p = inf
    let f32 n = -inf
    v = select:
      n when x < 0.0
      p when 0.5 < x
      x when true
{part}
    for j in 0..2 seed=false:
      for l in 0..2 seed=false:
        f32 y = load Y[i, k, j, l]
        w = select:
          p when y < -0.5
          y when true
        m <- minimum(m, w) over k, j, l
{part}
    m <- minimum(m, v) over k
{part}
    S[i, k] = m
  O[i] = m",
    // One update under a test, the running value read between.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- add(m, x) over k
    r = m * 2
    R[i, k] = r
{part}
    if k < 2:
      m <- add(m, y) over k
{part}
  O[i] = m",
    // Three updates beside a loop that folds a value of its own: as many updates as values.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    m <- maximum(m, x) over k
    m <- maximum(m, y) over k
    p <- add(p, x) over k
    for j in 0..2 seed=false:
      f32 z = load Z[i, k, j]
      n <- add(n, z) over k, j
  for k in 0..4:
    f32 w = load W[i, k]
    q <- maximum(q, w) over k
  O[i] = m
  P[i] = p
  N[i] = n
  Q[i] = q",
    // A loop that folds a value of its own beside a scan of another: two reductions, each folded once.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    p <- add(p, x) over k
    R[i, k] = p
{part}
    for j in 0..2 seed=false:
      f32 z = load Z[i, k, j]
      n <- add(n, z) over k, j
{part}
  O[i] = n
  P[i] = p",
    // The same beside a sibling loop of the walk, so the merge reads the loop's parts.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
{part}
    p <- add(p, x) over k
{part}
    for j in 0..2 seed=false:
      f32 z = load Z[i, k, j]
      n <- add(n, z) over k, j
{part}
  for k in 0..4:
    f32 y = load Y[i, k]
    q <- maximum(q, y) over k
  O[i] = n
  P[i] = p
  Q[i] = q",
    // An update that reads nothing of the axis folded, under a test, under two and in a loop: it runs every pass.
    "for i in 0..4:
  f32 x = load X[i]
  for k in 0..4:
    f32 y = load Y[i, k]
{part}
    m <- add(m, y) over k
{part}
    if i < 2:
      m <- add(m, x) over k
{part}
  O[i] = m",
    "for i in 0..4:
  f32 x = load X[i]
  for k in 0..4:
    f32 y = load Y[i, k]
{part}
    m <- add(m, y) over k
{part}
    if x < 0.5:
      if 0 < i:
        m <- add(m, x) over k
{part}
  O[i] = m",
    "for i in 0..4:
  for k in 0..4:
    f32 y = load Y[i, k]
{part}
    m <- add(m, y) over k
{part}
    for j in 0..2 seed=false:
      f32 z = load Z[i, j]
      m <- add(m, z) over k, j
{part}
  O[i] = m",
    // The same in a subroutine, called at two places.
    "sub part(i in 0..4) -> m:
  f32 x = load X[i]
  for k in 0..4:
    f32 y = load Y[i, k]
    m <- add(m, y) over k
    if i < 2:
      m <- add(m, x) over k
for i in 0..4:
  f32 a = call part[X, Y](i)
  f32 b = call part[X, Y](3 - i)
  f32 c = a * b
  O[i] = c",
];

#[test]
fn a_fold_updated_by_a_loop_and_beside_it_gives_one_answer() {
    for kernel in FOLDED_BY_A_LOOP_AND_BESIDE_IT {
        let spellings = match kernel.contains("{part}") {
            true => both_orders(kernel).to_vec(),
            false => vec![kernel.to_string()],
        };
        for given in spellings {
            let normal = checked(&given);
            assert_eq!(text(&afresh(&normal)), normal, "{given}");
        }
    }
}

/// Kernels with a run of updates of one fold that commute, written to break the numbering that reads the run as a
/// set: each spelling, its parts in any order, computes what it says and has one form, which is final.
const COMMUTING_RUNS: &[&str] = &[
    // Two equal updates: two terms, not one.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- add(m, x) over k
{part}
    m <- add(m, x) over k
{part}
    m <- add(m, y) over k
{part}
  O[i] = m",
    // Two equal tests, each holding one update.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    if k < 2:
      m <- add(m, x) over k
{part}
    if k < 2:
      m <- add(m, x) over k
{part}
    if k < 3:
      m <- add(m, y) over k
{part}
  O[i] = m",
    // One buffer at two places, and a minimum over infinities.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 w = load X[i, 3 - k]
    let f32 p = inf
    let f32 n = -inf
    v = select:
      n when x < 0.0
      p when 0.5 < x
      x when true
{part}
    m <- minimum(m, v) over k
{part}
    m <- minimum(m, w) over k
{part}
    m <- minimum(m, x) over k
{part}
  O[i] = m",
    // A term read off the running value ahead of the run, and a read and an update behind it.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    f32 z = load Z[i, k]
    u = m * y
{part}
    m <- add(m, x) over k
{part}
    m <- add(m, u) over k
{part}
    m <- add(m, z) over k
{part}
    r = m * 2
    R[i, k] = r
    m <- add(m, y) over k
  O[i] = m",
    // Two updates beside a loop that holds a third.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- maximum(m, x) over k
{part}
    m <- maximum(m, y) over k
{part}
    for j in 0..2 seed=false:
      f32 z = load Z[i, k, j]
      m <- maximum(m, z) over k, j
{part}
  O[i] = m",
    // Two runs of two folds, one through the other's terms.
    "for i in 0..4:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
{part}
    m <- maximum(m, x) over k
{part}
    n <- add(n, y) over k
{part}
    m <- maximum(m, y) over k
{part}
    n <- add(n, x) over k
{part}
  O[i] = m
  P[i] = n",
];

#[test]
fn a_run_of_commuting_updates_has_one_form_and_one_answer() {
    for kernel in COMMUTING_RUNS {
        let pieces: Vec<&str> = kernel.split("{part}\n").collect();
        let (head, tail) = (pieces[0], pieces[pieces.len() - 1]);
        let mut forms = HashSet::new();
        for parts in permutations(&pieces[1..pieces.len() - 1]) {
            let given = format!("{head}{}{tail}", parts.concat());
            let normal = checked(&given);
            assert_eq!(text(&afresh(&normal)), normal, "{given}");
            forms.insert(normal);
        }
        assert_eq!(
            forms.len(),
            1,
            "{kernel}\n{}",
            forms.into_iter().collect::<Vec<_>>().join("\n\n")
        );
    }
}

/// Kernels that read a sum while it runs, where two reads look alike and hold two values.
const READS_OF_A_RUNNING_SUM: &[&str] = &[
    "for a in 0..3:
  for b in 0..2:
    f32 x = load Y[a, b]
    f32 y = s * 0.5
    W[a, b] = y
    s <- add(s, x) over b
    for k in 0..2 seed=false:
      f32 z = s * 0.5
      V[a, b, k] = z
      f32 w = load X[a, k]
      s <- add(s, w) over b, k
  O[a] = s",
    // Each update names the outer loop alone.
    "for a in 0..3:
  for b in 0..2:
    f32 x = load Y[a, b]
    f32 y = s * 0.5
    W[a, b] = y
    s <- add(s, x) over b
    for j in 0..2 seed=false:
      f32 z = s * 0.5
      V[a, b, j] = z
      for k in 0..2 seed=false:
        f32 u = s * 0.5
        U[a, b, j, k] = u
        f32 w = load X[a, k]
        s <- add(s, w) over b
  O[a] = s",
    // The loop inside updates nothing: its reads are the ones of the step around it.
    "for a in 0..3:
  for b in 0..2:
    for m in 0..2:
      f32 y = s * 0.5
      W[a, b, m] = y
    for k in 0..2 seed=false:
      f32 z = s * 0.5
      V[a, b, k] = z
      f32 w = load X[a, k]
      s <- add(s, w) over b, k
    f32 x = load Y[a, b]
    s <- add(s, x) over b
  O[a] = s",
    // One branch reads behind its update, the other ahead of it.
    "for a in 0..3:
  for b in 0..3:
    f32 x = load Y[a, b]
    f32 w = load X[a, b]
    if b < 1:
      s <- add(s, w) over b
      f32 y = s * 0.5
      W[a, b] = y
    else:
      f32 z = s * 0.5
      V[a, b] = z
      s <- add(s, x) over b
    s <- add(s, x) over b
  O[a] = s",
    // Two sums, each with its own start, and one loop that adds the same to both.
    "for a in 0..3:
  for b in 0..2:
    f32 x = load Y[a, b]
    f32 y = load X[a, b]
    s <- add(s, x) over b
    t <- add(t, y) over b
    for k in 0..2 seed=false:
      f32 w = load X[a, k]
      s <- add(s, w) over b, k
      t <- add(t, w) over b, k
      f32 p = s * 0.5
      f32 q = t * 0.5
      W[a, b, k] = p
      V[a, b, k] = q
  O[a] = s
  P[a] = t",
    // The sum up to one step of the outer loop, and the same sum up to one step of the inner.
    "for a in 0..3:
  for k in 0..2:
    f32 x = load X[k]
    s <- add(s, x) over k
    f32 z = s * 0.5
    V[a, k] = z
    for j in 0..2:
      f32 w = load X[j]
      t <- add(t, w) over j
      f32 y = t * 0.5
      W[a, k, j] = y
  O[a] = s",
    // Two sums take one value first, and one of them another behind it.
    "for a in 0..3:
  for k in 0..3:
    f32 x = load X[k]
    s <- add(s, x) over k
    t <- add(t, x) over k
    f32 y = s * 0.5
    W[a, k] = y
    f32 w = load Y[a + 2]
    s <- add(s, w) over k
    f32 z = t * 0.5
    V[a, k] = z
  O[a] = s
  P[a] = t",
    // Two sums that start at two numbers.
    "for a in 0..3:
  init f32 s = 1.0
  init f32 t = 2.0
  for b in 0..3 seed=false:
    f32 x = load X[a, b]
    s <- add(s, x)
    t <- add(t, x)
  O[a] = s
  P[a] = t",
    // Each branch starts a sum of its own at one number.
    "for a in 0..3:
  if a < 2:
    init f32 s = 2.0
    f32 y = s * 0.5
    W[a] = y
    f32 x = load X[a]
    s <- add(s, x)
    O[a] = s
  else:
    init f32 t = 2.0
    f32 z = t * 0.5
    V[a] = z
    f32 w = load Y[a]
    t <- add(t, w)
    P[a] = t",
];

#[test]
fn two_reads_of_a_running_sum_are_two_values() {
    for kernel in READS_OF_A_RUNNING_SUM {
        let given = body(kernel);
        let want = Run::of(&given).stored;
        for (step, form) in [
            ("normal", normalize_body(&given).unwrap()),
            (
                "optimized",
                crate::normalize::optimize_body(&given).unwrap(),
            ),
        ] {
            let got = Run::of(&form).stored;
            assert_eq!(want.len(), got.len());
            for (cell, want) in &want {
                let near = (want - got[cell]).abs() <= 1e-4 * want.abs().max(1.0);
                assert!(
                    near,
                    "{step} {cell:?}: {want}, {}\n{kernel}\n\n{}",
                    got[cell],
                    text(&form)
                );
            }
        }
    }
}

/// Kernels where a number stands for the coordinate a quotient in a test reads: the test beside it holds it to one, its
/// loop has one trip, a call gives it, a choice reads it on the side of the number. The test compares integers.
const QUOTIENTS_IN_A_TEST: &[&str] = &[
    "for i in 0..4:
  for k in 0..2:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    v = select:
      x when i / 2 < k && k == i
      y when true
    O[i, k] = v",
    "for i in 0..8:
  for k in 0..4:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    v = select:
      x when (5 - i) / 2 + 1 < k && i == 2 * k
      y when i / 4 == k && i / 2 == 1
      x when true
    O[i, k] = v",
    "for i in 1..2 of 4:
  for k in 0..2:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    v = select:
      x when i / 2 < k
      y when true
    O[i, k] = v",
    "sub s(p in 0..4, q in 0..2) -> v:
  f32 x = load X[p, q]
  f32 y = load Y[p, q]
  v = select:
    x when p / 2 < q && q == p
    y when true
for k in 0..2:
  f32 a = call s[X, Y](1, k)
  f32 b = call s[X, Y](3, k)
  f32 c = a - b
  O[k] = c",
    "for i in 0..4:
  for k in 0..2:
    f32 x = load X[i, k]
    f32 y = load Y[i, k]
    O[i, k] = y
    if i / 2 < k && k == i:
      P[i, k] = x",
];

#[test]
fn a_quotient_in_a_test_floors_at_a_number() {
    for kernel in QUOTIENTS_IN_A_TEST {
        checked(kernel);
        let optimized = crate::normalize::optimize_body(&body(kernel)).unwrap();
        let (want, got) = (Run::of(&body(kernel)), Run::of(&optimized));
        assert_eq!(want.stored, got.stored, "{kernel}\n\n{}", text(&optimized));
    }
}

/// Kernels with loops that start their sums beside loops that go on with one started further out, and with a sum
/// updated in several places and read while it runs.
const STARTED_AND_CONTINUED: &[&str] = &[
    // Two loops over one range, one that starts a sum and one that goes on with the other.
    "for a in 0..3:
  for k in 0..3:
    for b in 0..2 seed=false:
      f32 x = load Y[k]
      s <- add(s, x) over k, b
    for c in 0..2:
      f32 y = load Y[k]
      t <- add(t, y) over c
    O[a, k] = t
  P[a] = s",
    // The same under a test, over two ranges.
    "for a in 0..3:
  for k in 0..3:
    if a < 1:
      for c in 0..3:
        f32 x = load X[k]
        t <- add(t, x) over c
      O[a, k] = t
      for b in 0..3 seed=false:
        f32 y = load Y[b]
        s <- add(s, y) over k, b
  P[a] = s",
    // The sum so far, read in the loop around the one that goes on with it: no value of the coordinates alone.
    "for a in 0..3:
  for k in 0..3:
    for b in 0..2 seed=false:
      for c in 0..2 seed=false:
        f32 x = load Y[k]
        s <- add(s, x) over k, b, c
      f32 y = s * 0.5
      W[a, k, b] = y",
    "for a in 0..3:
  for k in 0..3:
    for b in 0..2 seed=false:
      if b < 1:
        f32 x = load X[k]
        s <- add(s, x) over k, b
      f32 y = s * 0.5
      W[a, k, b] = y",
    // A sum read where one branch updates it needs what the other adds, whatever leaves the loop beside it.
    "for a in 0..3:
  for k in 0..3:
    f32 x = load X[k]
    s <- add(s, x) over k
    for c in 0..3:
      if c < 2:
        f32 y = load X[k]
        t <- add(t, y) over c
      else:
        f32 z = load Y[a, k]
        t <- add(t, z) over c
        f32 w = t * 0.5
        W[a, k, c] = w
  O[a] = s",
];

#[test]
fn a_loop_starts_its_sums_or_goes_on_with_them() {
    for kernel in STARTED_AND_CONTINUED {
        checked(kernel);
    }
}

/// Reductions read both ways take the way of the two that stands first, each way read as the round leaves it. The
/// kernels are generator seeds whose two ways were compared under less than the round knows, or from two places, so
/// each round took the other way and the body never settled.
///
/// A reduction read both ways under a guarded range (`(1 <= i1 ? i1 - 1 : 0)..`), with a read that a choice takes
/// only where `i1` is 0 (seed 46614908). Demand writes that into the read's index in the same round. The fact belongs to
/// the read and not to the range around it, which is read at every outer value: in the third kernel (seed 46691589)
/// the read runs only where `i1` is past 1, and that fact written into the range of `k2` would add a trip at `i1 = 0`
/// that reads `Y[-1]`.
const READ_UNDER_DEMAND: &[&str] = &[
    "for i1 in 0..4:
  for k2 in (1 <= i1 ? i1 - 1 : 0)..i1 + 1 of 4:
    for k4 in 0..2 of 3:
      f32 x6 = load X[5 - k4, 2 * k2 + i1]
      t5 <- minimum(t5, x6) over k4
      f32 x8 = load W[13 - i1 - k2, 2 * k2 + k4]
      let f32 z9 = -inf
      v10 = select:
        z9 when k4 <= i1
        x8 when true
      t7 <- maximum(t7, v10) over k4
    f32 v11 = t5 * t7
    t3 <- add(t3, v11) over k2
  O12[i1] = t3",
    "for i1 in 0..3:
  for k2 in 0..i1 + 1 of 3:
    for k4 in (1 <= i1 ? i1 - 1 : 0)..i1 + 1 of 3:
      f32 x6 = load W[k4, 1 - 1 * k4]
      t5 <- add(t5, x6) over k4
    let f32 z9 = -inf
    v10 = select:
      t5 when i1 < k2
      z9 when true
    t3 <- maximum(t3, v10) over k2
  O20[i1] = t3",
    "for i1 in 0..3:
  for k2 in (1 <= i1 ? i1 - 1 : 0)..2:
    for k4 in 0..2:
      f32 x6 = load X[(1 - k4 + k2) / 1]
      let f32 z7 = 0.0
      v8 = select:
        x6 when k4 - 1 < i1 - 2
        z7 when true
      t5 <- add(t5, v8) over k4
    f32 x9 = load Y[1 - 1 * k2]
    f32 v10 = t5 + x9
    t3 <- maximum(t3, v10) over k2
  O14[i1] = t3",
];

/// A loop of one trip (`k5` in `i1 + 1..2`) around a loop whose range reads it (`k10` in `k5..3`) and holds a fold over
/// both (seed 46378979). The range step writes the trip's value into the statements inside, not into that range.
const ONE_TRIP_UNDER_A_RANGE: &[&str] = &["for i1 in 0..2:
  for i2 in 0..1:
    for k3 in 0..2:
      for k5 in i1 + 1..2:
        for k10 in k5..3:
          f32 x11 = load Y[1 * k10 + k3, 1 - k10]
          t6 <- minimum(t6, x11) over k5, k10
        u14 <- add(u14, t6) over k5
      t4 <- minimum(t4, u14) over k3
    O22[i1, i2] = t4"];

/// A reduction (`k3`) whose reads go one way or both, as the reduction inside it (`k30`, over a range that reads `k3`)
/// is turned or not (seed 46324071). Read one way, it was placed where its reads stand; read both ways, it counted its
/// trips from 0, so its two ways were compared from two places. It counts its trips from 0 either way.
const WAY_WAITS_ON_A_LOOP_INSIDE: &[&str] = &["for i1 in 0..3:
  for i2 in 0..1:
    for k3 in 0..2:
      for k30 in 0..k3 + 1 of 2:
        f32 x32 = load X[k3, k30]
        f32 x33 = load X[i1 + 1 - k30]
        v34 = select:
          x32 when i1 / 2 < k30
          x33 when true
        t31 <- add(t31, v34) over k30
      let f32 z35 = 0.0
      v36 = select:
        z35 when k3 < i1
        t31 when true
      t29 <- add(t29, v36) over k3
    O38[i1, i2] = t29"];

/// Reductions read both ways, one inside another whose range reads the outer axis (seed 31013624, which settles on
/// main). Taken both ways the inner one first, its two ways never met; the outer one goes first. Which order is right
/// for every such nest is open: seed 46247912 needs the inner one first.
const BOTH_WAYS_OUTER_FIRST: &[&str] = &["for i1 in 0..2:
  for k2 in 0..2:
    for k4 in k2 + 1..4:
      f32 x6 = load Y[k4 < 2 ? k4 : 0, 1 - k4]
      f32 x7 = load X[k4]
      f32 v8 = x6 * x7
      t5 <- add(t5, v8) over k4
    let f32 z9 = -inf
    v10 = select:
      t5 when i1 + k2 < 2
      z9 when true
    t3 <- maximum(t3, v10) over k2
  O23[i1] = t3"];

#[test]
fn the_two_ways_of_a_reduction_are_read_as_the_round_leaves_them() {
    for kernels in [
        READ_UNDER_DEMAND,
        ONE_TRIP_UNDER_A_RANGE,
        WAY_WAITS_ON_A_LOOP_INSIDE,
        BOTH_WAYS_OUTER_FIRST,
    ] {
        for kernel in kernels {
            checked(kernel);
        }
    }
}

/// A kernel whose reduction reads by its axis and an inner loop's (`Y[k + m]`), where a loop further in has a range that
/// reads the inner axis. The inner loop's axis is no place the outer range can move to: moved by it, the inner loop read
/// its axis in its own range, and taking that range ran with no end.
const MOVED_BY_AN_INNER_AXIS: &[&str] = &["for i in 0..2:
  for k in 0..2:
    for m in 0..3 - k of 3:
      f32 y = load Y[m + k]
      for n in (1 <= m ? m - 1 : 0)..m + 1 of 3:
        f32 v = y * 0.5
        t <- maximum(t, v) over m, n
      f32 h = tanh(t)
      u <- add(u, h) over m
    let f32 z = inf
    w = select:
      u when i <= k
      z when true
    s <- minimum(s, w) over k
  O[i] = s"];

#[test]
fn a_range_moves_by_no_inner_axis() {
    for kernel in MOVED_BY_AN_INNER_AXIS {
        checked(kernel);
    }
}

/// Two reductions over one loop, whose accesses agree only where a parameter of one reads the axis of that loop
/// (generator seeds 46403341, shrunk, and 50008765). A parameter is one value over the whole subroutine, so that is no
/// answer: taken, it put the axis into the loop's own range, and the proof that the two are one value never settled.
/// The second ran for hours after #1665, until #1668 made such a parameter a value of none.
const PARAMETER_READS_AN_AXIS: &[&str] = &[
    "for i13 in 0..2:
  for k14 in 0..2:
    for k22 in k14..2:
      f32 x24 = load X[(i13 + k22) / 1, 1 - k22]
      t23 <- add(t23, x24) over k22
      f32 x28 = load X[k22, k22 / 2]
      t27 <- minimum(t27, x28) over k22
    f32 v29 = t23 * t27
    t21 <- maximum(t21, v29) over k14
  O46[i13] = t21",
    "for i1 in 0..4:
  for k2 in 0..2:
    f32 x4 = load W[0 == k2 ? i1 : 1, k2 < 2 ? k2 : 0]
    t3 <- minimum(t3, x4) over k2
    f32 x6 = load Y[5 - i1, i1 <= k2 ? k2 - i1 : 0]
    let f32 z7 = 0.0
    v8 = select:
      x6 when k2 < (i1 + 1) / 2
      z7 when true
    t5 <- add(t5, v8) over k2
    f32 x10 = load W[2 * k2 + i1, (9 - k2 + i1) / 2]
    t9 <- add(t9, x10) over k2
  f32 v11 = t3 + t5
  f32 v12 = v11 + t9
  O13[i1] = v12
  O14[i1] = v12",
];

#[test]
fn no_parameter_reads_the_axis_of_a_loop_of_its_subroutine() {
    for kernel in PARAMETER_READS_AN_AXIS {
        checked(kernel);
    }
}
