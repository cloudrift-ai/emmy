//! A kernel run on the values of the model, numbers or symbols: what is stored with what it holds.
//!
//! The run takes the statements as they are given and every trip of every loop. A call is the body of its subroutine
//! at the place it passes, and a recurrence is its step at the step before. What the proofs do not cover is refused
//! by name and never guessed: see [`outside`].

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::model::{Code, FAR, Model, Operands, Value, mix, started};
use super::symbol::{self, AT_MOST, EQUAL, LESS};
use crate::body::{Body, Seed, Subroutine, free_names, ordered_sibling_defs};
use crate::dtype::{DType, promote};
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{CastTarget, Expr, Expression, LitType, Num, apply_binop};
use crate::hash::WordMap;
use crate::statement::*;
use crate::types::value_types;
use crate::{Error, Name, Result};

#[path = "free.rs"]
mod free;
pub(super) use free::{WHOLE, bound_once};

/// What a run past its limit of statements is refused by.
pub(super) const TOO_LONG: &str = "a run longer than its limit of statements";

/// The answer for a kernel the run does not cover: `what` it met.
fn outside<T>(what: impl AsRef<str>) -> Result<T> {
    Err(Error::NotTold(format!(
        "the fingerprint is not told: {}",
        what.as_ref()
    )))
}

/// `made`, or the refusal of what has no limit where its infinities have no end.
fn ended<T>(made: Option<T>) -> Result<T> {
    match made {
        Some(made) => Ok(made),
        None => outside("an infinity that may give no number"),
    }
}

/// Whether `op` is told of `given`, of which one may be an infinity: by a law that holds there too, or as a value of
/// numbers that is itself no infinity.
fn takes_infinities(op: Option<Operation>, given: &[Typed]) -> bool {
    use Operation as O;
    match (op, given) {
        (Some(O::Divide), [_, by]) => {
            by.value.is_literal() && !by.value.is_zero() && !by.value.may_be_infinite()
        }
        (Some(O::Exp), [of]) => !of.value.infinities().1,
        (Some(op), _) => {
            op.is_comparison()
                || matches!(
                    op,
                    O::Add
                        | O::Subtract
                        | O::Negative
                        | O::Multiply
                        | O::Maximum
                        | O::Minimum
                        | O::Abs
                )
        }
        _ => false,
    }
}

/// The type a value is of: a literal has none of its own, a whole one apart from a float.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ty {
    Whole,
    Float,
    Of(DType),
}

impl Ty {
    fn is_whole(self) -> bool {
        match self {
            Ty::Whole => true,
            Ty::Float => false,
            Ty::Of(dtype) => dtype.is_whole(),
        }
    }
}

/// A value with its type. Numbers are exact and a type is a rounding: an operation at a type is the exact operation
/// and then a rounding to that type, and a rounding to a type that already holds the value does nothing.
#[derive(Clone, Copy, Debug)]
struct Typed {
    value: Value,
    ty: Ty,
    /// The narrowest type known to hold the value.
    held: Option<DType>,
    /// The sum or the product this value is the rounding of, where it is one at its type: a sum at one type is
    /// one collection in any order, rounded once, and so is a product.
    collected: Option<(Collection, Value)>,
    /// Whether it reads a whole number that was loaded: a number of this run, and no number of the kernel.
    drawn: bool,
    /// The cells of stored buffers that it was computed from ([`Reads`]): none where it is nought.
    reads: u32,
    /// Where it is a whole number of trips kept free: what is known of it ([`free::Span`]), else nought.
    trip: u32,
}

impl Typed {
    fn of(value: Value, ty: Ty) -> Typed {
        let held = match ty {
            Ty::Of(dtype) => Some(dtype),
            Ty::Whole | Ty::Float => None,
        };
        Typed {
            value,
            ty,
            held,
            collected: None,
            drawn: false,
            reads: 0,
            trip: 0,
        }
    }

    fn whole(value: i64) -> Typed {
        Typed::of(Value::whole(value), Ty::Whole)
    }

    /// What it gives a collection of `kind` at `ty`: the collection it rounds where it is one of that kind at that
    /// type, else itself.
    fn part(&self, ty: Ty, kind: Collection) -> Value {
        match self.collected {
            Some((held, exact)) if self.ty == ty && held == kind => exact,
            _ => self.value,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Collection {
    Sum,
    Product,
}

/// Where a value is rounded to a type: behind an operation at that type, with the sum or the product it is, if it is one, or
/// where a value of another type is converted.
#[derive(Clone, Copy, Debug)]
enum Rounding {
    Operation(Option<(Collection, Value)>),
    Conversion,
}

/// Whether a value at `dtype` is a rounding of the number: a float narrower than 32 bits.
fn rounds(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F16 | DType::BF16 | DType::F8E4M3 | DType::F8E5M2
    )
}

/// What a name holds: a value, or a maximum or a minimum that is still taking operands. A minimum is the maximum
/// of its operands negated, negated: it holds them negated.
#[derive(Clone)]
enum Slot {
    Value(Typed),
    Maximum(Operands, Ty, u32),
    Minimum(Operands, Ty, u32),
}

type Env = WordMap<Name, Slot>;
type Types = Arc<HashMap<Name, DType>>;
type Cell = (Name, Vec<i64>);
type Waits = Arc<Vec<(usize, usize, Name)>>;

/// Sets of stored cells, each cell a number and each set a number: what a value was computed from. Nought is the
/// empty set.
#[derive(Default)]
struct Reads {
    sets: Vec<Vec<u32>>,
    numbered: HashMap<Vec<u32>, u32>,
    joined: HashMap<(u32, u32), u32>,
}

impl Reads {
    fn set(&mut self, cells: Vec<u32>) -> u32 {
        if cells.is_empty() {
            return 0;
        }
        if let Some(number) = self.numbered.get(&cells) {
            return *number;
        }
        self.sets.push(cells.clone());
        let number = self.sets.len() as u32;
        self.numbered.insert(cells, number);
        number
    }

    fn cells(&self, set: u32) -> &[u32] {
        match set {
            0 => &[],
            _ => &self.sets[set as usize - 1],
        }
    }

    fn join(&mut self, one: u32, other: u32) -> u32 {
        if one == other || other == 0 {
            return one;
        }
        if one == 0 {
            return other;
        }
        let key = (one.min(other), one.max(other));
        if let Some(number) = self.joined.get(&key) {
            return *number;
        }
        let mut cells: Vec<u32> = [self.cells(one), self.cells(other)].concat();
        cells.sort_unstable();
        cells.dedup();
        let number = self.set(cells);
        self.joined.insert(key, number);
        number
    }
}

/// The cells that are on a cycle of `reads`, or from which one is reached: `reads` gives, for a cell, the cells its
/// value was computed from.
fn on_a_cycle_or_leading_to_one(reads: &HashMap<u32, Vec<u32>>) -> HashSet<u32> {
    // Each cell is either being walked, or done with its answer. A cell met again while it is being walked closes
    // a cycle, and every cell that reaches a marked one is marked.
    let mut done: HashMap<u32, bool> = HashMap::new();
    let mut walked: HashSet<u32> = HashSet::new();
    let none: Vec<u32> = Vec::new();
    for start in reads.keys() {
        if done.contains_key(start) {
            continue;
        }
        // The cells being walked, each with the next of its reads to follow and whether it is marked so far.
        let mut path: Vec<(u32, usize, bool)> = vec![(*start, 0, false)];
        walked.insert(*start);
        while let Some((cell, next, marked)) = path.last().copied() {
            let read = reads.get(&cell).unwrap_or(&none);
            if next == read.len() {
                path.pop();
                walked.remove(&cell);
                done.insert(cell, marked);
                if let (true, Some(last)) = (marked, path.last_mut()) {
                    last.2 = true;
                }
                continue;
            }
            path.last_mut().expect("a cell").1 += 1;
            let to = read[next];
            if walked.contains(&to) {
                // A cycle: every cell on the path from `to` on is on it.
                let from = path
                    .iter()
                    .position(|(held, _, _)| *held == to)
                    .expect("on the path");
                for held in &mut path[from..] {
                    held.2 = true;
                }
            } else if let Some(marked) = done.get(&to) {
                if *marked {
                    path.last_mut().expect("a cell").2 = true;
                }
            } else {
                walked.insert(to);
                path.push((to, 0, false));
            }
        }
    }
    done.into_iter()
        .filter(|(_, marked)| *marked)
        .map(|(cell, _)| cell)
        .collect()
}

/// The names a body binds for itself, each with what it held around the body: a name defined inside a loop or a
/// branch is not seen outside it, and each trip binds it anew. A reduction is seen: it crosses with its value.
struct Scope(Vec<(Name, Option<Slot>)>);

impl Scope {
    fn of(body: &Body, env: &Env) -> Scope {
        Scope::over(&Scope::own(body), env)
    }

    /// The names `body` binds for itself.
    fn own(body: &Body) -> Vec<Name> {
        let crossing = body.escaping_states();
        let own = body
            .defined()
            .iter()
            .filter(|name| !crossing.contains(*name));
        own.copied().collect()
    }

    fn over(own: &[Name], env: &Env) -> Scope {
        Scope(
            own.iter()
                .map(|name| (*name, env.get(name).cloned()))
                .collect(),
        )
    }

    /// `env` with the body's own names as they were around it.
    fn closed(&self, env: &mut Env) {
        for (name, around) in &self.0 {
            match around {
                Some(slot) => env.insert(*name, slot.clone()),
                None => env.remove(name),
            };
        }
    }
}

/// Whether an operation at `dtype` gives the number the laws compute with: a float of 32 bits or more, or an integer
/// of 32 bits or more, which no index passes.
fn exact(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::I32 | DType::I64)
}

/// The type that `op` gives on `given`, as the promotion of types has it ([`crate::types::promoted`]). Numbers spelled out
/// alone give none: a whole number where each is one and the operation has a meaning on them.
fn given_type(op: Option<Operation>, given: &[Ty]) -> Ty {
    let types = given.iter().filter_map(|ty| match ty {
        Ty::Of(dtype) => Some(*dtype),
        _ => None,
    });
    let mut held: Vec<DType> = types.collect();
    if held.is_empty() {
        let whole = given.iter().all(|ty| ty.is_whole());
        return match whole && op.is_some_and(|op| op.info().integer) {
            true => Ty::Whole,
            false => Ty::Float,
        };
    }
    if held.iter().all(|dtype| dtype.is_whole()) && given.contains(&Ty::Float) {
        held.push(DType::F32);
    }
    if held.iter().all(|dtype| *dtype == DType::Bool) && given.contains(&Ty::Whole) {
        held.push(DType::I32);
    }
    Ty::Of(promote(op, &held))
}

/// Whether every value of `from` is a value of `to` as it is.
fn widens(from: DType, to: DType) -> bool {
    use DType::*;
    if from == to {
        return true;
    }
    match (from, to) {
        (F16 | BF16 | F8E4M3 | F8E5M2, F32 | F64) | (F32, F64) => true,
        _ if from.is_whole() && to.is_integer() => {
            let (bits, signed) = (from.width(), from.signed());
            let (least, most) = match signed {
                true => (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1) - 1.0),
                false => (0.0, 2f64.powi(bits) - 1.0),
            };
            to.holds(least) && to.holds(most)
        }
        _ => false,
    }
}

fn cast_dtype(target: &CastTarget) -> Option<DType> {
    match target {
        CastTarget::Known(LitType::Int) => Some(DType::I32),
        CastTarget::Known(LitType::Float) => Some(DType::F32),
        CastTarget::Known(LitType::Bool) => Some(DType::Bool),
        CastTarget::Other(name) if name.as_str() == "long long" => Some(DType::I64),
        CastTarget::Other(name) => name.as_str().parse().ok(),
    }
}

/// The address of a shared object, which tells it from every other while it lives.
fn object<T>(shared: &Arc<T>) -> usize {
    Arc::as_ptr(shared) as usize
}

/// What the runs of one key read off the kernel and not off its values: each fact is taken once, by the place in
/// memory of the body or the loop it is of. The body stands as long as its key is taken: it is held here.
pub(super) struct Known {
    /// The slices that its loops walk ([`super::slices_of`]).
    slices: Vec<String>,
    /// The body as the runs read it, and the named sizes of the body as it was given.
    pub body: Body,
    pub sizes: Vec<Name>,
    types: RefCell<WordMap<usize, Types>>,
    /// For each body the statements that have to run in another order than written for a name read ahead of its
    /// binding: the one that runs first, the one that runs behind it, and the name.
    waits: RefCell<WordMap<usize, Waits>>,
    loops: free::Loops,
}

impl Known {
    pub fn of(body: Body, sizes: Vec<Name>, slices: Vec<String>) -> Known {
        Known {
            slices,
            body,
            sizes,
            types: RefCell::default(),
            waits: RefCell::default(),
            loops: free::Loops::default(),
        }
    }

    /// The types of the values of `body`.
    fn types(&self, body: &Body) -> Types {
        (self
            .types
            .borrow_mut()
            .entry(body.stmts().as_ptr() as usize))
        .or_insert_with(|| Arc::new(value_types(body)))
        .clone()
    }
}

pub(crate) struct Run<'a> {
    model: Model,
    seed: &'a dyn Fn(Name) -> u64,
    /// The buffers the kernel stores to.
    stores: HashSet<Name>,
    pub stored: HashMap<Cell, Value>,
    /// What the pass before stored: what a load ahead of the store of its cell reads.
    before: HashMap<Cell, Value>,
    /// The cells of those buffers that this pass loaded before it stored them.
    ahead: HashSet<Cell>,
    /// The sets of stored cells that values were computed from, the number of each such cell, and for each stored
    /// cell the set its value was computed from.
    reads: Reads,
    cells: HashMap<Cell, u32>,
    read_by: HashMap<u32, u32>,
    /// The cells on a cycle of that dependence or leading to one: a load of such a cell is read in the order
    /// written.
    marked: HashSet<Cell>,
    called: HashMap<(usize, usize, Vec<i64>), Typed>,
    known: Rc<Known>,
    /// How many statements the run may still take.
    left: u64,
    /// Whether the run met a test that compares no whole numbers, or a loaded whole number: what a run answers one
    /// way only.
    pub tested: std::cell::Cell<bool>,
    /// Which run this is. A run draws its own hash for every load, its own number for every loaded whole number,
    /// and its own answers to the tests that compare no whole numbers.
    answers: Answers,
    /// The type each buffer is declared at: what a cell holds when it is loaded, and what a store rounds to.
    buffers: &'a super::Buffers,
    /// Whether the run takes no side of a choice on a loaded value: the choice is then a value of its test and of
    /// both its arms, and a comparison of loaded values a value of its two sides. Such a run gives each stored cell
    /// its second hash, which does not follow what a test answered.
    no_side: bool,
    /// The flags the run made, each by its words: a test that is one less a flag is that flag with the arms of
    /// its choice swapped.
    flags: HashSet<super::model::Word>,
    /// What the sides of the tests on loaded values now running have stored: the cells of the innermost side
    /// last. A side stores nothing for good; its test leaves each cell the choice between its two sides.
    sides: Vec<HashMap<Cell, Value>>,
    /// Whether what is evaluated is a value a statement computes, and no index, bound, test or `let`: a quotient of whole
    /// numbers is a float there ([`Run::true_quotient`]).
    computes: bool,
    /// Whether what is evaluated is a side of a comparison.
    compared: bool,
    /// What each named size of the kernel is in this run, and whether that is its number in a row of the table.
    sizes: Env,
    in_row: bool,
    /// The most trips a loop takes whole where every trip is free.
    whole: i64,
    /// What a run that keeps every trip free holds, where this is one.
    pub free: Option<Box<free::Free>>,
}

/// The folds over the loop `l`: one update of each accumulator its trips carry. A trip updates every one its body
/// leaves behind, whatever loops the update names, but for those it binds anew ([`free::rebound`]).
pub(super) fn folds_over(l: &Loop) -> Vec<Accum> {
    let mut crossing = l.body.escaping_states();
    let anew = free::rebound(l);
    crossing.retain(|name| !anew.contains(name));
    let mut out: Vec<Accum> = Vec::new();
    for stmt in l.body.iter_stmts() {
        if let Statement::Accum(accum) = &*stmt
            && crossing.contains(&accum.name)
            && !out.iter().any(|held| held.name == accum.name)
        {
            out.push(accum.clone());
        }
    }
    out
}

impl<'a> Run<'a> {
    /// The slices that the loops of the kernel walk ([`super::slices_of`]).
    pub fn slices(&self) -> &[String] {
        &self.known.slices
    }

    /// The tests that the run met and what it answered.
    pub fn met(&self) -> BTreeMap<Test, bool> {
        self.answers.met.borrow().clone()
    }

    pub fn of(
        kernel: super::Kernel<'a>,
        seed: &'a dyn Fn(Name) -> u64,
        run: u64,
        no_side: bool,
    ) -> Result<Run<'a>> {
        Run::answering(kernel, seed, [run, run], no_side, BTreeMap::new())
    }

    /// The run `run`, whose loaded values are those of the run `values`, with the answers of `said` to the tests it holds.
    pub fn answering(
        kernel: super::Kernel<'a>,
        seed: &'a dyn Fn(Name) -> u64,
        [run, values]: [u64; 2],
        no_side: bool,
        said: BTreeMap<Test, bool>,
    ) -> Result<Run<'a>> {
        let (body, limit) = (kernel.body, kernel.limit);
        let stores = body
            .writes()
            .iter()
            .filter_map(|held| match &**held.stmt() {
                Statement::Write(write) => Some(write.output),
                _ => None,
            })
            .collect();
        let mut run = Run {
            model: Model::default(),
            seed,
            stores,
            stored: HashMap::new(),
            before: HashMap::new(),
            ahead: HashSet::new(),
            reads: Reads::default(),
            cells: HashMap::new(),
            read_by: HashMap::new(),
            marked: HashSet::new(),
            called: HashMap::new(),
            known: kernel.read()?,
            left: limit,
            tested: std::cell::Cell::new(false),
            answers: Answers {
                run,
                values,
                said,
                met: Default::default(),
            },
            buffers: kernel.buffers,
            no_side,
            flags: HashSet::new(),
            sides: Vec::new(),
            computes: false,
            compared: false,
            sizes: Env::default(),
            in_row: kernel.row.is_some(),
            whole: kernel.whole,
            free: None,
        };
        if kernel.cells == super::Cells::Free {
            run.free = Some(Box::default());
            symbol::table(|t| t.whole = kernel.whole);
        }
        run.sizes = run.sized(kernel.row)?;
        let types = run.known.types(body);
        if kernel.cells == super::Cells::Free {
            run.body(body, &mut run.sizes.clone(), &types, None)?;
            run.free_told()?;
            return Ok(run);
        }
        // A load of a cell the kernel stores reads what the kernel stores there, wherever the store stands. A
        // pass gives a load that stands ahead of its store what the pass before stored, and the passes go on
        // until one stores what the one before did: then every load has read what the kernel stores. Where every
        // load stands behind its store, the first pass is that already.
        //
        // A cell that depends on itself has no value that way. So a load of a cell on a cycle of the dependence,
        // or of one that leads to a cycle, is read in the order written: what came in while its store has not
        // run, what was stored after. The first pass finds those cells.
        let mut passes = 0;
        loop {
            run.body(body, &mut run.sizes.clone(), &types, None)?;
            run.ahead.retain(|cell| run.stored.contains_key(cell));
            let settled = (run.stored.iter()).all(|(cell, value)| {
                run.before
                    .get(cell)
                    .is_some_and(|before| before.word == value.word)
            });
            if run.ahead.is_empty() || settled {
                return Ok(run);
            }
            if passes == 0 {
                let reads: HashMap<u32, Vec<u32>> = (run.read_by.iter())
                    .map(|(cell, set)| (*cell, run.reads.cells(*set).to_vec()))
                    .collect();
                let marked = on_a_cycle_or_leading_to_one(&reads);
                run.marked = (run.cells.iter())
                    .filter(|(_, number)| marked.contains(number))
                    .map(|(cell, _)| cell.clone())
                    .collect();
            }
            passes += 1;
            if passes > run.ahead.len() + 2 {
                return outside("stored cells that do not settle");
            }
            run.before = std::mem::take(&mut run.stored);
            run.ahead.clear();
            run.called.clear();
        }
    }

    /// The names a body starts with: each named size a symbol of its own, or its number in a row of the table
    /// ([`super::at_row`]). A size is a whole number of the input, known as a trip of a loop is.
    fn sized(&mut self, row: Option<(usize, &[Name])>) -> Result<Env> {
        let known = self.known.clone();
        let mut held = Env::default();
        for size in &known.sizes {
            let typed = match row {
                Some((row, sizes)) => {
                    let column = sizes.iter().position(|held| held == size);
                    let row = super::sizes::RUNS[row];
                    match column.and_then(|column| row.get(column)) {
                        Some(number) => Typed::of(Value::whole(*number), Ty::Of(DType::I64)),
                        None => return outside("a named size with no column in the table"),
                    }
                }
                None if self.free.is_some() => self.free_size((self.seed)(super::as_size(*size))),
                // A size has no last number, and neither have the cells at every size.
                None => return outside(TOO_LONG),
            };
            held.insert(*size, Slot::Value(typed));
        }
        Ok(held)
    }

    /// The value a name holds.
    fn value_of(&mut self, slot: &Slot) -> Typed {
        match slot {
            Slot::Value(typed) => *typed,
            Slot::Maximum(operands, ty, reads) => Typed {
                reads: *reads,
                ..Typed::of(self.model.packed(operands), *ty)
            },
            Slot::Minimum(operands, ty, reads) => Typed {
                reads: *reads,
                ..Typed::of(self.model.packed(operands).negated(), *ty)
            },
        }
    }

    fn read(&mut self, env: &Env, name: &Name) -> Result<Typed> {
        match env.get(name) {
            Some(slot) => Ok(self.value_of(slot)),
            None => outside(format!("a named size, or a name with no value: {name}")),
        }
    }

    /// The whole number `e` is.
    fn place(&mut self, e: &Expression, env: &Env, what: &str) -> Result<i64> {
        let at = self.eval(e, env, None)?;
        match at.value.as_whole() {
            Some(place) if !at.drawn => Ok(place),
            _ => outside(what),
        }
    }

    /// Whether `test` holds in this run: a number is nought or not, and any other value is asked whether it
    /// equals nought ([`Answers`]).
    fn truth(&self, test: &Typed) -> Result<bool> {
        Ok(match test.value.is_literal() {
            true => test.value.number != 0.0,
            false => {
                self.tested.set(true);
                !self.answers.of(Asked::Equal, &test.value, &Value::whole(0))
            }
        })
    }

    /// Whether an operation at `dtype` is the exact one and then a rounding to it. A narrow whole type wraps, which
    /// is computed where its operands are numbers; where the run takes no side they are none, and the wrap is a
    /// rounding like any other: a sum at such a type is one collection, wrapped once. A whole type of 32 bits or more is
    /// none that an index passes ([`exact`]), in a fold as in an operation: a sum of such holds what its terms are.
    fn rounds(&self, dtype: DType) -> bool {
        rounds(dtype) || (self.no_side && dtype.is_whole() && !exact(dtype))
    }

    /// The choice by `test` between `yes` and `no` where the run takes no side: `no` and, as often as the test
    /// holds, what `yes` is more. With the test a flag that is the choice by the laws of a sum and a product, so
    /// equal arms are that arm, and what both arms share stands outside.
    fn chosen(&mut self, test: &Typed, yes: Typed, no: Typed) -> Result<Typed> {
        self.tested.set(true);
        let ty = given_type(Some(Operation::Where), &[yes.ty, no.ty]);
        let (yes, no) = (self.as_arm(yes, ty)?, self.as_arm(no, ty)?);
        let test_value = self.flag(test);
        let whole = self.free.is_some() && [&yes, &no].iter().all(|arm| self.span(arm).is_some());
        let value = self.pick(&test_value, &yes.value, &no.value, whole);
        if self.free.is_some()
            && let Some(out) = self.chosen_trips(value, &yes, &no)
        {
            return Ok(out);
        }
        let reads = self.reads.join(yes.reads, no.reads);
        Ok(Typed {
            drawn: true,
            reads: self.reads.join(reads, test.reads),
            ..Typed::of(value, yes.ty)
        })
    }

    /// `arm` as a choice of the type `ty` gives it.
    fn as_arm(&self, arm: Typed, ty: Ty) -> Result<Typed> {
        match ty {
            Ty::Of(dtype) => self.converted(arm, dtype),
            // A float is no whole number of trips, though its value is one.
            Ty::Float => Ok(Typed { ty, trip: 0, ..arm }),
            Ty::Whole => Ok(Typed { ty, ..arm }),
        }
    }

    /// `taken`, the arm of a settled choice, as the choice gives it: at the type that both arms have together, so a whole
    /// number beside a float is a float.
    fn taken(&self, taken: Typed, other: &Expression, env: &Env) -> Result<Typed> {
        let ty = given_type(Some(Operation::Where), &[taken.ty, self.said(other, env)]);
        // A number spelled out has no type of its own, and needs none beside a type of its kind.
        let plain = !matches!(taken.ty, Ty::Of(_)) && taken.ty.is_whole() == ty.is_whole();
        match plain || ty == taken.ty {
            true => Ok(taken),
            false => self.as_arm(taken, ty),
        }
    }

    /// The type that `e` has where it is read, as [`Run::eval`] gives it.
    fn said(&self, e: &Expression, env: &Env) -> Ty {
        use Operation as O;
        if let Some((_, arms)) = e.choice() {
            return given_type(Some(O::Where), &arms.map(|arm| self.said(arm, env)));
        }
        match &**e {
            Expr::Var(name) => match env.get(name) {
                Some(Slot::Value(typed)) => typed.ty,
                Some(Slot::Maximum(_, ty, _) | Slot::Minimum(_, ty, _)) => *ty,
                None => Ty::Float,
            },
            Expr::Literal(literal) => match literal.value {
                Num::Int(_) => Ty::Whole,
                Num::Bool(_) => Ty::Of(DType::Bool),
                Num::Float(_) => Ty::Float,
            },
            Expr::Cast(target, _) => cast_dtype(target).map_or(Ty::Float, Ty::Of),
            Expr::Apply(op, operands) => {
                let given: Vec<Ty> = operands.iter().map(|of| self.said(of, env)).collect();
                match op.known() {
                    Some(op) if op.is_comparison() => Ty::Of(DType::Bool),
                    Some(O::Divide) if given.iter().all(|ty| ty.is_whole()) => {
                        match self.computes && !self.compared {
                            true => Ty::Of(DType::F32),
                            false => given_type(Some(O::FloorDivide), &given),
                        }
                    }
                    op => given_type(op, &given),
                }
            }
            _ => Ty::Of(DType::I32),
        }
    }

    /// Whether `value` is known to be one or nought: a test, or one less a test.
    fn is_flag(&self, value: &Value) -> bool {
        let opposite = Value::whole(1).minus(value);
        self.flags.contains(&value.word) || self.flags.contains(&opposite.word)
    }

    /// The test as a value that is one or nought.
    fn flag(&mut self, test: &Typed) -> Value {
        match test.ty {
            Ty::Of(DType::Bool) => test.value,
            _ => {
                if self.is_flag(&test.value) {
                    return test.value;
                }
                let mut sides = [test.value, Value::whole(0)];
                sides.sort_by_key(|side| side.word);
                let equal = self.model.applied(Code::of(EQUAL), &sides);
                self.flags.insert(equal.word);
                Value::whole(1).minus(&equal)
            }
        }
    }

    /// The choice by a flag, or by one less a flag with the arms swapped. `whole` says that both arms are whole numbers of
    /// trips and sizes, with symbols for values.
    fn pick(&mut self, test: &Value, yes: &Value, no: &Value, whole: bool) -> Value {
        let opposite = Value::whole(1).minus(test);
        let (flag, yes, no) = match self.flags.contains(&opposite.word) {
            true => (opposite, no, yes),
            false => (*test, yes, no),
        };
        let ((low, high), (least, most)) = (yes.infinities(), no.infinities());
        let more = yes.minus(no);
        let value = no.plus(&match whole {
            true => symbol::whole_choice(&flag, &more),
            false => self.model.times(&flag, &more),
        });
        match yes.may_be_infinite() || no.may_be_infinite() {
            true => value.ending((low || least, high || most)),
            false => value,
        }
    }

    /// `typed` as a value of `to`: a rounding to `to`, which does nothing where `to` holds every value of the
    /// narrowest type known to hold it.
    fn converted(&self, typed: Typed, to: DType) -> Result<Typed> {
        let mut out = self.rounded_to(typed, to)?;
        out.drawn = typed.drawn;
        out.reads = typed.reads;
        Ok(out)
    }

    fn rounded_to(&self, typed: Typed, to: DType) -> Result<Typed> {
        let floats = [DType::F16, DType::BF16, DType::F32, DType::F64];
        ended((!typed.value.may_be_infinite() || floats.contains(&to)).then_some(()))?;
        if typed.value.is_literal() {
            // A loaded whole number is a number here, which a half-width float rounds to the nearest it holds.
            let drawn = typed.value.as_whole().filter(|_| typed.drawn);
            let near = drawn.filter(|_| [DType::F16, DType::BF16].contains(&to));
            return match (
                to.holds(typed.value.number),
                near.and_then(|of| to.nearest(of)),
            ) {
                (true, _) => Ok(Typed::of(typed.value, Ty::Of(to))),
                (false, Some(near)) => Ok(Typed::of(Value::whole(near), Ty::Of(to))),
                (false, None) => outside(format!("a number that {to} does not hold")),
            };
        }
        let from = match typed.ty {
            Ty::Of(from) => from,
            Ty::Whole => DType::I32,
            Ty::Float => DType::F32,
        };
        if self.free.is_some()
            && let Some(out) = self.free_converted(&typed, from, to)
        {
            return Ok(out);
        }
        let held = typed.held.unwrap_or(from);
        if widens(held, to) {
            return Ok(Typed {
                value: typed.value,
                ty: Ty::Of(to),
                held: Some(held),
                collected: typed.collected.filter(|_| from == to),
                drawn: false,
                reads: 0,
                trip: 0,
            });
        }
        // A whole number that is no number, as every loaded one is where the run takes no side, is converted as a
        // float is rounded: to a value of what it was and of the type.
        match (!from.is_whole() && rounds(to)) || (from.is_whole() && self.no_side) {
            true => Ok(self.rounded(typed.value, to, Rounding::Conversion)),
            false => outside(format!("a conversion from {from} to {to}")),
        }
    }

    /// The value of `e`. `top` is the type its statement says, where it is the whole value of one: an `f16`
    /// operation computes at that type then.
    fn eval(&mut self, e: &Expression, env: &Env, top: Option<DType>) -> Result<Typed> {
        match &**e {
            Expr::Var(name) => self.read(env, name),
            Expr::Literal(literal) => match literal.value {
                Num::Int(value) => self.near(Typed::whole(value)),
                Num::Bool(value) => Ok(Typed::of(Value::whole(value.into()), Ty::Of(DType::Bool))),
                Num::Float(value) if !value.is_nan() => {
                    Ok(Typed::of(Value::literal(value), Ty::Float))
                }
                Num::Float(_) => outside("a float that is no number"),
            },
            Expr::Ternary(test, yes, no) => {
                let test = self.as_whole(test, env)?;
                if self.no_side && on_a_loaded_value(&test) {
                    let yes = self.eval(yes, env, top)?;
                    let no = self.eval(no, env, top)?;
                    let chosen = self.chosen(&test, yes, no)?;
                    return Ok(self.as_far_as(e, chosen, env));
                }
                let (taken, other) = if self.truth(&test)? {
                    (yes, no)
                } else {
                    (no, yes)
                };
                let out = self.eval(taken, env, top)?;
                let mut out = self.taken(out, other, env)?;
                if !test.value.is_literal() {
                    out = self.as_far_as(e, out, env);
                }
                out.drawn |= test.drawn || !test.value.is_literal();
                out.reads = self.reads.join(out.reads, test.reads);
                Ok(out)
            }
            Expr::Cast(target, inner) => {
                let inner = self.as_whole(inner, env)?;
                let Some(to) = cast_dtype(target) else {
                    return outside(format!("a cast to {target}"));
                };
                let finite = !inner.value.may_be_infinite();
                match inner.value.is_literal() && to.is_whole() && !inner.ty.is_whole() && finite {
                    true => Ok(Typed::of(
                        Value::whole(to.wrapped(inner.value.number.trunc() as i64)),
                        Ty::Of(to),
                    )),
                    false => self.converted(inner, to),
                }
            }
            Expr::Apply(op, operands) => self.applied(op, operands, env, top),
            Expr::Builtin(_) => outside("a built-in of a launched kernel"),
            Expr::FlatIndex(..) => outside("a flat index"),
        }
    }

    /// The value of a statement's own expression, which computes at its type.
    fn computed(&mut self, e: &Expression, env: &Env, top: Option<DType>) -> Result<Typed> {
        self.computes = true;
        let out = self.eval(e, env, top);
        self.computes = false;
        out
    }

    /// The value of `e` as an index has it: a test and what a cast takes are read as they are written.
    fn as_whole(&mut self, e: &Expression, env: &Env) -> Result<Typed> {
        let computes = std::mem::replace(&mut self.computes, false);
        let out = self.eval(e, env, None);
        self.computes = computes;
        out
    }

    /// The quotient of two whole numbers in a value: no whole number has the operation,
    /// so it computes on the two as floats ([`crate::types::promoted`]). Two literals alone are whole to that rule and a float to the canonical form,
    /// so only one that leaves nothing is told.
    fn true_quotient(&mut self, given: &[Typed]) -> Result<Typed> {
        let [x, y] = given else {
            return outside("a quotient of other than two");
        };
        let literals = [x, y].iter().all(|side| side.ty == Ty::Whole);
        let sides = [
            self.converted(*x, DType::F32)?,
            self.converted(*y, DType::F32)?,
        ];
        let Some(value) = self.model.over(&sides[0].value, &sides[1].value) else {
            return outside("a quotient by zero");
        };
        if self.free.is_some() {
            self.divides(Operation::Divide, given)?;
        }
        match literals {
            true if value.as_whole().is_none() => outside("a quotient of two whole literals"),
            true => Ok(Typed::of(value, Ty::Whole)),
            false => Ok(Typed::of(value, Ty::Of(DType::F32))),
        }
    }

    fn applied(
        &mut self,
        op: &ElementwiseOp,
        operands: &[Expression],
        env: &Env,
        top: Option<DType>,
    ) -> Result<Typed> {
        use Operation as O;
        let known = op.known();
        if known == Some(O::Where) && operands.len() == 3 {
            let test = self.as_whole(&operands[0], env)?;
            if self.no_side && on_a_loaded_value(&test) {
                let yes = self.eval(&operands[1], env, top)?;
                let no = self.eval(&operands[2], env, top)?;
                return self.chosen(&test, yes, no);
            }
            let (taken, other) = if self.truth(&test)? { (1, 2) } else { (2, 1) };
            let out = self.eval(&operands[taken], env, top)?;
            let mut out = self.taken(out, &operands[other], env)?;
            out.drawn |= test.drawn || !test.value.is_literal();
            out.reads = self.reads.join(out.reads, test.reads);
            return Ok(out);
        }
        let around = self.compared;
        self.compared |= known.is_some_and(Operation::is_comparison);
        let given: Result<Vec<Typed>> = (operands.iter())
            .map(|operand| self.eval(operand, env, None))
            .collect();
        self.compared = around;
        let given = given?;
        // A quotient of two whole numbers is a float in a value, and the whole one in a test and in an index.
        let whole = known == Some(O::Divide) && given.iter().all(|operand| operand.ty.is_whole());
        let mut out = match whole {
            true if self.computes && !self.compared => self.true_quotient(&given)?,
            true => self.operated(&O::FloorDivide.into(), Some(O::FloorDivide), &given, top)?,
            false => self.operated(op, known, &given, top)?,
        };
        out.drawn |= given.iter().any(|operand| operand.drawn);
        for operand in &given {
            out.reads = self.reads.join(out.reads, operand.reads);
        }
        self.near(out)
    }

    /// `typed`, or a refusal where it is a whole number past every index: what is known of the ends of one is held in
    /// numbers that stop there.
    fn near(&self, typed: Typed) -> Result<Typed> {
        let far = typed.value.is_literal() && typed.value.number.abs() >= FAR;
        match self.free.is_some() && typed.ty.is_whole() && far {
            true => outside("a whole number past every index"),
            false => Ok(typed),
        }
    }

    /// The operation `op` on the values `given`.
    fn operated(
        &mut self,
        op: &ElementwiseOp,
        known: Option<Operation>,
        given: &[Typed],
        top: Option<DType>,
    ) -> Result<Typed> {
        use Operation as O;
        if op.copies() && given.len() == 1 {
            return Ok(given[0]);
        }
        if self.free.is_some()
            && let Some(op) = known
        {
            self.divides(op, given)?;
            if let Some(out) = self.on_trips(op, given)? {
                return Ok(out);
            }
        }
        let literal = given.iter().all(|operand| operand.value.is_literal());
        let whole = given.iter().all(|operand| operand.ty.is_whole());
        // Where the run takes no side, a comparison that reads a loaded whole number is a flag and no answer.
        let drawn = given.iter().any(|operand| operand.drawn);
        let flagged = self.no_side
            && drawn
            && known.is_some_and(|op| {
                let tests = [
                    O::Less,
                    O::LessEqual,
                    O::Greater,
                    O::GreaterEqual,
                    O::Equal,
                    O::NotEqual,
                ];
                tests.contains(&op) || matches!(op, O::LogicalAnd | O::LogicalOr)
            });
        // Whole numbers alone compute as an index does.
        if let (true, true, false, Some(op)) = (literal, whole, flagged, known)
            && let Some(out) = whole_numbers(op, given)?
        {
            // In the width of its type, so a byte sum wraps.
            let held: Vec<DType> = given.iter().filter_map(|operand| operand.held).collect();
            return Ok(match (out.ty, out.value.as_whole()) {
                (Ty::Whole, Some(number)) if !held.is_empty() => {
                    // The whole type its operands have in common: a quotient of whole numbers is one too.
                    let dtype = promote(Some(O::Add), &held);
                    // An index passes no whole type of 32 bits, so a row whose numbers do is none of the kernel's.
                    if self.in_row && exact(dtype) && dtype.wrapped(number) != number {
                        return outside("a whole number past every index");
                    }
                    Typed::of(Value::whole(dtype.wrapped(number)), Ty::Of(dtype))
                }
                _ => out,
            });
        }
        let value = |at: usize| given[at].value;
        let infinite = given.iter().any(|operand| operand.value.may_be_infinite());
        ended((!infinite || takes_infinities(known, given)).then_some(()))?;
        let answers = &self.answers;
        let model = &mut self.model;
        let out = match known {
            Some(O::Add) => {
                let mut terms = given.iter().skip(1);
                ended(terms.try_fold(value(0), |sum, term| sum.sum(&term.value)))?
            }
            Some(O::Subtract) if given.len() == 2 => ended(value(0).sum(&value(1).negated()))?,
            Some(O::Negative) if given.len() == 1 => value(0).negated(),
            Some(O::Multiply) => {
                let mut factors = given.iter().skip(1);
                ended(factors.try_fold(value(0), |product, factor| {
                    model.product(&product, &factor.value)
                }))?
            }
            Some(O::Maximum) => {
                (given.iter().skip(1)).fold(value(0), |most, other| model.join(&most, &other.value))
            }
            // A minimum is the maximum through a minus.
            Some(O::Minimum) => (given.iter().skip(1))
                .fold(value(0).negated(), |most, other| {
                    model.join(&most, &other.value.negated())
                })
                .negated(),
            Some(O::Abs) if given.len() == 1 => model.join(&value(0), &value(0).negated()),
            // A quotient of whole numbers is one of their ratio where the divisor is a number, so `8 * a // 64` is
            // `a // 8`, and a remainder is what the quotient leaves.
            Some(op @ (O::FloorDivide | O::TruncDivide | O::Remainder))
                if given.len() == 2 && whole =>
            {
                let by = value(1);
                if by.is_zero() {
                    return outside("a quotient by zero");
                }
                let named = match op {
                    O::TruncDivide => op,
                    _ => O::FloorDivide,
                };
                let code = Code::of(named.text());
                let quotient = match by.as_whole() {
                    Some(1) => value(0),
                    Some(number) => model.applied(code, &[value(0).part(number)]),
                    None => model.applied(code, &[value(0), by]),
                };
                match op {
                    O::Remainder => value(0).minus(&model.times(&by, &quotient)),
                    _ => quotient,
                }
            }
            // By a number that is not nought, which leaves an infinity one: as a product by the sign of it.
            Some(O::Divide) if infinite => {
                let sign = Value::literal(value(1).number.signum());
                let signed = ended(model.product(&value(0), &sign))?;
                match value(0).is_literal() {
                    true => signed,
                    false => ended(model.over(&value(0), &value(1)))?.ending(signed.infinities()),
                }
            }
            Some(O::Divide) if given.len() == 2 && !whole => {
                match model.over(&value(0), &value(1)) {
                    Some(quotient) => quotient,
                    None => return outside("a quotient by zero"),
                }
            }
            Some(
                op @ (O::Less
                | O::LessEqual
                | O::Greater
                | O::GreaterEqual
                | O::Equal
                | O::NotEqual
                | O::LogicalAnd
                | O::LogicalOr),
            ) if given.len() == 2 => {
                // A test on numbers is computed. Any other is answered from the hashes of its two sides, so no
                // value that rounds is compared, and it is a fact of this run: a comparison used as a value is
                // the choice between one and nought.
                if !literal {
                    self.tested.set(true);
                }
                // Where the run takes no side, a comparison of loaded values is a flag: a value of the comparison
                // and its two sides that stands for one where it holds and nought where it does not, and no
                // answer. `x <= y` is then one less the flag of `y < x`, "and" a product, "or" what a sum
                // less the product gives.
                if self.no_side && (!literal || drawn) {
                    let one = Value::whole(1);
                    let flags = &mut self.flags;
                    let mut told = |name: &str, x: Value, y: Value| {
                        let flag = model.applied(Code::of(name), &[x, y]);
                        flags.insert(flag.word);
                        flag
                    };
                    let flag = match op {
                        O::Less => told(LESS, value(0), value(1)),
                        O::Greater => told(LESS, value(1), value(0)),
                        O::LessEqual if whole => one.minus(&told(LESS, value(1), value(0))),
                        O::GreaterEqual if whole => one.minus(&told(LESS, value(0), value(1))),
                        O::LessEqual => told(AT_MOST, value(0), value(1)),
                        O::GreaterEqual => told(AT_MOST, value(1), value(0)),
                        O::Equal | O::NotEqual => {
                            let mut sides = [value(0), value(1)];
                            sides.sort_by_key(|side| side.word);
                            let equal = told(EQUAL, sides[0], sides[1]);
                            match op {
                                O::Equal => equal,
                                _ => one.minus(&equal),
                            }
                        }
                        // Each side is read as a truth value, which a loaded number is not yet.
                        _ => {
                            let [one, other] = [self.flag(&given[0]), self.flag(&given[1])];
                            let both = self.model.times(&one, &other);
                            match op {
                                O::LogicalAnd => both,
                                _ => one.plus(&other).minus(&both),
                            }
                        }
                    };
                    let mut out = Typed::of(flag, Ty::Of(DType::Bool));
                    out.drawn = true;
                    return Ok(out);
                }
                let holds = match (literal, op) {
                    (true, _) => {
                        apply_binop(op, Num::Float(value(0).number), Num::Float(value(1).number))?
                            .truthy()
                    }
                    (false, O::Less) => answers.of(Asked::Less, &value(0), &value(1)),
                    (false, O::Greater) => answers.of(Asked::Less, &value(1), &value(0)),
                    (false, O::LessEqual) => answers.of(Asked::Most, &value(0), &value(1)),
                    (false, O::GreaterEqual) => answers.of(Asked::Most, &value(1), &value(0)),
                    (false, O::Equal) => answers.of(Asked::Equal, &value(0), &value(1)),
                    (false, O::NotEqual) => !answers.of(Asked::Equal, &value(0), &value(1)),
                    (false, _) => {
                        let holds = |at: usize| match value(at).is_literal() {
                            true => value(at).number != 0.0,
                            false => !answers.of(Asked::Equal, &value(at), &Value::whole(0)),
                        };
                        match op {
                            O::LogicalAnd => holds(0) && holds(1),
                            _ => holds(0) || holds(1),
                        }
                    }
                };
                let mut out = Typed::of(Value::whole(holds.into()), Ty::Of(DType::Bool));
                out.drawn = !literal;
                return Ok(out);
            }
            _ => match (known, given) {
                (Some(op), [one]) if let Some(value) = literal_value(model, op, one) => value,
                _ => {
                    let values: Vec<Value> = given.iter().map(|operand| operand.value).collect();
                    model.applied(Code::of(op.name()), &values)
                }
            },
        };
        let types: Vec<Ty> = given.iter().map(|operand| operand.ty).collect();
        let mut dtype = match given_type(known, &types) {
            Ty::Of(dtype) => dtype,
            ty => return Ok(Typed::of(out, ty)),
        };
        // Where not all operands and the value are at f16, the operation is one at f32, and the value is converted.
        if dtype == DType::F16 && top.is_some_and(|top| top != DType::F16) {
            dtype = DType::F32;
        }
        let ty = Ty::Of(dtype);
        // An operation that picks one of its operands or turns its sign rounds nothing, and neither does one at a
        // type that holds what the laws compute with.
        let exact_here = matches!(known, Some(O::Maximum | O::Minimum | O::Negative | O::Abs))
            || known.is_some_and(|op| op.info().selecting);
        if out.is_literal() || exact(dtype) {
            return Ok(Typed::of(out, ty));
        }
        if known == Some(O::Negative) && given.len() == 1 && given[0].ty == ty {
            // The negation of a collection is that collection negated.
            let collected = given[0]
                .collected
                .map(|(kind, exact)| (kind, exact.negated()));
            return Ok(Typed {
                collected,
                ..Typed::of(out, ty)
            });
        }
        if exact_here {
            return Ok(Typed::of(out, ty));
        }
        if !self.rounds(dtype) {
            return outside(format!("an operation computed at {dtype}"));
        }
        // The exact operation, then a rounding to its type. A sum at one type is one collection in any order,
        // rounded once, and so is a product.
        let part = |at: usize, kind| given[at].part(ty, kind);
        let collected = match known {
            Some(O::Add) => Some((
                Collection::Sum,
                (1..given.len()).fold(part(0, Collection::Sum), |sum, at| {
                    sum.plus(&part(at, Collection::Sum))
                }),
            )),
            Some(O::Subtract) if given.len() == 2 => Some((
                Collection::Sum,
                part(0, Collection::Sum).minus(&part(1, Collection::Sum)),
            )),
            Some(O::Multiply) => Some((
                Collection::Product,
                (1..given.len()).fold(part(0, Collection::Product), |product, at| {
                    self.model.times(&product, &part(at, Collection::Product))
                }),
            )),
            _ => None,
        };
        let exact = collected.map_or(out, |(_, exact)| exact);
        Ok(self.rounded(exact, dtype, Rounding::Operation(collected)))
    }

    /// `exact` rounded to `dtype`. An operation at a type is no operation at a wider one with a conversion behind it: a chain at
    /// f16 is one collection, whose steps all round, and it is not the chain at f32 that is rounded once. So the two are two
    /// functions, and where they are one, as for a single product, a match is lost.
    fn rounded(&self, exact: Value, dtype: DType, rounding: Rounding) -> Typed {
        let collected = match rounding {
            Rounding::Operation(collected) => collected,
            Rounding::Conversion => None,
        };
        // Every type holds one and nought.
        if exact.is_literal() || (collected.is_none() && self.is_flag(&exact)) {
            return Typed::of(exact, Ty::Of(dtype));
        }
        // Among real numbers a float type rounds nothing.
        if symbol::on()
            && symbol::real()
            && [DType::F16, DType::BF16, DType::F32, DType::F64].contains(&dtype)
        {
            return Typed {
                value: exact,
                ty: Ty::Of(dtype),
                held: Some(dtype),
                collected,
                drawn: false,
                reads: 0,
                trip: 0,
            };
        }
        // A narrow whole type wraps, and a wrap at each step is the wrap of the whole.
        let code = match rounding {
            Rounding::Operation(_) if !dtype.is_whole() => format!("computed at {dtype}"),
            _ => format!("round to {dtype}"),
        };
        let code = Code::of(&code);
        Typed {
            value: (self.model.applied(code, &[exact])).ending(exact.infinities()),
            ty: Ty::Of(dtype),
            held: Some(dtype),
            collected,
            drawn: false,
            reads: 0,
            trip: 0,
        }
    }

    fn body(
        &mut self,
        body: &Body,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        let order = self.order(body, env)?;
        for at in 0..body.stmts().len() {
            if self.left == 0 {
                return outside(TOO_LONG);
            }
            self.left -= 1;
            let at = order.as_ref().map_or(at, |order| order[at]);
            self.statement(&body.stmts()[at], env, types, walk)?;
            if self.free.is_some() && super::memo::on() {
                // A fold is logged where its loop ends: within the loop its name holds the term of one trip.
                let stmt: &Statement = &body.stmts()[at];
                let names = match stmt {
                    Statement::Accum(_) => Vec::new(),
                    Statement::Loop(l) => folds_over(l).iter().map(|accum| accum.name).collect(),
                    _ => stmt.defines(),
                };
                for name in names {
                    if let Some(Slot::Value(typed)) = env.get(&name) {
                        let ty = match typed.ty {
                            Ty::Whole => 0,
                            Ty::Float => 1,
                            Ty::Of(dtype) => 2 + dtype as u64,
                        };
                        // What each open loop's variable is, in the symbols the value is told in.
                        let open = super::memo::axes(|axes| {
                            (axes.iter())
                                .filter_map(|axis| match env.get(axis) {
                                    Some(Slot::Value(held)) => Some((*axis, held.value)),
                                    _ => None,
                                })
                                .collect()
                        });
                        super::memo::seen(
                            stmt as *const Statement as usize,
                            name,
                            &typed.value,
                            ty,
                            open,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// The order to run the statements of `body` in, where it is not the one written. A name that one statement of
    /// a body binds is that value wherever it is read, so a statement that reads it runs behind the one that binds
    /// it. A name bound more than once, or one that holds a value where the body starts, is read where it stands.
    fn order(&mut self, body: &Body, env: &Env) -> Result<Option<Vec<usize>>> {
        let stmts = body.stmts();
        let waits = (self.known.waits.borrow_mut().entry(stmts.as_ptr() as usize))
            .or_insert_with(|| {
                let mut binders: HashMap<Name, Vec<usize>> = HashMap::new();
                for (at, stmt) in stmts.iter().enumerate() {
                    for name in ordered_sibling_defs(stmt) {
                        binders.entry(name).or_default().push(at);
                    }
                }
                let mut out = Vec::new();
                for (at, stmt) in stmts.iter().enumerate() {
                    for name in free_names(stmt) {
                        match binders.get(&name).map(Vec::as_slice) {
                            // Bound once: the reader runs behind the binding.
                            Some([binder]) if *binder > at => out.push((*binder, at, name)),
                            // Bound again: a reader ahead of every binding reads the first, and stays ahead of
                            // the second.
                            Some([first, second, ..]) if *first > at => {
                                out.push((*first, at, name));
                                out.push((at, *second, name));
                            }
                            _ => {}
                        }
                    }
                }
                Arc::new(out)
            })
            .clone();
        let live: Vec<(usize, usize)> = (waits.iter())
            .filter(|(_, _, name)| !env.contains_key(name))
            .map(|(first, behind, _)| (*first, *behind))
            .collect();
        if live.is_empty() {
            return Ok(None);
        }
        // The first statement, in the order written, that waits on none still to run.
        let mut ran = vec![false; stmts.len()];
        let mut order = Vec::with_capacity(stmts.len());
        while order.len() < stmts.len() {
            let next = (0..stmts.len()).find(|at| {
                !ran[*at] && (live.iter()).all(|(first, behind)| behind != at || ran[*first])
            });
            let Some(next) = next else {
                return outside("names that wait on each other");
            };
            ran[next] = true;
            order.push(next);
        }
        Ok(Some(order))
    }

    fn statement(
        &mut self,
        stmt: &Statement,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        if self.free.is_some() && self.free_statement(stmt, env, types, walk)? {
            return Ok(());
        }
        match stmt {
            Statement::Loop(l) => self.trips(l, env, types, walk)?,
            Statement::Cond(cond) => {
                let test = self.eval(&cond.cond, env, None)?;
                if self.no_side && on_a_loaded_value(&test) {
                    // Both sides run from the same cells and names. Each cell one of them stores is then the choice
                    // between what the two sides leave in it, and so is each fold.
                    let flag = self.flag(&test);
                    let mut left = Vec::with_capacity(2);
                    for body in [&cond.body, &cond.else_body] {
                        let mut beside = env.clone();
                        self.sides.push(HashMap::new());
                        let ran = self.body(body, &mut beside, types, walk);
                        let stored = self.sides.pop().expect("the side that ran");
                        ran?;
                        left.push((beside, stored));
                    }
                    let mut cells: Vec<Cell> = left
                        .iter()
                        .flat_map(|(_, stored)| stored.keys().cloned())
                        .collect();
                    cells.sort();
                    cells.dedup();
                    for cell in cells {
                        let held = self.holds(&cell);
                        let yes = left[0].1.get(&cell).copied().unwrap_or(held);
                        let no = left[1].1.get(&cell).copied().unwrap_or(held);
                        let chosen = self.pick(&flag, &yes, &no, false);
                        self.keep(cell, chosen, 0, true)?;
                    }
                    let mut folds = cond.body.escaping_states();
                    folds.extend(cond.else_body.escaping_states());
                    let mut folds: Vec<Name> = folds.into_iter().collect();
                    folds.sort();
                    for name in folds {
                        let both = (self.read(&left[0].0, &name), self.read(&left[1].0, &name));
                        if let (Ok(yes), Ok(no)) = both {
                            let chosen = self.chosen(&test, yes, no)?;
                            env.insert(name, Slot::Value(chosen));
                        }
                    }
                    return Ok(());
                }
                let taken = match self.truth(&test)? {
                    true => &cond.body,
                    false => &cond.else_body,
                };
                let scope = Scope::of(taken, env);
                self.body(taken, env, types, walk)?;
                scope.closed(env);
            }
            Statement::Load(load) => self.load(load, env, types)?,
            Statement::Assign(Assign { name, value, .. })
            | Statement::Let(Let { name, value, .. }) => {
                let stated = types.get(name).copied();
                // A `let` binds a coordinate, and is read as an index is.
                let mut typed = match stmt {
                    Statement::Assign(_) => self.computed(value, env, stated)?,
                    _ => self.eval(value, env, stated)?,
                };
                // The type of a quotient of two numbers follows from reading names as literals, and it is no whole one.
                let quotient = stmt.dtype().is_none() && typed.ty == Ty::Of(DType::F32);
                if let Some(stated) = stated.filter(|stated| !(quotient && stated.is_whole())) {
                    typed = self.converted(typed, stated)?;
                }
                env.insert(*name, Slot::Value(typed));
            }
            Statement::Select(select) => {
                let mut taken = None;
                // The branches whose tests read a loaded value, where the run takes no side: each is a choice
                // over what stands behind it.
                let mut open: Vec<(Typed, Typed)> = Vec::new();
                for branch in select.branches.iter() {
                    let test = self.eval(&branch.select, env, None)?;
                    if self.no_side && on_a_loaded_value(&test) {
                        open.push((test, self.read(env, &branch.value)?));
                        continue;
                    }
                    if self.truth(&test)? {
                        let mut value = self.read(env, &branch.value)?;
                        value.drawn |= test.drawn || !test.value.is_literal();
                        value.reads = self.reads.join(value.reads, test.reads);
                        taken = Some(value);
                        break;
                    }
                }
                if taken.is_none() {
                    taken = open.pop().map(|(_, value)| value);
                }
                while let (Some(behind), Some((test, value))) = (taken, open.pop()) {
                    taken = Some(self.chosen(&test, value, behind)?);
                }
                let Some(mut typed) = taken else {
                    return Err(Error::Value(format!(
                        "no branch of {} is taken",
                        select.name
                    )));
                };
                if let Some(stated) = types.get(&select.name) {
                    typed = self.converted(typed, *stated)?;
                }
                env.insert(select.name, Slot::Value(typed));
            }
            Statement::Accum(accum) => self.update(accum, env, types)?,
            Statement::Write(write) => self.store(write, env)?,
            Statement::Call(call) => {
                let place = self.places(&call.args, env, "a call at a loaded place")?;
                let walk = match &call.recur {
                    Some(recur) => Some(&recur.0),
                    None => walk,
                };
                let value = self.call(&call.target.0, &place, walk)?;
                env.insert(call.name, Slot::Value(value));
            }
            Statement::Recur(recur) => {
                let Some(walk) = walk else {
                    return Err(Error::Value("a step reads a recurrence".into()));
                };
                let place = self.places(&recur.args, env, "a step read at a loaded place")?;
                let value = self.call(walk, &place, None)?;
                env.insert(recur.name, Slot::Value(value));
            }
            Statement::Init(init) => {
                let typed = Typed::of(Value::literal(init.identity.0), Ty::Of(init.dtype));
                env.insert(init.name, Slot::Value(typed));
            }
            other => {
                return outside(format!(
                    "a statement of a launched kernel: {}",
                    other.ty().name()
                ));
            }
        }
        Ok(())
    }

    fn places(&mut self, index: &[Expression], env: &Env, what: &str) -> Result<Vec<i64>> {
        index.iter().map(|e| self.place(e, env, what)).collect()
    }

    fn trips(
        &mut self,
        l: &Loop,
        env: &mut Env,
        types: &Types,
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<()> {
        if l.step.is_some() {
            return outside("a loop that steps");
        }
        // A loop that seeds starts every reduction that escapes its body, each from what folding nothing gives.
        if l.seed {
            let started_here = l.body.escaping_states();
            // The first update of a fold says what it starts from.
            for held in l.body.accums().iter().rev() {
                let Statement::Accum(accum) = &**held.stmt() else {
                    continue;
                };
                if !started_here.contains(&accum.name) {
                    continue;
                }
                let slot = self.nothing_folded(accum, types)?;
                env.insert(accum.name, slot);
            }
        }
        let (first, last) = match &l.range {
            Some((first, last)) => (
                self.place(first, env, "a range that reads a loaded value")?,
                self.place(last, env, "a range that reads a loaded value")?,
            ),
            None => (
                0,
                self.place(
                    &l.axis.extent.expression,
                    env,
                    "a size that reads a loaded value",
                )?,
            ),
        };
        let scope = Scope::of(&l.body, env);
        let around = env.get(&l.axis.name).cloned();
        for trip in first..last {
            scope.closed(env);
            let at = Typed::of(Value::whole(trip), Ty::Of(DType::I32));
            env.insert(l.axis.name, Slot::Value(at));
            self.body(&l.body, env, types, walk)?;
        }
        scope.closed(env);
        match around {
            Some(slot) => env.insert(l.axis.name, slot),
            None => env.remove(&l.axis.name),
        };
        Ok(())
    }

    /// What a fold by `accum` holds before its first term.
    fn nothing_folded(&self, accum: &Accum, types: &Types) -> Result<Slot> {
        let Some(start) = accum.op.seed() else {
            return outside(format!(
                "a fold by {} with nothing to start from",
                accum.op.name()
            ));
        };
        let ty = (types.get(&accum.name)).map_or(Ty::Float, |dtype| Ty::Of(*dtype));
        Ok(match accum.op.known() {
            Some(Operation::Maximum) => Slot::Maximum(started(start), ty, 0),
            Some(Operation::Minimum) => Slot::Minimum(started(-start), ty, 0),
            _ => Slot::Value(Typed::of(Value::literal(start), ty)),
        })
    }

    /// What the cell `place` of the buffer under `seed` holds when the kernel starts. A whole number is computed
    /// in a run, so a loaded one is a number the buffer and the cell decide, in the range of its type: one of a
    /// signed type has its sign drawn like the rest of it.
    fn came_in(&self, buffer: u64, place: &[i64], dtype: DType) -> Value {
        if !dtype.is_whole() || self.no_side {
            return self
                .model
                .load(mix(105, &[buffer, self.answers.values]), place);
        }
        self.tested.set(true);
        let seed = mix(105, &[buffer, self.answers.run]);
        let words: Vec<u64> = std::iter::once(seed)
            .chain(place.iter().map(|at| *at as u64))
            .collect();
        let below = match dtype {
            DType::Bool => 2,
            DType::U8 => 256,
            _ => 32768,
        };
        let drawn = mix(102, &words);
        let size = (drawn % below) as i64;
        let negative = dtype.signed() && drawn >> 32 & 1 == 1;
        Value::whole(if negative { -size - 1 } else { size })
    }

    fn load(&mut self, load: &Load, env: &mut Env, types: &Types) -> Result<()> {
        // The buffer in this run.
        let buffer = (self.seed)(load.input);
        let seed = mix(105, &[buffer, self.answers.values]);
        let mut index = Vec::with_capacity(load.index.len());
        let mut index_reads = 0;
        for e in load.index.iter() {
            let at = self.eval(e, env, None)?;
            index_reads = self.reads.join(index_reads, at.reads);
            index.push(at.value);
        }
        let place: Option<Vec<i64>> = index.iter().map(Value::as_whole).collect();
        // A cell holds a value of the type its buffer is declared at. A load that states another type converts
        // what it loaded; with no type declared, the cell is of the type the load states.
        let declared = self.buffers.get(&load.input).copied();
        for (nth, name) in load.names.iter().enumerate() {
            let stated = load.dtype.or(types.get(name).copied());
            let dtype = declared.or(stated).unwrap_or(DType::F32);
            let mut reads = index_reads;
            let value = match &place {
                Some(place) => {
                    let mut place = place.clone();
                    if let Some(last) = place.last_mut() {
                        *last += nth as i64;
                    }
                    let cell = (load.input, place);
                    if self.stores.contains(&load.input) {
                        let known = self.cells.len() as u32 + 1;
                        let number = *self.cells.entry(cell.clone()).or_insert(known);
                        let own = self.reads.set(vec![number]);
                        reads = self.reads.join(reads, own);
                    }
                    match (self.stores.contains(&load.input), self.stored.get(&cell)) {
                        (_, Some(stored)) => *stored,
                        (false, None) => self.came_in(buffer, &cell.1, dtype),
                        (true, None) => {
                            // Ahead of its store: what the kernel stores there, but in the order written, so
                            // what came in, where the cell is on a cycle or leads to one.
                            let value = match self.before.get(&cell) {
                                Some(stored) if !self.marked.contains(&cell) => *stored,
                                _ => self.came_in(buffer, &cell.1, dtype),
                            };
                            self.ahead.insert(cell);
                            value
                        }
                    }
                }
                None if self.stores.contains(&load.input) => {
                    return outside("a load at a loaded index of a buffer the kernel stores");
                }
                None if dtype.is_whole() && !self.no_side => {
                    return outside("a whole number loaded at an index that is no whole number");
                }
                // A cell that a loaded value picks is told by the buffer and that value.
                None => {
                    let mut operands = index.clone();
                    operands.push(Value::whole(nth as i64));
                    self.model.applied(Code(seed, load.input), &operands)
                }
            };
            let mut typed = Typed::of(value, Ty::Of(dtype));
            typed.drawn = dtype.is_whole();
            typed.reads = reads;
            if let Some(stated) = stated.filter(|stated| *stated != dtype) {
                typed = self.converted(typed, stated)?;
            }
            env.insert(*name, Slot::Value(typed));
        }
        Ok(())
    }

    fn store(&mut self, write: &Write, env: &Env) -> Result<()> {
        if write.atomic {
            return outside("a store that adds to its cell");
        }
        let place = self.places(&write.index, env, "a store at a loaded index")?;
        for (nth, name) in write.values.iter().enumerate() {
            let mut place = place.clone();
            if let Some(last) = place.last_mut() {
                *last += nth as i64;
            }
            let cell = (write.output, place);
            let mut stored = self.read(env, name)?;
            // A store rounds to the type its buffer is declared at, written in the body or not.
            if let Some(declared) = self.buffers.get(&write.output) {
                stored = self.converted(stored, *declared)?;
            }
            self.keep(cell, stored.value, stored.reads, false)?;
        }
        Ok(())
    }

    /// What `cell` holds now: what a side now running stored in it, the innermost first, else what the kernel
    /// stored, else what came in.
    fn holds(&self, cell: &Cell) -> Value {
        let sides = self.sides.iter().rev().find_map(|side| side.get(cell));
        match sides.or(self.stored.get(cell)) {
            Some(held) => *held,
            None => {
                let dtype = self.buffers.get(&cell.0).copied();
                self.came_in((self.seed)(cell.0), &cell.1, dtype.unwrap_or(DType::F32))
            }
        }
    }

    /// Stores `value` in `cell`: in the side of a test now running, or for good. `chosen` is a cell a test leaves
    /// as the choice between its sides, which may stand over what the cell held.
    fn keep(&mut self, cell: Cell, value: Value, reads: u32, chosen: bool) -> Result<()> {
        if let Some(side) = self.sides.last_mut() {
            return match side.insert(cell, value).is_some() && !chosen {
                true => outside("a cell stored twice"),
                false => Ok(()),
            };
        }
        let known = self.cells.len() as u32 + 1;
        let number = *self.cells.entry(cell.clone()).or_insert(known);
        self.read_by.insert(number, reads);
        match self.stored.insert(cell, value).is_some() && !chosen {
            true => outside("a cell stored twice"),
            false => Ok(()),
        }
    }

    fn update(&mut self, accum: &Accum, env: &mut Env, types: &Types) -> Result<()> {
        let term = self.computed(&accum.value, env, None)?;
        self.folded(accum, term, env, types)
    }

    /// The term of a sum or a product over a loop at the type the fold is computed at, which is `stated`. A fold of narrow
    /// floats that states none holds f32, so what it holds is no value of the type of its terms. None is computed at a narrow
    /// float type but f16, where all its terms are: any other is converted at every trip, in the order of the trips.
    fn at_fold(&self, term: Typed, stated: Option<DType>) -> Result<Typed> {
        let (Some(stated), Ty::Of(own)) = (stated, term.ty) else {
            return Ok(term);
        };
        match rounds(stated) {
            true if stated == DType::F16 && own == stated => Ok(term),
            true => outside(format!(
                "a fold of {own} converted to {stated} at every trip"
            )),
            false if rounds(own) && !stated.is_whole() => Ok(Typed {
                ty: Ty::Of(stated),
                held: Some(stated),
                collected: None,
                ..term
            }),
            false => Ok(term),
        }
    }

    /// The fold of `accum` with `term` taken in.
    fn folded(&mut self, accum: &Accum, term: Typed, env: &mut Env, types: &Types) -> Result<()> {
        use Operation as O;
        let from = accum.base.unwrap_or(accum.name);
        let stated = types.get(&accum.name).copied();
        // A maximum takes one more operand, and a minimum the same operand negated.
        if let Some(least) = match accum.op.known() {
            Some(O::Maximum) => Some(false),
            Some(O::Minimum) => Some(true),
            _ => None,
        } {
            let signed = |value: Value| if least { value.negated() } else { value };
            let folding = match env.get(&from) {
                Some(Slot::Maximum(..)) => !least,
                Some(Slot::Minimum(..)) => least,
                _ => false,
            };
            let (mut operands, ty, reads) = match folding {
                // The operands so far are taken, and not copied at every trip, where the fold goes on under its
                // own name.
                true => {
                    let held = match from == accum.name {
                        true => env.remove(&from),
                        false => env.get(&from).cloned(),
                    };
                    match held {
                        Some(
                            Slot::Maximum(operands, ty, reads) | Slot::Minimum(operands, ty, reads),
                        ) => (operands, ty, reads),
                        _ => unreachable!("a maximum or a minimum is folding"),
                    }
                }
                false => {
                    let held = self.read(env, &from)?;
                    let mut operands = Operands::default();
                    self.model.joined(&mut operands, &signed(held.value));
                    (operands, held.ty, held.reads)
                }
            };
            self.model.joined(&mut operands, &signed(term.value));
            let (ty, reads) = (
                stated.map_or(ty, Ty::Of),
                self.reads.join(reads, term.reads),
            );
            let slot = if least {
                Slot::Minimum(operands, ty, reads)
            } else {
                Slot::Maximum(operands, ty, reads)
            };
            env.insert(accum.name, slot);
            return Ok(());
        }
        let held = self.read(env, &from)?;
        let term = self.at_fold(term, stated)?;
        // A sum at a type that rounds is one collection, and so is a product.
        let kind = match accum.op.known() {
            Some(O::Add) => Some(Collection::Sum),
            Some(O::Multiply) => Some(Collection::Product),
            _ => None,
        };
        if let (Some(kind), Some(stated)) = (kind, stated.filter(|stated| self.rounds(*stated))) {
            let ty = Ty::Of(stated);
            let (left, right) = (held.part(ty, kind), term.part(ty, kind));
            let exact = match kind {
                Collection::Sum => ended(left.sum(&right))?,
                Collection::Product => ended(self.model.product(&left, &right))?,
            };
            let mut folded = self.rounded(exact, stated, Rounding::Operation(Some((kind, exact))));
            folded.reads = self.reads.join(held.reads, term.reads);
            env.insert(accum.name, Slot::Value(folded));
            return Ok(());
        }
        let value = match accum.op.known() {
            Some(O::Add) => ended(held.value.sum(&term.value))?,
            Some(O::Multiply) => ended(self.model.product(&held.value, &term.value))?,
            _ => {
                let of = [held.value, term.value];
                ended((!of.iter().any(Value::may_be_infinite)).then_some(()))?;
                self.model.applied(Code::of(accum.op.name()), &of)
            }
        };
        let mut folded = Typed::of(value, term.ty);
        folded.drawn = held.drawn || term.drawn;
        folded.reads = self.reads.join(held.reads, term.reads);
        let typed = match stated {
            // A sum holds what its terms are at the type it folds at; a narrower one rounds at every update.
            Some(stated) if exact(stated) || value.is_literal() => {
                self.converted(folded, stated)?
            }
            Some(stated) => return outside(format!("a fold computed at {stated}")),
            None => folded,
        };
        env.insert(accum.name, Slot::Value(typed));
        Ok(())
    }

    /// The value of `sub` at `place`, where `walk` is the recurrence it reads if it is a value of a step.
    fn call(
        &mut self,
        sub: &Arc<Subroutine>,
        place: &[i64],
        walk: Option<&Arc<Subroutine>>,
    ) -> Result<Typed> {
        if let Some(seed) = &sub.seed
            && place.first().is_some_and(|step| *step < 0)
        {
            return match seed {
                Seed::Value(seed) => self.call(seed, &place[1..], None),
                Seed::Number(literal) => self.eval(
                    &Expression::literal(literal.value, literal.dtype),
                    &Env::default(),
                    None,
                ),
            };
        }
        let walk = if sub.seed.is_none() { walk } else { Some(sub) };
        let key = (object(sub), walk.map_or(0, object), place.to_vec());
        if let Some(value) = self.called.get(&key) {
            return Ok(*value);
        }
        let types = self.known.types(&sub.body);
        let mut env = self.sizes.clone();
        for (param, at) in sub.params().into_iter().zip(place) {
            let at = Typed::of(Value::whole(*at), Ty::Of(DType::I32));
            env.insert(param, Slot::Value(at));
        }
        self.body(&sub.body, &mut env, &types, walk)?;
        let value = self.read(&env, &sub.result)?;
        self.called.insert(key, value);
        Ok(value)
    }
}

/// Whether `test` reads a loaded value: a number of this run and no number of the kernel, or a value that is no
/// number at all. A run answers it one way.
fn on_a_loaded_value(test: &Typed) -> bool {
    test.drawn || !test.value.is_literal()
}

/// What a test asks of its two sides: `x > y` is `y < x`, and `x >= y` is `y <= x`.
#[derive(Clone, Copy)]
enum Asked {
    Less,
    Most,
    Equal,
}

/// A test that compares no whole numbers: what it asks, and its two sides.
pub(super) type Test = (u64, super::model::Word, super::model::Word);

/// The answers of a run to the tests that compare no whole numbers.
pub(super) struct Answers {
    run: u64,
    /// The run whose hashes the loaded values take that are no whole numbers. Runs that share them ask the same tests.
    values: u64,
    /// The answers that were settled ahead of the run. Any other test is answered by the run.
    said: BTreeMap<Test, bool>,
    /// The tests that the run met, each with its answer.
    met: std::cell::RefCell<BTreeMap<Test, bool>>,
}

impl Answers {
    /// The answer to a test, from the hashes of its two sides. Equal sides give one answer, and whether two values are equal
    /// does not follow which is on the left. No more is known of such a test: a value that rounds is never compared.
    fn of(&self, asked: Asked, x: &Value, y: &Value) -> bool {
        if x.word == y.word {
            return !matches!(asked, Asked::Less);
        }
        let (first, second) = match asked {
            Asked::Equal if y.word < x.word => (y.word, x.word),
            _ => (x.word, y.word),
        };
        let test = (asked as u64, first, second);
        let answer = self.said.get(&test).copied().unwrap_or_else(|| {
            let words: Vec<u64> = std::iter::once(asked as u64)
                .chain(first)
                .chain(second)
                .collect();
            mix(4000 + self.run, &words).is_multiple_of(2)
        });
        self.met.borrow_mut().insert(test, answer);
        answer
    }
}

/// `op` on whole numbers, as the one evaluator has it: a truth value where it is a comparison.
fn whole_numbers(op: Operation, given: &[Typed]) -> Result<Option<Typed>> {
    let numbers: Option<Vec<i64>> = (given.iter())
        .map(|operand| operand.value.as_whole())
        .collect();
    let Some(numbers) = numbers else {
        return Ok(None);
    };
    let truth = op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr);
    Ok(op.on_whole(&numbers)?.map(|value| match truth {
        true => Typed::of(Value::whole(value), Ty::Of(DType::Bool)),
        false => Typed::whole(value),
    }))
}

/// The value of `op` on the literal `of`, where the laws give it one: zero is the one argument with a rational value
/// for these functions, but for the reciprocal root, which has one at every square.
fn literal_value(model: &Model, op: Operation, of: &Typed) -> Option<Value> {
    use Operation as O;
    if !of.value.is_literal() {
        return None;
    }
    let number = of.value.number;
    match op {
        O::Exp | O::Cos if number == 0.0 => Some(Value::whole(1)),
        O::Exp if number == f64::NEG_INFINITY => Some(Value::whole(0)),
        O::Sin if number == 0.0 => Some(Value::whole(0)),
        O::Rsqrt if number > 0.0 && number.sqrt().powi(2) == number => {
            model.over(&Value::whole(1), &Value::literal(number.sqrt()))
        }
        _ => None,
    }
}
