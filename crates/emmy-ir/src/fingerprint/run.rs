//! A kernel run on the values of the model: every stored cell with what it holds.
//!
//! The run takes the statements as they are given and every trip of every loop. A call is the body of its subroutine
//! at the place it passes, and a recurrence is its step at the step before. What the proofs do not cover is refused
//! by name and never guessed: see [`outside`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::model::{Code, Model, Operands, Value, mix, mixed, started};
use crate::body::{Body, Seed, Subroutine, free_names, ordered_sibling_defs};
use crate::dtype::{DType, promote};
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{CastTarget, Expr, Expression, LitType, Num, apply_binop};
use crate::hash::{WordMap, WordSet};
use crate::statement::*;
use crate::types::value_types;
use crate::{Error, Name, Result};

#[path = "wide.rs"]
mod wide;

#[path = "free.rs"]
mod free;
pub(super) use free::Item;

/// What a run past its limit of statements is refused by.
pub(super) const TOO_LONG: &str = "a run longer than its limit of statements";

/// The answer for a kernel the run does not cover: `what` it met.
fn outside<T>(what: impl AsRef<str>) -> Result<T> {
    Err(Error::NotTold(format!(
        "the fingerprint is not told: {}",
        what.as_ref()
    )))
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
    /// PROTOTYPE. Where it is a whole number of trips kept free: what is known of it ([`free::Span`]), else nought.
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
    numbered: WordMap<Vec<u32>, u32>,
    joined: WordMap<(u32, u32), u32>,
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
    fn own(body: &Body) -> Vec<Name> {
        let crossing = body.escaping_states();
        let own = body
            .defined()
            .iter()
            .filter(|name| !crossing.contains(*name));
        own.copied().collect()
    }

    /// [`Scope::of`] with the names known: those `body` binds for itself, but for what crosses.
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

/// PROTOTYPE. What a run reads off the kernel and not off its values: the same in every run of a key, so it is made
/// once and handed on. By places in memory, which stand while the key is taken.
#[derive(Clone, Default)]
struct Made {
    types: WordMap<usize, Types>,
    waits: WordMap<usize, Waits>,
    own: WordMap<usize, Arc<Vec<Name>>>,
    /// With every trip free: the number each loop takes, and which of its folds no trip moves.
    levels: WordMap<usize, u64>,
    still: WordMap<usize, Vec<bool>>,
    folds: WordMap<usize, Arc<Vec<Accum>>>,
    /// Whether a loop is run over lanes.
    fits: WordMap<usize, bool>,
}

/// What is known of a kernel before a run: the buffers it stores, what a run of the kept cells was told, the types
/// of its values, and [`Made`].
#[derive(Clone)]
struct Known {
    stores: Arc<WordSet<Name>>,
    told: Arc<Kept>,
    types: Types,
    made: Made,
    loads_stored: bool,
}

thread_local! {
    /// The body whose key is being taken, and what is known of it over every cell and over the kept ones.
    static HELD: std::cell::RefCell<(usize, [Option<Known>; 2])> = const { std::cell::RefCell::new((0, [None, None])) };
}

/// `work` with what is known of `body` kept from run to run.
pub(super) fn holding<T>(body: &Body, work: impl FnOnce() -> T) -> T {
    let at = body.stmts().as_ptr() as usize;
    if HELD.with_borrow(|held| held.0 == at) {
        return work();
    }
    HELD.set((at, [None, None]));
    let out = work();
    HELD.set((0, [None, None]));
    out
}

pub(crate) struct Run<'a> {
    model: Model,
    seed: &'a dyn Fn(Name) -> u64,
    /// The buffers the kernel stores to.
    stores: Arc<WordSet<Name>>,
    pub stored: WordMap<Cell, Value>,
    /// What the pass before stored: what a load ahead of the store of its cell reads.
    before: WordMap<Cell, Value>,
    /// The cells of those buffers that this pass loaded before it stored them.
    ahead: WordSet<Cell>,
    /// The sets of stored cells that values were computed from, the number of each such cell, and for each stored
    /// cell the set its value was computed from.
    reads: Reads,
    cells: WordMap<Cell, u32>,
    read_by: WordMap<u32, u32>,
    /// The cells on a cycle of that dependence or leading to one: a load of such a cell is read in the order
    /// written.
    marked: WordSet<Cell>,
    called: WordMap<(usize, usize, Vec<i64>), Typed>,
    /// What each subroutine is at each place, for a run over lanes.
    at_places: WordMap<usize, WordMap<[i64; wide::ARGS], Typed>>,
    /// Whether loops are run over lanes, and whether the kernel loads a buffer that it stores.
    lanes: bool,
    loads_stored: bool,
    /// The types in each subroutine; and for each body, by its place in memory, the statements that have to run in
    /// another order than written for a name read ahead of its binding: the one that runs first, the one that runs
    /// behind it, and the name.
    made: Made,
    /// The stretches of a loop whose tests read its trip alone, by the loop and its range.
    cut: WordMap<(usize, i64, i64), Vec<(i64, i64)>>,
    /// How many statements the run may still take.
    left: u64,
    /// Whether the run met a test that compares no whole numbers, or a loaded whole number: what a run answers one
    /// way only.
    pub tested: std::cell::Cell<bool>,
    /// Which run this is. A run draws its own hash for every load, its own number for every loaded whole number,
    /// and its own answers to the tests that compare no whole numbers.
    run: u64,
    /// Whether the run takes the kept cells alone ([`kept_cells_told`]): the first two and the last two trips of
    /// every loop.
    kept: bool,
    /// The type each buffer is declared at: what a cell holds when it is loaded, and what a store rounds to.
    buffers: &'a super::Buffers,
    /// Whether the run takes no side of a choice on a loaded value: the choice is then a value of its test and of
    /// both its arms, and a comparison of loaded values a value of its two sides. Such a run gives each stored cell
    /// its second hash, which does not follow what a test answered.
    no_side: bool,
    /// The flags the run made, each by its words: a test that is one less a flag is that flag with the arms of
    /// its choice swapped.
    flags: WordSet<super::model::Word>,
    /// What the sides of the tests on loaded values now running have stored: the cells of the innermost side
    /// last. A side stores nothing for good; its test leaves each cell the choice between its two sides.
    sides: Vec<WordMap<Cell, Value>>,
    /// What a run of the kept cells was told of the kernel: the coordinates in digits of its stores and the tests
    /// of the trip of its loops.
    told: Arc<Kept>,
    /// The number each named size of the kernel is in this run.
    sizes: Vec<(Name, i64)>,
    /// The place of each in the table.
    places: Vec<usize>,
    /// How often the run went over the body again for a load ahead of its store.
    pub passes: usize,
    /// PROTOTYPE. What a run that keeps every trip free holds, where this is one.
    pub free: Option<Box<free::Free>>,
}

/// The trips a run of the kept cells takes at each end of a range.
const ENDS: i64 = 2;

/// The most trips a loop takes whole in a run of the kept cells. Two at each end tell an index that is a sum from
/// six trips on, and not at five, so a short loop runs every trip.
const WHOLE: i64 = 8;

/// The most stretches the tests of a loop may cut its range into.
const STRETCHES: usize = 64;

/// The tests of its trip that the loop over `axis` with `body` holds, where the loop may take kept trips: on each
/// stretch of its range where every one of them answers one way, the loop reads its trip as a whole-number sum in
/// an index or nowhere. `others` are the other loops in reach. Else the refusal, by name.
///
/// Two trips at each end of a stretch tell an index that is a sum of the loop variables there, and nothing else.
/// So everything on the trip that is no sum is a test, and the range is cut where one changes its answer: a
/// comparison, a minimum or a maximum, a choice, a quotient, a remainder, an inner range that may be empty. Each
/// test is of a sum of the trip, so its answer changes one way along the range and the cuts are found without
/// running every trip. Refused: a test of what is itself cut by a test, a test that reads another loop, the trip
/// as a number in a value or times itself, more than three loads of a buffer at the trip, and a fold whose term
/// combines two loads of one buffer the way the fold combines its trips, since the kept terms of one load can
/// stand in for those of the other.
fn tests_of_its_trip(body: &Body, axis: Name, others: &HashSet<Name>) -> Result<Vec<Expression>> {
    use Operation as O;
    /// A load at the trip: how often it runs, and its step where it has one.
    type Loaded = (usize, Option<Vec<i64>>);
    const NO_SUM: &str = "kept trips of a loop that reads its trip through what is no sum";
    struct Read<'a> {
        axis: Name,
        others: &'a HashSet<Name>,
        tests: Vec<Expression>,
        /// The loads of each buffer at the trip: how often, and the step each moves by from trip to trip, coordinate
        /// by coordinate, where its index is one sum over the whole range.
        loaded: HashMap<Name, Vec<Loaded>>,
        /// How often a statement read now runs in a trip, as far as that is known, and by how much the trip of the
        /// loop moves the coordinate read: a call hands its argument on.
        times: usize,
        scale: i64,
    }
    impl Read<'_> {
        /// A side of a test: a whole-number sum of the trip that no test cuts and no other loop moves.
        fn side(&self, side: &Expression) -> Result<()> {
            let reads = side.free_vars();
            if reads.iter().any(|name| self.others.contains(name)) {
                return outside("kept trips of a loop with a test that reads two loops");
            }
            let axis = self.axis;
            match crate::expr::affine_form(side, &|name| name == axis) {
                Some((rest, _)) if !rest.free_vars().contains(&axis) => Ok(()),
                _ => outside("kept trips of a loop with a test of what a test cuts"),
            }
        }

        /// What `e` is in the trip between the cuts: nought where it is one value there, one where it is a
        /// whole-number sum with the trip. Its tests are kept.
        fn between(&mut self, e: &Expression) -> Result<u8> {
            if !e.free_vars().contains(&self.axis) {
                return Ok(0);
            }
            let less =
                |x: &Expression, y: &Expression| Expression::binary(O::Less, x.clone(), y.clone());
            match &**e {
                Expr::Var(_) => Ok(1),
                Expr::Cast(_, inner) => self.between(inner),
                Expr::Ternary(test, yes, no) => {
                    self.test(test)?;
                    Ok(self.between(yes)?.max(self.between(no)?))
                }
                Expr::Apply(op, operands) => match (op.known(), &operands[..]) {
                    (Some(O::Less | O::LessEqual | O::Greater | O::GreaterEqual), [x, y]) => {
                        self.side(x)?;
                        self.side(y)?;
                        self.tests.push(e.clone());
                        Ok(0)
                    }
                    // Equal where neither is less: two answers that each change one way.
                    (Some(O::Equal | O::NotEqual), [x, y]) => {
                        self.side(x)?;
                        self.side(y)?;
                        self.tests.extend([less(x, y), less(y, x)]);
                        Ok(0)
                    }
                    (Some(O::LogicalAnd | O::LogicalOr), [x, y]) => {
                        self.test(x)?;
                        self.test(y)?;
                        Ok(0)
                    }
                    (Some(O::Minimum | O::Maximum), [x, y]) => {
                        self.side(x)?;
                        self.side(y)?;
                        self.tests.push(less(x, y));
                        Ok(1)
                    }
                    (Some(O::Where), [test, yes, no]) => {
                        self.test(test)?;
                        Ok(self.between(yes)?.max(self.between(no)?))
                    }
                    (Some(O::Divide | O::FloorDivide | O::TruncDivide), [x, by])
                        if !by.free_vars().contains(&self.axis) =>
                    {
                        self.side(x)?;
                        self.tests.push(e.clone());
                        Ok(0)
                    }
                    // A remainder is its dividend less whole blocks, as many as the quotient says.
                    (Some(op @ (O::Remainder | O::Mod | O::Fmod)), [x, by])
                        if !by.free_vars().contains(&self.axis) =>
                    {
                        self.side(x)?;
                        let quotient = match op {
                            O::Fmod => O::TruncDivide,
                            _ => O::FloorDivide,
                        };
                        self.tests
                            .push(Expression::binary(quotient, x.clone(), by.clone()));
                        Ok(1)
                    }
                    (Some(O::Add | O::Sum | O::Subtract | O::Sub | O::Negative), _) => {
                        let mut most = 0;
                        for operand in operands.iter() {
                            most = most.max(self.between(operand)?);
                        }
                        Ok(most)
                    }
                    (Some(O::Multiply | O::Prod), _) => {
                        let mut all = 0;
                        for operand in operands.iter() {
                            all += self.between(operand)?;
                        }
                        // A product of the trip and another loop in reach is a sum of neither.
                        let other = |operand: &Expression| {
                            let reads = operand.free_vars();
                            reads.iter().any(|name| self.others.contains(name))
                        };
                        match all {
                            0 => Ok(0),
                            1 if operands.iter().any(other) => outside(
                                "kept trips of a loop with a product of two loops in an index",
                            ),
                            1 => Ok(1),
                            _ => outside(NO_SUM),
                        }
                    }
                    _ => outside(NO_SUM),
                },
                _ => outside(NO_SUM),
            }
        }

        /// A condition: where it reads the trip, it is a test of it.
        fn test(&mut self, test: &Expression) -> Result<()> {
            match self.between(test)? {
                0 => Ok(()),
                _ => outside("kept trips of a loop whose trip is a number in a value or a test"),
            }
        }

        /// A place: an index or an end of a range, a whole-number sum with the trip between the cuts.
        fn place(&mut self, place: &Expression) -> Result<bool> {
            self.between(place)?;
            Ok(place.free_vars().contains(&self.axis))
        }

        /// The step a load at `index` moves by with the trip: of each coordinate, how far. `None` where a test
        /// cuts a coordinate, so that it is no one sum over the range.
        fn step(&self, index: &[Expression]) -> Option<Vec<i64>> {
            let axis = self.axis;
            let mut step = Vec::with_capacity(index.len());
            for coordinate in index {
                let (rest, by) = crate::expr::affine_form(coordinate, &|name| name == axis)?;
                if rest.free_vars().contains(&axis) {
                    return None;
                }
                step.push(self.scale * by.get(&axis).copied().unwrap_or(0));
            }
            Some(step)
        }

        fn body(&mut self, body: &Body) -> Result<()> {
            for stmt in body.stmts() {
                match &**stmt {
                    Statement::Load(load) => {
                        for index in load.index.iter() {
                            self.place(index)?;
                        }
                        // A load that stands still along the trip is a load of its buffer by a step of nought:
                        // beside one that moves, the two move by different steps.
                        let load = (self.times * load.names.len(), self.step(&load.index));
                        self.loaded.entry(load_buffer(stmt)).or_default().push(load);
                    }
                    Statement::Write(write) => {
                        for index in write.index.iter() {
                            self.place(index)?;
                        }
                    }
                    Statement::Call(call) => {
                        // A subroutine called at the trip reads it as its own parameter, and holds no test of it.
                        // Its loads count at every call of it.
                        for (at, arg) in call.args.iter().enumerate() {
                            if !arg.free_vars().contains(&self.axis) {
                                continue;
                            }
                            self.side(arg)?;
                            let axis = self.axis;
                            let by = crate::expr::affine_form(arg, &|name| name == axis)
                                .and_then(|(_, by)| by.get(&axis).copied())
                                .unwrap_or(0);
                            let sub = &call.target.0;
                            let Some(param) = sub.params().get(at).copied() else {
                                return outside(
                                    "kept trips of a loop that steps a recurrence by its trip",
                                );
                            };
                            let mut within = Read {
                                axis: param,
                                others: self.others,
                                tests: Vec::new(),
                                loaded: std::mem::take(&mut self.loaded),
                                times: self.times,
                                scale: self.scale * by,
                            };
                            within.body(&sub.body)?;
                            if !within.tests.is_empty() {
                                return outside(
                                    "kept trips of a loop whose subroutine tests the trip",
                                );
                            }
                            self.loaded = within.loaded;
                        }
                    }
                    Statement::Loop(inner) => {
                        // An inner range that follows the trip is empty on one side of a cut.
                        let ends = match &inner.range {
                            Some((first, last)) => vec![first.clone(), last.clone()],
                            None => vec![Expression::int(0), inner.axis.extent.expression.clone()],
                        };
                        if self.place(&ends[0])? | self.place(&ends[1])? {
                            self.side(&ends[0])?;
                            self.side(&ends[1])?;
                            let nonempty =
                                Expression::binary(O::Less, ends[0].clone(), ends[1].clone());
                            self.tests.push(nonempty);
                            // Its own test would be cut at a place that slides with this trip: the kept trips of
                            // this loop can all lie on one side of it.
                            let mut others = self.others.clone();
                            others.remove(&inner.axis.name);
                            others.insert(self.axis);
                            let own = tests_of_its_trip(&inner.body, inner.axis.name, &others)?;
                            if !own.is_empty() {
                                return outside(
                                    "kept trips of a loop around a range that follows a kept loop, with a test of \
                                     its own",
                                );
                            }
                        }
                        // A short inner loop runs every trip, each a load; one that keeps its own trips is one
                        // operand that may be turned, so its loads count twice.
                        let trips = inner
                            .axis
                            .extent
                            .as_static()
                            .filter(|_| inner.range.is_none());
                        let times = match trips {
                            Some(trips) if trips <= WHOLE => trips.max(1) as usize,
                            _ => 2,
                        };
                        let around = self.times;
                        self.times = around * times;
                        let told = self.body(&inner.body);
                        self.times = around;
                        told?;
                    }
                    other => {
                        let mut names = other.deps();
                        let mut own: Vec<Name> = Vec::new();
                        for expression in other.own_expressions() {
                            if self.between(&expression)? != 0 {
                                return outside(
                                    "kept trips of a loop whose trip is a number in a value or a test",
                                );
                            }
                            own.extend(expression.free_vars());
                        }
                        names.extend(own.iter().copied());
                        if names.contains(&self.axis) && !own.contains(&self.axis) {
                            return outside(
                                "kept trips of a loop whose trip is a number in a value or a test",
                            );
                        }
                        for inner in other.nested() {
                            self.body(&inner)?;
                        }
                    }
                }
            }
            Ok(())
        }
    }
    let mut found = Read {
        axis,
        others,
        tests: Vec::new(),
        loaded: HashMap::new(),
        times: 1,
        scale: 1,
    };
    found.body(body)?;
    // Loads of one buffer that all move by one step are told by two trips, however many they are. More than three
    // that move by different steps are more than four kept trips tell.
    for loads in found.loaded.values() {
        let many = loads.iter().map(|(times, _)| times).sum::<usize>() > 3;
        let one_step = loads
            .iter()
            .all(|(_, step)| step.is_some() && *step == loads[0].1);
        if !one_step {
            super::probe::by_steps();
        }
        if many && !one_step {
            return outside(
                "kept trips of a loop that loads one buffer at its trip more than three times, by different steps",
            );
        }
    }
    Ok(found.tests)
}

/// What a run of the kept cells was told of a kernel before it started: the coordinates in digits of each store,
/// and the tests of its trip of each loop, both by the statement's place in memory.
#[derive(Default)]
struct Kept {
    digits: HashMap<usize, Vec<Digits>>,
    cuts: HashMap<usize, Vec<Expression>>,
}

/// Whether the kept cells of `body` are what the first two and the last two trips of each of its loops store, and
/// a fold over those trips is the fold of its kept trips: else the refusal, by name.
///
/// The kept cells of a buffer are the corners of the cells stored in it and the cells one apart from a corner. On
/// a box that one statement stores, at an index with one loop a coordinate, those are the first two and the last
/// two along each coordinate. Every other shape is refused here and not sampled: several statements that store
/// one buffer, a range that follows an outer loop, an index that is no one loop a coordinate, a store under a
/// test. A kept cell that loads a cell the kernel stores asks for that cell, kept or not, which this run does not
/// compute, so that is refused too. A fold takes the first two and the last two trips of its range where no
/// other statement of its loop reads it: a value carried from trip to trip is no fold of its trips.
fn kept_cells_told(body: &Body, stores: &HashSet<Name>) -> Result<Kept> {
    /// A loop around a store: its coordinate, and the count of its trips where it starts at nought and the count
    /// is a number.
    type Around = (Name, Option<i64>);
    const NOT_ONE: &str = "kept cells of a store at an index that is not one loop a coordinate";
    struct Told<'a> {
        stores: &'a HashSet<Name>,
        written: HashSet<Name>,
        subs: HashSet<usize>,
        kept: Kept,
        /// The loops around the statement read, each with whether it runs every trip.
        around: Vec<(Name, bool)>,
    }
    impl Told<'_> {
        fn body(&mut self, body: &Body, loops: &mut Vec<Around>, tested: bool) -> Result<()> {
            for stmt in body.stmts() {
                match &**stmt {
                    Statement::Load(load) if self.stores.contains(&load.input) => {
                        return outside("kept cells that load a cell the kernel stores");
                    }
                    Statement::Write(write) => self.store(write, loops, tested)?,
                    Statement::Loop(l) => self.nest(l, loops, tested)?,
                    Statement::Cond(cond) => {
                        self.body(&cond.body, loops, true)?;
                        self.body(&cond.else_body, loops, true)?;
                    }
                    Statement::Call(call) => self.sub(&call.target.0)?,
                    _ => {}
                }
            }
            Ok(())
        }

        fn store(&mut self, write: &Write, loops: &[Around], tested: bool) -> Result<()> {
            if tested {
                return outside("kept cells of a store under a test");
            }
            if write.values.len() != 1 {
                return outside("kept cells of a store of several values");
            }
            if !self.written.insert(write.output) {
                return outside("kept cells of a buffer that several statements store");
            }
            // One loop a coordinate, one trip apart from cell to cell: the box of the loops is the box of the cells.
            // Or a coordinate in the digits of several loops, each a whole block of the one before: its cells are
            // one range too, and the store keeps the two at each end of it ([`Digits`]).
            let looped = |name: Name| loops.iter().any(|(held, _)| *held == name);
            let trips = |name: Name| {
                let around = loops.iter().find(|(held, _)| *held == name);
                around.and_then(|(_, trips)| *trips)
            };
            let mut taken: HashSet<Name> = HashSet::new();
            let mut digits: Vec<Digits> = Vec::new();
            for at in write.index.iter() {
                let Some((_, held)) = crate::expr::affine_form(at, &looped) else {
                    return outside(
                        "kept cells of a store at an index that is no sum of its loops",
                    );
                };
                let mut own: Vec<(Name, i64)> =
                    held.into_iter().filter(|(_, by)| *by != 0).collect();
                if !own.iter().all(|(name, _)| taken.insert(*name)) {
                    return outside(NOT_ONE);
                }
                match own[..] {
                    [] => {}
                    [(_, by)] if by.abs() == 1 => {}
                    [_] => return outside(NOT_ONE),
                    _ => {
                        own.sort_by_key(|(_, by)| *by);
                        let mut block = 1;
                        for (name, by) in &own {
                            let Some(count) = trips(*name).filter(|_| *by == block) else {
                                return outside(NOT_ONE);
                            };
                            block *= count;
                        }
                        digits.push((own, block));
                    }
                }
            }
            if taken.len() != loops.len() {
                return outside(NOT_ONE);
            }
            if !digits.is_empty() {
                self.kept
                    .digits
                    .insert(write as *const Write as usize, digits);
            }
            Ok(())
        }

        fn nest(&mut self, l: &Loop, loops: &mut Vec<Around>, tested: bool) -> Result<()> {
            let axis = l.axis.name;
            // A loop that may take more trips than it runs whole is cut at the tests of its trip, or refused. A
            // loop around it that runs every trip is one number at a time, and no second loop of a test.
            let trips = l.axis.extent.as_static();
            let short = l.range.is_none() && trips.is_some_and(|trips| trips <= WHOLE);
            if !short {
                let sampled = self.around.iter().filter(|(_, short)| !short);
                let mut others: HashSet<Name> = sampled.map(|(name, _)| *name).collect();
                others.extend(l.body.axis_names().iter().copied());
                let tests = tests_of_its_trip(&l.body, axis, &others)?;
                self.kept.cuts.insert(l as *const Loop as usize, tests);
            }
            self.around.push((axis, short));
            let told = self.inside(l, loops, tested);
            self.around.pop();
            told
        }

        fn inside(&mut self, l: &Loop, loops: &mut Vec<Around>, tested: bool) -> Result<()> {
            let axis = l.axis.name;
            let folded = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Accum(a) if a.axes.is_empty() || a.axes.contains(&axis));
            if l.body.writes().is_empty() {
                if crate::normalize::reads_a_fold_of(&l.body, axis) {
                    return outside(
                        "kept trips of a fold that another statement of its loop reads",
                    );
                }
                return self.body(&l.body, loops, tested);
            }
            let ends = match &l.range {
                Some((first, last)) => vec![first.clone(), last.clone()],
                None => vec![l.axis.extent.expression.clone()],
            };
            let follows = |name: &Name| loops.iter().any(|(held, _)| held == name);
            if (ends.iter()).any(|end| end.free_vars().iter().any(follows)) {
                return outside("kept cells of a store in a range that follows an outer loop");
            }
            if l.body.iter_stmts().iter().any(folded) {
                return outside("kept cells of a loop that stores and folds");
            }
            let count = match l.range {
                None => l.axis.extent.as_static(),
                Some(_) => None,
            };
            loops.push((axis, count));
            let told = self.body(&l.body, loops, tested);
            loops.pop();
            told
        }

        fn sub(&mut self, sub: &Arc<Subroutine>) -> Result<()> {
            if !self.subs.insert(object(sub)) {
                return Ok(());
            }
            let around = std::mem::take(&mut self.around);
            let told = self.body(&sub.body, &mut Vec::new(), false);
            self.around = around;
            told?;
            match &sub.seed {
                Some(Seed::Value(seed)) => self.sub(seed),
                _ => Ok(()),
            }
        }
    }
    let mut told = Told {
        stores,
        written: HashSet::new(),
        subs: HashSet::new(),
        kept: Kept::default(),
        around: Vec::new(),
    };
    told.body(body, &mut Vec::new(), false)?;
    Ok(told.kept)
}

/// The buffer a load statement loads.
fn load_buffer(stmt: &Arc<Statement>) -> Name {
    match &**stmt {
        Statement::Load(load) => load.input,
        _ => unreachable!("a load"),
    }
}

/// The folds over the loop `l`: one update of each accumulator its trips carry.
pub(super) fn folds_over(l: &Loop) -> Vec<Accum> {
    let mut out: Vec<Accum> = Vec::new();
    for stmt in l.body.iter_stmts() {
        if let Statement::Accum(accum) = &*stmt
            && (accum.axes.is_empty() || accum.axes.contains(&l.axis.name))
            && !out.iter().any(|held| held.name == accum.name)
        {
            out.push(accum.clone());
        }
    }
    out
}

/// A coordinate of a store that several loops give in digits: each loop with the cells one trip of it is apart,
/// and the count of cells along the coordinate. The loops take their kept trips, which reach more cells than the
/// two at each end of the coordinate, so the store keeps those alone.
type Digits = (Vec<(Name, i64)>, i64);

impl Known {
    fn of(body: &Body, kept: bool) -> Result<Known> {
        let stores: HashSet<Name> = (body.writes().iter())
            .filter_map(|held| match &**held.stmt() {
                Statement::Write(write) => Some(write.output),
                _ => None,
            })
            .collect();
        let told = match kept {
            true => kept_cells_told(body, &stores)?,
            false => Kept::default(),
        };
        let loads_stored = super::buffers_met(body, false)
            .iter()
            .any(|name| stores.contains(name));
        Ok(Known {
            loads_stored,
            stores: Arc::new(stores.into_iter().collect()),
            told: Arc::new(told),
            types: Arc::new(value_types(body)),
            made: Made::default(),
        })
    }
}

impl<'a> Run<'a> {
    /// The names `body` binds for itself, but for what crosses.
    fn own(&mut self, body: &Body) -> Arc<Vec<Name>> {
        let own = self.made.own.entry(body.stmts().as_ptr() as usize);
        own.or_insert_with(|| Arc::new(Scope::own(body))).clone()
    }

    pub fn of(
        kernel: super::Kernel<'a>,
        seed: &'a dyn Fn(Name) -> u64,
        run: u64,
        no_side: bool,
    ) -> Result<Run<'a>> {
        let (body, limit) = (kernel.body, kernel.limit);
        let kept = kernel.cells == super::Cells::Kept;
        let at = body.stmts().as_ptr() as usize;
        let held = HELD.with_borrow(|held| match held.0 == at {
            true => held.1[usize::from(kept)].clone(),
            false => None,
        });
        let known = match held {
            Some(known) => known,
            None => Known::of(body, kept)?,
        };
        let Known {
            stores,
            told,
            types,
            made,
            loads_stored,
        } = known;
        let mut run = Run {
            model: Model::default(),
            seed,
            stores,
            stored: WordMap::default(),
            before: WordMap::default(),
            ahead: WordSet::default(),
            reads: Reads::default(),
            cells: WordMap::default(),
            read_by: WordMap::default(),
            marked: WordSet::default(),
            called: WordMap::default(),
            made,
            at_places: WordMap::default(),
            // Lanes keep no record of the stored cells a value was computed from.
            lanes: super::probe::settings().lanes && !loads_stored,
            loads_stored,
            cut: WordMap::default(),
            left: limit,
            tested: std::cell::Cell::new(false),
            run,
            kept,
            buffers: kernel.buffers,
            no_side,
            flags: WordSet::default(),
            sides: Vec::new(),
            told,
            places: kernel.places.iter().map(|(_, place)| *place).collect(),
            sizes: (kernel.places.iter())
                .map(|(size, place)| {
                    let row = super::sizes::RUNS[run as usize % super::sizes::RUNS.len()];
                    (*size, row[*place])
                })
                .collect(),
            passes: 0,
            free: None,
        };
        // What the next run of this key need not ask of the kernel again.
        let hold = |run: &mut Run, types: Types| {
            let known = Known {
                stores: run.stores.clone(),
                told: run.told.clone(),
                types,
                made: std::mem::take(&mut run.made),
                loads_stored,
            };
            HELD.with_borrow_mut(|held| {
                if held.0 == at {
                    held.1[usize::from(kept)] = Some(known);
                }
            });
        };
        if kernel.cells == super::Cells::Free {
            run.free = Some(Box::default());
            run.lanes = false;
            let mut env = match super::probe::settings().free_sizes {
                true => run.free_sizes(kernel.places),
                false => run.told_sizes(),
            };
            run.body(body, &mut env, &types, None)?;
            run.free_told()?;
            hold(&mut run, types);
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
            run.body(body, &mut run.sized(), &types, None)?;
            run.ahead.retain(|cell| run.stored.contains_key(cell));
            let settled = !run.ahead.is_empty()
                && (run.stored.iter()).all(|(cell, value)| {
                    run.before
                        .get(cell)
                        .is_some_and(|before| before.word == value.word)
                });
            if run.ahead.is_empty() || settled {
                hold(&mut run, types);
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
            run.passes = passes;
            if passes > run.ahead.len() + 2 {
                return outside("stored cells that do not settle");
            }
            run.before = std::mem::take(&mut run.stored);
            run.ahead.clear();
            run.called.clear();
        }
    }

    /// How many of its `limit` statements the run took.
    pub fn statements(&self, limit: u64) -> u64 {
        limit - self.left
    }

    /// The names a body starts with: each named size at its number in this run. A size is a whole number of the
    /// input, known as a trip of a loop is, so a test of it is computed and is no choice.
    fn sized(&self) -> Env {
        let held = |(size, number): &(Name, i64)| {
            let typed = Typed::of(Value::whole(*number), Ty::Of(DType::I64));
            (*size, Slot::Value(typed))
        };
        self.sizes.iter().map(held).collect()
    }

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
    /// equals nought ([`answered`]).
    fn truth(&self, test: &Typed) -> Result<bool> {
        Ok(match test.value.is_literal() {
            true => test.value.number != 0.0,
            false => {
                self.tested.set(true);
                !answered(self.run, Asked::Equal, &test.value, &Value::whole(0))
            }
        })
    }

    /// Whether an operation at `dtype` is the exact one and then a rounding to it. A narrow whole type wraps, which
    /// is computed where its operands are numbers; where the run takes no side they are none, and the wrap is a
    /// rounding like any other: a sum at such a type is one collection, wrapped once.
    fn rounds(&self, dtype: DType) -> bool {
        rounds(dtype) || (self.no_side && dtype.is_whole())
    }

    /// The choice by `test` between `yes` and `no` where the run takes no side: `no` and, as often as the test
    /// holds, what `yes` is more. With the test a flag that is the choice by the laws of a sum and a product, so
    /// equal arms are that arm, and what both arms share stands outside.
    fn chosen(&mut self, test: &Typed, yes: Typed, no: Typed) -> Result<Typed> {
        self.tested.set(true);
        let (mut yes, mut no) = (yes, no);
        let held: Vec<DType> = [yes.ty, no.ty]
            .iter()
            .filter_map(|ty| match ty {
                Ty::Of(d) => Some(*d),
                _ => None,
            })
            .collect();
        if !held.is_empty() {
            let mut held = held;
            if held.iter().all(|d| d.is_whole()) && (yes.ty == Ty::Float || no.ty == Ty::Float) {
                held.push(DType::F32);
            }
            // Between two whole numbers the choice is one too.
            let whole = self.free.is_some() && held.iter().all(|d| d.is_whole());
            let ty = promote(whole.then_some(Operation::Where), &held);
            yes = self.converted(yes, ty)?;
            no = self.converted(no, ty)?;
        }
        let test_value = self.flag(test);
        let value = self.pick(&test_value, &yes.value, &no.value);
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

    /// The test as a value that is one or nought.
    fn flag(&mut self, test: &Typed) -> Value {
        match test.ty {
            Ty::Of(DType::Bool) => test.value,
            _ => {
                let known = Value::whole(1).minus(&test.value).word;
                if self.flags.contains(&test.value.word) || self.flags.contains(&known) {
                    return test.value;
                }
                let mut sides = [test.value, Value::whole(0)];
                sides.sort_by_key(|side| side.word);
                let equal = self.model.applied(Code::of("equal"), &sides);
                self.flags.insert(equal.word);
                Value::whole(1).minus(&equal)
            }
        }
    }

    /// The choice by a flag, or by one less a flag with the arms swapped.
    fn pick(&mut self, test: &Value, yes: &Value, no: &Value) -> Value {
        let opposite = Value::whole(1).minus(test);
        let (flag, yes, no) = match self.flags.contains(&opposite.word) {
            true => (opposite, no, yes),
            false => (*test, yes, no),
        };
        no.plus(&self.model.times(&flag, &yes.minus(no)))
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
        if typed.value.is_literal() {
            return match to.holds(typed.value.number) {
                // A number of the sizes stays one.
                true => Ok(Typed {
                    trip: if to.is_whole() { typed.trip } else { 0 },
                    ..Typed::of(typed.value, Ty::Of(to))
                }),
                false => outside(format!("a number that {to} does not hold")),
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
            true => Ok(self.rounded(typed.value, to, None)),
            false => outside(format!("a conversion from {from} to {to}")),
        }
    }

    /// The value of `e`. `top` is the type its statement says, where it is the whole value of one: an `f16`
    /// operation computes at that type then.
    fn eval(&mut self, e: &Expression, env: &Env, top: Option<DType>) -> Result<Typed> {
        match &**e {
            Expr::Var(name) => self.read(env, name),
            Expr::Literal(literal) => match literal.value {
                Num::Int(value) => Ok(Typed::whole(value)),
                Num::Bool(value) => Ok(Typed::of(Value::whole(value.into()), Ty::Of(DType::Bool))),
                Num::Float(value) if value.is_finite() => {
                    Ok(Typed::of(Value::literal(value), Ty::Float))
                }
                Num::Float(_) => outside("a spelled infinity"),
            },
            Expr::Ternary(test, yes, no) => {
                let test = self.eval(test, env, None)?;
                if self.no_side && on_a_loaded_value(&test) {
                    let yes = self.eval(yes, env, top)?;
                    let no = self.eval(no, env, top)?;
                    return self.chosen(&test, yes, no);
                }
                let taken = if self.truth(&test)? { yes } else { no };
                let mut out = self.eval(taken, env, top)?;
                out.drawn |= test.drawn || !test.value.is_literal();
                out.reads = self.reads.join(out.reads, test.reads);
                Ok(out)
            }
            Expr::Cast(target, inner) => {
                let inner = self.eval(inner, env, None)?;
                self.cast(target, inner)
            }
            Expr::Apply(op, operands) => self.applied(op, operands, env, top),
            Expr::Builtin(_) => outside("a built-in of a launched kernel"),
            Expr::FlatIndex(..) => outside("a flat index"),
        }
    }

    fn cast(&self, target: &CastTarget, inner: Typed) -> Result<Typed> {
        let Some(to) = cast_dtype(target) else {
            return outside(format!("a cast to {target}"));
        };
        match inner.value.is_literal() && to.is_whole() && !inner.ty.is_whole() {
            true => Ok(Typed::of(
                Value::whole(to.wrapped(inner.value.number.trunc() as i64)),
                Ty::Of(to),
            )),
            false => self.converted(inner, to),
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
            let test = self.eval(&operands[0], env, None)?;
            if self.no_side && on_a_loaded_value(&test) {
                let yes = self.eval(&operands[1], env, top)?;
                let no = self.eval(&operands[2], env, top)?;
                return self.chosen(&test, yes, no);
            }
            let taken = if self.truth(&test)? { 1 } else { 2 };
            let mut out = self.eval(&operands[taken], env, top)?;
            out.drawn |= test.drawn || !test.value.is_literal();
            out.reads = self.reads.join(out.reads, test.reads);
            return Ok(out);
        }
        let mut given = Vec::with_capacity(operands.len());
        for operand in operands {
            given.push(self.eval(operand, env, None)?);
        }
        let mut out = self.operated(op, known, &given, top)?;
        out.drawn |= given.iter().any(|operand| operand.drawn);
        for operand in &given {
            out.reads = self.reads.join(out.reads, operand.reads);
        }
        Ok(out)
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
            && let Some(out) = self.on_trips(op, given)?
        {
            return Ok(out);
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
            let sized = given.iter().any(|operand| operand.trip != 0);
            let out = match (out.ty, out.value.as_whole()) {
                (Ty::Whole, Some(number)) if !held.is_empty() => {
                    // The whole type its operands have in common: a quotient of whole numbers is one too.
                    let dtype = promote(Some(O::Add), &held);
                    Typed::of(Value::whole(dtype.wrapped(number)), Ty::Of(dtype))
                }
                _ => out,
            };
            return Ok(if sized { self.of_sizes(out) } else { out });
        }
        let value = |at: usize| given[at].value;
        let run = self.run;
        let model = &mut self.model;
        let out = match known {
            Some(O::Add | O::Sum) => {
                (given.iter().skip(1)).fold(value(0), |sum, term| sum.plus(&term.value))
            }
            Some(O::Subtract | O::Sub) if given.len() == 2 => value(0).minus(&value(1)),
            Some(O::Negative) if given.len() == 1 => value(0).negated(),
            Some(O::Multiply | O::Prod) => (given.iter().skip(1))
                .fold(value(0), |product, factor| {
                    model.times(&product, &factor.value)
                }),
            Some(O::Square) if given.len() == 1 => model.times(&value(0), &value(0)),
            Some(O::Maximum) => {
                (given.iter().skip(1)).fold(value(0), |most, other| model.join(&most, &other.value))
            }
            // A minimum is the maximum through a minus.
            Some(O::Minimum) => (given.iter().skip(1))
                .fold(value(0).negated(), |most, other| {
                    model.join(&most, &other.value.negated())
                })
                .negated(),
            Some(O::Divide | O::TrueDivide) if given.len() == 2 && !whole => {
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
                        O::Less => told("less", value(0), value(1)),
                        O::Greater => told("less", value(1), value(0)),
                        O::LessEqual if whole => one.minus(&told("less", value(1), value(0))),
                        O::GreaterEqual if whole => one.minus(&told("less", value(0), value(1))),
                        O::LessEqual => told("most", value(0), value(1)),
                        O::GreaterEqual => told("most", value(1), value(0)),
                        O::Equal | O::NotEqual => {
                            let mut sides = [value(0), value(1)];
                            sides.sort_by_key(|side| side.word);
                            let equal = told("equal", sides[0], sides[1]);
                            match op {
                                O::Equal => equal,
                                _ => one.minus(&equal),
                            }
                        }
                        O::LogicalAnd => model.times(&value(0), &value(1)),
                        _ => {
                            let both = model.times(&value(0), &value(1));
                            value(0).plus(&value(1)).minus(&both)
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
                    (false, O::Less) => answered(run, Asked::Less, &value(0), &value(1)),
                    (false, O::Greater) => answered(run, Asked::Less, &value(1), &value(0)),
                    (false, O::LessEqual) => answered(run, Asked::Most, &value(0), &value(1)),
                    (false, O::GreaterEqual) => answered(run, Asked::Most, &value(1), &value(0)),
                    (false, O::Equal) => answered(run, Asked::Equal, &value(0), &value(1)),
                    (false, O::NotEqual) => !answered(run, Asked::Equal, &value(0), &value(1)),
                    (false, _) => {
                        let holds = |at: usize| match value(at).is_literal() {
                            true => value(at).number != 0.0,
                            false => !answered(run, Asked::Equal, &value(at), &Value::whole(0)),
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
        // The type the operands give it, as the promotion of types has it.
        let mut held: Vec<DType> = (given.iter())
            .filter_map(|operand| match operand.ty {
                Ty::Of(dtype) => Some(dtype),
                _ => None,
            })
            .collect();
        if held.is_empty() {
            let ty = match whole && known.is_some_and(|op| op.info().integer) {
                true => Ty::Whole,
                false => Ty::Float,
            };
            return Ok(Typed::of(out, ty));
        }
        if held.iter().all(|dtype| dtype.is_whole())
            && given.iter().any(|operand| operand.ty == Ty::Float)
        {
            held.push(DType::F32);
        }
        if held.iter().all(|dtype| *dtype == DType::Bool)
            && given.iter().any(|operand| operand.ty == Ty::Whole)
        {
            held.push(DType::I32);
        }
        let mut dtype = promote(known, &held);
        if dtype == DType::F16 && top.is_some_and(|top| top != DType::F16) {
            dtype = top.expect("a stated type");
        }
        let ty = Ty::Of(dtype);
        // An operation that picks one of its operands or turns its sign rounds nothing, and neither does one at a
        // type that holds what the laws compute with.
        let exact_here = matches!(
            known,
            Some(O::Maximum | O::Minimum | O::Negative | O::Abs | O::Absolute | O::Fabs)
        ) || known.is_some_and(|op| op.info().selecting);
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
            Some(O::Add | O::Sum) => Some((
                Collection::Sum,
                (1..given.len()).fold(part(0, Collection::Sum), |sum, at| {
                    sum.plus(&part(at, Collection::Sum))
                }),
            )),
            Some(O::Subtract | O::Sub) if given.len() == 2 => Some((
                Collection::Sum,
                part(0, Collection::Sum).minus(&part(1, Collection::Sum)),
            )),
            Some(O::Multiply | O::Prod) => Some((
                Collection::Product,
                (1..given.len()).fold(part(0, Collection::Product), |product, at| {
                    self.model.times(&product, &part(at, Collection::Product))
                }),
            )),
            Some(O::Square) if given.len() == 1 => {
                let factor = part(0, Collection::Product);
                Some((Collection::Product, self.model.times(&factor, &factor)))
            }
            _ => None,
        };
        Ok(self.rounded(collected.map_or(out, |(_, exact)| exact), dtype, collected))
    }

    /// `exact` rounded to `dtype`, where `collected` says the sum or the product it is, if it is one.
    fn rounded(&self, exact: Value, dtype: DType, collected: Option<(Collection, Value)>) -> Typed {
        if exact.is_literal() {
            return Typed::of(exact, Ty::Of(dtype));
        }
        let code = rounding(dtype);
        Typed {
            value: self.model.applied(code, &[exact]),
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
        }
        Ok(())
    }

    /// The order to run the statements of `body` in, where it is not the one written. A name that one statement of
    /// a body binds is that value wherever it is read, so a statement that reads it runs behind the one that binds
    /// it. A name bound more than once, or one that holds a value where the body starts, is read where it stands.
    fn order(&mut self, body: &Body, env: &Env) -> Result<Option<Vec<usize>>> {
        let stmts = body.stmts();
        let waits = (self.made.waits.entry(stmts.as_ptr() as usize))
            .or_insert_with(|| {
                let mut binders: WordMap<Name, Vec<usize>> = WordMap::default();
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
                        self.sides.push(WordMap::default());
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
                        let chosen = self.pick(&flag, &yes, &no);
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
                let scope = Scope::over(&self.own(taken), env);
                self.body(taken, env, types, walk)?;
                scope.closed(env);
            }
            Statement::Load(load) => self.load(load, env, types)?,
            Statement::Assign(Assign { name, value, .. })
            | Statement::Let(Let { name, value, .. }) => {
                let stated = types.get(name).copied();
                let mut typed = self.eval(value, env, stated)?;
                if let Some(stated) = stated {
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
                let identity = init.identity.0;
                if !identity.is_finite() {
                    return outside("a spelled infinity");
                }
                let typed = Typed::of(Value::literal(identity), Ty::Of(init.dtype));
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
        if l.axis.window.is_some() {
            return outside("a loop over a window");
        }
        if self.lanes
            && walk.is_none()
            && self.sides.is_empty()
            && self.over_lanes(l, env, types)?
        {
            return Ok(());
        }
        // A loop that seeds starts every reduction that escapes its body, each from what folding nothing gives.
        if l.seed {
            let started_here = l.body.escaping_states();
            for held in l.body.accums() {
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
        let scope = Scope::over(&self.own(&l.body), env);
        let around = env.get(&l.axis.name).cloned();
        let trip = |run: &mut Self, env: &mut Env, trip: i64| {
            scope.closed(env);
            let at = Typed::of(Value::whole(trip), Ty::Of(DType::I32));
            env.insert(l.axis.name, Slot::Value(at));
            run.body(&l.body, env, types, walk)
        };
        match self.kept && last - first > WHOLE {
            false => {
                for at in first..last {
                    trip(self, env, at)?;
                }
            }
            // The kept trips: of each stretch of the range that no test of the trip cuts, its first two and its
            // last two, and every trip of a short one. What the loop folds over a long stretch is folded from
            // nothing and marked with the count of its trips, and the marks are folded into the total: a stretch
            // that went on from the total before it would make a loop and the same loop turned two kernels.
            true => {
                let folds = (self.made.folds.entry(l as *const Loop as usize))
                    .or_insert_with(|| Arc::new(folds_over(l)))
                    .clone();
                for (from, upto) in self.stretches(l, first, last, env)? {
                    if upto - from <= WHOLE {
                        for at in from..upto {
                            trip(self, env, at)?;
                        }
                        continue;
                    }
                    // Each kept trip is folded alone and told with its place in the stretch, counted from the
                    // first trip and from the last: the trips of a sum have no order, and without its place one
                    // trip of a kernel stands in for another trip of another kernel. Both counts together are the
                    // same for a loop and for that loop turned.
                    let trips = upto - from;
                    let totals: Vec<Option<Slot>> = (folds.iter())
                        .map(|accum| env.get(&accum.name).cloned())
                        .collect();
                    let mut told: Vec<(Value, Value, Option<Typed>)> =
                        vec![(Value::whole(0), Value::whole(0), None); folds.len()];
                    for at in [from, from + 1, upto - 2, upto - 1] {
                        for accum in folds.iter() {
                            env.insert(accum.name, self.nothing_folded(accum, types)?);
                        }
                        trip(self, env, at)?;
                        for (accum, (ahead, behind, last)) in folds.iter().zip(told.iter_mut()) {
                            let part = self.read(env, &accum.name)?;
                            let placed = |run: &Self, place: i64| {
                                let of = [part.value, Value::whole(place)];
                                run.model.applied(Code::of("kept trip"), &of)
                            };
                            *ahead = ahead.plus(&placed(self, at - from));
                            *behind = behind.plus(&placed(self, upto - 1 - at));
                            let reads = last
                                .map_or(part.reads, |last| self.reads.join(last.reads, part.reads));
                            *last = Some(Typed { reads, ..part });
                        }
                    }
                    for ((accum, total), (ahead, behind, last)) in
                        folds.iter().zip(totals).zip(told)
                    {
                        let last = last.expect("a stretch has kept trips");
                        let counted = |run: &Self, side: Value| {
                            run.model
                                .applied(Code::of("kept trips"), &[side, Value::whole(trips)])
                        };
                        let marked = Typed {
                            reads: last.reads,
                            ..Typed::of(counted(self, ahead).plus(&counted(self, behind)), last.ty)
                        };
                        match total {
                            Some(total) => {
                                env.insert(accum.name, total);
                                self.folded(accum, marked, env, types)?;
                            }
                            None => {
                                env.insert(accum.name, Slot::Value(marked));
                            }
                        }
                    }
                }
            }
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

    /// The stretches of the range `first..last` of the loop `l`: the longest runs of trips on which every test of
    /// the trip answers one way. Each test is of a whole-number sum of the trip, so its answer changes one way
    /// along the range: two trips with one answer have it at every trip between them, and the cuts are found by
    /// halving.
    fn stretches(
        &mut self,
        l: &Loop,
        first: i64,
        last: i64,
        env: &mut Env,
    ) -> Result<Vec<(i64, i64)>> {
        let tests = self.told.cuts.get(&(l as *const Loop as usize)).cloned();
        let tests = tests.unwrap_or_default();
        if tests.is_empty() {
            return Ok(vec![(first, last)]);
        }
        let own = |test: &Expression| test.free_vars().iter().all(|name| *name == l.axis.name);
        let range = (l as *const Loop as usize, first, last);
        if let Some(held) = self.cut.get(&range) {
            return Ok(held.clone());
        }
        let around = env.get(&l.axis.name).cloned();
        let answers = |run: &mut Self, env: &mut Env, at: i64| -> Result<Vec<i64>> {
            let trip = Typed::of(Value::whole(at), Ty::Of(DType::I32));
            env.insert(l.axis.name, Slot::Value(trip));
            let mut out = Vec::with_capacity(tests.len());
            for test in &tests {
                let Some(answer) = run.eval(test, env, None)?.value.as_whole() else {
                    return outside(
                        "kept trips of a loop with a test of its trip against a loaded value",
                    );
                };
                out.push(answer);
            }
            Ok(out)
        };
        // The first trip of each stretch behind the first.
        let mut cuts: Vec<i64> = Vec::new();
        let mut open = vec![(
            first,
            answers(self, env, first)?,
            last - 1,
            answers(self, env, last - 1)?,
        )];
        while let Some((low, at_low, high, at_high)) = open.pop() {
            if at_low == at_high {
                continue;
            }
            if high == low + 1 {
                cuts.push(high);
                if cuts.len() >= STRETCHES {
                    return outside(format!(
                        "kept trips of a loop its tests cut into more than {STRETCHES} stretches"
                    ));
                }
                continue;
            }
            let middle = low + (high - low) / 2;
            let at_middle = answers(self, env, middle)?;
            open.push((low, at_low, middle, at_middle.clone()));
            open.push((middle, at_middle, high, at_high));
        }
        match around {
            Some(slot) => env.insert(l.axis.name, slot),
            None => env.remove(&l.axis.name),
        };
        cuts.sort();
        let starts = std::iter::once(first).chain(cuts.iter().copied());
        let ends = cuts.iter().copied().chain(std::iter::once(last));
        let out: Vec<(i64, i64)> = starts.zip(ends).collect();
        if tests.iter().all(own) {
            self.cut.insert(range, out.clone());
        }
        Ok(out)
    }

    /// What the cell `place` of the buffer under `seed` holds when the kernel starts. A whole number is computed
    /// in a run, so a loaded one is a number the buffer and the cell decide, in the range of its type: one of a
    /// signed type has its sign drawn like the rest of it.
    fn came_in(&self, seed: u64, place: &[i64], dtype: DType) -> Value {
        if !dtype.is_whole() || self.no_side {
            return self.model.load(seed, place);
        }
        self.tested.set(true);
        let below = match dtype {
            DType::Bool => 2,
            DType::U8 => 256,
            _ => 32768,
        };
        let words = std::iter::once(seed).chain(place.iter().map(|at| *at as u64));
        let drawn = mixed(102, words);
        let size = (drawn % below) as i64;
        let negative = dtype.signed() && drawn >> 32 & 1 == 1;
        Value::whole(if negative { -size - 1 } else { size })
    }

    fn load(&mut self, load: &Load, env: &mut Env, types: &Types) -> Result<()> {
        // The buffer in this run.
        let seed = mix(105, &[(self.seed)(load.input), self.run]);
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
                        (false, None) => self.came_in(seed, &cell.1, dtype),
                        (true, None) => {
                            // Ahead of its store: what the kernel stores there, but in the order written, so
                            // what came in, where the cell is on a cycle or leads to one.
                            let value = match self.before.get(&cell) {
                                Some(stored) if !self.marked.contains(&cell) => *stored,
                                _ => self.came_in(seed, &cell.1, dtype),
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
                    self.model.applied(Code(seed), &operands)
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
        // A coordinate in digits keeps the two cells at each end of it.
        if let Some(digits) = self
            .told
            .digits
            .get(&(write as *const Write as usize))
            .cloned()
        {
            for (loops, cells) in &digits {
                let mut at = 0;
                for (name, by) in loops {
                    let trip = self.read(env, name)?.value.as_whole();
                    at += by * trip.expect("a loop is at a whole number");
                }
                if at >= ENDS && at < cells - ENDS {
                    return Ok(());
                }
            }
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
                let seed = mix(105, &[(self.seed)(cell.0), self.run]);
                let dtype = self.buffers.get(&cell.0).copied();
                self.came_in(seed, &cell.1, dtype.unwrap_or(DType::F32))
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
        if self.loads_stored {
            let known = self.cells.len() as u32 + 1;
            let number = *self.cells.entry(cell.clone()).or_insert(known);
            self.read_by.insert(number, reads);
        }
        match self.stored.insert(cell, value).is_some() && !chosen {
            true => outside("a cell stored twice"),
            false => Ok(()),
        }
    }

    fn update(&mut self, accum: &Accum, env: &mut Env, types: &Types) -> Result<()> {
        let term = self.eval(&accum.value, env, None)?;
        self.folded(accum, term, env, types)
    }

    /// The fold of `accum` with `term` taken in.
    fn folded(&mut self, accum: &Accum, term: Typed, env: &mut Env, types: &Types) -> Result<()> {
        let from = accum.base.unwrap_or(accum.name);
        // The operands so far are taken, and not copied at every trip, where the fold goes on under its own name.
        let held = match from == accum.name {
            true => env.remove(&from),
            false => env.get(&from).cloned(),
        };
        let Some(held) = held else {
            return outside(format!("a named size, or a name with no value: {from}"));
        };
        let slot = self.fold_slot(accum, held, term, types.get(&accum.name).copied())?;
        env.insert(accum.name, slot);
        Ok(())
    }

    /// What `held` is with `term` folded in by `accum`, which says the type `stated`.
    fn fold_slot(
        &mut self,
        accum: &Accum,
        held: Slot,
        term: Typed,
        stated: Option<DType>,
    ) -> Result<Slot> {
        use Operation as O;
        // A maximum takes one more operand, and a minimum the same operand negated.
        if let Some(least) = match accum.op.known() {
            Some(O::Maximum) => Some(false),
            Some(O::Minimum) => Some(true),
            _ => None,
        } {
            let signed = |value: Value| if least { value.negated() } else { value };
            let (mut operands, ty, reads) = match (held, least) {
                (Slot::Maximum(operands, ty, reads), false)
                | (Slot::Minimum(operands, ty, reads), true) => (operands, ty, reads),
                (held, _) => {
                    let held = self.value_of(&held);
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
            return Ok(match least {
                true => Slot::Minimum(operands, ty, reads),
                false => Slot::Maximum(operands, ty, reads),
            });
        }
        let held = self.value_of(&held);
        // A sum at a type that rounds is one collection, rounded once, and so is a product.
        let kind = match accum.op.known() {
            Some(O::Add | O::Sum) => Some(Collection::Sum),
            Some(O::Multiply | O::Prod) => Some(Collection::Product),
            _ => None,
        };
        if let (Some(kind), Some(stated)) = (kind, stated.filter(|stated| self.rounds(*stated))) {
            let ty = Ty::Of(stated);
            let (left, right) = (held.part(ty, kind), term.part(ty, kind));
            let exact = match kind {
                Collection::Sum => left.plus(&right),
                Collection::Product => self.model.times(&left, &right),
            };
            let mut folded = self.rounded(exact, stated, Some((kind, exact)));
            folded.reads = self.reads.join(held.reads, term.reads);
            return Ok(Slot::Value(folded));
        }
        let value = match accum.op.known() {
            Some(O::Add | O::Sum) => held.value.plus(&term.value),
            Some(O::Multiply | O::Prod) => self.model.times(&held.value, &term.value),
            _ => self
                .model
                .applied(Code::of(accum.op.name()), &[held.value, term.value]),
        };
        let mut folded = Typed::of(value, term.ty);
        folded.drawn = held.drawn || term.drawn;
        folded.reads = self.reads.join(held.reads, term.reads);
        Ok(Slot::Value(match stated {
            // A sum holds what its terms are at the type it folds at; a narrower one rounds at every update.
            Some(stated) if exact(stated) || value.is_literal() => {
                self.converted(folded, stated)?
            }
            Some(stated) => return outside(format!("a fold computed at {stated}")),
            None => folded,
        }))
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
        let types = (self.made.types.entry(object(sub)))
            .or_insert_with(|| Arc::new(value_types(&sub.body)))
            .clone();
        let mut env = self.sized();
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

/// The code of a rounding to `dtype`, spelled once.
fn rounding(dtype: DType) -> Code {
    thread_local! {
        static CODES: std::cell::RefCell<Vec<(DType, Code)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    CODES.with_borrow_mut(
        |codes| match codes.iter().find(|(held, _)| *held == dtype) {
            Some((_, code)) => *code,
            None => {
                let code = Code::of(&format!("round to {dtype}"));
                codes.push((dtype, code));
                code
            }
        },
    )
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

/// The answer of the run `run` to a test that compares no whole numbers, from the hashes of its two sides. Equal
/// sides give one answer, and whether two values are equal does not follow which is on the left. No more is known
/// of such a test: a value that rounds is never compared.
fn answered(run: u64, asked: Asked, x: &Value, y: &Value) -> bool {
    if x.word == y.word {
        return !matches!(asked, Asked::Less);
    }
    let (first, second) = match asked {
        Asked::Equal if y.word < x.word => (y.word, x.word),
        _ => (x.word, y.word),
    };
    let words: Vec<u64> = std::iter::once(asked as u64)
        .chain(first)
        .chain(second)
        .collect();
    mix(4000 + run, &words).is_multiple_of(2)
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
        O::Sin | O::Silu if number == 0.0 => Some(Value::whole(0)),
        O::Rsqrt if number > 0.0 && number.sqrt().powi(2) == number => {
            model.over(&Value::whole(1), &Value::literal(number.sqrt()))
        }
        _ => None,
    }
}
