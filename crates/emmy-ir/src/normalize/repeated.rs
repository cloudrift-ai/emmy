//! The rule for what is a subroutine: a value is one only where it names repeated work.
//!
//! The rule reads a kernel written out, where every operation stands at the outermost loop that binds what it reads
//! and equal values are one value. Repeated work there is a value read more than once, and a value a loop repeats
//! that placement cannot move out of that loop: it reads a coordinate bound further in, and that loop's not at all
//! or only as a quotient or a remainder that takes fewer values than the loop has trips (a key head read at half
//! the query head). Every use counts: two readers at one cell are two, and a store is one. A copy passes its
//! readers on to what it copies, and a conversion that loses nothing is a copy; one that rounds to a narrower type
//! computes. A load, a constant and a copy compute nothing and are never a subroutine. A recurrence and its seed
//! stay as they are, and the rule reads the body of each as a place of its own, its parameters the coordinates
//! around it.
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::affine_terms;
use super::calls::object;
use super::canonical_subroutine;
use super::outline::{Content, Reading, outline_values, reading};
use super::{extend_simplify_ctx, folded, inner_ctx, without_accum};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, Num, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::numbering::{Chains, Number, spelled_key, value_numbers};
use crate::statement::{Assign, Call, Loop, Statement};
use crate::{Name, Result};

/// `body`, a kernel written out, with every value that is repeated work a call of a subroutine; `body` itself where
/// it holds none.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    Places::default().place(body, &[], &[])
}

/// Whether `stmt` computes a value: it folds, selects, applies an operation, or rounds a value to a narrower type.
/// `types` are the types the values of the body say.
fn computes(stmt: &Statement, types: &HashMap<Name, DType>) -> bool {
    match stmt {
        Statement::Accum(_) | Statement::Select(_) => true,
        Statement::Assign(assign) => match assign.value.as_var() {
            Some(_) => narrows(assign, types),
            None => assign.value.as_literal().is_none(),
        },
        _ => false,
    }
}

/// Whether `assign`, which defines its value as another, rounds it: it says a type that holds less than the type the
/// other is computed at, which is `f32` where the other says none. Such a conversion is part of the value it gives:
/// a square rounded to `bf16` is the rounded square to every reader, and so is a sum rounded to `f16`. A conversion
/// that loses nothing is a copy.
fn narrows(assign: &Assign, types: &HashMap<Name, DType>) -> bool {
    let (Some(to), Some(from)) = (assign.dtype, assign.value.as_var()) else {
        return false;
    };
    let from = types.get(from).copied().unwrap_or(DType::F32);
    match (held(to), held(from)) {
        (Some(to), Some(from)) => to.0 != from.0 || to.1 < from.1,
        _ => to != from,
    }
}

/// What a type holds: whether it is a float, and in how many bits. `None` for a pair packed in one element.
fn held(dtype: DType) -> Option<(bool, u8)> {
    use DType::*;
    Some(match dtype {
        F64 => (true, 64),
        F32 => (true, 32),
        F16 | BF16 => (true, 16),
        F8E4M3 | F8E5M2 => (true, 8),
        I64 | U64 => (false, 64),
        I32 | U32 => (false, 32),
        I16 | U16 => (false, 16),
        U8 => (false, 8),
        Bool => (false, 1),
        F16x2 | F4E2M1x2 => return None,
    })
}

/// The type each value of `body` says, at any depth.
fn said(body: &Body) -> HashMap<Name, DType> {
    let mut types = HashMap::new();
    for stmt in body.iter_stmts() {
        if let Some(dtype) = stmt.dtype() {
            types.extend(stmt.defines().into_iter().map(|name| (name, *dtype)));
        }
    }
    types
}

/// Who reads the values of one body, and which coordinates each value moves with.
struct Readers {
    /// Per value, each statement that reads it: the value a copy defines, which passes its own readers on, or the
    /// statement's place in the pre-order walk.
    by: HashMap<Name, Vec<Reader>>,
    /// The statements of the body, pre-order.
    stmts: Vec<Arc<Statement>>,
    /// Per value, the coordinates it reads, of the loops of the body and of the frame around it.
    reads: HashMap<Name, HashSet<Name>>,
    /// Per value, the coordinates it moves with at every step ([`moved_by`]).
    moves: HashMap<Name, HashSet<Name>>,
    /// Per value, the terms through which it reads each coordinate it does not move with.
    coarse: HashMap<Name, Coarse>,
    /// The ranges of every coordinate.
    ctx: SimplifyCtx,
    /// Every coordinate, the frame's and the body's own loops', and the extent of each that has a static one.
    bound: HashSet<Name>,
    extents: HashMap<Name, i64>,
}

#[derive(Clone, Copy)]
enum Reader {
    Copy(Name),
    Statement(usize),
}

impl Readers {
    /// The readers of `body`, which stands under the coordinates `frame` binds around it.
    fn of(body: &Body, frame: &[Arc<Axis>]) -> Readers {
        let defined: HashSet<Name> = body.defined().iter().copied().collect();
        let stmts = body.iter_stmts();
        let types = said(body);
        let mut by: HashMap<Name, Vec<Reader>> = HashMap::new();
        for (ordinal, stmt) in stmts.iter().enumerate() {
            let own = match &**stmt {
                Statement::Accum(accum) => Some(accum.name),
                _ => None,
            };
            let reader = match &**stmt {
                Statement::Assign(assign)
                    if assign.value.as_var().is_some() && !narrows(assign, &types) =>
                {
                    Reader::Copy(assign.name)
                }
                _ => Reader::Statement(ordinal),
            };
            let read: HashSet<Name> = stmt
                .deps()
                .into_iter()
                .filter(|name| defined.contains(name) && Some(*name) != own)
                .collect();
            for name in read {
                by.entry(name).or_default().push(reader);
            }
        }
        let bound: HashSet<Name> = frame
            .iter()
            .map(|axis| axis.name)
            .chain(body.axis_names().iter().copied())
            .collect();
        let extents: HashMap<Name, i64> = frame
            .iter()
            .cloned()
            .chain(stmts.iter().flat_map(|stmt| stmt.bound_axes()))
            .filter_map(|axis| Some((axis.name, axis.extent.as_static()?)))
            .collect();
        let ctx = stmts.iter().fold(
            frame.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
                extend_simplify_ctx(&ctx, axis)
            }),
            |ctx, stmt| inner_ctx(&ctx, stmt),
        );
        // What each value moves with: what its own expressions do, and what the values it reads do. A statement
        // stands after what it reads, so one pass in order sees every operand first.
        let reads = under(body, frame).axis_dependencies();
        let mut moves: HashMap<Name, HashSet<Name>> = HashMap::new();
        let mut coarse: HashMap<Name, Coarse> = HashMap::new();
        for stmt in stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
            let (moved, through) = moved_of(stmt, &moves, &coarse, &ctx, &bound, &extents);
            for name in stmt.defines() {
                // A reduction does not move with the axis it folds, which the coordinates it reads leave out.
                let read = reads.get(&name);
                let kept = moved
                    .iter()
                    .filter(|axis| read.is_some_and(|read| read.contains(axis)))
                    .copied();
                moves.entry(name).or_default().extend(kept);
                coarse.insert(name, through.clone());
            }
        }
        Readers {
            by,
            stmts,
            reads,
            moves,
            coarse,
            ctx,
            bound,
            extents,
        }
    }

    /// The statements that read `name`, through the copies of it; `outside` holds the values read from outside
    /// the body, each with how many readers it has there, which count as statements of no place.
    fn of_value(&self, name: Name, outside: &[(Name, usize)], out: &mut Vec<Option<usize>>) {
        for (_, count) in outside.iter().filter(|(root, _)| *root == name) {
            out.extend(std::iter::repeat_n(None, *count));
        }
        for reader in self.by.get(&name).into_iter().flatten() {
            match reader {
                Reader::Copy(copy) => self.of_value(*copy, outside, out),
                Reader::Statement(ordinal) => out.push(Some(*ordinal)),
            }
        }
    }

    /// The coordinates the value `name` reads.
    fn read(&self, name: Name) -> HashSet<Name> {
        self.reads.get(&name).cloned().unwrap_or_default()
    }

    /// The coordinates the value `name` moves with at every step.
    fn moved(&self, name: Name) -> HashSet<Name> {
        self.moves.get(&name).cloned().unwrap_or_default()
    }

    /// The coordinates the one reader of a value moves with, where it has one in the body and that is no store:
    /// what its operands move with and what its own expressions do. `None` for a value read from outside, by a store
    /// or by several statements, which moves with every coordinate around it.
    fn reader_moves(&self, readers: &[Option<usize>]) -> Option<HashSet<Name>> {
        let [Some(ordinal)] = readers else {
            return None;
        };
        let stmt = &self.stmts[*ordinal];
        if matches!(**stmt, Statement::Write(_)) {
            return None;
        }
        let (moved, _) = moved_of(
            stmt,
            &self.moves,
            &self.coarse,
            &self.ctx,
            &self.bound,
            &self.extents,
        );
        Some(moved)
    }
}

/// The terms through which a value reads each coordinate it does not move with: a quotient or a remainder each.
type Coarse = HashMap<Name, Vec<Expression>>;

/// The coordinates the statement `stmt` moves with at every step, and the terms through which it reads the others:
/// what its own expressions do ([`moved_by`]) and what the values it reads do. Terms that read one coordinate move
/// with it together where no two of its values give them the same values: a row read as its quotient and as its
/// remainder by one divisor is read at every row.
fn moved_of(
    stmt: &Statement,
    moves: &HashMap<Name, HashSet<Name>>,
    coarse: &HashMap<Name, Coarse>,
    ctx: &SimplifyCtx,
    bound: &HashSet<Name>,
    extents: &HashMap<Name, i64>,
) -> (HashSet<Name>, Coarse) {
    let mut moved: HashSet<Name> = HashSet::new();
    let mut through = Coarse::new();
    for expression in stmt.own_expressions() {
        moved_by(&expression, ctx, bound, extents, &mut moved, &mut through);
    }
    for name in stmt.deps() {
        moved.extend(moves.get(&name).into_iter().flatten().copied());
        for (coordinate, terms) in coarse.get(&name).into_iter().flatten() {
            let held = through.entry(*coordinate).or_default();
            held.extend(
                terms
                    .iter()
                    .filter(|term| !held.contains(term))
                    .cloned()
                    .collect::<Vec<_>>(),
            );
        }
    }
    through.retain(|coordinate, terms| {
        if !moved.contains(coordinate)
            && terms.len() > 1
            && together(terms, *coordinate, extents[coordinate])
        {
            moved.insert(*coordinate);
        }
        !moved.contains(coordinate)
    });
    (moved, through)
}

/// Whether `terms`, each of `coordinate` alone, take at each of its `extent` values what they take at no other.
fn together(terms: &[Expression], coordinate: Name, extent: i64) -> bool {
    let mut seen: HashSet<Vec<i64>> = HashSet::new();
    (0..extent).all(|at| {
        let here = HashMap::from([(coordinate, Num::Int(at))]);
        let taken: Option<Vec<i64>> = terms
            .iter()
            .map(|term| term.eval(&here).ok()?.as_int().ok())
            .collect();
        taken.is_some_and(|taken| seen.insert(taken))
    })
}

/// The coordinates `expression` moves with at every step, into `out`: every coordinate of `extents` and of
/// `symbolic` it reads, but the one a term reads only as a quotient or a remainder that takes fewer values than the
/// coordinate has, which goes to `through` under its coordinate. A comparison, a clamp and a term over two
/// coordinates move with what they read.
fn moved_by(
    expression: &Expression,
    ctx: &SimplifyCtx,
    bound: &HashSet<Name>,
    extents: &HashMap<Name, i64>,
    out: &mut HashSet<Name>,
    through: &mut Coarse,
) {
    for (_, term) in affine_terms(expression, ExprClass::Index).terms {
        let read: HashSet<Name> = term
            .free_vars()
            .into_iter()
            .filter(|name| bound.contains(name))
            .collect();
        let coarse = term.as_binary().is_some_and(|(op, _, by)| {
            (op.is_division() || op == Operation::Remainder)
                && by.int_literal().is_some()
                && read.len() == 1
                && read.iter().all(|coordinate| {
                    extents.get(coordinate).is_some_and(|extent| {
                        term.range(ctx)
                            .is_some_and(|range| range.hi - range.lo + 1 < *extent as i128)
                    })
                })
        });
        match read.iter().next().filter(|_| coarse) {
            Some(coordinate) => {
                let held = through.entry(*coordinate).or_default();
                if !held.contains(&term) {
                    held.push(term);
                }
            }
            None => out.extend(read),
        }
    }
}

/// Whether the loops `repeating` a value are the value's own repeated work: its reader moves with one of them. A
/// reader that moves with none is repeated with it, and the repeated work is the reader's, which is the value to
/// name.
fn names_the_repetition(repeating: &[Name], reader: Option<&HashSet<Name>>) -> bool {
    !repeating.is_empty()
        && reader.is_none_or(|moves| repeating.iter().any(|name| moves.contains(name)))
}

/// The loops of `around` that repeat a value which reads the coordinates `read` and moves with `moved` of them: the
/// ones down to the innermost coordinate it reads that it does not move with. Placement holds a value at the
/// innermost loop it reads, so it runs once for every trip of these, and takes a value it took before.
fn repeating(around: &[Name], read: &HashSet<Name>, moved: &HashSet<Name>) -> Vec<Name> {
    let Some(innermost) = around.iter().rposition(|name| read.contains(name)) else {
        return Vec::new();
    };
    around[..=innermost]
        .iter()
        .filter(|name| !moved.contains(name))
        .copied()
        .collect()
}

// --- which values are made subroutines ------------------------------------------------------------------

/// `body` under loops over `around`, outermost first: the kernel a place's statements run in.
pub(super) fn under(body: &Body, around: &[Arc<Axis>]) -> Body {
    around.iter().rev().fold(body.clone(), |inner, axis| {
        Body::new(vec![Arc::new(Statement::Loop(Loop {
            axis: axis.clone(),
            body: inner,
            unroll: false,
            seed: true,
            unrolled: false,
            range: None,
            step: None,
        }))])
    })
}

/// The values of `body` that are repeated work, each group one computation at other coordinates, in the order of
/// their first value, which is after the values it reads. `around` are the coordinates bound around `body` and
/// `roots` the values read from outside it.
///
/// Values are one computation where they number alike over the same buffers, their coordinates left out
/// ([`value_numbers`]), and such a group is repeated work where [`Reads::repeated`] says so.
///
/// With the groups comes how every value is read ([`Reads`]): the outline makes one subroutine of the values that
/// are one computation over the tests they take too, which a number leaves out, and the same question is asked of
/// the values of each subroutine it would make.
fn heads<'a>(
    body: &'a Body,
    around: &'a [Arc<Axis>],
    roots: &[Name],
) -> Result<(Vec<Vec<Name>>, Reads<'a>)> {
    let reading = Readers::of(body, around);
    let outside: Vec<(Name, usize)> = roots.iter().map(|root| (*root, 1)).collect();
    // Every value that computes, with the coordinates around it.
    let mut values: Vec<(Name, Vec<Name>)> = Vec::new();
    let mut stack: Vec<Name> = around.iter().map(|axis| axis.name).collect();
    let types = said(body);
    let mut consider = |name: Name, stmt: &Statement, stack: &[Name]| {
        if computes(stmt, &types) && !roots.contains(&name) {
            values.push((name, stack.to_vec()));
        }
    };
    fn walk(
        scope: &Body,
        stack: &mut Vec<Name>,
        consider: &mut dyn FnMut(Name, &Statement, &[Name]),
    ) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Loop(l) => {
                    stack.push(l.axis.name);
                    walk(&l.body, stack, consider);
                    stack.pop();
                    // A reduction is read after the loop that folds it, under the loops around that one. A loop that
                    // does not seed its accumulators folds onto what they held before: no value to name.
                    // Nor is an accumulator another statement reads while it runs.
                    for name in l.body.defined_states().iter().filter(|_| l.seed) {
                        if let Some(accum) = folded(l, *name)
                            && without_accum(stmt, *name).is_some()
                        {
                            consider(*name, &Statement::Accum(accum.clone()), stack);
                        }
                    }
                }
                Statement::Accum(_) => {}
                _ if stmt.nested().is_empty() => {
                    for name in stmt.defines() {
                        consider(name, stmt, stack);
                    }
                }
                // A value under a condition is no subroutine.
                _ => {}
            }
        }
    }
    walk(body, &mut stack, &mut consider);

    let framed = under(body, around);
    let numbering = value_numbers(&framed, &spelled_key, Chains::Flat);
    let mut number_of: HashMap<Name, Number> = HashMap::new();
    framed.walk(&mut |here| {
        let number = numbering
            .ordinal_of(here)
            .and_then(|ordinal| numbering.instance(ordinal));
        if let Some((number, _)) = number {
            number_of.extend(
                here.stmt()
                    .defines()
                    .into_iter()
                    .map(|name| (name, *number)),
            );
        }
    });
    // The groups, by the place of their first value.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<Number, usize> = HashMap::new();
    for (index, (name, _)) in values.iter().enumerate() {
        match number_of
            .get(name)
            .map(|number| *group_of.entry(*number).or_insert(groups.len()))
        {
            Some(group) if group < groups.len() => groups[group].push(index),
            _ => groups.push(vec![index]),
        }
    }
    let mut of: HashMap<Name, Read> = HashMap::new();
    for (name, stack) in &values {
        let mut read_from = Vec::new();
        reading.of_value(*name, &outside, &mut read_from);
        let repeated = !read_from.is_empty()
            && names_the_repetition(
                &repeating(stack, &reading.read(*name), &reading.moved(*name)),
                reading.reader_moves(&read_from).as_ref(),
            );
        let reader = match &read_from[..] {
            [Some(place)] => Some((*place, reading.stmts[*place].defines().first().copied())),
            _ => None,
        };
        of.insert(
            *name,
            Read {
                uses: read_from.len(),
                repeated,
                reader,
            },
        );
    }
    let reads = Reads {
        body,
        around,
        of,
        number_of,
        readings: RefCell::default(),
        contents: RefCell::default(),
    };
    let mut found: Vec<Vec<usize>> = Vec::new();
    for group in groups {
        let names: Vec<Name> = group.iter().map(|index| values[*index].0).collect();
        if reads.repeated(&names)? {
            found.push(group);
        }
    }
    Ok((ordered(found, &values, &reading), reads))
}

/// How one value is read: by how many statements, whether a loop repeats it under a reader that moves with that
/// loop, and its reader where one statement is all that reads it: that statement's place and the value it defines.
struct Read {
    uses: usize,
    repeated: bool,
    reader: Option<(usize, Option<Name>)>,
}

/// How the values of one body are read, and their numbers.
struct Reads<'a> {
    body: &'a Body,
    around: &'a [Arc<Axis>],
    of: HashMap<Name, Read>,
    number_of: HashMap<Name, Number>,
    /// Each reader asked about as the outline reads it ([`reading`]), and what tells it from another computation,
    /// kept: a group and the subroutines the outline makes of it ask about the same readers.
    readings: RefCell<HashMap<Name, Option<Rc<Reading>>>>,
    contents: RefCell<HashMap<Name, Option<Content>>>,
}

impl Reads<'_> {
    /// Whether `values`, one computation at other coordinates, are repeated work: a loop repeats one of them, or
    /// they are read twice or more between them and no other computation carries them.
    fn repeated(&self, values: &[Name]) -> Result<bool> {
        let read: Vec<&Read> = values.iter().filter_map(|name| self.of.get(name)).collect();
        if read.iter().any(|read| read.repeated) {
            return Ok(true);
        }
        Ok(read.iter().map(|read| read.uses).sum::<usize>() >= 2 && !self.carried(&read)?)
    }

    /// Whether another computation carries the values read as `read`: each has its one reader, and the readers are
    /// the values of one computation themselves. The repeated work is then the readers', which are the values to
    /// name. Readers are one computation where they number alike, or where the outline tells them one, which it
    /// makes one subroutine of: a sum read at a group and at the quotient of a column by the group's width number
    /// apart.
    fn carried(&self, read: &[&Read]) -> Result<bool> {
        let mut places: Vec<usize> = Vec::new();
        let mut defined: Vec<Name> = Vec::new();
        for read in read {
            let Some((place, Some(name))) = read.reader else {
                return Ok(false);
            };
            if places.contains(&place) {
                return Ok(false);
            }
            places.push(place);
            defined.push(name);
        }
        let Some(first) = defined.first() else {
            return Ok(false);
        };
        let number = self.number_of.get(first);
        if number.is_some()
            && defined
                .iter()
                .all(|name| self.number_of.get(name) == number)
        {
            return Ok(true);
        }
        // Two values of one computation are computed with as many statements over as many parameters, which is
        // read off each with no numbering: most readers are told apart there.
        let Some(size) = self.reading(*first)?.map(|reading| reading.size()) else {
            return Ok(false);
        };
        for name in &defined[1..] {
            if self.reading(*name)?.map(|reading| reading.size()) != Some(size) {
                return Ok(false);
            }
        }
        let first = self.content(*first)?;
        if first.is_none() {
            return Ok(false);
        }
        for name in &defined[1..] {
            if self.content(*name)? != first {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn reading(&self, name: Name) -> Result<Option<Rc<Reading>>> {
        if let Some(known) = self.readings.borrow().get(&name) {
            return Ok(known.clone());
        }
        let found = reading(self.body, name, self.around)?.map(Rc::new);
        self.readings.borrow_mut().insert(name, found.clone());
        Ok(found)
    }

    fn content(&self, name: Name) -> Result<Option<Content>> {
        if let Some(known) = self.contents.borrow().get(&name) {
            return Ok(known.clone());
        }
        let found = self.reading(name)?.and_then(|reading| reading.content());
        self.contents.borrow_mut().insert(name, found.clone());
        Ok(found)
    }
}

/// The groups `found`, each as the names of its values, in an order that puts a group after the groups its values
/// are computed from, so the subroutine of each calls the ones its values read. Groups that read each other, which
/// one computation at two depths can, keep the order of their first values.
fn ordered(
    found: Vec<Vec<usize>>,
    values: &[(Name, Vec<Name>)],
    reading: &Readers,
) -> Vec<Vec<Name>> {
    let group_of: HashMap<Name, usize> = found
        .iter()
        .enumerate()
        .flat_map(|(at, group)| group.iter().map(move |index| (values[*index].0, at)))
        .collect();
    // The groups each value is computed from, through the values of no group.
    let mut reaches: HashMap<Name, HashSet<usize>> = HashMap::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let defined = stmt.defines();
        let mut reached: HashSet<usize> = HashSet::new();
        for name in stmt.deps().iter().filter(|name| !defined.contains(name)) {
            reached.extend(reaches.get(name).into_iter().flatten().copied());
            reached.extend(group_of.get(name).copied());
        }
        for name in defined {
            reaches
                .entry(name)
                .or_default()
                .extend(reached.iter().copied());
        }
    }
    let needs: Vec<HashSet<usize>> = found
        .iter()
        .enumerate()
        .map(|(at, group)| {
            group
                .iter()
                .flat_map(|index| {
                    reaches
                        .get(&values[*index].0)
                        .into_iter()
                        .flatten()
                        .copied()
                })
                .filter(|other| *other != at)
                .collect()
        })
        .collect();
    let mut placed: Vec<usize> = Vec::with_capacity(found.len());
    while placed.len() < found.len() {
        let waiting = (0..found.len()).filter(|at| !placed.contains(at));
        let ready = waiting
            .clone()
            .find(|at| needs[*at].iter().all(|other| placed.contains(other)));
        placed.extend(ready.or_else(|| waiting.clone().next()));
    }
    placed
        .into_iter()
        .map(|at| found[at].iter().map(|index| values[*index].0).collect())
        .collect()
}

/// The places of one kernel with the values that are repeated work made subroutines: the subroutines rebuilt, by
/// the object each was.
#[derive(Default)]
struct Places {
    done: HashMap<usize, Arc<Subroutine>>,
}

impl Places {
    /// One place: the subroutines it calls rebuilt first, then its own values.
    fn place(&mut self, body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Result<Body> {
        let out = body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            let target = self.subroutine(&call.target.0)?;
            Ok(Some(if Arc::ptr_eq(&target, &call.target.0) {
                stmt.clone()
            } else {
                Arc::new(Statement::Call(Call {
                    target: SubroutineRef(target),
                    ..call.clone()
                }))
            }))
        })?;
        let mut out = out;
        let read = out.clone();
        let (groups, reads) = heads(&read, around, roots)?;
        // The values the outline makes one subroutine are asked what their group was: three reads of a padded row
        // under three tests are three values read once each, and the reads of one of them at three places are
        // carried by the products that read them.
        for group in groups {
            let made = outline_values(&out, &group, around, roots, &|values| {
                reads.repeated(values)
            })?;
            if let Some((kept, _)) = made {
                out = kept;
            }
        }
        Ok(out)
    }

    fn subroutine(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = object(sub);
        if let Some(known) = self.done.get(&key) {
            return Ok(known.clone());
        }
        let body = self.place(&sub.body, &sub.axes, &[sub.result])?;
        let seed = sub
            .seed
            .as_ref()
            .map(|seed| self.subroutine(seed))
            .transpose()?;
        let same = body.ptr_eq(&sub.body)
            && seed
                .iter()
                .zip(&sub.seed)
                .all(|(new, old)| Arc::ptr_eq(new, old));
        let out = if same {
            sub.clone()
        } else {
            canonical_subroutine(&Subroutine::new(
                sub.name,
                sub.axes.clone(),
                body,
                sub.result,
                seed,
            )?)?
        };
        self.done.insert(key, out.clone());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// The normal form of `given`, as text; written out and normalized again it is itself.
    fn formed(given: &str) -> String {
        let normal = normalize_body(&body(given)).unwrap();
        let again = normalize_body(&crate::normalize::written_out(&normal).unwrap()).unwrap();
        assert!(
            again == normal,
            "{}\nagain:\n{}",
            text(&normal),
            text(&again)
        );
        text(&normal)
    }

    #[test]
    fn the_two_halves_of_a_row_are_one_subroutine_over_the_row() {
        // A projection read at its first eight columns and at the eight behind them, in one loop. The two operands
        // of the product are indexed alike, so the content does not say which parameter is which: the sites agree
        // by the buffers each parameter indexes.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..64:
      x = load X[i, k]
      low = load W[j, k]
      high = load W[j + 8, k]
      p = x * low
      a <- add(a, p) over k
      q = x * high
      b <- add(b, q) over k
    g = sigmoid(b)
    v = a * g
    out[i, j] = v",
        );
        assert_eq!(
            seen.matches("\nsub ").count() + usize::from(seen.starts_with("sub ")),
            1,
            "{seen}"
        );
        assert!(
            seen.contains("p0 in 0..16") && seen.contains("p1 in 0..4"),
            "{seen}"
        );
        assert!(
            seen.contains("](a1 + 8, a0)") && seen.contains("](a1, a0)"),
            "{seen}"
        );
    }

    #[test]
    fn a_value_read_at_a_quotient_of_a_coordinate_is_repeated_work_over_the_quotients() {
        // The sum of a group of sixteen is read by every one of its sixteen columns, and once more at the group
        // itself: one subroutine over the four groups. The square it folds has one reader once the two sums are
        // one subroutine, and is written into it.
        let seen = formed(
            "for i in 0..8:
  for c in 0..3:
    for g in 0..4:
      for e in 0..16:
        x = load X[i, 16 * g + e]
        s = x * x
        t <- add(t, s) over e
      w = load W2[g, c]
      u = t * w
      left <- add(left, u) over g
    for k in 0..64:
      for e in 0..16:
        y = load X[i, 16 * (k / 16) + e]
        r = y * y
        z <- add(z, r) over e
      own = load X[i, k]
      scaled = z * own
      m = load W1[k, c]
      n = m * scaled
      right <- add(right, n) over k
    v = left + right
    out[i, c] = v",
        );
        // Over the eight rows and the four groups, whichever of the two its roles put first: read at the group, and
        // at the quotient of the column.
        assert!(
            seen.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                || seen.contains("(p0 in 0..4, p1 in 0..8) -> acc0:"),
            "{seen}"
        );
        assert!(seen.contains(", a2)") || seen.contains("](a2, "), "{seen}");
        assert_eq!(seen.matches(" / 16").count(), 1, "{seen}");
        // The square is folded where the sum stands: the sum, and the operand it scales, are the two subroutines.
        assert_eq!(seen.matches(") -> ").count(), 2, "{seen}");
    }

    #[test]
    fn a_row_read_as_two_quotients_is_a_value_over_the_finer_one() {
        // The operand reads its row as `m / 4` and as `m / 8`: a value over the three quotients by four, which
        // give the quotient by eight.
        let seen = formed(
            "for m in 0..10:
  for j in 0..3:
    for k in 0..7:
      x = load X[m / 4, k]
      y = load Y[m / 8, k]
      p = x * y
      w = load W[k, j]
      q = p * w
      acc <- add(acc, q) over k
    out[m, j] = acc",
        );
        assert!(seen.contains("p0 in 0..3"), "{seen}");
        assert!(
            seen.contains("load Y[p0 / 2, ") || seen.contains("load Y[p1 / 2, "),
            "{seen}"
        );
        assert!(seen.contains("a0 / 4"), "{seen}");
    }

    #[test]
    fn two_values_of_one_content_over_other_buffers_are_two_calls() {
        // Two weights decoded alike, each read by its own product. The two decodes are one content, and a call
        // is told from another by the buffers it is bound to: each output keeps its own weight.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      a = load A[j, k]
      sa = load SA[0]
      da = exp(a)
      wa = da * sa
      b = load B[j, k]
      sb = load SB[0]
      db = exp(b)
      wb = db * sb
      p = x * wa
      s <- add(s, p) over k
      q = x * wb
      t <- add(t, q) over k
    one[i, j] = s
    two[i, j] = t",
        );
        assert_eq!(
            seen.matches("\nsub ").count() + usize::from(seen.starts_with("sub ")),
            1,
            "{seen}"
        );
        assert!(
            seen.contains("[SA, A](") && seen.contains("[SB, B]("),
            "{seen}"
        );
        assert_eq!(seen.matches(" <- add(").count(), 2, "{seen}");
    }

    #[test]
    fn a_sum_rounded_to_a_narrower_type_is_repeated_work_with_its_rounding() {
        // The rounded sum is what the two readers take: one subroutine, the rounding its last statement.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      w = load W[j, k]
      p = x * w
      s <- add(s, p) over k
    f16 r = s
    a = exp(r)
    b = a * r
    out[i, j] = b",
        );
        assert_eq!(seen.matches(") -> ").count(), 1, "{seen}");
        let kernel = seen.find("\nfor ").unwrap();
        assert!(
            seen[..kernel].contains("f16 v") && !seen[kernel..].contains("f16 "),
            "{seen}"
        );
    }

    #[test]
    fn a_value_read_through_a_clamp_is_over_the_cells_the_clamp_takes() {
        // A projection of a row read at `j < 4 ? j : 0`: the row is the parameter, over the four rows the clamp
        // takes, and the sixty-four columns that read it call it at the clamp.
        let seen = formed(
            "for i in 0..4:
  for j in 0..64:
    for k in 0..16:
      x = load X[j < 4 ? j : 0, k]
      w = load W[k, i]
      p = x * w
      s <- add(s, p) over k
    a = exp(s)
    b = a * s
    out[i, j] = b",
        );
        assert!(seen.contains("(p0 in 0..4, p1 in 0..4) -> acc0:"), "{seen}");
        assert!(seen.contains("a1 < 4 ? a1 : 0"), "{seen}");
    }

    #[test]
    fn a_test_a_value_takes_is_no_parameter() {
        // A padded read, read twice: its two indices are expressions of the column and its test reads the column
        // itself. A test is no parameter, so the value is over the row and the column.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    a = load H[i, j < 3 ? j + 1 : 0]
    b = load X[i, j < 3 ? 0 : j - 3]
    s = select:
      a when j < 3
      b when true
    e = exp(s)
    v = e * s
    out[i, j] = v",
        );
        assert!(
            seen.contains("(p0 in 0..4, p1 in 0..8) -> v0:")
                || seen.contains("(p0 in 0..8, p1 in 0..4) -> v0:"),
            "{seen}"
        );
        assert!(
            seen.contains(" when p0 < 3") || seen.contains(" when p1 < 3"),
            "{seen}"
        );
    }

    #[test]
    fn a_value_that_reads_an_accumulator_while_it_runs_is_no_subroutine() {
        // A running maximum, read at each step by the weight of a sum the same loop folds, under a loop the
        // weights do not read. The weight is repeated by that loop, and it is no value of its coordinates: it reads
        // the maximum as far as the loop has run. A subroutine of it would hold the accumulation with no loop,
        // and written out again the kernel would fold the maximum twice.
        let given = "for i in 0..4:
  for c in 0..8:
    for j in 0..16:
      x = load X[i, j]
      m = maximum(run, x)
      d = run - m
      run <- maximum(run, x) over j
      e = exp(d)
      v = load V[j, c]
      p = v * e
      s <- add(s, p) over j
    out[i, c] = s
    top[i, c] = run";
        let seen = formed(given);
        assert!(!seen.contains("sub "), "{seen}");
        let normal = normalize_body(&body(given)).unwrap();
        let written = text(&crate::normalize::written_out(&normal).unwrap());
        assert_eq!(written.matches(" <- maximum(").count(), 1, "{written}");
    }

    #[test]
    fn an_accumulation_a_later_loop_goes_on_folding_is_no_subroutine() {
        // One accumulator, folded by two loops over other ranges and read under a loop it does not move with. The
        // value after the first loop is part of the accumulation, which stays whole in the kernel.
        let seen = formed(
            "for i in 0..4:
  for j in 0..3:
    x = load X[i, j]
    s <- add(s, x) over j
  for k in 0..5:
    y = load Y[i, k]
    s <- add(s, y) over k
  for c in 0..8:
    w = load W[c]
    v = w * s
    out[i, c] = v",
        );
        assert_eq!(seen.matches(" <- add(").count(), 2, "{seen}");
        assert!(!seen.contains("call "), "{seen}");
    }

    #[test]
    fn values_that_number_alike_under_other_tests_are_each_read_once() {
        // Two taps of a padded row. The two reads number alike, since a number leaves out the tests they take, and
        // each takes its own test: they are no one subroutine, and each is read once, so neither is repeated work.
        let seen = formed(
            "for t in 0..12:
  for c in 0..16:
    a = load H[c, t < 3 ? t + 1 : 0]
    b = load X[c, t < 3 ? 0 : t - 3]
    s = select:
      a when t < 3
      b when true
    d = load H[c, t < 2 ? t + 2 : 0]
    e = load X[c, t < 2 ? 0 : t - 2]
    u = select:
      d when t < 2
      e when true
    w = load P[c, 0]
    y = load P[c, 1]
    f = w * s
    g = y * u
    v = f + g
    out[t, c] = v",
        );
        assert!(!seen.contains("sub "), "{seen}");
    }

    #[test]
    fn a_row_read_as_its_quotient_and_its_remainder_is_read_at_every_row() {
        // A projection over rows flattened from eight rows of three heads: the activation is read at the row's
        // quotient and the weight at its remainder. Neither load moves with the flat row, and the two together take
        // every row once, so the reduction is no repeated work.
        let seen = formed(
            "for i in 0..24:
  for d in 0..4:
    for k in 0..16:
      x = load X[0, i // 3, k]
      w = load W[i % 3 * 4 + d, k]
      p = x * w
      a <- add(a, p) over k
    out[i, d] = a",
        );
        assert!(!seen.contains("sub "), "{seen}");
    }

    #[test]
    fn a_value_under_other_loops_is_the_same_subroutine() {
        // One value, the sum of two loads and a reduction, at two places. At the first its reduction shares a loop
        // with one that moves with the columns, so it stands under the column loop while the sum of the loads stands
        // outside it. At the second the three stand in one scope. A sum is one region wherever its terms stand, so
        // the two are spelled alike and are one subroutine.
        let seen = formed(
            "for i in 0..4:
  a = load A[i]
  b = load B[i]
  t = a + b
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      s <- add(s, x) over k
      y = load Y[j, k]
      r <- add(r, y) over k
    v = t + s
    w = exp(v)
    u = w * r
    out[i, j] = u
for m in 0..4:
  d = load A[m]
  e = load B[m]
  for n in 0..16:
    z = load X[m, n]
    q <- add(q, z) over n
  f = d + e + q
  g = exp(f)
  low[m] = g",
        );
        // The value, and the reduction that moves with the columns, which the rows repeat.
        assert_eq!(seen.matches("sub ").count(), 2, "{seen}");
        assert_eq!(seen.matches("[X, A, B](").count(), 2, "{seen}");
    }

    #[test]
    fn a_padded_row_beside_the_row_shifted_is_given_by_it() {
        // Two taps of a window: each reads the history at the row shifted and the rows before it padded. The
        // shifted row tells the row, so one subroutine over the shifted rows computes the padded one, however each
        // tap spells its test.
        let seen = formed(
            "for i in 0..8:
  for k in 0..16:
    h = load H[i + 3, k]
    t = load T[i < 1 ? 0 : i - 1, k]
    y = h * t
    s <- add(s, y) over k
    g = load H[i + 2, k]
    u = load T[i < 2 ? 0 : i - 2, k]
    z = g * u
    r <- add(r, z) over k
  v = s * r
  out[i] = v",
        );
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
        assert!(seen.contains("(p0 in 0..11) -> acc0:"), "{seen}");
        assert!(seen.contains("load T[p0 < 4 ? 0 : p0 - 4, "), "{seen}");
        assert!(
            seen.contains("](a0 + 3)") && seen.contains("](a0 + 2)"),
            "{seen}"
        );
    }

    #[test]
    fn a_group_beside_a_column_at_twice_its_number_is_its_quotient() {
        // The two columns of a pair are read at `2 * j` and `2 * j + 1`, beside the pair's group of eight: the
        // column tells the pair, and the group is the column divided by sixteen.
        let seen = formed(
            "for i in 0..4:
  for j in 0..16:
    for k in 0..8:
      a = load A[2 * j, k]
      b = load B[j / 8, k]
      p = a * b
      s <- add(s, p) over k
      c = load A[2 * j + 1, k]
      q = c * b
      t <- add(t, q) over k
    v = s * t
    out[i, j] = v",
        );
        assert!(seen.contains("(p0 in 0..32) -> acc0:"), "{seen}");
        assert!(seen.contains("load B[p0 / 16, "), "{seen}");
        assert!(
            seen.contains("](2 * p0 + 1)") && seen.contains("](2 * p0)"),
            "{seen}"
        );
    }

    #[test]
    fn what_is_left_of_a_parameter_is_terms_of_each_sites_own_sum() {
        // One site reads the flat index as a row and a column, beside the row; the other reads it whole, beside its
        // quotient. The row gives the first site's multiple of eight, and nothing the second site's sum holds:
        // the index stays whole, and gives the row at both.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..8:
      a = load A[8 * i + j, k]
      b = load B[i, k]
      p = a * b
      s <- add(s, p) over k
    out[i, j] = s
for m in 0..32:
  for k in 0..8:
    c = load A[m, k]
    d = load B[m / 8, k]
    q = c * d
    t <- add(t, q) over k
  e = exp(t)
  out2[m] = e",
        );
        assert!(seen.contains("(p0 in 0..32) -> acc0:"), "{seen}");
        assert!(seen.contains("load B[p0 / 8, "), "{seen}");
        assert!(
            seen.contains("](8 * a1 + a2)") && seen.contains("](a0)"),
            "{seen}"
        );
    }

    #[test]
    fn a_nest_with_a_value_between_its_loops_is_ordered_as_one_without() {
        // The store puts the rows outside, where they repeat the value of a column: one subroutine over the columns.
        // A nest that arrives with the columns outside and the value between its loops is the same nest: the
        // first layer orders it before the rule reads which loop repeats what.
        let between = formed(
            "for j in 0..4:
  y = load Y[j]
  e = exp(y)
  for i in 0..8:
    x = load X[i, j]
    z = x * e
    out[i, j] = z",
        );
        let perfect = formed(
            "for j in 0..4:
  for i in 0..8:
    y = load Y[j]
    e = exp(y)
    x = load X[i, j]
    z = x * e
    out[i, j] = z",
        );
        assert_eq!(between, perfect);
        assert!(between.contains("(p0 in 0..4) -> v0:"), "{between}");
        assert!(
            between.contains("for a0 in 0..8:\n  for a1 in 0..4:"),
            "{between}"
        );
    }
}
