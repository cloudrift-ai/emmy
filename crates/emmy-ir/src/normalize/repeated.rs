//! The rule for what is a subroutine: a value is one only where it names repeated work.
//!
//! The rule reads a kernel written out, where every operation stands at the outermost loop that binds what it reads
//! and equal values are one value. Repeated work there is a value that goes into more than one of the computations
//! made of it, the kernel's own nest or a subroutine each, and a value a loop repeats that placement cannot move out
//! of that loop: it reads a coordinate bound further in, and that loop's not at all or only as a quotient or a
//! remainder that takes fewer values than the loop has trips (a key head read at half the query head). How many
//! statements read a value is not asked: what one computation holds it computes once. A reduction over two weights is
//! two readings of one computation, as a value at two places is. A copy passes its readers on to what it copies, and a
//! conversion that loses nothing is a copy; one that rounds to a narrower type computes. A load, a constant and a copy
//! compute nothing and are never a subroutine. A recurrence and its seed stay what they are, and the rule reads each
//! in place, as the nest that stores it ([`InPlace`]): a value a step computes and another place reads goes into two.
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::in_place::InPlace;
use super::outline::{
    Shape, Site, Sites, by_value, operation, outline_value, outline_values, shape,
};
use super::{canonical_subroutine, folded, inner_ctx, without_accum};
use crate::axis::Axis;
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expression, Num, SimplifyCtx};
use crate::numbering::{Chains, Key, Parameters, numbered};
use crate::statement::{Assign, Statement};
use crate::{Name, Result};

/// `body`, a kernel written out, with every value that is repeated work a call of a subroutine; `body` itself where
/// it holds none.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    let (reading, one) = InPlace::of(body)?;
    let ruled = placed(&one, &reading)?;
    if ruled.ptr_eq(&one) {
        return Ok(body.clone());
    }
    reading.back(&ruled)
}

/// `body`, a kernel in its normal form, with every reduction a subroutine: each one `body` or a subroutine it reaches
/// folds itself, read once, becomes a call too. A reduction is made one as its reader takes it, with the rounding to a
/// narrower type ([`narrows`]) where that is its one reader. It is the kernel a cut reads: each of its seams is a call.
pub fn reductions_outlined(body: &Body) -> Result<Body> {
    fn outlined(body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Result<Body> {
        let (reading, types) = (Readers::of(body), said(body));
        let mut made = body.clone();
        for folded in body.defined_states() {
            let taken = match reading.reader(*folded) {
                Some((place, Some(name))) => match &*reading.stmts[place] {
                    Statement::Assign(assign) if narrows(assign, &types) => name,
                    _ => *folded,
                },
                _ => *folded,
            };
            if !roots.contains(&taken)
                && let Some((kept, _)) = outline_value(&made, taken, around, roots)?
            {
                made = kept;
            }
        }
        Ok(made)
    }
    let called = body.map_reached(&mut |target| {
        let body = outlined(&target.body, &target.axes, &[target.result])?;
        canonical_subroutine(&target.with_parts(target.axes.clone(), body, target.seed.clone())?)
    })?;
    outlined(&called, &[], &[])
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
    /// Per value, the coordinates it reads.
    reads: HashMap<Name, HashSet<Name>>,
    /// Per value, the coordinates it moves with at every step ([`moved_by`]).
    moves: HashMap<Name, HashSet<Name>>,
    /// Per value, the terms through which it reads each coordinate it does not move with.
    coarse: HashMap<Name, Coarse>,
    /// The ranges of every coordinate.
    ctx: SimplifyCtx,
    /// Every coordinate, and the extent of each that has a static one.
    bound: HashSet<Name>,
    extents: HashMap<Name, i64>,
}

#[derive(Clone, Copy)]
enum Reader {
    Copy(Name),
    Statement(usize),
}

impl Readers {
    /// The readers of `body`.
    fn of(body: &Body) -> Readers {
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
        let bound: HashSet<Name> = body.axis_names().iter().copied().collect();
        let extents: HashMap<Name, i64> = stmts
            .iter()
            .flat_map(|stmt| stmt.bound_axes())
            .filter_map(|axis| Some((axis.name, axis.extent.as_static()?)))
            .collect();
        let ctx = stmts
            .iter()
            .fold(SimplifyCtx::empty(), |ctx, stmt| inner_ctx(&ctx, stmt));
        // What each value moves with: what its own expressions do, and what the values it reads do. A statement
        // stands after what it reads, so one pass in order sees every operand first.
        let reads = body.axis_dependencies();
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

    /// The statements that read `name`, through the copies of it.
    fn of_value(&self, name: Name, out: &mut Vec<usize>) {
        for reader in self.by.get(&name).into_iter().flatten() {
            match reader {
                Reader::Copy(copy) => self.of_value(*copy, out),
                Reader::Statement(ordinal) => out.push(*ordinal),
            }
        }
    }

    /// The one statement that reads `name`, where one does: its place and the value it defines.
    fn reader(&self, name: Name) -> Option<(usize, Option<Name>)> {
        let mut read_from = Vec::new();
        self.of_value(name, &mut read_from);
        match read_from[..] {
            [place] => Some((place, self.stmts[place].defines().first().copied())),
            _ => None,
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

    /// The coordinates the statements `readers` move with, where none of them is a store: what their operands move with
    /// and what their own expressions do. `None` where one is, which moves with every coordinate around it.
    fn readers_move(&self, readers: &[usize]) -> Option<HashSet<Name>> {
        let mut out = HashSet::new();
        for reader in readers {
            let stmt = &self.stmts[*reader];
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
            out.extend(moved);
        }
        Some(out)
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

/// The coordinates `expression` moves with at every step, into `out`: every coordinate it reads, but the one a part of
/// it reads only as a quotient or a remainder that takes fewer values than the coordinate has. That part goes to
/// `through` under its coordinate, whatever it stands in: a clamp of a quotient moves with the quotient.
fn moved_by(
    expression: &Expression,
    ctx: &SimplifyCtx,
    bound: &HashSet<Name>,
    extents: &HashMap<Name, i64>,
    out: &mut HashSet<Name>,
    through: &mut Coarse,
) {
    if let Some(name) = expression.as_var() {
        out.extend(bound.get(name));
        return;
    }
    let divides = expression.as_binary().is_some_and(|(op, _, by)| {
        (op.is_division() || op == Operation::Remainder) && by.int_literal().is_some()
    });
    if divides
        && let [coordinate] = &expression.free_vars()[..]
        && let Some(extent) = extents.get(coordinate)
        && let Some(range) = expression.range(ctx)
        && range.hi - range.lo + 1 < i128::from(*extent)
    {
        let held = through.entry(*coordinate).or_default();
        if !held.contains(expression) {
            held.push(expression.clone());
        }
        return;
    }
    expression.each_child(&mut |child| moved_by(child, ctx, bound, extents, out, through));
}

/// Whether the loops `repeating` a value are the value's own repeated work: a reader of it moves with one of them.
/// Readers that move with none are repeated with it, and the repeated work is theirs, which are the values to name.
fn names_the_repetition(repeating: &[Name], readers: Option<&HashSet<Name>>) -> bool {
    !repeating.is_empty()
        && readers.is_none_or(|moves| repeating.iter().any(|name| moves.contains(name)))
}

/// The loops of `around` that repeat a value which reads the coordinates `read` and moves with `moved` of them: the
/// ones down to the innermost coordinate it reads that it does not move with. Placement holds a value at the
/// innermost loop it reads, so it runs once for every trip of these, and takes a value it took before. A loop of
/// one trip, by `extents`, repeats nothing.
fn repeating(
    around: &[Name],
    read: &HashSet<Name>,
    moved: &HashSet<Name>,
    extents: &HashMap<Name, i64>,
) -> Vec<Name> {
    let Some(innermost) = around.iter().rposition(|name| read.contains(name)) else {
        return Vec::new();
    };
    around[..=innermost]
        .iter()
        .filter(|name| !moved.contains(name) && extents.get(name) != Some(&1))
        .copied()
        .collect()
}

// --- which values are made subroutines ------------------------------------------------------------------

/// The values of `body` that are repeated work, each group the values that are one subroutine, in an order that puts
/// a group after the groups its values are computed from, and how every value is read ([`Reads`]). `states` is the
/// reading `body` is the one body of. Values are one subroutine where they are one number with what stands at the places of
/// their indices apart, and every one of them but one is a call of that one ([`by_value`]).
fn heads(body: &Body, states: &InPlace) -> Result<(Vec<Vec<Name>>, Reads)> {
    let reading = Readers::of(body);
    // Every value that computes, with the coordinates around it.
    let mut values: Vec<(Name, Vec<Name>)> = Vec::new();
    let types = said(body);
    let mut consider = |name: Name, stmt: &Statement, stack: &[Name]| {
        if computes(stmt, &types) {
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
    walk(body, &mut Vec::new(), &mut consider);

    // Values of one number, with what stands at the places of their indices apart and every buffer a caller passes
    // unnamed, are one computation, at other places or over other buffers. A copy at one place may compute there with
    // other operations what the value at any place does, where the simplifier folded what it reads: values that read
    // the same buffers and compute their value by one operation are asked too. Each value is asked of the others it is
    // joined to so ([`by_value`]).
    let passed = |buffer: &Name| match states.is_state(*buffer) {
        true => Key::Str(*buffer),
        false => Key::None,
    };
    let numbering = numbered(body, &passed, Chains::Flat, Parameters::Arguments);
    let mut read: HashMap<Name, (BTreeSet<Name>, String)> = HashMap::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let mut buffers: BTreeSet<Name> = stmt.external_reads().into_iter().collect();
        for name in stmt.deps() {
            buffers.extend(
                read.get(&name)
                    .into_iter()
                    .flat_map(|(held, _)| held)
                    .copied(),
            );
        }
        for name in stmt.defines() {
            read.insert(name, (buffers.clone(), operation(stmt)));
        }
    }
    let mut joined: Vec<usize> = (0..values.len()).collect();
    fn root(joined: &mut [usize], at: usize) -> usize {
        match joined[at] == at {
            true => at,
            false => {
                joined[at] = root(joined, joined[at]);
                joined[at]
            }
        }
    }
    let (mut by_number, mut by_reads) = (HashMap::new(), HashMap::new());
    for (at, (name, _)) in values.iter().enumerate() {
        let number = numbering.values.get(name).map(|(number, _)| number.clone());
        let firsts = [
            number.map(|number| *by_number.entry(number).or_insert(at)),
            read.get(name)
                .map(|reads| *by_reads.entry(reads.clone()).or_insert(at)),
        ];
        for first in firsts.into_iter().flatten() {
            let (first, here) = (root(&mut joined, first), root(&mut joined, at));
            joined[here] = first;
        }
    }
    let roots: Vec<usize> = (0..values.len()).map(|at| root(&mut joined, at)).collect();
    let mut alike: HashMap<usize, usize> = HashMap::new();
    for held in &roots {
        *alike.entry(*held).or_default() += 1;
    }
    // The groups, by the place of their first value. A value joined to no other is one of its own.
    let mut groups: Vec<(Vec<Name>, Vec<Site>)> = Vec::new();
    let mut several: Vec<(usize, Vec<Site>)> = Vec::new();
    let mut sites = Sites::of(body, &[]);
    for ((name, _), joined) in values.iter().zip(&roots) {
        let site = match alike[joined] > 1 {
            true => sites.at(*name)?,
            false => None,
        };
        let Some(site) = site else {
            groups.push((vec![*name], Vec::new()));
            continue;
        };
        match several.iter_mut().find(|(held, _)| held == joined) {
            Some((_, held)) => held.push(site),
            None => several.push((*joined, vec![site])),
        }
    }
    for (_, sites) in several {
        let held = by_value(sites)?.into_iter();
        groups.extend(held.map(|sites| (sites.iter().map(Site::name).collect(), sites)));
    }
    let places: HashMap<Name, usize> = values.iter().map(|(name, _)| *name).zip(0..).collect();
    groups.sort_by_key(|(names, _)| names.iter().map(|name| places[name]).min());
    let shape_of = |(_, sites): &(Vec<Name>, Vec<Site>)| -> Option<Shape> {
        let held: Vec<&Site> = sites.iter().collect();
        let in_its_step = |value, buffer| states.in_its_step(value, buffer);
        (!held.is_empty()).then(|| shape(&held, &in_its_step))?
    };
    let shapes: Vec<Option<Shape>> = groups.iter().map(shape_of).collect();
    let mut groups: Vec<Vec<Name>> = groups.into_iter().map(|(values, _)| values).collect();
    let mut of: HashMap<Name, Read> = HashMap::new();
    let stacks: HashMap<Name, Vec<Name>> = values.into_iter().collect();
    let mut folding: HashSet<Name> = HashSet::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let folds = matches!(**stmt, Statement::Accum(_))
            || stmt.deps().iter().any(|name| folding.contains(name));
        for name in stmt.defines() {
            folding.extend(folds.then_some(name));
            let mut read_from = Vec::new();
            reading.of_value(name, &mut read_from);
            let repeated = stacks.get(&name).is_some_and(|stack| {
                let (read, moved) = (reading.read(name), reading.moved(name));
                let repeating = repeating(stack, &read, &moved, &reading.extents);
                let moves = reading.readers_move(&read_from);
                !read_from.is_empty() && names_the_repetition(&repeating, moves.as_ref())
            });
            let into = (read_from.iter())
                .map(|place| reading.stmts[*place].defines().first().copied())
                .collect();
            of.insert(name, Read { repeated, into });
        }
    }
    let shape_of = |group: usize| {
        let alike = |shape: &Option<Shape>| shape.is_some() && *shape == shapes[group];
        shapes.iter().position(alike).unwrap_or(group)
    };
    let shape_of: Vec<usize> = (0..groups.len()).map(shape_of).collect();
    let mut reads = Reads {
        of,
        shape_of: (groups.iter().zip(&shape_of))
            .flat_map(|(group, shape)| group.iter().map(|name| (*name, *shape)))
            .collect(),
        shapes: (0..groups.len())
            .map(|shape| {
                let held = groups.iter().zip(&shape_of).filter(|(_, of)| **of == shape);
                held.map(|(group, _)| group.clone()).collect()
            })
            .collect(),
        folding,
        named: HashSet::new(),
    };
    reads.name(&groups);
    groups.retain(|group| reads.named.contains(&group[0]));
    Ok((ordered(groups, &reading), reads))
}

/// How one value is read: whether a loop repeats it under a reader that moves with that loop, and the values its
/// readers define, `None` for a store.
struct Read {
    repeated: bool,
    into: Vec<Option<Name>>,
}

/// How the values of one body are read, and which of them are repeated work.
struct Reads {
    of: HashMap<Name, Read>,
    /// Per value, the shape it has: how it is read whatever its buffers are called ([`shape`]).
    shape_of: HashMap<Name, usize>,
    /// Per shape, the groups of it, each over buffers of its own.
    shapes: Vec<Vec<Vec<Name>>>,
    /// The values that are a reduction or are computed from one.
    folding: HashSet<Name>,
    /// The values that are repeated work.
    named: HashSet<Name>,
}

impl Reads {
    /// Finds the values of `groups` that are repeated work. Whether a value is computed twice follows from which of the
    /// values it goes into are subroutines: the largest set that says the same of itself.
    fn name(&mut self, groups: &[Vec<Name>]) {
        self.named = groups.iter().flatten().copied().collect();
        loop {
            let kept = groups.iter().filter(|group| self.is_one(group));
            let kept: HashSet<Name> = kept.flatten().copied().collect();
            if kept.len() == self.named.len() {
                return;
            }
            self.named = kept;
        }
    }

    /// The computations the value `name` goes into: what its readers do, up to the first value that is a subroutine,
    /// or the kernel (`None`).
    fn holders(&self, name: Name, out: &mut HashSet<Option<Name>>, seen: &mut HashSet<Name>) {
        for into in self.of.get(&name).into_iter().flat_map(|read| &read.into) {
            match into {
                Some(value) if !self.named.contains(value) => {
                    if seen.insert(*value) {
                        self.holders(*value, out, seen);
                    }
                }
                _ => {
                    out.insert(*into);
                }
            }
        }
    }

    /// Whether `values`, one computation at other places, are repeated work: a loop repeats one of them, or they go
    /// into more than one computation between them. They do not where each goes into one alone and those are one
    /// computation themselves, each with a value of its own: the subroutine of that one computes it once.
    fn repeated(&self, values: &[Name]) -> bool {
        let repeats = |name: &Name| self.of.get(name).is_some_and(|read| read.repeated);
        if values.iter().any(repeats) {
            return true;
        }
        let mut held: HashSet<Option<Name>> = HashSet::new();
        for name in values {
            let mut holders = HashSet::new();
            self.holders(*name, &mut holders, &mut HashSet::new());
            if holders.len() > 1 || holders.into_iter().any(|holder| !held.insert(holder)) {
                return true;
            }
        }
        let shapes = held
            .iter()
            .map(|holder| holder.map(|name| self.shape_of[&name]));
        shapes.collect::<HashSet<_>>().len() > 1
    }

    /// Whether `values`, one computation at other places, are calls of a subroutine: they are repeated work, or compute
    /// over buffers of their own what is. A reduction over two weights is repeated work of the two together. An
    /// operation on two other buffers is another operation.
    fn is_one(&self, values: &[Name]) -> bool {
        let shape = &self.shapes[self.shape_of[&values[0]]];
        let folds = || shape.len() > 1 && self.folding.contains(&values[0]);
        self.repeated(values)
            || shape
                .iter()
                .any(|group| !group.contains(&values[0]) && self.repeated(group))
            || folds() && self.repeated(&shape.concat())
    }
}

/// The groups `found` in an order that puts a group after the groups its values are computed from, so the subroutine
/// of each calls the ones its values read. Groups that read each other, which one computation at two depths can, keep
/// the order of their first values.
fn ordered(found: Vec<Vec<Name>>, reading: &Readers) -> Vec<Vec<Name>> {
    let group_of: HashMap<Name, usize> = found
        .iter()
        .enumerate()
        .flat_map(|(at, group)| group.iter().map(move |name| (*name, at)))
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
                .flat_map(|name| reaches.get(name).into_iter().flatten())
                .copied()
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
    placed.into_iter().map(|at| found[at].clone()).collect()
}

/// `body` with the values that are repeated work made subroutines; `body` itself where it holds none.
fn placed(body: &Body, states: &InPlace) -> Result<Body> {
    let (groups, reads) = heads(body, states)?;
    let mut out = body.clone();
    for group in groups {
        // The values the outline makes one subroutine are asked what their group was: three reads of a padded row under
        // three tests are three values read once each.
        if let Some((kept, _)) =
            outline_values(&out, &group, &[], &[], &|values| reads.is_one(values))?
        {
            out = kept;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{Statement, reductions_outlined};
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    #[test]
    fn the_cut_reads_every_reduction_as_its_reader_takes_it() {
        // One sum is read once, so the kernel holds it written out; the other is rounded by its one reader. The cut
        // reads both as calls, the rounding the second one's last statement, and a scope that folds nothing as it is.
        let body = body(
            "for i in 0..4:
  for k in 0..8:
    x = load a[i, k]
    s <- add(s, x) over k
  o[i] = s
  for k in 0..6:
    y = load b[i, k]
    t <- add(t, y) over k
  bf16 r = t
  q[i] = r",
        );
        let outlined = reductions_outlined(&normalize_body(&body).unwrap()).unwrap();
        let mut results = Vec::new();
        outlined
            .map_reached(&mut |target| {
                let last = target.body.definitions()[&target.result].clone();
                results.push(matches!(*last, Statement::Assign(_)));
                Ok::<_, crate::Error>(target)
            })
            .unwrap();
        results.sort();
        assert_eq!(results, [false, true]);
        assert!(outlined.accums().is_empty());
        assert!(reductions_outlined(&outlined).unwrap().ptr_eq(&outlined));
    }
}
