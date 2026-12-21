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

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use super::in_place::InPlace;
use super::outline::{Shape, Site, Sites, by_subroutine, outline_value, outline_values, shape};
use super::{canonical_subroutine, folded, inner_ctx, without_accum};
use crate::axis::Axis;
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expression, Num, SimplifyCtx};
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
pub(super) struct Readers {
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
    pub(super) fn of(body: &Body) -> Readers {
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
/// reading `body` is the one body of. Values are one subroutine where they are read one way ([`Site::read`]), or one of
/// them is another at a place of its own ([`Site::placed_at`]).
fn heads(body: &Body, states: &InPlace) -> Result<(Vec<Vec<Name>>, Reads)> {
    let reading = Readers::of(body);
    let values = candidates(body);
    let sketches = sketches(&reading.stmts);
    let mut alike: HashMap<u64, usize> = HashMap::new();
    for (name, _) in &values {
        *alike.entry(sketches[name]).or_default() += 1;
    }
    // The groups, by the place of their first value. A value whose sketch no other has is one of its own.
    let mut groups: Vec<(Vec<Name>, Vec<Site>)> = Vec::new();
    let mut several: Vec<(u64, Vec<Site>)> = Vec::new();
    let mut sites = Sites::of(body, &[]);
    for (name, _) in &values {
        let sketch = sketches[name];
        let site = match alike[&sketch] > 1 {
            true => sites.at(*name)?,
            false => None,
        };
        match (site, several.iter_mut().find(|(held, _)| *held == sketch)) {
            (None, _) => groups.push((vec![*name], Vec::new())),
            (Some(site), Some((_, held))) => held.push(site),
            (Some(site), None) => several.push((sketch, vec![site])),
        }
    }
    for (_, sites) in several {
        let held = by_subroutine(sites)?.into_iter();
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
    let shape_of = |group: usize| {
        let alike = |shape: &Option<Shape>| shape.is_some() && *shape == shapes[group];
        shapes.iter().position(alike).unwrap_or(group)
    };
    let shape_of: Vec<usize> = (0..groups.len()).map(shape_of).collect();
    let mut reads = Reads::of(&reading, values, &groups, &shape_of);
    reads.name(&groups);
    groups.retain(|group| reads.named.contains(&group[0]));
    Ok((ordered(groups, &reading), reads))
}

/// Every value of `body` that computes, with the coordinates around it, in the order of the walk: a reduction after
/// the loop that folds it. A value under a condition is none, nor is a reduction its loop does not seed or another
/// statement reads while it runs.
pub(super) fn candidates(body: &Body) -> Vec<(Name, Vec<Name>)> {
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
    values
}

/// Per value, what its statements are and what they read of other values, with no coordinate, no buffer and no literal
/// in it: two values that are read one way have one sketch, and most others are told apart by it at no cost.
fn sketches(stmts: &[Arc<Statement>]) -> HashMap<Name, u64> {
    let mut out: HashMap<Name, u64> = HashMap::new();
    for stmt in stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let defined = stmt.defines();
        let mut read: Vec<u64> = stmt
            .deps()
            .iter()
            .filter(|name| !defined.contains(name))
            .filter_map(|name| out.get(name).copied())
            .collect();
        read.sort_unstable();
        for (place, name) in defined.iter().enumerate() {
            let mut hasher = DefaultHasher::new();
            (stmt.ty().name(), place, &read).hash(&mut hasher);
            out.insert(*name, hasher.finish());
        }
    }
    out
}

/// How one value is read: whether a loop repeats it under a reader that moves with that loop, and the values its
/// readers define, `None` for a store.
pub(super) struct Read {
    pub(super) repeated: bool,
    into: Vec<Option<Name>>,
}

/// How the values of one body are read, and which of them are repeated work.
pub(super) struct Reads {
    pub(super) of: HashMap<Name, Read>,
    /// Per value, the shape it has: how it is read whatever its buffers are called ([`shape`]).
    shape_of: HashMap<Name, usize>,
    /// Per shape, the groups of it, each over buffers of its own.
    pub(super) shapes: Vec<Vec<Vec<Name>>>,
    /// The values that are a reduction or are computed from one.
    folding: HashSet<Name>,
    /// The values that are repeated work.
    pub(super) named: HashSet<Name>,
}

impl Reads {
    /// How the values of the body `reading` reads are read: `values` are its [`candidates`], `groups` the values that
    /// are one subroutine, and `shape_of` the first group of each group's shape.
    pub(super) fn of(
        reading: &Readers,
        values: Vec<(Name, Vec<Name>)>,
        groups: &[Vec<Name>],
        shape_of: &[usize],
    ) -> Reads {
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
        Reads {
            of,
            shape_of: (groups.iter().zip(shape_of))
                .flat_map(|(group, shape)| group.iter().map(|name| (*name, *shape)))
                .collect(),
            shapes: (0..groups.len())
                .map(|shape| {
                    let held = groups.iter().zip(shape_of).filter(|(_, of)| **of == shape);
                    held.map(|(group, _)| group.clone()).collect()
                })
                .collect(),
            folding,
            named: HashSet::new(),
        }
    }

    /// Finds the values of `groups` that are repeated work. Whether a value is computed twice follows from which of the
    /// values it goes into are subroutines: the largest set that says the same of itself.
    pub(super) fn name(&mut self, groups: &[Vec<Name>]) {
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
    #[cfg(test)]
    let started = std::time::Instant::now();
    let (groups, reads) = heads(body, states)?;
    #[cfg(test)]
    super::by_number::compare::compared(
        body,
        states,
        &groups,
        &reads.shapes.concat(),
        started.elapsed(),
    );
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

    /// The normal form of `given`, as text; written out and normalized again it is itself.
    fn formed(given: &str) -> String {
        let normal = normalize_body(&body(given)).unwrap();
        let again = written_out_afresh(&text(&normal));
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
    fn rows_read_at_one_multiple_and_offsets_that_are_multiples_of_it_are_one_subroutine_over_the_rows_read()
     {
        // Three blocks of one weight at rows 0, 64 and 128, each read at every sixteenth row. The sum of such a row
        // is read by sixteen columns: one subroutine over the twelve rows the blocks read between them, called at
        // the column's group moved by its block. It does not stand over the 177 rows a flat row would take.
        let seen = formed(
            "for k in 0..64:
  for e in 0..8:
    y0 = load X[16 * (k / 16), e]
    z0 <- add(z0, y0) over e
    y1 = load X[16 * (k / 16) + 64, e]
    z1 <- add(z1, y1) over e
    y2 = load X[16 * (k / 16) + 128, e]
    z2 <- add(z2, y2) over e
  own = load O[k]
  a = z0 * own
  b = z1 + own
  d = z2 - own
  u = a * b
  v = u * d
  out[k] = v",
        );
        assert_eq!(seen.matches(") -> ").count(), 1, "{seen}");
        assert!(seen.contains("(p0 in 0..12) -> acc0:"), "{seen}");
        assert!(seen.contains("load X[16 * p0, a0]"), "{seen}");
        for moved in ["](a0 / 16)", "](a0 / 16 + 4)", "](a0 / 16 + 8)"] {
            assert!(seen.contains(moved), "{seen}");
        }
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
        // The loop over the groups is `a2` or `a3`, as the two sums stand.
        assert!(
            ["](a0, a2)", "](a2, a0)", "](a0, a3)", "](a3, a0)"]
                .iter()
                .any(|call| seen.contains(call)),
            "{seen}"
        );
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
        // So are the two sums, and the decode is repeated by the rows of `X` within the one subroutine of them.
        assert_eq!(seen.matches(") -> ").count(), 2, "{seen}");
        assert!(
            seen.contains("[A, SA, X](") && seen.contains("[B, SB, X]("),
            "{seen}"
        );
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
    }

    #[test]
    fn a_value_one_computation_holds_is_computed_once_however_often_it_is_read() {
        // A sum read by a gate and by the product with it: the kernel computes it once and names nothing.
        let nest = |weights: &str, name: &str| {
            format!(
                "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      w = load {weights}[k, j]
      p = x * w
      s <- add(s, p) over k
    a = sigmoid(s)
    b = a * s
    {name}[i, j] = b
"
            )
        };
        let seen = formed(nest("W", "out").trim_end());
        assert!(!seen.contains("sub "), "{seen}");
        // Computed again for every row of an outer loop, what the gate gives is the repeated work, and not the sum.
        let outer = "for c in 0..2:
  for i in 0..4:
    for j in 0..8:
      for k in 0..16:
        x = load X[i, k]
        w = load W[k, j]
        p = x * w
        s <- add(s, p) over k
      a = sigmoid(s)
      b = a * s
      m = load M[c, i]
      v = m * b
      out[c, i, j] = v";
        let seen = formed(outer);
        assert_eq!(seen.matches(") -> ").count(), 1, "{seen}");
        assert!(seen.contains("sigmoid(acc0)"), "{seen}");
        // Read by the product with the weight as well, the sum goes into two.
        let seen = formed(&outer.replace("v = m * b", "u = m * b\n      v = u - s"));
        assert_eq!(seen.matches(") -> ").count(), 2, "{seen}");
        // Two such sums over two weights are one subroutine, and two products of two pairs of buffers are none.
        let seen = formed(&format!(
            "{}{}",
            nest("W", "out"),
            nest("V", "other").trim_end()
        ));
        assert_eq!(
            (
                seen.matches(") -> ").count(),
                seen.matches(" <- add(").count()
            ),
            (1, 1),
            "{seen}"
        );
        let seen = formed(
            "for i in 0..4:
  a = load A[i]
  b = load B[i]
  c = load C[i]
  d = load D[i]
  p = a * b
  q = c * d
  r = p - q
  out[i] = r",
        );
        assert!(!seen.contains("sub "), "{seen}");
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
    one[i, j] = r
  for c in 0..3:
    for e in 0..8:
      m = load M[c, e]
      for k in 0..16:
        x = load X[i, k]
        w = load W[e, k]
        p = x * w
        t <- add(t, p) over k
      f16 q = t
      b = m * q
      u <- add(u, b) over e
    out[c, i] = u",
        );
        assert_eq!(seen.matches(") -> ").count(), 1, "{seen}");
        let kernel = seen.find("\nfor ").unwrap();
        assert!(
            seen[..kernel].contains("f16 v") && !seen[kernel..].contains("f16 "),
            "{seen}"
        );
    }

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

    #[test]
    fn a_value_read_through_a_clamp_is_over_the_cells_the_clamp_takes() {
        // A projection of a row read at `j < 4 ? j : 0`: the row is the parameter, over the four rows the clamp
        // takes, and the sixty-four columns that read it call it at the clamp.
        let seen = formed(
            "for c in 0..2:
  for i in 0..4:
    for j in 0..64:
      for k in 0..16:
        x = load X[j < 4 ? j : 0, k]
        w = load W[k, i]
        p = x * w
        s <- add(s, p) over k
      m = load M[c, j]
      b = m * s
      out[c, i, j] = b",
        );
        assert!(seen.contains("(p0 in 0..4, p1 in 0..4) -> acc0:"), "{seen}");
        assert!(seen.contains("a2 < 4 ? a2 : 0"), "{seen}");
    }

    #[test]
    fn a_test_a_value_takes_is_no_parameter() {
        // A padded read, read by two weights: its two indices are expressions of the column and its test reads the column
        // itself. A test is no parameter, so the value is over the row and the column.
        let seen = formed(
            "for c in 0..2:
  for i in 0..4:
    for j in 0..8:
      a = load H[i, j < 3 ? j + 1 : 0]
      b = load X[i, j < 3 ? 0 : j - 3]
      s = select:
        a when j < 3
        b when true
      m = load M[c, j]
      v = m * s
      out[c, i, j] = v",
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

    /// Two taps of a padded row: the history ahead of the first `held` rows of the tokens, and the same one step on.
    fn taps(held: [&str; 2], read: &str) -> String {
        formed(&format!(
            "for t in 0..12:
  for c in 0..16:
    a = load H[c, {0} ? t + 1 : 0]
    b = load X[c, {0} ? 0 : t - 3]
    s = select:
      a when {0}
      b when true
    d = load H[c, {1} ? t + 2 : 0]
    e = load X[c, {1} ? 0 : t - 2]
    u = select:
      d when {1}
      e when true
    w = load P[c, 0]
    y = load P[c, 1]
    f = w * s
    g = y * u
{read}",
            held[0], held[1]
        ))
    }

    #[test]
    fn values_that_number_alike_under_other_tests_are_each_read_once() {
        // The second tap is the first one step on, so their sum is one reduction over two taps, which reads the
        // row's value once: no value is repeated work.
        let seen = taps(["t < 3", "t < 2"], "    v = f + g\n    out[t, c] = v");
        assert!(!seen.contains("sub "), "{seen}");
    }

    #[test]
    fn two_taps_of_two_outputs_are_one_subroutine_a_step_apart() {
        // The offset is the call's, and a test moves with what it compares.
        let seen = taps(["t < 3", "t < 2"], "    one[t, c] = f\n    two[t, c] = g");
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
        assert!(
            seen.contains("(p0 in 0..13, p1 in 0..16) -> v0:")
                || seen.contains("(p0 in 0..16, p1 in 0..13) -> v0:"),
            "{seen}"
        );
        assert!(seen.contains("a1 + 1"), "{seen}");
    }

    #[test]
    fn two_taps_whose_tests_do_not_move_with_their_rows_stay_apart() {
        // One test for both: the second tap reads the row one step on, and pads the same tokens.
        let seen = taps(["t < 3", "t < 1"], "    one[t, c] = f\n    two[t, c] = g");
        assert!(!seen.contains("sub "), "{seen}");
    }

    #[test]
    fn one_reduction_over_two_weights_is_one_subroutine() {
        // The gate and the up projection are one sum over two weights: one subroutine, called over each. Over a shorter
        // row the up projection is another computation, and both stay where they are read.
        let given = |columns: usize| {
            format!(
                "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      g = load G[j, k]
      p = x * g
      s <- add(s, p) over k
    for k in 0..{columns}:
      y = load X[i, k]
      u = load U[j, k]
      q = y * u
      t <- add(t, q) over k
    e = sigmoid(s)
    a = s * e
    r = a * t
    out[i, j] = r"
            )
        };
        let seen = formed(&given(16));
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
        assert_eq!(seen.matches(" = call ").count(), 2, "{seen}");
        let seen = formed(&given(12));
        assert_eq!(seen.matches(" = call ").count(), 0, "{seen}");
    }

    #[test]
    fn a_reduction_of_a_step_and_one_of_its_state_are_two_computations() {
        // The step folds the state before it against one weight, and the kernel folds the state against another. The
        // one reads the step before and the other calls the recurrence, so no subroutine is both, and each is
        // computed once.
        let seen = formed(
            "sub state(t in 0..3, i in 0..4, r in 0..2) -> v seed 0.5:
  for k in 0..4:
    w = load W[i, k]
    b = recur(t - 1, k, r)
    p = w * b
    s <- add(s, p) over k
  u = load U[t, i]
  v = s + u
for t in 0..3:
  for i in 0..4:
    for r in 0..2:
      for k in 0..4:
        q = load Q[i, k]
        b = call state[W, U](t, k, r)
        p = q * b
        s <- add(s, p) over k
      out[t, i, r] = s",
        );
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
    }

    #[test]
    fn a_clamp_of_a_quotient_moves_with_the_quotient() {
        // Three rows of a flattened axis read one row of each buffer, the second under a clamp. The sum of the two
        // reductions is the same in all three, and it is the one value to call: each of the two is read once there.
        let seen = formed(
            "for i in 0..24:
  for s in 0..4:
    for k in 0..8:
      x = load X[i // 3, k]
      w = load W[s, k]
      p = x * w
      a <- add(a, p) over k
    for k in 0..8:
      y = load Y[s < 2 ? i // 3 : 0, k]
      v = load V[s, k, k]
      q = y * v
      b <- maximum(b, q) over k
    c = a + b
    g = load G[i]
    r = c * g
    out[i, s] = r",
        );
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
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
for m in 0..3:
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
        // shifted row tells the row, so one subroutine over the rows the two read between them computes the padded
        // one, however each tap spells its test: the first row's is an equality.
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
        assert!(seen.contains("(p0 in 0..9) -> acc0:"), "{seen}");
        assert!(seen.contains("load T[p0 < 2 ? 0 : p0 - 2, "), "{seen}");
        assert!(
            seen.contains("](a0)") && seen.contains("](a0 + 1)"),
            "{seen}"
        );
    }

    #[test]
    fn two_columns_of_a_pair_are_one_subroutine_over_the_columns() {
        // The two columns of a pair are read at `2 * j` and `2 * j + 1`, beside the pair's group of eight: between
        // them the calls read every column of the group.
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
        assert!(
            seen.contains("(p0 in 0..2, p1 in 0..16) -> acc0:"),
            "{seen}"
        );
        assert!(
            seen.contains("](p1, 2 * p0)") && seen.contains("](p1, 2 * p0 + 1)"),
            "{seen}"
        );
    }

    #[test]
    fn a_box_holds_no_value_between_the_parts_the_calls_read() {
        // Three rows of every 64 are read, in one way: the box is the blocks and the three rows, not the 451 rows
        // from the first to the last. Read on to the 64th row, the three parts are every row.
        let given = |last: usize| {
            formed(&format!(
                "for b in 0..8:
  for k in 0..8:
    x = load A[64 * b, k]
    a <- add(a, x) over k
    y = load A[64 * b + 1, k]
    c <- add(c, y) over k
    z = load A[64 * b + {last}, k]
    d <- add(d, z) over k
  p = a * c
  q = p * d
  out[b] = q"
            ))
        };
        let seen = given(2);
        assert!(seen.contains("(p0 in 0..8, p1 in 0..3) -> acc0:"), "{seen}");
        assert!(seen.contains("load A[64 * p0 + p1, "), "{seen}");
        let seen = given(63);
        assert!(seen.contains("(p0 in 0..9, p1 in 0..3) -> acc0:"), "{seen}");
        assert!(seen.contains("](a0 + 1, 0)"), "{seen}");
    }

    #[test]
    fn two_rows_read_alike_stand_in_one_order_however_far_on_they_are_read() {
        // Two rows of one buffer are read alike, half a head apart, by a query head and by the key head sixteen on.
        // Nothing but their offsets tells the two arguments apart, and those are `0` and `4`, and `128` and `132`.
        let given = |at: usize, out: &str| {
            format!(
                "for h in 0..16:
  for d in 0..4:
    for k in 0..8:
      x = load A[8 * h + d + {at}, k]
      a <- add(a, x) over k
      y = load A[8 * h + d + {}, k]
      b <- add(b, y) over k
    v = a * b
    w = exp(v)
    {out}[h, d] = w",
                at + 4
            )
        };
        let seen = formed(&format!("{}\n{}", given(0, "q"), given(128, "r")));
        assert!(
            seen.contains("](a0, a1)") || seen.contains("](a1, a0)"),
            "{seen}"
        );
        assert!(
            seen.contains("a0 + 16") || seen.contains("a1 + 16"),
            "{seen}"
        );
    }

    #[test]
    fn a_half_of_a_row_read_beside_the_whole_row_is_read_the_same_way() {
        // The rotary embedding reads a projection at its own column, at `8 * h + d`, and at the column half a head
        // on, where a test keeps the column in the head. Both are the column, so one subroutine is over it.
        let seen = formed(
            "for h in 0..4:
  for d in 0..8:
    for k in 0..16:
      x = load A[8 * h + d, k]
      a <- add(a, x) over k
      y = load A[8 * h + (d < 4 ? d : 0) + 4, k]
      c <- add(c, y) over k
    v = a * c
    out[h, d] = v",
        );
        assert_eq!(seen.matches("sub s_").count(), 1, "{seen}");
        assert!(seen.contains("(p0 in 0..32) -> acc0:"), "{seen}");
    }

    #[test]
    fn a_flat_index_a_site_writes_whole_is_its_row_and_its_column() {
        // One site reads the flat index as a row and a column, beside the row; the other reads it whole, beside its
        // quotient. Of whole rows the flat index is a row and a column there too. One cell less is no whole rows: a
        // subroutine over rows and columns would read past the buffers, and the row and the column are a flat index.
        let given = |whole: usize, rows: usize| {
            formed(&format!(
                "for i in 0..{whole}:
  for j in 0..8:
    for k in 0..8:
      a = load A[8 * i + j, k]
      b = load B[i, k]
      p = a * b
      s <- add(s, p) over k
    out[i, j] = s
for n in 0..3:
  for m in 0..{rows}:
    for k in 0..8:
      c = load A[m, k]
      d = load B[m / 8, k]
      q = c * d
      t <- add(t, q) over k
    e = load C[n, m]
    f = t * e
    r <- add(r, f) over m
  out2[n] = r"
            ))
        };
        let seen = given(4, 32);
        assert!(seen.contains("(p0 in 0..4, p1 in 0..8) -> acc0:"), "{seen}");
        assert!(seen.contains("load A[8 * p0 + p1, "), "{seen}");
        assert!(seen.contains("out[a2, a3] = v2"), "{seen}");
        // The other site reads the cell that is left out.
        let seen = given(4, 31);
        assert!(seen.contains("](a1 / 8, a1 % 8)"), "{seen}");
        let seen = given(3, 31);
        assert!(seen.contains("(p0 in 0..31) -> acc0:"), "{seen}");
        assert!(seen.contains("load B[p0 / 8, "), "{seen}");
        assert!(seen.contains("](8 * a0 + a2)"), "{seen}");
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

    /// Two sums of products over a row of `X` and a row of `Y`, at the rows `one` and at the rows `other`.
    fn two_sums(one: [&str; 2], other: [&str; 2]) -> String {
        formed(&format!(
            "for i in 0..8:
  for j in 0..8:
    for k in 0..16:
      a = load X[{}, k]
      b = load Y[{}, k]
      p = a * b
      s <- add(s, p) over k
      c = load X[{}, k]
      d = load Y[{}, k]
      q = c * d
      t <- add(t, q) over k
    v = s - t
    out[i, j] = v",
            one[0], one[1], other[0], other[1]
        ))
    }

    #[test]
    fn a_value_at_one_place_is_a_call_of_the_value_at_any() {
        // The product of any row with a row of `Y`, and the product of the last row with it.
        let seen = two_sums(["i", "j"], ["7", "j"]);
        assert_eq!(seen.matches("sub ").count(), 1, "{seen}");
        assert!(
            seen.contains("](7, a1)") || seen.contains("](a1, 7)"),
            "{seen}"
        );
        // The box spans what its calls read, so the row after the last widens it.
        let seen = two_sums(["i", "j"], ["8", "j"]);
        assert!(seen.contains("p0 in 0..9, p1 in 0..8) -> acc0:"), "{seen}");
        // One row of both, and the two rows 3 and 4: no row is both.
        let seen = two_sums(["i", "i"], ["3", "3"]);
        assert_eq!(seen.matches("-> acc0:").count(), 1, "{seen}");
        let seen = two_sums(["i", "i"], ["3", "4"]);
        assert!(!seen.contains("](3)") && !seen.contains("](4)"), "{seen}");
    }

    #[test]
    fn a_value_at_places_that_move_together_is_a_call_of_the_value_at_any() {
        // Any row of `X` with any of `Y`, beside the rows of one number.
        let seen = two_sums(["i", "j"], ["j", "j"]);
        assert_eq!(seen.matches("-> acc0:").count(), 1, "{seen}");
        assert!(seen.contains("](a1, a1)"), "{seen}");
        // A row in two digits that the other reads apart.
        let seen = two_sums(["i", "j"], ["8 * i + j", "j"]);
        assert_eq!(seen.matches("-> acc0:").count(), 1, "{seen}");
        assert!(seen.contains("(8 * a0 + a1, a1)"), "{seen}");
        // Neither is the other: the rows of one number, and a row beside the next.
        let seen = two_sums(["j", "j"], ["j", "j + 1"]);
        assert_eq!(seen.matches(" <- add(").count(), 2, "{seen}");
    }

    #[test]
    fn a_value_of_two_rows_of_a_block_is_the_value_of_the_two_swapped() {
        // A row of a block is `8 * b + i`: the block and the row in it are read apart, though no index reads either
        // alone.
        let product = |v: &str, i: &str, j: &str| {
            format!(
                "      for k in 0..16:
        q{v} = load X[8 * b + {i}, c + 4, k]
        r{v} = load X[8 * b + {j}, c, k]
        p{v} = q{v} * r{v}
        s{v} <- add(s{v}, p{v}) over k
"
            )
        };
        let seen = formed(&format!(
            "for b in 0..4:
 for c in 0..4:
  for i in 0..8:
    for j in 0..8:
{}{}      e = exp(sa)
      v = e - sb
      out[b, c, i, j] = v",
            product("a", "i", "j"),
            product("b", "j", "i")
        ));
        assert_eq!(seen.matches(" <- add(").count(), 1, "{seen}");
    }

    #[test]
    fn a_window_at_one_token_is_the_window_at_any_token_there() {
        // A causal window reads the history where `a + t < 3` and the tokens behind it. At token 2 one slot reads the
        // history, at a cell of its own, and the test is an equality: the same computation all the same.
        let window = |v: &str, t: &str, bound: i64| {
            format!(
                "    for a{v} in 0..4:
      h{v} = load H[i, a{v} + {t} < {bound} ? a{v} + {t} : 0]
      x{v} = load X[a{v} + {t} < {bound} ? 0 : a{v} + {t} - {bound}, i]
      c{v} = load C[i, a{v}]
      w{v} = select:
        h{v} when a{v} + {t} < {bound}
        x{v} when true
      p{v} = c{v} * w{v}
      s{v} <- add(s{v}, p{v}) over a{v}
    y{v} = exp(s{v})
"
            )
        };
        let nest = |last: String| {
            let (any, first) = (window("g", "j", 3), window("k", "0", 3));
            formed(&format!(
                "for i in 0..8:\n  for j in 0..9:\n{any}{first}{last}    r = yg * yk\n    q = r * yl\n    out[i, j] = q"
            ))
        };
        let seen = nest(window("l", "2", 3));
        assert_eq!(
            (
                seen.matches(") -> ").count(),
                seen.matches(" <- add(").count()
            ),
            (1, 1),
            "{seen}"
        );
        assert!(
            seen.contains("(a0, 0)") && seen.contains("(a0, 2)"),
            "{seen}"
        );
        // A window over another history is another computation, whichever token it is read at.
        let seen = nest(window("l", "2", 4));
        assert_eq!(seen.matches(" <- add(").count(), 2, "{seen}");
    }

    #[test]
    fn a_read_that_says_a_part_of_a_parameter_agrees_with_the_one_that_says_it_whole() {
        // A head is scaled by the norm of its group of six: one read says the head, the other its group alone.
        let nest = |group: &str| {
            let scaled = |v: &str, head: &str, group: &str, row: &str| {
                format!(
                    "    x{v} = load X[{head}, {row}]\n    w{v} = load W[{row}, {group}]\n    m{v} = x{v} * w{v}\n    y{v} = exp(m{v})\n"
                )
            };
            let any = scaled("g", "h", "h / 6", "i");
            let there = scaled("k", "6 * (j / 2) + a + 12", group, "0");
            formed(&format!(
                "for i in 0..3:\n  for h in 0..24:\n{any}    out[i, h] = yg\nfor j in 0..4:\n  for a in 0..6:\n{there}    \
                 last[j, a] = yk"
            ))
        };
        let seen = nest("j / 2 + 2");
        assert_eq!(
            (seen.matches(") -> ").count(), seen.matches("exp(").count()),
            (1, 1),
            "{seen}"
        );
        // Scaled by the norm of another group it is another computation.
        let seen = nest("j / 2 + 1");
        assert_eq!(seen.matches("exp(").count(), 2, "{seen}");
    }

    #[test]
    fn a_value_read_backwards_is_the_value_read_forwards() {
        let nest = |x: &str, y: &str| {
            let one = |v: &str, x: &str, y: &str| {
                format!(
                    "  x{v} = load X[{x}]\n  y{v} = load Y[{y}]\n  p{v} = x{v} * y{v}\n  e{v} = exp(p{v})\n"
                )
            };
            formed(&format!(
                "for i in 0..8:\n{}{}  r = ea / eb\n  out[i] = r",
                one("a", "i", "i"),
                one("b", x, y)
            ))
        };
        let seen = nest("7 - i", "7 - i");
        assert_eq!(
            (seen.matches(") -> ").count(), seen.matches("exp(").count()),
            (1, 1),
            "{seen}"
        );
        // One buffer backwards and the other forwards is another computation.
        let seen = nest("7 - i", "i");
        assert_eq!(
            (seen.matches(") -> ").count(), seen.matches("exp(").count()),
            (0, 2),
            "{seen}"
        );
    }

    #[test]
    fn a_value_whose_test_never_holds_is_at_no_place_of_another() {
        // A product of two rows, summed where the first is the lower. Where that never holds the sum is zero, and
        // zero says nothing of which rows it would read: they could lie outside the buffer.
        let nest = |one: &str, other: &str| {
            let summed = |v: &str, one: &str, other: &str| {
                format!(
                    "    for e{v} in 0..4:\n      x{v} = load X[{one}, e{v}]\n      y{v} = load X[{other}, e{v}]\n      m{v} = x{v} \
                     * y{v}\n      h{v} = select:\n        m{v} when {one} < {other}\n        z when true\n      s{v} <- add(s{v}, h{v}) over e{v}\n"
                )
            };
            let (any, there) = (summed("a", "(j + 1)", "(i + 8)"), summed("b", one, other));
            formed(&format!(
                "let f32 z = 0.0\nfor i in 0..4:\n  for j in 0..8:\n{any}{there}    p = exp(sa)\n    q = sigmoid(sb)\n    r = p * q\n    \
                 out[i, j] = r"
            ))
        };
        let never = nest("(i + j)", "(i / 2)");
        assert_eq!(never.matches(") -> ").count(), 0, "{never}");
        let sometimes = nest("(i + j)", "(j + 2)");
        assert_eq!(sometimes.matches(" <- add(").count(), 1, "{sometimes}");
    }
}
