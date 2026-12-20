//! Sibling nests: what each store of a kernel computes is a nest of free loops, and the nests share the loops that are
//! one coordinate. Which coordinates are one is read off the nests alone, never off how the body was joined, so a
//! kernel has one set of loops whatever it was joined from.
//!
//! A nest is read alone: the free loops around one store and everything the store reads. The nests are taken in the
//! order of what they compute, and each has its coordinates in storage order ([`storage_order`]).
//!
//! - *Rounds in order.* A loop that loads what it stores at another value of its axis runs its rounds in order
//!   ([`in_rounds`]). The nests in it share it; it stands outside their other loops, and in one of its rounds its
//!   coordinate is one value in all of them ([`apart`]).
//!
//! - *Digits.* A coordinate one nest reads by a quotient (`h / 3`) and another by its parts is compared by its digits,
//!   cut by every divisor any nest reads it by ([`cut`]). Digits every nest reads together are one loop again
//!   ([`rejoined`]).
//! - *One coordinate.* A nest shares every loop it may share. The loops of the nests are one by their extent, once
//!   cut, a digit to a digit and a whole loop to a whole loop, the first free one in storage order
//!   ([`Shared::by_extent`]). No two coordinates of one nest are one, nor two of different extents. Where data runs
//!   between two nests, a loop is one only where each round of the loading nest loads what that round or an earlier one
//!   stores, through no nest outside the loop ([`Shared::joins`]). Data to a later round makes the loop run its rounds
//!   in order.
//! - *Which nest goes first* is what the nests load, never the order the body stands in: a kernel stores each cell
//!   once, and a load of a buffer the kernel stores reads what the kernel stores there, so a nest stands behind every
//!   one that stores what it loads. Two stores that are not provably of other cells are an error ([`stored_once`]).
//! - *The order* of the loops is storage order, the loops that run their rounds in order outermost ([`Shared::order`]).
//! - *Nests that load each other's stores* are an error ([`circular`]): a value of them is defined by itself.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::{loop_over, nest_over, storage_order};
use super::ranges::{canonical_directions, reductions_to_turn};
use super::siblings::reductions_apart;
use super::{extend_simplify_ctx, operations, until_final};
use crate::axis::{Axis, Dim};
use crate::body::{Body, exposed_defines, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expr, Expression, Interval, SimplifyCtx};
use crate::numbering::{Chains, Form, Number, Place, Touch, digest, touches};
use crate::statement::*;
use crate::text::body_text;
use crate::{Error, Name, Result};

/// The normal form of `body`'s operations over the loops its nests share ([`merge_sibling_nests`]).
pub(crate) fn operations_over_shared_loops(body: &Body) -> Result<Body> {
    until_final(operations(body)?, "the merge of sibling nests", |out| {
        let merged = merge_sibling_nests(out)?;
        // Where every store stands under the loops it stood under, and no load reads what the body stores, the body is
        // the one it was.
        if !loads_a_store(out) && placement(&merged) == placement(out) {
            return Ok(None);
        }
        let merged = operations(&merged)?;
        // Two bodies compare equal over loops of other windows; the text tells them apart.
        let unchanged = merged == *out && body_text(&merged)? == body_text(out)?;
        Ok((!unchanged).then_some(merged))
    })
}

/// Whether `body` loads a buffer it stores.
fn loads_a_store(body: &Body) -> bool {
    let (mut loaded, mut stored) = (HashSet::new(), HashSet::new());
    body.walk(&mut |here| match &**here.stmt() {
        Statement::Load(load) => {
            loaded.insert(load.input.clone());
        }
        Statement::Write(write) => {
            stored.insert(write.output.clone());
        }
        _ => {}
    });
    !loaded.is_disjoint(&stored)
}

/// Where the stores of `body` stand: each loop that stores by its extent and window over what stands in it, and each
/// store by its buffer and its indices, every loop named by its depth and siblings in no order; and how many updates
/// of a fold it holds. Where a load or a loop that only folds stands is the normal form's, not the merge's, but a fold
/// the merge writes in two nests stays two.
fn placement(body: &Body) -> (Vec<String>, usize) {
    let mut folds = 0;
    body.walk(&mut |here| folds += matches!(&**here.stmt(), Statement::Accum(_)) as usize);
    (placed(body, &mut HashMap::new()), folds)
}

fn placed(body: &Body, depth: &mut HashMap<Name, Expression>) -> Vec<String> {
    let spelled = |index: &[Expression], depth: &HashMap<Name, Expression>| -> Vec<String> {
        index
            .iter()
            .map(|at| at.substitute(depth).to_string())
            .collect()
    };
    let mut out = Vec::new();
    for stmt in body.stmts() {
        let part = match &**stmt {
            Statement::Loop(_) if !stmt.has_side_effects() => continue,
            Statement::Loop(held) => {
                let name = held.axis.name.clone();
                let was = depth.insert(name.clone(), Expression::var(&format!("d{}", depth.len())));
                let inner = placed(&held.body, depth).join(" ");
                match was {
                    Some(was) => depth.insert(name, was),
                    None => depth.remove(&name),
                };
                let free = free_loop(stmt).is_some();
                format!(
                    "({free} {:?} {:?} {inner})",
                    held.axis.extent, held.axis.window
                )
            }
            Statement::Write(write) => {
                format!("{}={:?}", write.output, spelled(&write.index, depth))
            }
            _ => {
                let inner: Vec<String> = stmt
                    .nested()
                    .iter()
                    .flat_map(|nested| placed(nested, depth))
                    .collect();
                if inner.is_empty() {
                    continue;
                }
                format!("[{}]", inner.join(" "))
            }
        };
        out.push(part);
    }
    out.sort();
    out
}

/// `body` with the nests of its stores over the loops they share, the loops in their one order.
pub fn merge_sibling_nests(body: &Body) -> Result<Body> {
    let (mut loops, mut above, mut nests) = (Vec::new(), Vec::new(), Vec::new());
    gather(body, &mut loops, &mut above, &mut 0, &mut nests)?;
    if nests.len() < 2 && nests.iter().all(|nest| nest.loops.is_empty()) {
        return Ok(body.clone());
    }
    let mut keyed = Vec::with_capacity(nests.len());
    for nest in nests {
        keyed.push(nest.in_storage_order()?);
    }
    keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    let nests: Vec<Nest> = keyed.into_iter().map(|(_, nest)| nest).collect();
    let mut read = read_over(&nests, &vec![Vec::new(); nests.len()])?;
    stored_once(&read)?;
    let cuts = cut(&nests, &read);
    if cuts.iter().flatten().any(Option::is_some) {
        read = read_over(&nests, &cuts)?;
    }
    let mut shared = Shared::of(&read);
    shared.by_extent(&read);
    let loops = rejoined(shared.sequences(&read, &shared.order()));
    let waits =
        |classes: &BTreeSet<usize>, nest: usize, on: usize| shared.waits(&read, classes, nest, on);
    let tree = Tree::of(&loops, &waits).map_err(|nests| {
        let stores = nests.iter().flat_map(|nest| read[*nest].stores());
        circular(stores.map(|own| own.buffer))
    })?;
    Ok(tree.written(&nests, &read, &loops))
}

/// The error of a kernel that reads what it stores in `buffers` ahead of the store, in whatever order its loops run.
fn circular(buffers: impl Iterator<Item = Name>) -> Error {
    let names: BTreeSet<Name> = buffers.collect();
    let names: Vec<&str> = names.iter().map(|name| &**name).collect();
    Error::Value(format!(
        "no order of the loops stores every cell of {} ahead of what reads it",
        names.join(", ")
    ))
}

// --- a nest alone ------------------------------------------------------------------------------------------

/// One free loop around a store: the loop, which loop of the body it is, and whether it runs its rounds in order.
#[derive(Clone)]
struct Around {
    held: Loop,
    node: usize,
    rounds: bool,
}

/// What one store reads: the free loops around it and, flat, every statement it needs, the store last. `at` is where
/// each statement stands in the body.
struct Nest {
    loops: Vec<Around>,
    stmts: Vec<(usize, Arc<Statement>)>,
}

/// The free loop `stmt` is: one that stores over its whole axis. A loop that stores while it folds over its own axis, at
/// any depth, is one statement.
fn free_loop(stmt: &Statement) -> Option<&Loop> {
    let Statement::Loop(l) = stmt else {
        return None;
    };
    let mut folds = false;
    l.body.walk(&mut |here| {
        folds |= matches!(&**here.stmt(), Statement::Accum(a) if a.axes.contains(&l.axis.name))
    });
    (!folds && l.range.is_none() && l.step.is_none() && l.body.has_side_effects()).then_some(l)
}

/// Whether the loop `l` runs its rounds in order: one of them may load what another stores, or call a subroutine that
/// reads what the loop stores.
fn in_rounds(l: &Loop) -> bool {
    let touched = touches(
        &l.body,
        &extend_simplify_ctx(&SimplifyCtx::empty(), &l.axis),
    );
    let stored: HashSet<Name> = touched
        .iter()
        .filter(|held| held.stores)
        .map(|held| held.of)
        .collect();
    let (mut calls, mut bound) = (false, HashSet::new());
    l.body.walk(&mut |here| {
        let stmt = here.stmt();
        calls |= matches!(&**stmt, Statement::Call(c) if c.target.buffers.iter().any(|name| stored.contains(name)));
        bound.extend(stmt.defines());
        bound.extend(stmt.binds_axes());
    });
    let across = |store: &Touch, load: &Touch| {
        [true, false]
            .into_iter()
            .any(|later| other_round(l, &bound, store, load, later))
    };
    calls
        || (touched.iter().filter(|store| store.stores)).any(|store| {
            let mut loads = touched
                .iter()
                .filter(|load| !load.stores && load.of == store.of);
            loads.any(|load| across(store, load))
        })
}

/// Whether `load` may read what `store` stores in a later round of `l`, or an earlier one: the names bound in `l`,
/// `bound`, are other values in the two rounds, and every name bound around `l` the same value.
fn other_round(l: &Loop, bound: &HashSet<Name>, store: &Touch, load: &Touch, later: bool) -> bool {
    let axis = l.axis.name;
    let Some(hi) = store.ctx.ranges.get(&axis).map(|range| range.hi) else {
        return true;
    };
    if hi < 1 {
        return false;
    }
    let other = |name: &Name| Name::from(format!("{name}__other").as_str());
    let step = Name::from(format!("{axis}__rounds").as_str());
    let mut ctx = load.ctx.extend(
        &step,
        if later {
            Interval::new(1, hi)
        } else {
            Interval::new(-hi, -1)
        },
        None,
    );
    let mut names: HashMap<Name, Expression> = HashMap::new();
    for name in bound.iter().filter(|name| **name != axis) {
        names.insert(*name, Expression::var(&other(name)));
        if let Some(range) = store.ctx.ranges.get(name) {
            ctx = ctx.extend(&other(name), *range, None);
        }
    }
    names.insert(
        axis,
        Expression::binary(
            Operation::Add,
            Expression::var(&axis),
            Expression::var(&step),
        ),
    );
    let below = |low: &Expression, high: &Expression| {
        let next = Expression::binary(Operation::Add, low.clone(), Expression::int(1));
        at_most(&next, high, &ctx)
    };
    store.index.len() != load.index.len()
        || !store
            .index
            .iter()
            .zip(load.index.iter())
            .any(|(stored, loaded)| {
                let stored = stored.substitute(&names);
                below(&stored, loaded) || below(loaded, &stored)
            })
}

/// The nest of every store of `body`, a body in dependency order, which stands under `loops` and, flat, behind the
/// statements `above`. `count` is how many statements stand ahead.
fn gather(
    body: &Body,
    loops: &mut Vec<Around>,
    above: &mut Vec<(usize, Arc<Statement>)>,
    count: &mut usize,
    out: &mut Vec<Nest>,
) -> Result<()> {
    let height = above.len();
    for stmt in body.stmts() {
        let at = *count;
        *count += 1;
        if let Some(held) = free_loop(stmt) {
            loops.push(Around {
                held: held.clone(),
                node: at,
                rounds: in_rounds(held),
            });
            gather(&held.body, loops, above, count, out)?;
            loops.pop();
        } else if stmt.has_side_effects() {
            out.push(Nest {
                loops: loops.clone(),
                stmts: needed(above, (at, stmt.clone()))?,
            });
            // What a loop folds while it stores is a value to the nests behind it.
            if !exposed_defines(stmt).is_empty() {
                let value = Body::new(vec![stmt.clone()]).map_stmts(&mut |inner| match &**inner {
                    Statement::Write(_) => None,
                    _ => Some(inner.clone()),
                });
                above.extend(value.stmts().iter().map(|value| (at, value.clone())));
            }
        } else {
            above.push((at, stmt.clone()));
        }
    }
    above.truncate(height);
    Ok(())
}

/// What `store` needs of the statements `above`, then `store`. A reduce loop is cut to the reductions it needs, each a
/// loop of its own: which ones stand in one loop, and the way that loop walks, is what the loops around them let, and
/// those are what the nests are asked for.
fn needed(
    above: &[(usize, Arc<Statement>)],
    store: (usize, Arc<Statement>),
) -> Result<Vec<(usize, Arc<Statement>)>> {
    let mut wanted = free_names(&store.1);
    let mut kept = vec![store];
    for (at, stmt) in above.iter().rev() {
        if exposed_defines(stmt)
            .iter()
            .any(|name| wanted.contains(name))
        {
            let mut read = Vec::new();
            for part in reductions_apart(stmt)? {
                for stmt in Body::new(vec![part]).cone(&wanted)?.stmts() {
                    read.extend(free_names(stmt));
                    kept.push((*at, stmt.clone()));
                }
            }
            wanted.extend(read);
        }
    }
    kept.reverse();
    Ok(kept)
}

impl Nest {
    fn flat(&self) -> Body {
        Body::new(self.stmts.iter().map(|(_, stmt)| stmt.clone()).collect())
    }

    /// The nest with its loops in storage order, and what it computes: the key the nests are ordered by. Two nests
    /// that compute alike are told apart by the buffers they store. Its reductions walk
    /// the way their own reads go from here on: the loop they stand in holds other nests' too, and walks the way theirs go.
    fn in_storage_order(mut self) -> Result<((Number, Vec<Name>), Nest)> {
        let given = self.flat();
        let mut flat = canonical_directions(&given)?;
        if flat != given {
            // The direction step takes a loop's reductions apart, so each part stands at the place of its loop.
            let mut parts = Vec::with_capacity(self.stmts.len());
            for (at, stmt) in &self.stmts {
                let apart = reductions_to_turn(&Body::new(vec![stmt.clone()]))?;
                parts.extend(apart.stmts().iter().map(|part| (*at, part.clone())));
            }
            self.stmts = parts;
            flat = canonical_directions(&self.flat())?;
            if flat.len() != self.stmts.len() {
                return Err(Error::Value(format!(
                    "the direction step gave {} statements for a nest of {}",
                    flat.len(),
                    self.stmts.len()
                )));
            }
            for ((_, held), turned) in self.stmts.iter_mut().zip(flat.stmts()) {
                *held = turned.clone();
            }
        }
        let chain: Vec<Loop> = self
            .loops
            .iter()
            .map(|around| around.held.clone())
            .collect();
        // A loop that runs its rounds in order stands outside the others, in the order the body gives them.
        let mut order = storage_order(&flat, &chain)?;
        let given = |held: &Loop| {
            let around = self
                .loops
                .iter()
                .find(|around| around.held.axis.name == held.axis.name);
            around
                .filter(|around| around.rounds)
                .map(|around| around.node)
        };
        order.sort_by_key(|held| given(held).map_or((1, 0), |node| (0, node)));
        self.loops.sort_by_key(|around| {
            let name = around.held.axis.name;
            order.iter().position(|held| held.axis.name == name)
        });
        let alone = nest_over(&flat, &order)?;
        let stored = flat.buffers().1.clone();
        Ok(((digest(&alone, None, Chains::Flat).0, stored), self))
    }
}

// --- the digits of a coordinate ----------------------------------------------------------------------------

/// The digits of a coordinate, the highest first: the multiple of each and its extent.
type Digits = Vec<(i64, i64)>;

/// The digits a coordinate of `extent` has by `divisors`, or `None` where they cut it into no whole digits.
pub(crate) fn digits(extent: i64, divisors: &BTreeSet<i64>) -> Option<Digits> {
    let mut out = Vec::with_capacity(divisors.len() + 1);
    let mut below = 1;
    for end in divisors.iter().copied().chain([extent]) {
        if end <= below || end % below != 0 {
            return None;
        }
        out.push((below, end / below));
        below = end;
    }
    out.reverse();
    (out.len() > 1).then_some(out)
}

/// The coordinate its `digits` spell, each under its name.
pub(crate) fn spelled(digits: &[(i64, i64)], names: &[Name]) -> Expression {
    let terms = digits.iter().zip(names).map(|((multiple, _), name)| {
        let digit = Expression::var(name);
        match *multiple {
            1 => digit,
            multiple => Expression::binary(Operation::Multiply, Expression::int(multiple), digit),
        }
    });
    terms
        .reduce(|sum, term| Expression::binary(Operation::Add, sum, term))
        .unwrap_or_else(|| Expression::int(0))
}

/// The divisors `accesses` read the coordinate `name` by, in a quotient or a remainder.
fn divisors(accesses: &[Access], name: Name) -> BTreeSet<i64> {
    use Operation::{Divide, FloorDivide, Remainder};
    accesses
        .iter()
        .flat_map(|access| &access.index)
        .flat_map(|entry| entry.subterms())
        .filter_map(|term| match term.as_binary() {
            Some((Divide | FloorDivide | Remainder, left, right))
                if left.as_var() == Some(&name) =>
            {
                right.int_literal().filter(|by| *by > 1)
            }
            _ => None,
        })
        .collect()
}

/// The multiples in `entry`, an index that is the digits of one coordinate (`8 * g + j` with `j` below 8): each is one
/// past what the ones below reach.
fn multiples(entry: &Expression, loops: &[Around]) -> BTreeSet<i64> {
    let extent_of = |name: Name| {
        let around = loops.iter().find(|around| around.held.axis.name == name)?;
        around.held.axis.extent.as_static()
    };
    let Some(Affine { terms, constant }) = affine(entry) else {
        return BTreeSet::new();
    };
    if terms.len() < 2 || constant != 0 {
        return BTreeSet::new();
    }
    let mut terms: Vec<(i64, Name)> = terms.into_iter().map(|(name, by)| (by, name)).collect();
    terms.sort_unstable();
    let mut out = BTreeSet::new();
    let mut below = 1;
    for (by, name) in terms {
        match extent_of(name) {
            Some(extent) if by == below => {
                out.insert(below);
                below *= extent;
            }
            _ => return BTreeSet::new(),
        }
    }
    out.remove(&1);
    out
}

/// Per nest, the digits each of its loops is cut into, where it is cut: by every divisor the nest reads the coordinate
/// by, and by the multiples an index at a place of a buffer spells one coordinate by, where the loop walks that place.
fn cut(nests: &[Nest], read: &[Read]) -> Vec<Vec<Option<Digits>>> {
    let mut by: HashMap<Coordinate, BTreeSet<i64>> = HashMap::new();
    for nest in read {
        for held in &nest.coordinates {
            let divisors = divisors(&nest.accesses, held.name);
            by.entry(held.at).or_default().extend(divisors);
        }
    }
    // The coordinates of one position of one buffer, and the digits an index there spells one by.
    let mut positions: BTreeMap<Place, (BTreeSet<Coordinate>, BTreeSet<i64>)> = BTreeMap::new();
    for (nest, read) in nests.iter().zip(read) {
        for access in &read.accesses {
            for (position, entry) in access.index.iter().enumerate() {
                let held = positions.entry((access.buffer, position)).or_default();
                held.1.extend(multiples(entry, &nest.loops));
                if let (Some(_), [(_, one)]) = (entry.as_var(), &access.shapes[position].roles[..])
                {
                    held.0.insert(*one);
                }
            }
        }
    }
    for (coordinates, multiples) in positions.values() {
        for coordinate in coordinates {
            let extent = read[coordinate.nest].coordinates[coordinate.index]
                .extent
                .as_static();
            if let (Some(extent), Some(largest)) = (extent, multiples.last())
                && *largest < extent
            {
                by.entry(*coordinate).or_default().extend(multiples);
            }
        }
    }
    // A loop that runs its rounds in order is never cut.
    let digits_of = |held: &Digit| {
        let rounds = read[held.at.nest]
            .rounds
            .values()
            .any(|at| at.index == held.at.index);
        digits(held.extent.as_static()?, &by[&held.at]).filter(|_| !rounds)
    };
    read.iter()
        .map(|read| read.coordinates.iter().map(digits_of).collect())
        .collect()
}

// --- what a nest touches -----------------------------------------------------------------------------------

/// A coordinate: the nest, the loop of it in storage order, and the digit of that loop, the highest first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct Coordinate {
    nest: usize,
    index: usize,
    digit: usize,
}

struct Digit {
    at: Coordinate,
    name: Name,
    extent: Dim,
}

/// `entry` as a sum of multiples of names and a constant, where it reads a name.
fn affine(entry: &Expression) -> Option<Affine> {
    Affine::of(entry, &|_| true).filter(|sum| !sum.terms.is_empty())
}

/// One access of a buffer, or a call of a recurrence, which is a load of its state.
struct Access {
    buffer: Name,
    stores: bool,
    index: Vec<Expression>,
    shapes: Vec<Form<Coordinate>>,
}

/// A nest as its accesses read it, over its coordinates cut into digits.
struct Read {
    at: usize,
    coordinates: Vec<Digit>,
    accesses: Vec<Access>,
    /// The range of each coordinate.
    ctx: SimplifyCtx,
    /// The names bound in the nest's loops that are none of its coordinates.
    within: HashSet<Name>,
    /// The coordinate of each loop of the nest that runs its rounds in order, by which loop of the body it is.
    rounds: BTreeMap<usize, Coordinate>,
}

/// The nests as they read their accesses, over the digits `cuts` gives their loops, if any.
fn read_over(nests: &[Nest], cuts: &[Vec<Option<Digits>>]) -> Result<Vec<Read>> {
    let stored: HashSet<Name> = nests
        .iter()
        .flat_map(|nest| nest.flat().buffers().1.to_vec())
        .collect();
    (nests.iter().zip(cuts).enumerate())
        .map(|(at, (nest, cuts))| Read::of(at, nest, cuts, &stored))
        .collect()
}

impl Read {
    fn of(at: usize, nest: &Nest, cuts: &[Option<Digits>], stored: &HashSet<Name>) -> Result<Read> {
        let mut coordinates = Vec::new();
        let mut spelled_by = HashMap::new();
        let mut ctx = SimplifyCtx::empty();
        for (index, around) in nest.loops.iter().enumerate() {
            let axis = &around.held.axis;
            let mut digit = |digit: usize, name: Name, extent: Dim| {
                coordinates.push(Digit {
                    at: Coordinate {
                        nest: at,
                        index,
                        digit,
                    },
                    name,
                    extent,
                })
            };
            match cuts.get(index).and_then(Option::as_ref) {
                None => {
                    digit(0, axis.name, axis.extent.clone());
                    ctx = extend_simplify_ctx(&ctx, axis);
                }
                Some(cut) => {
                    let names: Vec<Name> = (0..cut.len())
                        .map(|digit| Name::from(format!("{}__digit{digit}", axis.name).as_str()))
                        .collect();
                    for (place, ((_, extent), name)) in cut.iter().zip(&names).enumerate() {
                        digit(place, *name, Dim::static_(*extent));
                        ctx = ctx.extend(name, Interval::new(0, i128::from(*extent) - 1), None);
                    }
                    spelled_by.insert(axis.name, spelled(cut, &names));
                }
            }
        }
        let outermost = nest.loops.iter().map(|around| around.node).min();
        let mut within = HashSet::new();
        for (_, stmt) in
            (nest.stmts.iter()).filter(|(at, _)| outermost.is_some_and(|node| *at > node))
        {
            Body::new(vec![stmt.clone()]).walk(&mut |here| {
                within.extend(here.stmt().defines());
                within.extend(here.stmt().binds_axes());
            });
        }
        let known: HashMap<Name, Coordinate> = (coordinates.iter())
            .map(|held| (held.name, held.at))
            .collect();
        // Another nest has no value of what the loops of this one bind.
        let value = |name: &Name| match within.contains(name) {
            true => Name::from(format!("{name}__{at}").as_str()),
            false => *name,
        };
        let form = |entry: &Expression| Form::of(entry, &|name| known.get(name).copied(), &value);
        let mut found: Vec<(Name, bool, Vec<Expression>)> = Vec::new();
        let mut seen = HashSet::new();
        for (_, stmt) in &nest.stmts {
            for touch in touches(&Body::new(vec![stmt.clone()]), &SimplifyCtx::empty()) {
                // A call reads anywhere in a buffer the kernel stores that its body or its seed loads.
                if let Statement::Call(c) = &*touch.stmt {
                    let within = c
                        .target
                        .buffers
                        .iter()
                        .filter(|name| stored.contains(*name));
                    found.extend(within.map(|buffer| (*buffer, false, Vec::new())));
                }
                let held = (touch.of, touch.stores, touch.index.to_vec());
                if seen.insert(held.clone()) {
                    found.push(held);
                }
            }
        }
        let accesses = found
            .into_iter()
            .map(|(buffer, stores, index)| {
                let index: Vec<Expression> = match spelled_by.is_empty() {
                    true => index,
                    false => index
                        .iter()
                        .map(|entry| entry.substitute(&spelled_by).simplify(&ctx))
                        .collect::<Result<_>>()?,
                };
                Ok(Access {
                    buffer,
                    stores,
                    shapes: index.iter().map(form).collect(),
                    index,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let rounds = (nest.loops.iter().enumerate())
            .filter(|(_, around)| around.rounds)
            .map(|(index, around)| {
                (
                    around.node,
                    Coordinate {
                        nest: at,
                        index,
                        digit: 0,
                    },
                )
            })
            .collect();
        Ok(Read {
            at,
            coordinates,
            accesses,
            ctx,
            within,
            rounds,
        })
    }

    fn stores(&self) -> impl Iterator<Item = &Access> {
        self.accesses.iter().filter(|access| access.stores)
    }

    fn loads(&self, buffer: Name) -> impl Iterator<Item = &Access> {
        self.accesses
            .iter()
            .filter(move |access| !access.stores && access.buffer == buffer)
    }

    fn extent(&self, at: Coordinate) -> Option<&Dim> {
        let held = self.coordinates.iter().find(|held| held.at == at);
        held.map(|held| &held.extent)
    }
}

/// Per nest, the nests that store what it loads: a store of one and a load of the other that may touch one cell.
fn before(read: &[Read]) -> Vec<BTreeSet<usize>> {
    let reads = |storing: &Read, other: &Read| {
        storing.stores().any(|own| {
            let mut loads = other.loads(own.buffer);
            loads.any(|load| {
                !apart(
                    (storing, own),
                    (other, load),
                    &one_round(storing, other),
                    None,
                )
            })
        })
    };
    let storing = |other: &Read| {
        let others = read.iter().filter(|storing| storing.at != other.at);
        others
            .filter(|storing| reads(storing, other))
            .map(|storing| storing.at)
            .collect()
    };
    read.iter().map(storing).collect()
}

/// A kernel stores each cell once: an error where two stores of one buffer are not provably of other cells.
fn stored_once(read: &[Read]) -> Result<()> {
    let stores: Vec<(&Read, &Access)> = (read.iter())
        .flat_map(|nest| nest.stores().map(move |own| (nest, own)))
        .collect();
    for (at, one) in stores.iter().enumerate() {
        let others = stores[at + 1..].iter();
        for other in others.filter(|other| other.1.buffer == one.1.buffer) {
            if !apart(*one, *other, &one_round(one.0, other.0), None) {
                return Err(Error::Value(format!(
                    "two statements store {}, and nothing says they store other cells of it",
                    one.1.buffer
                )));
            }
        }
    }
    Ok(())
}

/// Whether `left` is at most `right` wherever the coordinates stand in `ctx`, a select branch by branch.
fn at_most(left: &Expression, right: &Expression, ctx: &SimplifyCtx) -> bool {
    let terms = left.subterms();
    let select = terms
        .iter()
        .find(|term| matches!(***term, Expr::Ternary(..)));
    if let Some(select) = select
        && let Expr::Ternary(test, first, second) = &**select
    {
        return [(first, true), (second, false)]
            .into_iter()
            .all(|(branch, holds)| {
                let taken = left.rebuild(&mut |term| match term == *select {
                    true => branch.clone(),
                    false => term,
                });
                ctx.assuming(test, holds)
                    .is_none_or(|ctx| at_most(&taken, right, &ctx))
            });
    }
    Affine::difference(left, right, &|_| true)
        .and_then(|past| past.expression().range(ctx))
        .is_some_and(|past| past.hi <= 0)
}

/// The coordinate of `nest` a coordinate of `beside` is one value with: both in one loop of the body that runs its
/// rounds in order, they run one round together.
fn one_round<'a>(nest: &'a Read, beside: &'a Read) -> impl Fn(&Digit) -> Option<Name> + 'a {
    move |held: &Digit| {
        let (node, _) = beside.rounds.iter().find(|(_, at)| **at == held.at)?;
        nest.rounds.contains_key(node).then_some(held.name)
    }
}

/// Whether two accesses, each of its nest, touch other cells whatever the coordinates of the two are: one position of
/// the one stays below the other's (the seed of a state in its first slot, and the slots of its steps). A name bound
/// around both nests has one value in both, and so has a coordinate of the other that `same` names a coordinate of the
/// one for. With `later`, a coordinate of the one and a coordinate of the other, the first is a later value than the
/// second.
fn apart(
    one: (&Read, &Access),
    other: (&Read, &Access),
    same: &dyn Fn(&Digit) -> Option<Name>,
    later: Option<(Coordinate, Coordinate)>,
) -> bool {
    let (nest, beside) = (one.0, other.0);
    let theirs = |name: &Name| Name::from(format!("{name}__beside").as_str());
    let mut names: HashMap<Name, Expression> = HashMap::new();
    for held in &beside.coordinates {
        let name = same(held).unwrap_or_else(|| theirs(&held.name));
        names.insert(held.name, Expression::var(&name));
    }
    names.extend((beside.within.iter()).map(|name| (*name, Expression::var(&theirs(name)))));
    let mut ctx = (beside.coordinates.iter()).fold(nest.ctx.clone(), |ctx, held| {
        extend_simplify_ctx(
            &ctx,
            &Axis::new(&theirs(&held.name), held.extent.clone(), None),
        )
    });
    let mut index: Vec<Expression> = one.1.index.clone();
    if let Some((mine, at)) = later {
        let name = |read: &Read, at: Coordinate| {
            read.coordinates
                .iter()
                .find(|held| held.at == at)
                .map(|held| held.name)
        };
        let (Some(mine), Some(at)) = (name(nest, mine), name(beside, at)) else {
            return false;
        };
        let Some(hi) = nest.ctx.ranges.get(&mine).map(|range| range.hi) else {
            return false;
        };
        if hi < 1 {
            return true;
        }
        let step = Name::from(format!("{mine}__later").as_str());
        ctx = ctx.extend(&step, Interval::new(1, hi), None);
        let ahead = HashMap::from([(
            mine,
            Expression::binary(
                Operation::Add,
                Expression::var(&theirs(&at)),
                Expression::var(&step),
            ),
        )]);
        index = index.iter().map(|entry| entry.substitute(&ahead)).collect();
    }
    let below = |low: &Expression, high: &Expression| {
        let next = Expression::binary(Operation::Add, low.clone(), Expression::int(1));
        at_most(&next, high, &ctx)
    };
    index.iter().zip(&other.1.index).any(|(one, other)| {
        let other = other.substitute(&names);
        below(one, &other) || below(&other, one)
    })
}

// --- which coordinates are one ----------------------------------------------------------------------------

/// The coordinates of the nests by the loop they are: `class` per coordinate, and the coordinates of each.
struct Shared {
    class: BTreeMap<Coordinate, usize>,
    members: BTreeMap<usize, BTreeSet<Coordinate>>,
    /// Per nest, the nests that store what it loads ([`before`]).
    before: Vec<BTreeSet<usize>>,
    /// Per two nests, whether data runs from the first to the second, through any other nests.
    reach: Vec<Vec<bool>>,
    /// The classes that run their rounds in order.
    rounds: BTreeSet<usize>,
}

impl Shared {
    /// The coordinates of the nests `read`, each a loop of its own, and the data that runs between the nests.
    fn of(read: &[Read]) -> Shared {
        let all: Vec<Coordinate> = (read.iter())
            .flat_map(|nest| nest.coordinates.iter().map(|held| held.at))
            .collect();
        let before = before(read);
        let mut shared = Shared {
            class: all
                .iter()
                .enumerate()
                .map(|(class, at)| (*at, class))
                .collect(),
            members: (all.iter().enumerate())
                .map(|(class, at)| (class, BTreeSet::from([*at])))
                .collect(),
            reach: reach(&before),
            before,
            rounds: BTreeSet::new(),
        };
        // The nests in a loop that runs its rounds in order share it.
        let mut rounds: BTreeMap<usize, Vec<Coordinate>> = BTreeMap::new();
        for (node, at) in read.iter().flat_map(|nest| &nest.rounds) {
            rounds.entry(*node).or_default().push(*at);
        }
        for held in rounds.values() {
            shared.rounds.insert(shared.class[&held[0]]);
            for at in &held[1..] {
                shared.merge(shared.class[&held[0]], shared.class[at]);
            }
        }
        shared
    }

    /// The loops are one by their extent, once they are cut: a loop takes the first free one of its extent in storage
    /// order. A loop is whole where some nest walks it whole, and meets only a whole loop; a digit meets only a digit: a
    /// chunk of 2 tokens would meet a digit where a chunk of 3 does not.
    fn by_extent(&mut self, read: &[Read]) {
        let whole = |shared: &Shared, at: Coordinate| {
            let members = shared.members[&shared.class[&at]].iter();
            members
                .clone()
                .any(|at| digits_of(&read[at.nest], at.index).len() == 1)
        };
        let all: Vec<Coordinate> = (read.iter())
            .flat_map(|nest| nest.coordinates.iter().map(|held| held.at))
            .collect();
        // A join may let one that was refused: a nest data runs through now shares the loop, or a nest now stands in
        // the loops that run their rounds in order another stands in.
        let data = !self.rounds.is_empty() || self.before.iter().any(|storing| !storing.is_empty());
        let mut joined = true;
        while joined {
            joined = false;
            for (at, a) in all.iter().enumerate() {
                for b in &all[at + 1..] {
                    if whole(self, *a) == whole(self, *b) {
                        joined |= self.join(read, *a, *b) && data;
                    }
                }
            }
        }
    }

    /// The two coordinates made one, with all that are one with either, where nothing speaks against it.
    fn join(&mut self, read: &[Read], a: Coordinate, b: Coordinate) -> bool {
        let (one, other) = (self.class[&a], self.class[&b]);
        let Some(rounds) = (one != other)
            .then(|| self.joins(read, one, other))
            .flatten()
        else {
            return false;
        };
        if rounds {
            self.rounds.insert(one);
        }
        self.merge(one, other);
        true
    }

    fn merge(&mut self, one: usize, other: usize) {
        if one == other {
            return;
        }
        if self.rounds.remove(&other) {
            self.rounds.insert(one);
        }
        let moved = self.members.remove(&other).unwrap_or_default();
        for held in &moved {
            self.class.insert(*held, one);
        }
        self.members.entry(one).or_default().extend(moved);
    }

    /// Whether two classes may be one, and if so whether the loop runs its rounds in order: of one extent, with no two
    /// coordinates of one nest, and where data runs between two nests, it runs to the same round or a later one, through
    /// no nest outside the loop. Data to a later round makes the loop run its rounds in order. Any other loop is one only
    /// between nests in the same loops that run their rounds in order: their other loops stand inside them.
    fn joins(&self, read: &[Read], from: usize, to: usize) -> Option<bool> {
        let (one, other) = (&self.members[&from], &self.members[&to]);
        if self.extent(read, one) != self.extent(read, other) {
            return None;
        }
        let inside: BTreeSet<usize> = one.iter().chain(other).map(|at| at.nest).collect();
        let through = |a: usize, b: usize| {
            (0..read.len()).any(|x| self.reach[a][x] && self.reach[x][b] && !inside.contains(&x))
        };
        let mut rounds = self.rounds.contains(&from) || self.rounds.contains(&to);
        for a in one {
            for b in other {
                if a.nest == b.nest || through(a.nest, b.nest) || through(b.nest, a.nest) {
                    return None;
                }
                for (storing, loading) in [(*a, *b), (*b, *a)] {
                    if !self.before[loading.nest].contains(&storing.nest) {
                        continue;
                    }
                    let (nest, beside) = (&read[storing.nest], &read[loading.nest]);
                    for own in nest.stores() {
                        for load in beside.loads(own.buffer) {
                            let pair = ((nest, own), (beside, load));
                            if !apart(pair.0, pair.1, &|_| None, Some((storing, loading))) {
                                return None;
                            }
                            rounds |= !apart(pair.1, pair.0, &|_| None, Some((loading, storing)));
                        }
                    }
                }
            }
        }
        let around = |nest: usize| {
            let members = |class: &&usize| self.members[*class].iter().any(|at| at.nest == nest);
            self.rounds.iter().filter(members).collect::<BTreeSet<_>>()
        };
        let within = one
            .iter()
            .all(|a| other.iter().all(|b| around(a.nest) == around(b.nest)));
        (rounds || within).then_some(rounds)
    }

    /// Whether the nest `nest` loads what the nest `on` stores in one round of every loop of `classes`.
    fn waits(&self, read: &[Read], classes: &BTreeSet<usize>, nest: usize, on: usize) -> bool {
        if !self.before[nest].contains(&on) || classes.is_empty() {
            return self.before[nest].contains(&on);
        }
        let (storing, loading) = (&read[on], &read[nest]);
        let same = |held: &Digit| {
            let class = self.class[&held.at];
            let mine = self.members[&class].iter().find(|at| at.nest == on);
            let mine = mine.filter(|_| classes.contains(&class))?;
            storing
                .coordinates
                .iter()
                .find(|own| own.at == *mine)
                .map(|own| own.name)
        };
        storing.stores().any(|own| {
            let mut loads = loading.loads(own.buffer);
            loads.any(|load| !apart((storing, own), (loading, load), &same, None))
        })
    }

    fn extent<'a>(&self, read: &'a [Read], held: &BTreeSet<Coordinate>) -> Option<&'a Dim> {
        held.first().and_then(|at| read[at.nest].extent(*at))
    }

    /// The loops, outermost first: those that run their rounds in order, then the others, each in storage order at its
    /// first coordinate.
    fn order(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self.members.keys().copied().collect();
        out.sort_by_key(|class| {
            (
                !self.rounds.contains(class),
                self.members[class].first().copied(),
            )
        });
        out
    }

    /// The loops of each nest, outermost first.
    fn sequences(&self, read: &[Read], order: &[usize]) -> Vec<Vec<Merged>> {
        read.iter()
            .map(|nest| {
                order
                    .iter()
                    .filter_map(|class| {
                        let own = self.members[class]
                            .iter()
                            .find(|held| held.nest == nest.at)?;
                        Some(Merged {
                            class: *class,
                            nests: self.members[class].iter().map(|held| held.nest).collect(),
                            digits: vec![*own],
                        })
                    })
                    .collect()
            })
            .collect()
    }
}

/// Per two nests, whether data runs from the first to the second by `before`, through any other nests.
fn reach(before: &[BTreeSet<usize>]) -> Vec<Vec<bool>> {
    let nests = before.len();
    let mut reach = vec![vec![false; nests]; nests];
    for (other, storing) in before.iter().enumerate() {
        storing
            .iter()
            .for_each(|storing| reach[*storing][other] = true);
    }
    for through in 0..nests {
        let onward = reach[through].clone();
        for from in reach.iter_mut().filter(|from| from[through]) {
            from.iter_mut().zip(&onward).for_each(|(to, on)| *to |= *on);
        }
    }
    reach
}

// --- the nests over their loops ---------------------------------------------------------------------------

/// A loop of a nest: the class it is, the nests that have it, and the digits of the nest's coordinate it walks.
#[derive(Clone, Debug)]
struct Merged {
    class: usize,
    nests: BTreeSet<usize>,
    digits: Vec<Coordinate>,
}

/// `loops` with two loops one again where every nest that has one has the other next inside it, as the next digit of
/// the same coordinate: a digit is a loop of its own only where some nest reads it apart.
fn rejoined(mut loops: Vec<Vec<Merged>>) -> Vec<Vec<Merged>> {
    let is_next = |pair: &[Merged], outer: usize, inner: usize| {
        let (high, low) = (pair[0].digits[pair[0].digits.len() - 1], pair[1].digits[0]);
        (pair[0].class, pair[1].class) == (outer, inner)
            && pair[0].nests == pair[1].nests
            && (high.index, high.digit + 1) == (low.index, low.digit)
    };
    loop {
        let found = loops
            .iter()
            .flat_map(|nest| nest.windows(2))
            .map(|pair| (pair[0].class, pair[1].class, &pair[0].nests))
            .find(|(outer, inner, nests)| {
                nests.iter().all(|nest| {
                    loops[*nest]
                        .windows(2)
                        .any(|pair| is_next(pair, *outer, *inner))
                })
            });
        let Some((outer, _, _)) = found else {
            return loops;
        };
        for nest in &mut loops {
            if let Some(at) = nest.iter().position(|held| held.class == outer) {
                let low = nest.remove(at + 1);
                nest[at].digits.extend(low.digits);
            }
        }
    }
}

/// The loops the nests stand in: per nest, the loop it is in at each depth, by number, and the nests and loops of each
/// scope in order.
struct Tree {
    scopes: BTreeMap<Option<usize>, Vec<Member>>,
    held: Vec<Vec<usize>>,
}

/// Whether a nest loads what another stores in one round of every loop of the classes given.
type Waits<'a> = dyn Fn(&BTreeSet<usize>, usize, usize) -> bool + 'a;

enum Member {
    Nest(usize),
    Loop(usize),
}

impl Tree {
    /// The tree, or the nests that wait on each other.
    fn of(loops: &[Vec<Merged>], waits: &Waits) -> std::result::Result<Tree, Vec<usize>> {
        let mut tree = Tree {
            scopes: BTreeMap::new(),
            held: vec![Vec::new(); loops.len()],
        };
        tree.scope(None, (0..loops.len()).collect(), loops, waits, &mut 0)?;
        Ok(tree)
    }

    /// The scope `around`, holding `nests`. The nests whose next loop is one class stand in one loop, and each stands
    /// behind the ones that store what it loads.
    fn scope(
        &mut self,
        around: Option<usize>,
        nests: Vec<usize>,
        loops: &[Vec<Merged>],
        waits: &Waits,
        made: &mut usize,
    ) -> std::result::Result<(), Vec<usize>> {
        let depth = self.held[nests[0]].len();
        let classes: BTreeSet<usize> = loops[nests[0]][..depth]
            .iter()
            .map(|held| held.class)
            .collect();
        let on = |nest: usize, other: usize| waits(&classes, nest, other);
        let class_at = |nest: &usize| loops[*nest].get(depth).map(|held| held.class);
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for nest in nests {
            let class = class_at(&nest);
            match groups
                .iter_mut()
                .find(|held| class.is_some() && class_at(&held[0]) == class)
            {
                Some(held) => held.push(nest),
                None => groups.push(vec![nest]),
            }
        }
        let order = in_order(&waiting(&groups, &on)).ok_or_else(|| groups.concat())?;
        let mut members = Vec::new();
        for at in order {
            let group = std::mem::take(&mut groups[at]);
            if loops[group[0]].len() == depth {
                members.push(Member::Nest(group[0]));
                continue;
            }
            let number = *made;
            *made += 1;
            for nest in &group {
                self.held[*nest].push(number);
            }
            members.push(Member::Loop(number));
            self.scope(Some(number), group, loops, waits, made)?;
        }
        self.scopes.insert(around, members);
        Ok(())
    }

    /// The body: each nest's statements in its innermost loop, over the coordinates of the loops around it.
    fn written(&self, nests: &[Nest], read: &[Read], loops: &[Vec<Merged>]) -> Body {
        let taken: HashSet<Name> = nests
            .iter()
            .flat_map(|nest| &nest.stmts)
            .flat_map(|(_, stmt)| {
                let held = Body::new(vec![stmt.clone()]);
                let mut names: Vec<Name> = held.axis_names().iter().copied().collect();
                names.extend(free_names(stmt));
                names
            })
            .collect();
        let name_of = |number: usize| {
            let mut name = Name::from(format!("loop{number}").as_str());
            while taken.contains(&name) {
                name = Name::from(format!("{name}_").as_str());
            }
            name
        };
        self.body(None, nests, read, loops, &name_of)
    }

    fn body(
        &self,
        around: Option<usize>,
        nests: &[Nest],
        read: &[Read],
        loops: &[Vec<Merged>],
        name_of: &dyn Fn(usize) -> Name,
    ) -> Body {
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for member in &self.scopes[&around] {
            match member {
                Member::Nest(at) => {
                    let sigma =
                        self.coordinates(*at, &nests[*at], &read[*at], &loops[*at], name_of);
                    // Each nest has its own copy of a value two read: the values it defines are named apart.
                    let names: HashMap<Name, Name> = nests[*at]
                        .flat()
                        .defined()
                        .iter()
                        .map(|name| (*name, Name::from(format!("{name}__{at}").as_str())))
                        .collect();
                    let stmts = nests[*at].stmts.iter();
                    out.extend(stmts.map(|(_, stmt)| {
                        Statement::substitute(&Statement::rename(stmt, &names), &sigma)
                    }));
                }
                Member::Loop(number) => {
                    let inner = self.body(Some(*number), nests, read, loops, name_of);
                    let of = self.held.iter().enumerate().filter_map(|(nest, held)| {
                        Some((nest, held.iter().position(|at| at == number)?))
                    });
                    let brought = |(nest, depth): &(usize, usize)| {
                        let at = loops[*nest][*depth].digits[0].index;
                        &nests[*nest].loops[at].held.axis
                    };
                    // A window is the loop's whichever of its nests brings it, and so is a size hint: the largest
                    // that one of them states.
                    let of: Vec<(usize, usize)> = of.collect();
                    let stated = |axis: &Arc<Axis>| {
                        let hint = axis.extent.hint;
                        hint.filter(|_| hint != axis.extent.default_hint())
                    };
                    let hint = of.iter().filter_map(|at| stated(brought(at))).max();
                    let Some((nest, depth)) =
                        (of.into_iter()).min_by_key(|at| brought(at).window.is_none())
                    else {
                        continue;
                    };
                    let merged = &loops[nest][depth];
                    let held = &nests[nest].loops[merged.digits[0].index].held;
                    let digits = digits_of(&read[nest], merged.digits[0].index);
                    let axis = match merged.digits.len() == digits.len() {
                        true => {
                            let mut axis = held.axis.renamed(&mut |name| {
                                (name == held.axis.name).then(|| name_of(*number))
                            });
                            if hint.is_some() {
                                Arc::make_mut(&mut axis).extent.hint = hint;
                            }
                            axis
                        }
                        false => {
                            let sizes = merged
                                .digits
                                .iter()
                                .map(|at| digits[at.digit].extent.as_static());
                            let extent = sizes.map(|size| size.unwrap_or(1)).product();
                            Axis::new(&name_of(*number), Dim::static_(extent), None)
                        }
                    };
                    out.extend(loop_over(axis, inner, held).stmts().iter().cloned());
                }
            }
        }
        Body::new(out)
    }

    /// Each coordinate of the nest `at` as the loops around it spell it.
    fn coordinates(
        &self,
        at: usize,
        nest: &Nest,
        read: &Read,
        loops: &[Merged],
        name_of: &dyn Fn(usize) -> Name,
    ) -> HashMap<Name, Expression> {
        let mut out = HashMap::new();
        for (index, around) in nest.loops.iter().enumerate() {
            let digits = digits_of(read, index);
            let size = |digit: usize| digits[digit].extent.as_static().unwrap_or(1);
            let mut parts: Vec<(usize, Name)> = loops
                .iter()
                .zip(&self.held[at])
                .filter(|(merged, _)| merged.digits[0].index == index)
                .map(|(merged, number)| {
                    (
                        merged.digits[merged.digits.len() - 1].digit,
                        name_of(*number),
                    )
                })
                .collect();
            parts.sort_unstable();
            let multiples: Vec<(i64, i64)> = parts
                .iter()
                .map(|(last, _)| ((last + 1..digits.len()).map(size).product(), 0))
                .collect();
            let names: Vec<Name> = parts.into_iter().map(|(_, name)| name).collect();
            out.insert(around.held.axis.name, spelled(&multiples, &names));
        }
        out
    }
}

/// The digits of the loop `index` of a nest, the highest first.
fn digits_of(read: &Read, index: usize) -> Vec<&Digit> {
    read.coordinates
        .iter()
        .filter(|held| held.at.index == index)
        .collect()
}

/// Which of `groups` each one waits on: the ones that store what one of its nests loads, by `waits`.
fn waiting(groups: &[Vec<usize>], waits: &dyn Fn(usize, usize) -> bool) -> Vec<BTreeSet<usize>> {
    let on = |group: &[usize], other: &[usize]| {
        group
            .iter()
            .any(|nest| other.iter().any(|held| waits(*nest, *held)))
    };
    (0..groups.len())
        .map(|at| {
            (0..groups.len())
                .filter(|other| *other != at && on(&groups[at], &groups[*other]))
                .collect()
        })
        .collect()
}

/// Every member behind the ones it waits on, the first as it stands wherever none waits; `None` where they wait on
/// each other.
fn in_order(waits: &[BTreeSet<usize>]) -> Option<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(waits.len());
    while out.len() < waits.len() {
        let next = (0..waits.len())
            .filter(|at| !out.contains(at))
            .find(|at| waits[*at].iter().all(|source| out.contains(source)))?;
        out.push(next);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::{body, text};

    /// The normal form of the operations of `source`, its nests over the loops they share.
    fn merged(source: &str) -> String {
        text(&operations_over_shared_loops(&body(source)).unwrap())
    }

    /// A loop of steps stands outside the other loops of its nest, a batch the state is apart along among them: the
    /// nests beside it share their own loops.
    #[test]
    fn a_loop_of_steps_stands_outside_a_batch_of_its_nest() {
        let kernel = "for t in 0..8:
  for b in 0..4:
    old = load s[1 <= t ? t - 1 : 0, b]
    new = load x[b, t]
    sum = old + new
    s[t, b] = sum
for c in 0..4:
  last = load s[7, c]
  out[c] = last
for d in 0..4:
  for i in 0..16:
    v = load y[d, i]
    copy[d, i] = v";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[0 == a0 ? 0 : a0 - 1, a1]
    in1 = load x[a1, a0]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..4:
  in2 = load s[7, a2]
  for a3 in 0..16:
    in3 = load y[a2, a3]
    copy[a2, a3] = in3
  out[a2] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A nest shares a loop of steps where each of its rounds loads only what that round or an earlier one stores: a
    /// reader of each step, and a nest no data runs to.
    #[test]
    fn a_reader_of_a_step_shares_the_loop_of_steps() {
        let kernel = "for t in 0..3:
  for b in 0..4:
    old = load s[1 <= t ? t - 1 : 0, b]
    new = load x[t, b]
    sum = old + new
    s[t, b] = sum
for u in 0..3:
  for c in 0..4:
    now = load s[u, c]
    out[u, c] = now
for w in 0..3:
  v = load y[w]
  gate[w] = v";
        let shared = "for a0 in 0..3:
  in0 = load y[a0]
  for a1 in 0..4:
    in1 = load s[0 == a0 ? 0 : a0 - 1, a1]
    in2 = load x[a0, a1]
    v0 = in1 + in2
    s[a0, a1] = v0
    in3 = load s[a0, a1]
    out[a0, a1] = in3
  gate[a0] = in0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A fold beside a store over the same loop shares it, whichever is written first.
    #[test]
    fn a_fold_shares_its_loop_with_a_store_beside_it() {
        let store = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    w = x * 2.0
    W[i, k] = w";
        let fold = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    m <- add(m, x) over k
  Y[i] = m";
        let form = merged(&format!("{store}\n{fold}"));
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(&format!("{fold}\n{store}")), form);
        assert_eq!(merged(&form), form);
    }

    /// A store that reads a fold's total waits for the last round of the fold: the two keep loops of their own. Two
    /// folds of one walk share it.
    #[test]
    fn a_store_that_reads_the_total_of_a_fold_stands_behind_it() {
        let kernel = "for i in 0..4:
  for k in 0..16:
    x = load S[i, k]
    m <- add(m, x) over k
    y = load T[i, k]
    n <- maximum(n, y) over k
  for j in 0..16:
    z = load S[i, j]
    w = z * m
    W[i, j] = w
  Y[i] = n";
        let form = merged(kernel);
        assert_eq!(form.matches("for ").count(), 3, "{form}");
        assert_eq!(merged(&form), form);
    }

    /// A reader of each step written inside the loop of steps or behind it is one kernel.
    #[test]
    fn a_reader_of_a_step_is_one_form_inside_the_steps_or_behind_them() {
        let inside = "for t in 0..4:
  for i in 0..4:
    old = load s[t, i]
    x = load X[t, i]
    new = old + x
    s[t + 1, i] = new
  for j in 0..4:
    now = load s[t + 1, j]
    e = exp(now)
    out[t, j] = e";
        let behind = "for t in 0..4:
  for i in 0..4:
    old = load s[t, i]
    x = load X[t, i]
    new = old + x
    s[t + 1, i] = new
for u in 0..4:
  for j in 0..4:
    now = load s[u + 1, j]
    e = exp(now)
    out[u, j] = e";
        let form = merged(inside);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(behind), form);
        assert_eq!(merged(&form), form);
    }

    /// Two states that each read the other's step before are one kernel, written in one loop of steps or in two.
    #[test]
    fn two_states_that_read_each_other_are_one_form_in_one_loop_of_steps_or_two() {
        let one = "for t in 0..4:
  for i in 0..4:
    p0 = load p[t, i]
    q0 = load q[t, i]
    sum = p0 + q0
    p[t + 1, i] = sum
    p1 = load p[t, i]
    q1 = load q[t, i]
    product = p1 * q1
    q[t + 1, i] = product";
        let two = "for t in 0..4:
  for i in 0..4:
    p0 = load p[t, i]
    q0 = load q[t, i]
    sum = p0 + q0
    p[t + 1, i] = sum
for u in 0..4:
  for j in 0..4:
    p1 = load p[u, j]
    q1 = load q[u, j]
    product = p1 * q1
    q[u + 1, j] = product";
        let form = merged(one);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(two), form);
        assert_eq!(merged(&form), form);
    }

    /// The step reads its state at every cell, so no cell runs its steps alone: the steps stay outside, though two
    /// other nests have the cell.
    #[test]
    fn a_cell_the_step_mixes_stands_inside_the_steps() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    for j in 0..4:
      old = load s[1 <= t ? t - 1 : 0, j]
      k = load m[i, j]
      p = old * k
      acc <- add(acc, p) over j
    s[t, i] = acc
for c in 0..4:
  last = load s[7, c]
  out[c] = last
for d in 0..4:
  v = load y[d]
  copy[d] = v";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    for a2 in 0..4:
      in0 = load s[0 == a0 ? 0 : a0 - 1, a2]
      in1 = load m[a1, a2]
      v0 = in0 * in1
      acc0 <- add(acc0, v0) over a2
    s[a0, a1] = acc0
for a3 in 0..4:
  in2 = load s[7, a3]
  in3 = load y[a3]
  out[a3] = in2
  copy[a3] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The output reads every cell of the state the step before stored. All of them are stored once the step loop is at
    /// this step, so the output shares the loop over the cells with the step.
    #[test]
    fn a_load_of_an_earlier_step_shares_the_steps_whatever_its_cell() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[t, i]
    new = load x[t, i]
    sum = old + new
    s[t + 1, i] = sum
for u in 0..8:
  for c in 0..4:
    for j in 0..4:
      past = load s[u, j]
      acc <- add(acc, past) over j
    v = load x[u, c]
    r = v * acc
    out[u, c] = r";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[a0, a1]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0 + 1, a1] = v0
    for a2 in 0..4:
      in2 = load s[a0, a2]
      acc0 <- add(acc0, in2) over a2
    v1 = acc0 * in1
    out[a0, a1] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// As above, but at the first step the output reads what that step stores: the cells are stored in a loop ahead of
    /// it, and the output's cells run in loops of their own.
    #[test]
    fn a_load_of_this_step_waits_for_every_cell_it_reads() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for u in 0..8:
  for c in 0..4:
    for j in 0..4:
      past = load s[1 <= u ? u - 1 : 0, j]
      acc <- add(acc, past) over j
    v = load x[u, c]
    r = v * acc
    out[u, c] = r";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load x[a0, a1]
    in1 = load s[0 == a0 ? 0 : a0 - 1, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..4:
    in2 = load s[0 == a0 ? 0 : a0 - 1, a2]
    acc0 <- add(acc0, in2) over a2
  for a3 in 0..4:
    in3 = load x[a0, a3]
    v1 = acc0 * in3
    out[a0, a3] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A size hint guides tuning and is no part of what a loop is, so which nest stands first does not decide it.
    #[test]
    fn a_merged_loop_keeps_the_size_hint_whichever_nest_states_it() {
        let nest = |extent: &str, buffer: &str, operation: &str| {
            format!(
                "for i in 0..{extent}:\n  for j in 0..4:\n    x = load {buffer}[i, j]\n    y = {operation}(x)\n    \
                 O{buffer}[i, j] = y\n"
            )
        };
        for (first, second) in [("n~8", "n"), ("n", "n~8")] {
            for (one, other) in [("exp", "sqrt"), ("sqrt", "exp"), ("exp", "exp")] {
                let kernel = nest(first, "A", one) + &nest(second, "B", other);
                let shared = merged(&kernel);
                assert!(
                    shared.starts_with("for a0 in 0..n~8:"),
                    "{kernel}\n{shared}"
                );
                assert_eq!(shared.matches("\nfor ").count(), 0, "{shared}");
            }
        }
    }

    /// One nest reads `h / 3`, the other walks `g` and `j` of `3 * g + j`.
    #[test]
    fn a_quotient_is_read_by_the_digits_another_nest_walks() {
        let kernel = "for h in 0..12:
  for v in 0..5:
    a = load x[h / 3, v]
    b = load y[h, v]
    c = a * b
    o[h, v] = c
for g in 0..4:
  for j in 0..3:
    for w in 0..5:
      d = load y[3 * g + j, w]
      p[g, j, w] = d";
        let shared = "for a0 in 0..5:
  for a1 in 0..12:
    in0 = load y[a1, a0]
    in1 = load x[a1 / 3, a0]
    v0 = in0 * in1
    o[a1, a0] = v0
for a2 in 0..4:
  for a3 in 0..3:
    for a4 in 0..5:
      in2 = load y[3 * a2 + a3, a4]
      p[a2, a3, a4] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The last nest reads the sum of every cell the first stores, so it shares no loop with it.
    #[test]
    fn a_nest_that_waits_on_a_statement_between_stands_behind_it() {
        let kernel = "for i in 0..8:
  v = load x[i]
  w = exp(v)
  a[i] = w
for j in 0..8:
  e = load a[j]
  acc <- add(acc, e) over j
total[0] = acc
for k in 0..8:
  t = load total[0]
  f = load a[k]
  r = f * t
  out[k] = r";
        let shared = "for a0 in 0..8:
  in0 = load x[a0]
  v0 = exp(in0)
  a[a0] = v0
for a1 in 0..8:
  in1 = load a[a1]
  acc0 <- add(acc0, in1) over a1
total[0] = acc0
in2 = load total[0]
for a2 in 0..8:
  in3 = load a[a2]
  v1 = in2 * in3
  out[a2] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A kernel stores each cell once. Stores of one buffer in other cells, a state's seed and its steps, are no two
    /// of one.
    #[test]
    fn two_stores_not_provably_of_other_cells_are_an_error() {
        let kernel = |second: &str| {
            format!(
                "for i in 0..4:
  x = load X[i]
  s[i] = x
for j in 0..4:
  y = load Y[j]
  s[{second}] = y"
            )
        };
        let error = |second: &str| match merge_sibling_nests(&body(&kernel(second))) {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        for same in ["j", "j + 3", "3 - j"] {
            assert!(error(same).contains("two statements store s"), "{same}");
        }
        assert_eq!(error("j + 4"), "");
    }

    /// A call of a recurrence loads what its steps load, up to the step it names: a value kept once a step, which reads
    /// the state a step back while the state's step loads it, is stored no later than it is loaded. At the step of the
    /// store itself the value would be defined by itself.
    #[test]
    fn a_call_of_a_recurrence_loads_no_step_past_the_one_it_names() {
        let kernel = |step: &str| {
            format!(
                "sub state(p0 in 0..8, p1 in 0..4) -> new seed 0.0:
  old = recur(p0 - 1, p1)
  k = load kept[p0, p1]
  new = old + k
for t in 0..8:
  for i in 0..4:
    before = call state[kept]({step}, i)
    x = load X[t, i]
    v = before * x
    kept[t, i] = v"
            )
        };
        // The lift runs a round past the last step, which loads what the last one does.
        let source = kernel("t - 1");
        for source in [
            &source,
            &source.replace("kept[p0,", "kept[p0 < 7 ? p0 : 6,"),
        ] {
            let form = merged(source);
            assert_eq!(form.matches("for ").count(), 2, "{form}");
            assert_eq!(merged(&form), form);
        }
    }

    /// The round past the last step loads what the last one does, which is stored ahead of it.
    #[test]
    fn an_index_held_at_its_last_value_loads_what_is_stored_no_later() {
        let kernel = "for t in 0..4:
  for i in 0..4:
    old = load s[t - 1, i]
    x = load X[t, i]
    v = old * x
    kept[t, i] = v
    k = load kept[t < 3 ? t : 2, i]
    y = load Y[i]
    new = k + y
    s[t, i] = new";
        let form = merged(kernel);
        assert_eq!(form.matches("for ").count(), 2, "{form}");
        assert_eq!(merged(&form), form);
    }

    /// Another nest reads `u / 4` and runs the steps beside the state.
    #[test]
    fn a_loop_over_steps_is_not_cut_into_digits() {
        let kernel = "for t in 0..8:
  old = load s[1 <= t ? t - 1 : 0]
  new = load x[t]
  sum = old + new
  s[t] = sum
for u in 0..8:
  v = load y[u / 4]
  w = load s[u]
  r = v * w
  out[u] = r";
        let shared = "for a0 in 0..8:
  in0 = load s[0 == a0 ? 0 : a0 - 1]
  in1 = load x[a0]
  v0 = in0 + in1
  s[a0] = v0
for a1 in 0..8:
  in2 = load s[a1]
  in3 = load y[a1 / 4]
  v1 = in2 * in3
  out[a1] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step reads cell `2 * (i % 4) + 1`, which is past `i` at some cells and behind it at others.
    #[test]
    fn a_cell_read_at_another_value_of_itself_is_mixed_not_a_step() {
        let kernel = "for t in 0..8:
  for i in 0..8:
    old = load s[1 <= t ? t - 1 : 0, 2 * (i % 4) + 1]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for c in 0..8:
  last = load s[7, c]
  out[c] = last";
        let shared = "for a0 in 0..8:
  for a1 in 0..8:
    in0 = load s[0 == a0 ? 0 : a0 - 1, 2 * (a1 % 4) + 1]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..8:
  in2 = load s[7, a2]
  out[a2] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step loads a value that another nest computes from the step before: the two run in one loop over the steps
    /// and the cells.
    #[test]
    fn a_state_is_read_back_through_another_nest() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[t - 1, i]
    g = exp(old)
    kept[t, i] = g
  for i2 in 0..4:
    k = load kept[t, i2]
    new = load x[t, i2]
    sum = k + new
    s[t, i2] = sum
for c in 0..4:
  last = load s[7, c]
  out[c] = last";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[a0 - 1, a1]
    v0 = exp(in0)
    in1 = load x[a0, a1]
    kept[a0, a1] = v0
    in2 = load kept[a0, a1]
    v1 = in1 + in2
    s[a0, a1] = v1
for a2 in 0..4:
  in3 = load s[7, a2]
  out[a2] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The call reads `kept` in every step, so its nest stands behind the one that stores every step of it.
    #[test]
    fn a_recurrence_stands_behind_the_stores_its_body_reads() {
        let kernel = "sub first(p0 in 0..4) -> v:
  v = load start[p0]
sub steps(p0 in 0..8, p1 in 0..4) -> r seed first[start]:
  q = recur(p0 - 1, p1)
  w = load kept[p0, p1]
  r = q + w
for t in 0..8:
  for i in 0..4:
    a = load x[t, i]
    g = exp(a)
    kept[t, i] = g
for c in 0..4:
  e = call steps[kept, start](7, c)
  out[c] = e";
        let shared = "sub s_d76331f7a3a6(p0 in 0..4) -> in0:
  in0 = load start[p0]
sub s_686e31e34535(p0 in 0..8, p1 in 0..4) -> v1 seed s_d76331f7a3a6[start]:
  in0 = load kept[p0, p1]
  v0 = recur(p0 - 1, p1)
  v1 = in0 + v0
for a0 in 0..8:
  for a1 in 0..4:
    in0 = load x[a0, a1]
    v0 = exp(in0)
    kept[a0, a1] = v0
for a2 in 0..4:
  v1 = call s_686e31e34535[kept, start](7, a2)
  out[a2] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The cells the first state mixes are the steps of the second: the first keeps its own steps outside them.
    #[test]
    fn a_cell_one_nest_mixes_is_the_step_of_another() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, 3 - i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for u in 0..4:
  before = load r[1 <= u ? u - 1 : 0]
  last = load s[7, u]
  next = before * last
  r[u] = next
for c in 0..4:
  y0 = load r[c]
  out[c] = y0";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[0 == a0 ? 0 : a0 - 1, -a1 + 3]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..4:
  in2 = load s[7, a2]
  in3 = load r[0 == a2 ? 0 : a2 - 1]
  v1 = in2 * in3
  r[a2] = v1
  in4 = load r[a2]
  out[a2] = in4";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The second state sums the first over its cells, so the two share their steps alone: those stand outside the
    /// cells, however many nests have them.
    #[test]
    fn two_states_that_read_each_other_run_their_shared_steps_outermost() {
        let kernel = "for t in 0..5:
  for i in 0..8:
    old = load s[t - 1, i]
    other = load r[t - 1, i]
    sum = old + other
    s[t, i] = sum
  for j in 0..8:
    for k in 0..8:
      one = load s[t, k]
      w = load w[j, k]
      q = one * w
      acc <- add(acc, q) over k
    mine = load r[t - 1, j]
    both = acc + mine
    r[t, j] = both
for c in 0..8:
  last = load r[4, c]
  out[c] = last
for d in 0..8:
  v = load x[d]
  p[d] = v";
        let shared = "for a0 in 0..5:
  for a1 in 0..8:
    in0 = load s[a0 - 1, a1]
    in1 = load r[a0 - 1, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..8:
    for a3 in 0..8:
      in2 = load s[a0, a3]
      in3 = load w[a2, a3]
      v1 = in2 * in3
      acc0 <- add(acc0, v1) over a3
    in4 = load r[a0 - 1, a2]
    v2 = acc0 + in4
    r[a0, a2] = v2
for a4 in 0..8:
  in5 = load r[4, a4]
  in6 = load x[a4]
  out[a4] = in5
  p[a4] = in6";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A load of a buffer the kernel stores reads what the kernel stores there, wherever the text has it: among the
    /// loops of the store and in a loop of its own. Each round loads the cell it stores, so the two share the loop.
    #[test]
    fn where_a_load_stands_beside_the_store_it_reads_says_nothing() {
        let store = "for k in 0..8:
  v = load y[k]
  b[k] = v";
        let load = "for c in 0..8:
  w = load b[c]
  p[c] = w";
        let shared = "for a0 in 0..8:
  in0 = load y[a0]
  b[a0] = in0
  in1 = load b[a0]
  p[a0] = in1";
        let one_loop = "for c in 0..8:
  w = load b[c]
  p[c] = w
  v = load y[c]
  b[c] = v";
        for kernel in [
            format!("{store}\n{load}"),
            format!("{load}\n{store}"),
            one_loop.into(),
        ] {
            assert_eq!(merged(&kernel), shared, "{kernel}");
        }
        assert_eq!(merged(shared), shared);
    }

    /// The one earlier step of a state of two is at a constant, which the nest still reads as an earlier step.
    #[test]
    fn a_state_of_two_steps_merges() {
        let kernel = "for t in 0..2:
  for i in 0..4:
    old = load s[0, 3 - i]
    new = load x[t, i]
    sum = old + new
    s[t, i] = sum
for c in 0..4:
  last = load s[1, c]
  out[c] = last
for d in 0..4:
  v = load y[d]
  p[d] = v";
        let shared = "for a0 in 0..2:
  for a1 in 0..4:
    in0 = load s[0, -a1 + 3]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..4:
  in2 = load s[1, a2]
  in3 = load y[a2]
  out[a2] = in2
  p[a2] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// In storage order, each takes the first free loop of its extent.
    #[test]
    fn loops_no_buffer_speaks_of_are_one_by_their_extent() {
        let kernel = "for a in 0..4:
  for b in 0..8:
    v = load x[b, a]
    o[a, b] = v
for c in 0..8:
  for d in 0..4:
    w = load y[c, d]
    p[c, d] = w";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load y[a0, a1]
    in1 = load x[a0, a1]
    p[a0, a1] = in0
    o[a1, a0] = in1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// A whole loop meets no digit by extent: `t8` is one nest whether it is stored in the loops of `t12` or in a loop of
    /// its own, and the loop of six of `t16` meets it in neither.
    #[test]
    fn a_whole_loop_meets_no_digit_by_extent() {
        let head = "for i in 0..6:
  a = load y[i]
  b = tanh(a)
  t16[i] = b
  t3[i] = a
";
        let own = "for i in 0..6:
  c = load y[5 - i]
  d = load x[i]
  e = c - d
  t8[i] = e
for p in 0..2:
  for q in 0..3:
    c = load y[5 - 3 * p - q]
    d = load x[3 * p + q]
    e = c - d
    t12[p, q] = e";
        let digits = "for p in 0..2:
  for q in 0..3:
    c = load y[5 - 3 * p - q]
    d = load x[3 * p + q]
    e = c - d
    t8[3 * p + q] = e
    t12[p, q] = e";
        let shared = "for a0 in 0..6:
  in0 = load y[a0]
  v0 = tanh(in0)
  t16[a0] = v0
  t3[a0] = in0
for a1 in 0..6:
  in1 = load y[-a1 + 5]
  in2 = load x[a1]
  v1 = in1 - in2
  t8[a1] = v1
for a2 in 0..2:
  for a3 in 0..3:
    in3 = load y[-(3 * a2) - a3 + 5]
    in4 = load x[3 * a2 + a3]
    v2 = in3 - in4
    t12[a2, a3] = v2";
        assert_eq!(merged(&format!("{head}{own}")), shared);
        assert_eq!(merged(&format!("{head}{digits}")), shared);
        assert_eq!(merged(shared), shared);
    }

    /// What one nest stores and the other loads says which loop is which, though all have one extent.
    #[test]
    fn a_buffer_stored_and_loaded_the_other_way_round_swaps_the_loops() {
        let kernel = "for a in 0..8:
  for b in 0..8:
    v = load x[a, b]
    o[a, b] = v
for c in 0..8:
  for d in 0..8:
    w = load o[d, c]
    u = exp(w)
    p[c, d] = u";
        let shared = "for a0 in 0..8:
  for a1 in 0..8:
    in0 = load x[a1, a0]
    o[a1, a0] = in0
    in1 = load o[a1, a0]
    v0 = exp(in1)
    p[a0, a1] = v0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The nests are ordered by what they compute, so no order of the text decides the loops.
    #[test]
    fn the_order_the_nests_are_given_in_decides_nothing() {
        let nests = [
            "for a in 0..4:\n  for b in 0..8:\n    v = load x[b, a]\n    o[a, b] = v",
            "for c in 0..8:\n  for d in 0..4:\n    w = load y[c, d]\n    p[c, d] = w",
            "for e in 0..8:\n  u = load z[e]\n  r = exp(u)\n  q[e] = r",
        ];
        let first = merged(&nests.join("\n"));
        for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            assert_eq!(merged(&order.map(|at| nests[at]).join("\n")), first);
        }
    }

    /// A coordinate stands for the same one whatever order an index is written in, at any depth: the order of the loops
    /// writes a sum's terms and a test's sides, so a shape that read it would move with the loops it decides.
    #[test]
    fn an_index_is_one_shape_whatever_order_it_is_written_in() {
        let at = |index| Coordinate {
            nest: 0,
            index,
            digit: 0,
        };
        let known = HashMap::from([(Name::from("a"), at(0)), (Name::from("b"), at(1))]);
        let shape = |index: &str| {
            let source = body(&format!("x = load X[{index}]"));
            let Statement::Load(load) = &*source.stmts()[0] else {
                unreachable!()
            };
            Form::of(&load.index[0], &|name| known.get(name).copied(), &|name| {
                *name
            })
        };
        for (one, other) in [
            (
                "1 <= a + 2 * b ? a + 2 * b - 1 : 0",
                "1 <= 2 * b + a ? 2 * b + a - 1 : 0",
            ),
            ("a <= b + 1 ? a : 0", "a < b + 2 ? a : 0"),
            ("a == b + 1 ? a : 0", "b == a - 1 ? a : 0"),
            ("minimum(a, 2 * b)", "minimum(2 * b, a)"),
            ("a / 2 + 4 * b", "4 * b + a / 2"),
            ("k + a + 2 * m", "2 * m + a + k"),
        ] {
            assert!(shape(one) == shape(other), "{one} and {other}");
            assert!(!shape(one).alike(), "{one}");
        }
        // Nothing says which is which here.
        assert!(shape("minimum(a, b)").alike());
        assert!(shape("a == 1 - b ? 0 : 1").alike());
    }

    /// The digits three nests read of one another through a clamp have one order: the merge and the normal form of the
    /// operations come to an end.
    #[test]
    fn digits_read_through_a_clamp_settle() {
        let form = merged(
            "for i in 0..2:
  for j in 0..2:
    for k in 0..4:
      a = load w[i, j, k]
      b[i, k, j] = a
for i in 0..4:
  for j in 0..4:
    c = load b[i / 2, 1 <= j ? j - 1 : 0, j % 2]
    d[j, i] = c
for t in 0..4:
  for i in 0..8:
    e = load b[i % 2, t, 0]
    old = load s[1 <= t ? t - 1 : 0, i]
    f = e + old
    g = 0.5 * f
    s[t, i] = g
for i in 0..4:
  for j in 0..2:
    for k in 0..8:
      m = load b[i / 2, 1 <= i ? i - 1 : 0, k % 2]
      n = load s[k % 4, 2 * i + j]
      o = m * n
      out[k, i, j] = o",
        );
        assert_eq!(form, merged(&form));
    }

    /// Two nests touch one cell of a buffer at an offset only where the offset is one value: there they share the loop,
    /// and at two values each runs its own loop, or a round could load what a later one stores.
    #[test]
    fn two_loaded_offsets_are_one_place_only_where_they_are_one_value() {
        let kernel = |offset: &str| {
            merged(&format!(
                "i32 k = load K[0]
i32 m = load K[1]
for i in 0..8:
  x = load X[i]
  e = exp(x)
  b[k + i] = e
for j in 0..8:
  y = load b[{offset} + j]
  z = load Y[m, j]
  w = y * z
  out[j] = w"
            ))
        };
        assert_eq!(kernel("k").matches("for ").count(), 1, "{}", kernel("k"));
        assert_eq!(kernel("m").matches("for ").count(), 2, "{}", kernel("m"));
    }

    /// The order the nests are taken in follows what each computes. The loops the body had around a nest spelled its
    /// indices, so a key that read the spelling would let two nests change places from round to round.
    #[test]
    fn a_nest_is_one_key_whatever_its_indices_are_written_like() {
        let key = |stored: &str| {
            let source = body(&format!(
                "k = load K[0]
for i in 0..4:
  for j in 0..2:
    x = load X[i, j]
    b[{stored}] = x"
            ));
            let (mut loops, mut above, mut nests) = (Vec::new(), Vec::new(), Vec::new());
            gather(&source, &mut loops, &mut above, &mut 0, &mut nests).unwrap();
            nests.remove(0).in_storage_order().unwrap().0
        };
        assert_eq!(key("k + i + 4 * j"), key("k + 4 * j + i"));
        assert_eq!(key("k < i ? i + 4 * j : 0"), key("k < i ? 4 * j + i : 0"));
        assert_ne!(key("k + i + 4 * j"), key("k + 2 * i + j"));
    }

    #[test]
    fn a_nests_reductions_are_read_the_way_its_own_reads_go() {
        // Two sums of four rows share a loop, and the second reads both ways: the first is the same nest either way.
        let shared = "for i in 0..6:
  for j in 0..2:
    for k in 0..4:
      x = load X[j + k, 5 - i]
      w = load W[k]
      p = x * w
      s <- add(s, p) over k
    O[i, j] = s
for i in 0..6:
  for j in 0..2:
    for k in 0..2:
      u = load X[j + k, j / 2]
      t <- add(t, u) over k
    for k in 0..4:
      y = load Y[2 * k, 1 <= i ? i - 1 : 0]
      z = load Y[5 - k, 1]
      q = y * z
      m <- maximum(m, q) over k
    v = t + m
    P[i, j] = v";
        // Of one nest too: whether its two reductions share a loop is what the loops around them let.
        let parted = "w0 = load W[0]
for i in 0..6:
  for j in 0..2:
    for k in 0..3:
      a = load X[j + k, i]
      b = a * w0
      s <- add(s, b) over k
    for l in 0..3:
      for m in 0..3:
        c = load X[i % 2, i]
        d = load Y[5 - m, 2 * m + 2]
        e = c * d
        t <- maximum(t, e) over m
      u <- maximum(u, t) over l
    v = s - u
    O[i, j] = v
for i in 0..2:
  for j in 0..4:
    for l in 0..3:
      for k in 0..2:
        f = load X[i + k, 1]
        x <- add(x, f) over k
      z <- add(z, x) over l
    P[i, j] = z";
        for given in [shared, parted] {
            let one = operations_over_shared_loops(&body(given)).unwrap();
            assert_eq!(operations_over_shared_loops(&one).unwrap(), one);
        }
    }

    /// What a loop folds while it stores is a value to the nests behind it.
    #[test]
    fn a_nest_reads_a_total_stored_while_it_ran() {
        let form = merged(
            "for j in 0..2:
  for i in 0..4:
    for k in 0..3:
      x = load X[i, k]
      s <- add(s, x) over k
      O[i, j, k] = s
    y = load Y[j]
    p = s * y
    P[i, j] = p",
        );
        // The total is one value of a row, folded ahead of the columns that read it.
        let (rows, columns) = form.split_once("  for a2 in 0..2:").unwrap();
        assert!(rows.contains("acc0 <- add(acc0, in0) over a1"), "{form}");
        assert!(columns.contains("v0 = acc0 * in1"), "{form}");
    }
}
