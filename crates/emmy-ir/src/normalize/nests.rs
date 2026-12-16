//! Sibling nests: what each store of a kernel computes is a nest of free loops, and the nests share the loops that are
//! one coordinate. Which coordinates are one is read off the buffers the nests touch, never off how the body was
//! joined, so a kernel has one set of loops whatever it was joined from.
//!
//! A nest is read alone: the free loops around one store and everything the store reads. The nests are taken in the
//! order of what they compute, and each has its coordinates in storage order ([`storage_order`]).
//!
//! - *Digits.* A coordinate one nest reads by a quotient (`h / 3`) and another by its parts is compared by its digits,
//!   cut by every divisor any nest reads it by ([`cut`]). Digits every nest reads together are one loop again
//!   ([`rejoined`]).
//! - *One coordinate.* Two coordinates correspond where the nests touch one buffer at one position by them, by the
//!   same expression: first where one nest stores what the other loads, then where both load or both store. The
//!   coordinates left go by their extent: each nest in turn gives each the first free coordinate of the nest joined so
//!   far ([`by_extent`]). No two coordinates of one nest are one, nor two of different extents.
//! - *What is legal* is asked of every correspondence first ([`refused`]): a buffer one nest stores and another
//!   touches is touched at the merged coordinate at every access. The steps of a state run in order, so there a load of
//!   an earlier step is legal too.
//! - *The order* of the loops ([`place_of`]): the coordinate most nests have stands outermost. A cell a step mixes, one
//!   the step reads its state at another value of, stands inside the step loop whatever the count says.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::{loop_over, storage_order};
use super::{extend_simplify_ctx, operations};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine, exposed_defines, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expr, Expression, Interval, SimplifyCtx};
use crate::numbering::{Chains, Key, Number, digest, expression_key};
use crate::statement::*;
use crate::{Error, Name, Result};

/// The normal form of `body`'s operations over the loops its nests share ([`merge_sibling_nests`]).
pub(crate) fn operations_over_shared_loops(body: &Body) -> Result<Body> {
    let mut out = operations(body)?;
    for _ in 0..8 {
        let merged = merge_sibling_nests(&out)?;
        if merged.ptr_eq(&out) {
            return Ok(out);
        }
        out = operations(&merged)?;
    }
    super::unsettled(&out, "the merge of sibling nests")
}

/// `body` with the nests of its stores over the loops they share, the loops in their one order. `body` itself where
/// its loops stand so.
pub fn merge_sibling_nests(body: &Body) -> Result<Body> {
    let mut nests = Vec::new();
    gather(body, &mut Vec::new(), &mut Vec::new(), &mut 0, &mut nests)?;
    if nests.len() < 2 && nests.iter().all(|nest| nest.loops.is_empty()) {
        return Ok(body.clone());
    }
    let mut keyed = Vec::with_capacity(nests.len());
    for nest in nests {
        keyed.push(nest.in_storage_order()?);
    }
    keyed.sort_by(|(a, _), (b, _)| a.cmp(b));
    let nests: Vec<Nest> = keyed.into_iter().map(|(_, nest)| nest).collect();
    let cuts = cut(&nests)?;
    let stored = stored_by(&nests);
    let mut read: Vec<Read> = nests
        .iter()
        .zip(&cuts)
        .enumerate()
        .map(|(at, (nest, cuts))| Read::of(at, nest, cuts, &stored))
        .collect::<Result<_>>()?;
    if !read_states(&mut read) {
        return Ok(body.clone());
    }
    let shared = Shared::of(&read);
    let (before, misplaced) = dependences(&read, &shared);
    let loops = rejoined(shared.sequences(&read));
    let tree = Tree::of(&loops, &before).map_err(|what| {
        let mut lines = Vec::new();
        let _ = crate::text::body_lines(body, "  ", &mut lines);
        Error::Value(format!("{what}:\n{}", lines.join("\n")))
    })?;
    if !misplaced && tree.stands(&nests, &read, &loops) {
        return Ok(body.clone());
    }
    Ok(tree.written(&nests, &read, &loops))
}

// --- a nest alone ------------------------------------------------------------------------------------------

/// One free loop around a store: the loop, and which loop of the body it is.
#[derive(Clone)]
struct Around {
    held: Loop,
    node: usize,
}

/// What one store reads: the free loops around it and, flat, every statement it needs, the store last. `at` is where
/// each statement stands in the body.
struct Nest {
    loops: Vec<Around>,
    stmts: Vec<(usize, Arc<Statement>)>,
}

/// The free loop `stmt` is: one whose rounds store apart cells, over its whole axis.
fn free_loop(stmt: &Statement) -> Option<&Loop> {
    match stmt {
        Statement::Loop(l)
            if !l.is_reduce()
                && l.range.is_none()
                && l.step.is_none()
                && l.body.has_side_effects() =>
        {
            Some(l)
        }
        _ => None,
    }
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
            });
            gather(&held.body, loops, above, count, out)?;
            loops.pop();
        } else if stmt.has_side_effects() {
            out.push(Nest {
                loops: loops.clone(),
                stmts: needed(above, (at, stmt.clone()))?,
            });
        } else {
            above.push((at, stmt.clone()));
        }
    }
    above.truncate(height);
    Ok(())
}

/// What `store` needs of the statements `above`, then `store`. A reduce loop is cut to the reductions it needs: one that
/// two nests share holds another's.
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
            let cut = Body::new(vec![stmt.clone()]).cone(&wanted)?;
            for stmt in cut.stmts() {
                wanted.extend(free_names(stmt));
                kept.push((*at, stmt.clone()));
            }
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
    /// that compute alike are told apart by the buffers they store.
    fn in_storage_order(mut self) -> Result<((Number, Vec<Name>), Nest)> {
        let flat = self.flat();
        let chain: Vec<Loop> = self
            .loops
            .iter()
            .map(|around| around.held.clone())
            .collect();
        let order = storage_order(&flat, &chain)?;
        self.loops.sort_by_key(|around| {
            let name = around.held.axis.name;
            order.iter().position(|held| held.axis.name == name)
        });
        let alone = order.iter().rev().fold(flat.clone(), |body, held| {
            loop_over(held.axis.clone(), body, held)
        });
        let stored = flat.buffers().1.clone();
        Ok(((digest(&alone, None, Chains::Flat).0, stored), self))
    }
}

/// The buffers the nests store.
fn stored_by(nests: &[Nest]) -> HashSet<Name> {
    nests
        .iter()
        .flat_map(|nest| nest.flat().buffers().1.to_vec())
        .collect()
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

/// Per nest, the digits each of its loops is cut into, where it is cut: by every divisor some nest reads the
/// coordinate by, at whatever nest. Coordinates that correspond take each other's divisors.
fn cut(nests: &[Nest]) -> Result<Vec<Vec<Option<Digits>>>> {
    let stored = stored_by(nests);
    let mut whole: Vec<Read> = nests
        .iter()
        .enumerate()
        .map(|(at, nest)| Read::of(at, nest, &vec![None; nest.loops.len()], &stored))
        .collect::<Result<_>>()?;
    read_states(&mut whole);
    let mut by: HashMap<Coordinate, BTreeSet<i64>> = HashMap::new();
    for (nest, read) in nests.iter().zip(&whole) {
        for (coordinate, around) in read.coordinates.iter().zip(&nest.loops) {
            by.insert(
                coordinate.at,
                divisors(&read.accesses, around.held.axis.name),
            );
        }
    }
    // The coordinates of one position of one buffer, and the digits an index there spells one by.
    let mut links: BTreeSet<(Coordinate, Coordinate)> = BTreeSet::new();
    let mut positions: BTreeMap<(Name, usize), (BTreeSet<Coordinate>, BTreeSet<i64>)> =
        BTreeMap::new();
    let mut spoken: HashSet<(Coordinate, usize)> = HashSet::new();
    let mut alike: BTreeMap<Place, BTreeSet<Vec<Coordinate>>> = BTreeMap::new();
    for (nest, read) in nests.iter().zip(&whole) {
        for access in &read.accesses {
            for (position, entry) in access.index.iter().enumerate() {
                let held = positions.entry((access.buffer, position)).or_default();
                held.1.extend(multiples(entry, &nest.loops));
                if let (Some(_), [one]) = (entry.as_var(), &access.shapes[position].coordinates[..])
                {
                    held.0.insert(*one);
                }
                let shape = &access.shapes[position];
                if shape.tells() {
                    alike
                        .entry((access.buffer, position, shape.key.clone()))
                        .or_default()
                        .insert(shape.coordinates.clone());
                }
            }
        }
    }
    for found in alike.values() {
        for one in found {
            for other in found.iter().filter(|other| other[0].nest != one[0].nest) {
                for (a, b) in one.iter().zip(other) {
                    links.insert((*a, *b));
                    spoken.insert((*a, b.nest));
                }
            }
        }
    }
    for (coordinates, multiples) in positions.values() {
        for coordinate in coordinates {
            let extent = whole[coordinate.nest].coordinates[coordinate.index]
                .extent
                .as_static();
            if let (Some(extent), Some(largest)) = (extent, multiples.last())
                && *largest < extent
            {
                by.entry(*coordinate).or_default().extend(multiples);
            }
        }
    }
    for (at, one) in whole.iter().enumerate() {
        for other in &whole[at + 1..] {
            let mut free: Vec<&Digit> = other
                .coordinates
                .iter()
                .filter(|held| !spoken.contains(&(held.at, one.at)))
                .collect();
            for held in one
                .coordinates
                .iter()
                .filter(|held| !spoken.contains(&(held.at, other.at)))
            {
                if let Some(found) = free.iter().position(|free| free.extent == held.extent) {
                    let found = free.remove(found).at;
                    links.extend([(held.at, found), (found, held.at)]);
                }
            }
        }
    }
    // The steps of a state run in order: a loop over them is never cut, nor one that may be it.
    let mut ordered: HashSet<Coordinate> = whole
        .iter()
        .flat_map(|read| read.steps.iter().copied())
        .collect();
    let mut grown = true;
    while grown {
        grown = false;
        for (a, b) in &links {
            let theirs = by.get(b).cloned().unwrap_or_default();
            let own = by.entry(*a).or_default();
            let count = own.len();
            own.extend(theirs);
            grown |= own.len() != count || (ordered.contains(b) && ordered.insert(*a));
        }
    }
    Ok(whole
        .iter()
        .map(|read| {
            read.coordinates
                .iter()
                .map(|held| {
                    let cut = digits(held.extent.as_static()?, &by[&held.at]);
                    cut.filter(|_| !ordered.contains(&held.at))
                })
                .collect()
        })
        .collect())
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

/// One index of an access with each coordinate of the nest left blank, and what fills the blanks.
struct Shape {
    key: Key,
    coordinates: Vec<Coordinate>,
    /// Whether two coordinates stand in it alike, so the shape does not say which is which.
    alike: bool,
}

impl Shape {
    fn tells(&self) -> bool {
        !self.alike && !self.coordinates.is_empty()
    }

    fn of(entry: &Expression, known: &HashMap<Name, Coordinate>) -> Shape {
        if let Some(Affine { terms, constant }) = affine(entry) {
            let mut terms: Vec<(i64, Option<Coordinate>)> = terms
                .into_iter()
                .map(|(name, by)| (by, known.get(&name).copied()))
                .collect();
            terms.sort_unstable();
            let key = Key::tuple(terms.iter().map(|(by, coordinate)| {
                Key::tuple([Key::literal(*by), Key::Bool(coordinate.is_some())])
            }));
            let alike = terms
                .windows(2)
                .any(|pair| pair[0].0 == pair[1].0 && pair[0].1.is_some() == pair[1].1.is_some());
            return Shape {
                key: Key::tuple([key, Key::literal(constant)]),
                coordinates: terms.into_iter().filter_map(|(_, found)| found).collect(),
                alike,
            };
        }
        let mut coordinates = Vec::new();
        let key = expression_key(entry, &mut |inner| {
            let name = inner.as_var()?;
            Some(match known.get(name) {
                None => Key::Bool(false),
                Some(coordinate) => {
                    coordinates.push(*coordinate);
                    Key::Bool(true)
                }
            })
        });
        Shape {
            key,
            coordinates,
            alike: false,
        }
    }

    /// The coordinate that stands here where `coordinate` stands in `other`, an index of one shape with this one.
    fn facing(&self, other: &Shape, coordinate: Coordinate) -> Option<Coordinate> {
        let at = other
            .coordinates
            .iter()
            .position(|held| *held == coordinate)?;
        self.coordinates.get(at).copied()
    }
}

/// A buffer, a position of it and a shape of index there.
type Place = (Name, usize, Key);

/// One access of a buffer, or a call of a recurrence, which is a load of its state.
struct Access {
    buffer: Name,
    stores: bool,
    at: usize,
    index: Vec<Expression>,
    shapes: Vec<Shape>,
}

/// A nest as its accesses read it, over its coordinates cut into digits.
struct Read {
    at: usize,
    coordinates: Vec<Digit>,
    accesses: Vec<Access>,
    /// The range of each coordinate.
    ctx: SimplifyCtx,
    /// The coordinates what the nest stores is read back along, by itself or by a nest it reads: the steps of a state.
    steps: HashSet<Coordinate>,
    /// The number of the group of nests that read each other's stores, one through another, which it is in.
    group: usize,
    /// The cells a step reads the state at another value of.
    mixed: HashSet<Coordinate>,
}

/// A name for the state the recurrence of `call` keeps: what it computes, over the buffers it reads.
fn state_of(call: &Call) -> Name {
    let buffers: Vec<&str> = call.target.buffers.iter().map(|name| &**name).collect();
    Name::from(format!("{}({})", call.target.name, buffers.join(", ")).as_str())
}

/// What a call of `target` at `args` loads of the buffers `stored` inside its body and its seed. A parameter a
/// recurrence reads itself at another value of stands for every value it takes, as does a loop of the body: its name in
/// the index is none of the nest's.
fn loads_within(
    target: &Subroutine,
    args: &[Expression],
    stored: &HashSet<Name>,
    out: &mut Vec<(Name, Vec<Expression>)>,
) {
    if !target.buffers.iter().any(|name| stored.contains(name)) {
        return;
    }
    let stmts = target.body.iter_stmts();
    let kept = |index: usize, name: &Name| {
        stmts.iter().all(|stmt| match &**stmt {
            Statement::Recur(recur) => {
                recur.args.get(index).and_then(Expression::as_var) == Some(name)
            }
            _ => true,
        })
    };
    let given: HashMap<Name, Expression> = target
        .axes
        .iter()
        .zip(args)
        .enumerate()
        .filter(|(index, (axis, _))| kept(*index, &axis.name))
        .map(|(_, (axis, arg))| (axis.name, arg.clone()))
        .collect();
    let spelled = |entry: &Expression| {
        let names = entry.free_vars().into_iter().map(|name| {
            let within = || Expression::var(&Name::from(format!("{name}__within").as_str()));
            (name, given.get(&name).cloned().unwrap_or_else(within))
        });
        entry.substitute(&names.collect())
    };
    for stmt in &stmts {
        match &**stmt {
            Statement::Load(l) if stored.contains(&l.input) => {
                out.push((l.input, l.index.iter().map(spelled).collect()));
            }
            Statement::Call(c) => {
                let args: Vec<Expression> = c.args.iter().map(spelled).collect();
                loads_within(&c.target, &args, stored, out);
            }
            _ => {}
        }
    }
    if let Some(seed) = &target.seed {
        let cell: Vec<Expression> = target.axes[1..]
            .iter()
            .map(|axis| spelled(&Expression::var(&axis.name)))
            .collect();
        loads_within(seed, &cell, stored, out);
    }
}

impl Read {
    fn of(at: usize, nest: &Nest, cuts: &[Option<Digits>], stored: &HashSet<Name>) -> Result<Read> {
        let mut coordinates = Vec::new();
        let mut spelled_by = HashMap::new();
        let mut ctx = SimplifyCtx::empty();
        for (index, (around, cut)) in nest.loops.iter().zip(cuts).enumerate() {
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
            match cut {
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
        let known: HashMap<Name, Coordinate> = coordinates
            .iter()
            .map(|held| (held.name, held.at))
            .collect();
        let mut found: Vec<(Name, bool, usize, Vec<Expression>)> = Vec::new();
        let mut seen = HashSet::new();
        for (at, stmt) in &nest.stmts {
            let mut take = |leaf: &Statement| {
                let mut within = Vec::new();
                if let Statement::Call(c) = leaf {
                    loads_within(&c.target, &c.args, stored, &mut within);
                }
                found.extend(
                    within
                        .into_iter()
                        .map(|(buffer, index)| (buffer, false, *at, index)),
                );
                let (buffer, stores, index) = match leaf {
                    Statement::Load(l) => (l.input, false, &l.index),
                    Statement::Write(w) => (w.output, true, &w.index),
                    Statement::Call(c) => (state_of(c), false, &c.args),
                    _ => return,
                };
                let index: Vec<Expression> = index.iter().cloned().collect();
                if seen.insert((buffer, stores, *at, index.clone())) {
                    found.push((buffer, stores, *at, index));
                }
            };
            match stmt.nested().is_empty() {
                true => take(stmt),
                false => stmt
                    .nested()
                    .iter()
                    .for_each(|body| body.walk(&mut |here| take(here.stmt()))),
            }
        }
        let accesses = found
            .into_iter()
            .map(|(buffer, stores, at, index)| {
                let index = match spelled_by.is_empty() {
                    true => index,
                    false => index
                        .iter()
                        .map(|entry| entry.substitute(&spelled_by).simplify(&ctx))
                        .collect::<Result<_>>()?,
                };
                Ok(Access {
                    buffer,
                    stores,
                    at,
                    shapes: index.iter().map(|entry| Shape::of(entry, &known)).collect(),
                    index,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Read {
            at,
            coordinates,
            accesses,
            ctx,
            steps: HashSet::new(),
            group: at,
            mixed: HashSet::new(),
        })
    }

    fn stores(&self) -> impl Iterator<Item = &Access> {
        self.accesses.iter().filter(|access| access.stores)
    }

    /// What the nest touches of the buffer `own` stores, but the stores that fill apart cells.
    fn touching<'a>(&'a self, own: &'a Access) -> impl Iterator<Item = &'a Access> {
        self.accesses
            .iter()
            .filter(|access| access.buffer == own.buffer)
            .filter(|access| !(access.stores && apart(own, access)))
    }

    fn loads(&self, buffer: Name) -> impl Iterator<Item = &Access> {
        self.accesses
            .iter()
            .filter(move |access| !access.stores && access.buffer == buffer)
    }

    /// The coordinate of `other` at which its access `theirs` touches, at `position`, the cell this nest's store
    /// `own` fills at `coordinate`, or, at a step of this nest's state, a cell an earlier step filled.
    fn met(
        &self,
        own: &Access,
        theirs: &Access,
        position: usize,
        coordinate: Coordinate,
    ) -> Option<Coordinate> {
        let (stored, read) = (&own.shapes[position], &theirs.shapes[position]);
        if stored.alike || read.alike {
            return None;
        }
        if stored.key == read.key {
            return read.facing(stored, coordinate);
        }
        let mut found = read.coordinates.iter().copied();
        let facing = found.next()?;
        let earlier = !theirs.stores
            && self.steps.contains(&coordinate)
            && stored.coordinates == [coordinate]
            && found.all(|other| other == facing)
            && self.precedes(&theirs.index[position], &own.index[position], &self.ctx);
        earlier.then_some(facing)
    }

    /// The step of this nest's state and the coordinate of `reading` that walks it with it, where the load `theirs` of
    /// that nest reads what an earlier step stored by `own`, whatever its cell. Where each of the two nests reads what
    /// the other stores, the first step reads nothing of the state: a load there that names a cell has no reader.
    fn steps_back(
        &self,
        own: &Access,
        reading: &Read,
        theirs: &Access,
    ) -> Option<(Coordinate, Coordinate)> {
        if theirs.stores || own.index.len() != theirs.index.len() {
            return None;
        }
        (0..own.index.len()).find_map(|position| {
            let [held] = own.shapes[position].coordinates[..] else {
                return None;
            };
            let facing = *theirs.shapes[position].coordinates.first()?;
            let past = Expression::binary(
                Operation::Add,
                theirs.index[position].clone(),
                Expression::int(1),
            );
            let stored = &own.index[position];
            let after_first = || {
                let first =
                    Expression::binary(Operation::LessEqual, Expression::int(1), stored.clone());
                self.ctx.assuming(&first, true)
            };
            let back = self.precedes(&past, stored, &self.ctx)
                || self.group == reading.group
                    && after_first().is_some_and(|ctx| self.precedes(&past, stored, &ctx));
            (self.steps.contains(&held) && back).then_some((held, facing))
        })
    }

    /// Whether `read` is at most `stored`, an index of this nest over one coordinate, where both walk it together.
    fn precedes(&self, read: &Expression, stored: &Expression, ctx: &SimplifyCtx) -> bool {
        let names: Vec<Name> = stored.free_vars().into_iter().collect();
        let [walked] = names[..] else { return false };
        let theirs: Vec<Name> = read.free_vars().into_iter().collect();
        let [other] = theirs[..] else { return false };
        let read = read.substitute(&HashMap::from([(other, Expression::var(&walked))]));
        at_most(&read, stored, ctx)
    }
}

/// Per nest, the number of the group it is in: nests that read each other's stores, one through another, are one group.
fn cycles(read: &[Read]) -> Vec<usize> {
    let loads = |nest: &Read, other: &Read| {
        other
            .stores()
            .any(|own| nest.loads(own.buffer).next().is_some())
    };
    let mut reached: Vec<Vec<bool>> = read
        .iter()
        .map(|nest| read.iter().map(|other| loads(nest, other)).collect())
        .collect();
    for by in 0..read.len() {
        for from in 0..read.len() {
            if reached[from][by] {
                let through = reached[by].clone();
                for (held, also) in reached[from].iter_mut().zip(through) {
                    *held |= also;
                }
            }
        }
    }
    (0..read.len())
        .map(|nest| {
            (0..nest)
                .find(|other| reached[nest][*other] && reached[*other][nest])
                .unwrap_or(nest)
        })
        .collect()
}

/// The steps of the states the nests store and the cells they mix, or false where a state's order is no step of it: the
/// slots its steps share in turn do not say which step stored what a load reads.
///
/// A state is read back by the nest that stores it, or by one that nest reads (a value of a step in a buffer of its
/// own). Its steps are the coordinates no such load reads a later value of, so their rounds may run in order at any
/// depth. It mixes the other cells a load reads it at another value of.
fn read_states(read: &mut [Read]) -> bool {
    let group = cycles(read);
    let mut moved: BTreeSet<Coordinate> = BTreeSet::new();
    let mut later: HashSet<Coordinate> = HashSet::new();
    let mut alike: Vec<(Coordinate, Coordinate)> = Vec::new();
    for storing in read.iter() {
        for own in storing.stores() {
            for loading in read
                .iter()
                .filter(|nest| group[nest.at] == group[storing.at])
            {
                for load in loading.loads(own.buffer) {
                    for (position, (stored, loaded)) in
                        own.shapes.iter().zip(&load.shapes).enumerate()
                    {
                        let one_nest = loading.at == storing.at;
                        if stored.key == loaded.key
                            && (!one_nest || stored.coordinates == loaded.coordinates)
                        {
                            alike.extend(
                                stored
                                    .coordinates
                                    .iter()
                                    .copied()
                                    .zip(loaded.coordinates.iter().copied()),
                            );
                            continue;
                        }
                        moved.extend(&stored.coordinates);
                        let facing = loaded.coordinates.first();
                        let alone = matches!(stored.coordinates[..], [held] if !one_nest || facing == Some(&held))
                            && facing.is_some_and(|first| {
                                loaded.coordinates.iter().all(|other| other == first)
                            });
                        if alone
                            && storing.precedes(
                                &load.index[position],
                                &own.index[position],
                                &storing.ctx,
                            )
                        {
                            alike.extend(stored.coordinates.first().copied().zip(facing.copied()));
                        } else {
                            later.extend(&stored.coordinates);
                        }
                    }
                }
            }
        }
    }
    let mut steps: BTreeSet<Coordinate> = moved
        .difference(&later.iter().copied().collect())
        .copied()
        .collect();
    let mut grown = true;
    while grown {
        grown = false;
        for (a, b) in &alike {
            let (a_is, b_is) = (steps.contains(a), steps.contains(b));
            let new = if a_is { b } else { a };
            grown |= a_is != b_is && !later.contains(new) && steps.insert(*new);
        }
    }
    for nest in read.iter_mut() {
        let own = |at: &&Coordinate| at.nest == nest.at;
        nest.group = group[nest.at];
        nest.steps = steps.iter().filter(own).copied().collect();
        nest.mixed = moved
            .iter()
            .filter(own)
            .filter(|at| !steps.contains(at))
            .copied()
            .collect();
    }
    read.iter()
        .all(|nest| nest.mixed.is_empty() || !nest.steps.is_empty())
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

/// Whether the two stores fill apart cells whatever their coordinates are: a position holds two constants, or a
/// constant and a sum that stays past it (the seed of a state in its first slot, and the slots of its steps).
fn apart(one: &Access, other: &Access) -> bool {
    /// The least value an index takes, and whether it takes that one alone.
    fn least(access: &Access, position: usize) -> Option<(i64, bool)> {
        let entry = &access.index[position];
        if let Some(value) = entry.int_literal() {
            return Some((value, true));
        }
        let Affine { terms, constant } = affine(entry)?;
        let over_coordinates = access.shapes[position].coordinates.len() == terms.len();
        (over_coordinates && terms.values().all(|by| *by > 0)).then_some((constant, false))
    }
    (0..one.index.len()).any(
        |position| match (least(one, position), least(other, position)) {
            (Some((a, true)), Some((b, true))) => a != b,
            (Some((a, true)), Some((b, false))) | (Some((b, false)), Some((a, true))) => a < b,
            _ => false,
        },
    )
}

/// Which nests each nest must stand behind: it reads what another stores, wherever the body has the two (a buffer of a
/// name the kernel stores holds what the kernel stored), or stores over what another stored. With a class beside the
/// nest, it stands behind it outside the loop of that class alone: a load of an earlier step of a state stands
/// anywhere in the step loop the two share.
type Behind = Vec<HashSet<(usize, Option<usize>)>>;

/// Which nests each nest must stand behind, and whether the body has a load ahead of the store it must stand behind.
fn dependences(read: &[Read], shared: &Shared) -> (Behind, bool) {
    let mut before: Behind = vec![HashSet::new(); read.len()];
    let mut misplaced = false;
    for storing in read {
        for own in storing.stores() {
            for other in read.iter().filter(|other| other.at != storing.at) {
                for access in other.touching(own) {
                    let one_loop = storing
                        .steps_back(own, other, access)
                        .filter(|(held, facing)| shared.one(*held, *facing));
                    if let Some((held, _)) = one_loop {
                        before[other.at].insert((storing.at, Some(shared.class[&held])));
                    } else if own.at < access.at || !access.stores {
                        misplaced |= own.at > access.at;
                        before[other.at].insert((storing.at, None));
                    }
                }
            }
        }
    }
    (before, misplaced)
}

// --- which coordinates are one ----------------------------------------------------------------------------

/// The coordinates of the nests by the loop they are: `class` per coordinate, and the coordinates of each.
struct Shared {
    class: BTreeMap<Coordinate, usize>,
    members: BTreeMap<usize, BTreeSet<Coordinate>>,
    /// How many nests of a class the buffers alone say are one, as large as any such group of it.
    content: BTreeMap<usize, usize>,
    /// The pairs that are not one: a buffer one nest stores and the other touches is touched at another value of them.
    refused: HashSet<(Coordinate, Coordinate)>,
    /// The pairs that are one inside the step loop alone, where what reads the other value reads an earlier step.
    inside: HashSet<(Coordinate, Coordinate)>,
}

impl Shared {
    fn of(read: &[Read]) -> Shared {
        let all = || read.iter().flat_map(|nest| &nest.coordinates);
        let mut shared = Shared {
            class: all()
                .enumerate()
                .map(|(class, held)| (held.at, class))
                .collect(),
            members: all()
                .enumerate()
                .map(|(class, held)| (class, BTreeSet::from([held.at])))
                .collect(),
            content: BTreeMap::new(),
            refused: HashSet::new(),
            inside: HashSet::new(),
        };
        // The steps of a state first: what may be one inside a step loop follows from which nests run its steps.
        shared.refuse(read);
        let pairs = stored_and_loaded(read);
        let steps = |held: &Coordinate| read[held.nest].steps.contains(held);
        for (a, b) in pairs.iter().filter(|(a, _)| steps(a)) {
            shared.join(read, *a, *b);
        }
        shared.refuse(read);
        for (a, b) in pairs.into_iter().chain(touched_alike(read)) {
            shared.join(read, a, b);
        }
        shared.content = shared
            .members
            .iter()
            .map(|(class, held)| (*class, held.len()))
            .collect();
        by_extent(read, &mut shared);
        shared
    }

    fn one(&self, a: Coordinate, b: Coordinate) -> bool {
        self.class[&a] == self.class[&b]
    }

    /// Which pairs are not one, and which are one inside a step loop alone, by the steps made one so far.
    fn refuse(&mut self, read: &[Read]) {
        (self.refused, self.inside) = (HashSet::new(), HashSet::new());
        for storing in read {
            for own in storing.stores() {
                for reading in read.iter().filter(|nest| nest.at != storing.at) {
                    for access in reading.touching(own) {
                        let stepped = storing
                            .steps_back(own, reading, access)
                            .is_some_and(|(held, facing)| self.one(held, facing));
                        for held in storing.coordinates.iter().map(|held| held.at) {
                            for facing in reading.coordinates.iter().map(|held| held.at) {
                                let count = own.index.len().min(access.index.len());
                                let met = (0..count).any(|position| {
                                    storing.met(own, access, position, held) == Some(facing)
                                });
                                let pairs = match stepped && !storing.steps.contains(&held) {
                                    _ if met => continue,
                                    true => &mut self.inside,
                                    false => &mut self.refused,
                                };
                                pairs.extend([(held, facing), (facing, held)]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// The two coordinates made one, with all that are one with either, where nothing speaks against it.
    fn join(&mut self, read: &[Read], a: Coordinate, b: Coordinate) {
        let (one, other) = (self.class[&a], self.class[&b]);
        if one == other || !self.joins(read, one, other) {
            return;
        }
        let moved = self.members.remove(&other).unwrap_or_default();
        for held in &moved {
            self.class.insert(*held, one);
        }
        self.members.entry(one).or_default().extend(moved);
        if let Some(count) = self.content.remove(&other) {
            let held = self.content.entry(one).or_default();
            *held = count.max(*held);
        }
    }

    /// Whether two classes may be one: of one extent, with no two coordinates of one nest, and none refused.
    fn joins(&self, read: &[Read], one: usize, other: usize) -> bool {
        let (one, other) = (&self.members[&one], &self.members[&other]);
        self.extent(read, one) == self.extent(read, other)
            && one.iter().all(|a| {
                other
                    .iter()
                    .all(|b| a.nest != b.nest && !self.refused.contains(&(*a, *b)))
            })
    }

    fn extent<'a>(&self, read: &'a [Read], held: &BTreeSet<Coordinate>) -> Option<&'a Dim> {
        let first = held.first()?;
        let found = read[first.nest]
            .coordinates
            .iter()
            .find(|one| one.at == *first)?;
        Some(&found.extent)
    }

    /// Where the loop of a class stands, the outermost least: a cell a step mixes inside the steps, then the one most
    /// nests have, then a step loop, then the one most nests have by content, then storage order.
    fn place_of(&self, read: &[Read], class: usize) -> impl Ord + use<> {
        let held = &self.members[&class];
        let step = held.iter().any(|at| read[at.nest].steps.contains(at));
        let mixed = held.iter().any(|at| {
            read[at.nest].mixed.contains(at)
                || held
                    .iter()
                    .any(|other| self.inside.contains(&(*at, *other)))
        });
        (
            mixed && !step,
            Reverse(held.len()),
            !step,
            Reverse(self.content.get(&class).copied().unwrap_or(1)),
            held.first().copied(),
        )
    }

    /// The loops of each nest, outermost first.
    fn sequences(&self, read: &[Read]) -> Vec<Vec<Merged>> {
        let mut classes: Vec<usize> = self.members.keys().copied().collect();
        classes.sort_by_cached_key(|class| self.place_of(read, *class));
        read.iter()
            .map(|nest| {
                classes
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

/// The pairs of coordinates by which one nest stores and another loads one cell, at a step of a state a cell of an
/// earlier step among them.
fn stored_and_loaded(read: &[Read]) -> BTreeSet<(Coordinate, Coordinate)> {
    let mut out = BTreeSet::new();
    for storing in read {
        for own in storing.stores() {
            for loading in read.iter().filter(|nest| nest.at != storing.at) {
                for load in loading.loads(own.buffer) {
                    if load.index.len() != own.index.len() {
                        continue;
                    }
                    for (position, shape) in own.shapes.iter().enumerate() {
                        out.extend(shape.coordinates.iter().filter_map(|held| {
                            Some((*held, storing.met(own, load, position, *held)?))
                        }));
                    }
                }
            }
        }
    }
    out
}

/// The pairs of coordinates by which two nests load one cell, or store one.
fn touched_alike(read: &[Read]) -> BTreeSet<(Coordinate, Coordinate)> {
    let mut places: BTreeMap<(bool, Place), BTreeSet<&[Coordinate]>> = BTreeMap::new();
    for access in read.iter().flat_map(|nest| &nest.accesses) {
        for (position, shape) in access.shapes.iter().enumerate() {
            if shape.tells() {
                places
                    .entry((access.stores, (access.buffer, position, shape.key.clone())))
                    .or_default()
                    .insert(&shape.coordinates);
            }
        }
    }
    let mut out = BTreeSet::new();
    for found in places.values() {
        for one in found {
            for other in found.iter().filter(|other| one[0].nest < other[0].nest) {
                out.extend(one.iter().copied().zip(other.iter().copied()));
            }
        }
    }
    out
}

/// Each nest in turn gives each coordinate no nest before it has the first free coordinate of equal extent of the nest
/// joined so far, in the order that nest's loops stand in.
fn by_extent(read: &[Read], shared: &mut Shared) {
    let mut joined: Vec<usize> = Vec::new();
    for nest in read {
        for held in &nest.coordinates {
            let class = shared.class[&held.at];
            if joined.contains(&class) {
                continue;
            }
            let free = joined
                .iter()
                .copied()
                .filter(|other| shared.joins(read, *other, class))
                .min_by_key(|other| shared.place_of(read, *other));
            if let Some(free) = free
                && let Some(first) = shared.members[&free].first().copied()
            {
                shared.join(read, first, held.at);
            }
        }
        for held in &nest.coordinates {
            let class = shared.class[&held.at];
            if !joined.contains(&class) {
                joined.push(class);
            }
        }
    }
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

enum Member {
    /// A nest, and whether it waits on nothing else of the scope.
    Nest(usize, bool),
    Loop(usize),
}

impl Tree {
    fn of(loops: &[Vec<Merged>], before: &Behind) -> std::result::Result<Tree, String> {
        let mut tree = Tree {
            scopes: BTreeMap::new(),
            held: vec![Vec::new(); loops.len()],
        };
        let mut made = 0;
        tree.scope(
            None,
            (0..loops.len()).collect(),
            &mut Vec::new(),
            loops,
            before,
            &mut made,
        )?;
        Ok(tree)
    }

    /// The scope `around`, in the loops of the classes `inside`, holding `nests`. The nests whose next loop is one class
    /// stand in one loop, as far as none waits on another through a statement outside it. Two that wait on each other,
    /// two states each read by the other's step, stand in one loop or the kernel has no order.
    fn scope(
        &mut self,
        around: Option<usize>,
        nests: Vec<usize>,
        inside: &mut Vec<usize>,
        loops: &[Vec<Merged>],
        before: &Behind,
        made: &mut usize,
    ) -> std::result::Result<(), String> {
        let depth = inside.len();
        let mut groups = mutual(nests, before, inside);
        let class_at = |nest: &usize| loops[*nest].get(depth).map(|held| held.class);
        for group in groups.iter().filter(|group| group.len() > 1) {
            if class_at(&group[0]).is_none()
                || group
                    .iter()
                    .any(|nest| class_at(nest) != class_at(&group[0]))
            {
                return Err(format!(
                    "the stores of the nests {group:?} wait on each other"
                ));
            }
        }
        let class_of = |group: &[usize]| loops[group[0]].get(depth).map(|held| held.class);
        // The widest loop first: what it merges is one statement to the loops after it.
        let mut classes: Vec<(Reverse<usize>, usize)> = Vec::new();
        for class in groups.iter().filter_map(|group| class_of(group)) {
            let count = groups
                .iter()
                .filter(|group| class_of(group) == Some(class))
                .count();
            if !classes.contains(&(Reverse(count), class)) {
                classes.push((Reverse(count), class));
            }
        }
        classes.sort_unstable();
        for (_, class) in classes {
            let waits = waiting(&groups, before, inside);
            let order = in_order(&waits)?;
            let mut place = vec![0; groups.len()];
            let mut places: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for at in order {
                let own = class_of(&groups[at]) == Some(class);
                // A nest stands in the loop of one it waits on, and in the next one where it waits on a statement
                // between the two.
                let reached = waits[at].iter().map(|source| {
                    let there = class_of(&groups[*source]) == Some(class);
                    place[*source] + usize::from(own && !there && place[*source] > 0)
                });
                place[at] = reached.max().unwrap_or(0).max(usize::from(own));
                if own {
                    places.entry(place[at]).or_default().push(at);
                }
            }
            let mut merged: Vec<Option<Vec<usize>>> = groups.into_iter().map(Some).collect();
            for members in places.values() {
                let taken: Vec<usize> = members
                    .iter()
                    .flat_map(|at| merged[*at].take().unwrap_or_default())
                    .collect();
                merged[members[0]] = Some(taken);
            }
            groups = merged.into_iter().flatten().collect();
        }
        let waits = waiting(&groups, before, inside);
        let order = in_order(&waits)?;
        let mut members = Vec::new();
        for at in order {
            let mut group = std::mem::take(&mut groups[at]);
            group.sort_unstable();
            if loops[group[0]].len() == depth {
                members.push(Member::Nest(group[0], waits[at].is_empty()));
                continue;
            }
            let number = *made;
            *made += 1;
            for nest in &group {
                self.held[*nest].push(number);
            }
            members.push(Member::Loop(number));
            inside.push(loops[group[0]][depth].class);
            self.scope(Some(number), group, inside, loops, before, made)?;
            inside.pop();
        }
        self.scopes.insert(around, members);
        Ok(())
    }

    /// Whether the nests stand in these loops already: each in whole loops, in this order, two in one loop exactly
    /// where the tree has them in one, and what is computed ahead of the stores of its scope ahead of them.
    fn stands(&self, nests: &[Nest], read: &[Read], loops: &[Vec<Merged>]) -> bool {
        let late = |nest: usize| {
            read.iter().enumerate().any(|(other, storing)| {
                other != nest
                    && self.held[other].starts_with(&self.held[nest])
                    && storing
                        .stores()
                        .any(|own| read[nest].loads(own.buffer).any(|load| own.at < load.at))
            })
        };
        let mut members = self.scopes.values().flatten();
        if members.any(|member| matches!(member, Member::Nest(nest, true) if late(*nest))) {
            return false;
        }
        let mut node_of: HashMap<usize, usize> = HashMap::new();
        let mut loop_of: HashMap<usize, usize> = HashMap::new();
        nests
            .iter()
            .zip(loops)
            .zip(&self.held)
            .all(|((nest, loops), held)| {
                let mut nodes: Vec<usize> = nest.loops.iter().map(|around| around.node).collect();
                nodes.sort_unstable();
                nodes.len() == loops.len()
                    && loops
                        .iter()
                        .zip(held)
                        .zip(&nodes)
                        .all(|((merged, number), node)| {
                            nest.loops[merged.digits[0].index].node == *node
                                && *node_of.entry(*number).or_insert(*node) == *node
                                && *loop_of.entry(*node).or_insert(*number) == *number
                        })
            })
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
        // What a nest that waits on nothing here reads is computed ahead of the stores: a load of a state's earlier step
        // is one value with the load the step makes.
        let mut ahead: Vec<Arc<Statement>> = Vec::new();
        let mut out: Vec<Arc<Statement>> = Vec::new();
        for member in &self.scopes[&around] {
            match member {
                Member::Nest(at, first) => {
                    let sigma =
                        self.coordinates(*at, &nests[*at], &read[*at], &loops[*at], name_of);
                    // Each nest has its own copy of a value two read: the values it defines are named apart.
                    let names: HashMap<Name, Name> = nests[*at]
                        .flat()
                        .defined()
                        .iter()
                        .map(|name| (*name, Name::from(format!("{name}__{at}").as_str())))
                        .collect();
                    for (_, stmt) in &nests[*at].stmts {
                        let stmt = Statement::substitute(&Statement::rename(stmt, &names), &sigma);
                        match *first && !stmt.has_side_effects() {
                            true => ahead.push(stmt),
                            false => out.push(stmt),
                        }
                    }
                }
                Member::Loop(number) => {
                    let inner = self.body(Some(*number), nests, read, loops, name_of);
                    let of = self.held.iter().enumerate().find_map(|(nest, held)| {
                        Some((nest, held.iter().position(|at| at == number)?))
                    });
                    let Some((nest, depth)) = of else { continue };
                    let merged = &loops[nest][depth];
                    let held = &nests[nest].loops[merged.digits[0].index].held;
                    let digits = digits_of(&read[nest], merged.digits[0].index);
                    let axis = match merged.digits.len() == digits.len() {
                        true => held.axis.renamed(&mut |name| {
                            (name == held.axis.name).then(|| name_of(*number))
                        }),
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
        ahead.extend(out);
        Body::new(ahead)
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

/// Whether a nest waits on another by `before` in the loops of the classes `inside`.
fn waits(before: &Behind, nest: usize, source: usize, inside: &[usize]) -> bool {
    before[nest]
        .iter()
        .any(|(on, outside)| *on == source && outside.is_none_or(|class| !inside.contains(&class)))
}

/// `nests` in groups, the ones that wait on each other in one.
fn mutual(nests: Vec<usize>, before: &Behind, inside: &[usize]) -> Vec<Vec<usize>> {
    let reached = |from: usize| {
        let mut seen = HashSet::from([from]);
        let mut pending = vec![from];
        while let Some(at) = pending.pop() {
            let on = nests
                .iter()
                .filter(|source| waits(before, at, **source, inside));
            pending.extend(on.filter(|source| seen.insert(**source)));
        }
        seen
    };
    let reaches: HashMap<usize, HashSet<usize>> =
        nests.iter().map(|nest| (*nest, reached(*nest))).collect();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for nest in &nests {
        let with = |group: &&mut Vec<usize>| {
            reaches[nest].contains(&group[0]) && reaches[&group[0]].contains(nest)
        };
        match out.iter_mut().find(with) {
            Some(group) => group.push(*nest),
            None => out.push(vec![*nest]),
        }
    }
    out
}

/// Which of `groups` each one waits on, by the nests they hold, in the loops of the classes `inside`.
fn waiting(groups: &[Vec<usize>], before: &Behind, inside: &[usize]) -> Vec<BTreeSet<usize>> {
    let on = |group: &[usize], other: &[usize]| {
        let mut pairs = group
            .iter()
            .flat_map(|nest| other.iter().map(move |held| (*nest, *held)));
        pairs.any(|(nest, held)| waits(before, nest, held, inside))
    };
    (0..groups.len())
        .map(|at| {
            (0..groups.len())
                .filter(|other| *other != at && on(&groups[at], &groups[*other]))
                .collect()
        })
        .collect()
}

/// Every member behind the ones it waits on, the first as it stands wherever none waits.
fn in_order(waits: &[BTreeSet<usize>]) -> std::result::Result<Vec<usize>, String> {
    let mut out: Vec<usize> = Vec::with_capacity(waits.len());
    while out.len() < waits.len() {
        let next = (0..waits.len())
            .filter(|at| !out.contains(at))
            .find(|at| waits[*at].iter().all(|source| out.contains(source)))
            .ok_or_else(|| "the stores of a kernel wait on each other".to_string())?;
        out.push(next);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::{body, text};

    /// The normal form of the operations of `source`, its nests over the loops they share.
    fn merged(source: &str) -> String {
        text(&operations_over_shared_loops(&body(source)).unwrap())
    }

    /// Three nests have the batch and one the steps, so the batch is outermost: each cell of it runs its own steps, and
    /// the kernel is as many independent blocks. Steps outermost would leave it none.
    #[test]
    fn a_batch_the_state_is_apart_along_stands_outside_its_steps() {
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
        let shared = "for a0 in 0..4:
  for a1 in 0..8:
    in0 = load s[1 <= a1 ? a1 - 1 : 0, a0]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a1, a0] = v0
  in2 = load s[7, a0]
  for a2 in 0..16:
    in3 = load y[a0, a2]
    copy[a0, a2] = in3
  out[a0] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// Every nest walks the tokens, which are the steps of the state, so they are the one loop all share.
    #[test]
    fn the_steps_every_nest_has_stand_outermost() {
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
    in1 = load s[1 <= a0 ? a0 - 1 : 0, a1]
    in2 = load x[a0, a1]
    v0 = in1 + in2
    s[a0, a1] = v0
    in3 = load s[a0, a1]
    out[a0, a1] = in3
  gate[a0] = in0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step reads its state at every cell, so no cell runs its steps alone: the steps stay outside, though two other
    /// nests have the cell.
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
      in0 = load s[1 <= a0 ? a0 - 1 : 0, a2]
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
    /// this step, so the output stands in the loop over the cells beside the step.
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
    for a2 in 0..4:
      in0 = load s[a0, a2]
      acc0 <- add(acc0, in0) over a2
    in1 = load s[a0, a1]
    in2 = load x[a0, a1]
    v0 = acc0 * in2
    v1 = in1 + in2
    s[a0 + 1, a1] = v1
    out[a0, a1] = v0";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// As above, but at the first step the output reads what that step stores: the cells are stored in a loop ahead of it.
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
    in0 = load s[1 <= a0 ? a0 - 1 : 0, a1]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..4:
    in2 = load s[1 <= a0 ? a0 - 1 : 0, a2]
    acc0 <- add(acc0, in2) over a2
  for a3 in 0..4:
    in3 = load x[a0, a3]
    v1 = acc0 * in3
    out[a0, a3] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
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
        let shared = "for a0 in 0..4:
  for a1 in 0..3:
    for a2 in 0..5:
      in0 = load x[a0, a2]
      in1 = load y[3 * a0 + a1, a2]
      v0 = in0 * in1
      o[3 * a0 + a1, a2] = v0
      p[a0, a1, a2] = in1";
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

    /// A slot does not say which step stored what a load reads.
    #[test]
    fn a_state_whose_slots_its_steps_share_in_turn_is_left_as_it_stands() {
        let kernel = "for t in 0..8:
  for b in 0..4:
    old = load s[t % 2, b]
    new = load x[b, t]
    sum = old + new
    s[(t + 1) % 2, b] = sum
for c in 0..4:
  last = load s[0, c]
  out[c] = last";
        let shared = "for a0 in 0..8:
  for a1 in 0..4:
    in0 = load s[a0 % 2, a1]
    in1 = load x[a1, a0]
    v0 = in0 + in1
    s[(a0 + 1) % 2, a1] = v0
for a2 in 0..4:
  in2 = load s[0, a2]
  out[a2] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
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
  in0 = load s[1 <= a0 ? a0 - 1 : 0]
  in1 = load y[a0 / 4]
  in2 = load x[a0]
  v0 = in0 + in2
  s[a0] = v0
  in3 = load s[a0]
  v1 = in3 * in1
  out[a0] = v1";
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
    in0 = load s[1 <= a0 ? a0 - 1 : 0, 2 * (a1 % 4) + 1]
    in1 = load x[a0, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
for a2 in 0..8:
  in2 = load s[7, a2]
  out[a2] = in2";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The step loads a value that another nest computes from the step before: the two run in one loop over the steps.
    #[test]
    fn a_state_is_read_back_through_another_nest() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, i]
    g = exp(old)
    kept[t, i] = g
for t2 in 0..8:
  for i2 in 0..4:
    k = load kept[t2, i2]
    new = load x[t2, i2]
    sum = k + new
    s[t2, i2] = sum
for c in 0..4:
  last = load s[7, c]
  out[c] = last";
        let shared = "for a0 in 0..4:
  for a1 in 0..8:
    in0 = load s[1 <= a1 ? a1 - 1 : 0, a0]
    v0 = exp(in0)
    in1 = load x[a1, a0]
    kept[a1, a0] = v0
    in2 = load kept[a1, a0]
    v1 = in2 + in1
    s[a1, a0] = v1
  in3 = load s[7, a0]
  out[a0] = in3";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// The call reads `kept` in every step, so its nest stands behind the one that stores every step of it, though the
    /// text has it ahead.
    #[test]
    fn a_recurrence_stands_behind_the_stores_its_body_reads() {
        let kernel = "sub first(p0 in 0..4) -> v:
  v = load start[p0]
sub steps(p0 in 0..8, p1 in 0..4) -> r seed first[start]:
  q = recur(p0 - 1, p1)
  w = load kept[p0, p1]
  r = q + w
for c in 0..4:
  e = call steps[kept, start](7, c)
  out[c] = e
for t in 0..8:
  for i in 0..4:
    a = load x[t, i]
    g = exp(a)
    kept[t, i] = g";
        let shared = "sub s_73adf200b735(p0 in 0..4) -> in0:
  in0 = load start[p0]
sub s_ff058b487f04(p0 in 0..8, p1 in 0..4) -> v1 seed s_73adf200b735[start]:
  in0 = load kept[p0, p1]
  v0 = recur(p0 - 1, p1)
  v1 = in0 + v0
for a0 in 0..4:
  for a1 in 0..8:
    in0 = load x[a1, a0]
    v0 = exp(in0)
    kept[a1, a0] = v0
  v1 = call s_ff058b487f04[kept, start](7, a0)
  out[a0] = v1";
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
}
