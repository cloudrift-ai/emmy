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
//!   coordinates left are one by their extent where nothing else could meet them: every coordinate that could be one
//!   with one of them can be one with all ([`by_extent`]). Where two that could meet one cannot be one, every way of
//!   joining them is written, and the kernel is the one of the least identity ([`pairings`]). No two coordinates of one
//!   nest are one, nor two of different extents.
//! - *What is legal* is asked of every correspondence first ([`Shared::refuse`]): a buffer one nest stores and another
//!   touches is touched at the merged coordinate at every access, beside one value of every other name the two indices
//!   read. The steps of a state run in order, so there a load of an earlier step is legal too.
//! - *Which nest goes first* is what the nests load, never the order the body stands in: a kernel stores each cell
//!   once, and a load of a buffer the kernel stores reads what the kernel stores there, so a nest stands behind every
//!   one that stores what it loads. Two stores that are not provably of other cells are an error ([`stored_once`]).
//! - *The order* of the loops ([`Shared::order`]): the coordinate most nests have stands outermost. Ahead of the
//!   count go the orders a nest asks for: the steps of its state outside the cells they mix.
//! - *A kernel with no order* of its loops that stores every cell ahead of what reads it is an error ([`circular`]): a
//!   value of it is defined by itself.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use super::axes::{loop_over, nest_over, storage_order};
use super::ranges::canonical_directions;
use super::siblings::reductions_apart;
use super::{extend_simplify_ctx, operations, until_final};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Seed, Subroutine, exposed_defines, free_names};
use crate::elementwise::Operation;
use crate::expr::{Affine, Expr, Expression, Interval, SimplifyCtx};
use crate::numbering::{Chains, Form, Number, Place, digest, touches};
use crate::statement::*;
use crate::{Error, Name, Result};

/// The normal form of `body`'s operations over the loops its nests share ([`merge_sibling_nests`]).
pub(crate) fn operations_over_shared_loops(body: &Body) -> Result<Body> {
    until_final(operations(body)?, "the merge of sibling nests", |out| {
        let merged = merge_sibling_nests(out)?;
        match merged.ptr_eq(out) {
            true => Ok(None),
            false => operations(&merged).map(Some),
        }
    })
}

/// `body` with the nests of its stores over the loops they share, the loops in their one order. `body` itself where
/// its loops stand so.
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
    let mut shared = Shared::of(&mut read)?;
    let cuts = cut(&nests, &read, &shared);
    if cuts.iter().flatten().any(Option::is_some) {
        read = read_over(&nests, &cuts)?;
        shared = Shared::of(&mut read)?;
    }
    let waiting = |nests: &[usize]| {
        let stores = nests.iter().flat_map(|nest| read[*nest].stores());
        circular(stores.map(|own| own.buffer))
    };
    let all: Vec<usize> = (0..nests.len()).collect();
    let mut ways = Vec::new();
    pairings(&read, shared, &mut BTreeSet::new(), &mut ways);
    let mut least: Option<(Number, Shared, Vec<Vec<Merged>>, Tree, Body)> = None;
    let mut failed = None;
    for shared in ways {
        let Some(order) = shared.order(&read) else {
            failed.get_or_insert_with(|| waiting(&all));
            continue;
        };
        let loops = rejoined(shared.sequences(&read, &order));
        let tree = match Tree::of(&loops, &shared.before(read.len())) {
            Ok(tree) => tree,
            Err(nests) => {
                failed.get_or_insert_with(|| waiting(&nests));
                continue;
            }
        };
        let written = tree.written(&nests, &read, &loops);
        let number = digest(&written, None, Chains::Flat).0;
        if least.as_ref().is_none_or(|(held, ..)| number < *held) {
            least = Some((number, shared, loops, tree, written));
        }
    }
    let Some((_, shared, loops, tree, written)) = least else {
        return Err(failed.unwrap_or_else(|| waiting(&all)));
    };
    Ok(
        match !shared.loads_ahead() && tree.stands(&nests, &read, &loops) {
            true => body.clone(),
            false => written,
        },
    )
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
        let flat = canonical_directions(&self.flat())?;
        for ((_, held), turned) in self.stmts.iter_mut().zip(flat.stmts()) {
            *held = turned.clone();
        }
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

/// Per nest, the digits each of its loops is cut into, where it is cut: by every divisor some nest reads the
/// coordinate by, or one that is one with it. `read` and `shared` are the nests over their loops uncut. The steps of a
/// state run in order: a loop over them is never cut.
fn cut(nests: &[Nest], read: &[Read], shared: &Shared) -> Vec<Vec<Option<Digits>>> {
    let mut by: HashMap<usize, BTreeSet<i64>> = HashMap::new();
    for nest in read {
        for held in &nest.coordinates {
            let divisors = divisors(&nest.accesses, held.name);
            by.entry(shared.class[&held.at])
                .or_default()
                .extend(divisors);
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
                let class = shared.class[coordinate];
                by.entry(class).or_default().extend(multiples);
            }
        }
    }
    let digits_of = |held: &Digit| {
        let class = shared.class[&held.at];
        let stepped = |at: &Coordinate| read[at.nest].steps.contains(at);
        digits(held.extent.as_static()?, &by[&class])
            .filter(|_| !shared.members[&class].iter().any(stepped))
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
    at: usize,
    index: Vec<Expression>,
    shapes: Vec<Form<Coordinate>>,
}

impl Access {
    /// The coordinates of the two at one place of an index both spell alike: the two touch one cell where they are one.
    fn facing(&self, other: &Access) -> Vec<(Coordinate, Coordinate)> {
        if self.index.len() != other.index.len() {
            return Vec::new();
        }
        (self.shapes.iter().zip(&other.shapes))
            .filter(|(one, held)| faces(one, held) && !one.alike() && !held.alike())
            .flat_map(|(one, held)| one.coordinates().zip(held.coordinates()))
            .collect()
    }
}

/// Whether two indices are one where their coordinates are one.
fn faces(one: &Form<Coordinate>, other: &Form<Coordinate>) -> bool {
    let roles = one.roles.iter().zip(&other.roles);
    one.roles.len() == other.roles.len()
        && one.over == other.over
        && roles.into_iter().all(|((one, _), (other, _))| one == other)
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
    /// The names bound in the nest's loops that are none of its coordinates.
    within: HashSet<Name>,
}

/// The index `index` holds at its last value: `i`, of `i < 3 ? i : 2`. Where it is held, `i` is past that value, so what is
/// loaded there is stored no later than what `i` itself names.
fn unheld(index: &Expression) -> Option<&Expression> {
    let Expr::Ternary(test, free, last) = &**index else {
        return None;
    };
    let (Operation::Less, [tested, past]) = test.operation()? else {
        return None;
    };
    free.as_var()?;
    (tested == free && last.int_literal()? == past.int_literal()? - 1).then_some(free)
}

/// What a call of `target` at `args` loads of the buffers `stored` inside its body and its seed. A parameter a
/// recurrence reads itself at another value of stands for every value it takes, as does a loop of the body: its name in
/// the index is none of the nest's. The steps a call runs end at its argument: an index that grows with the step is the
/// one of the last step, and every earlier step loads what is stored no later.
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
    let step = target.seed.as_ref().map(|_| &target.axes[0].name);
    let spelled = |entry: &Expression| {
        let entry = unheld(entry).unwrap_or(entry);
        let grows = |step: &&Name| {
            let by = affine(entry).and_then(|sum| sum.terms.get(*step).copied());
            by.is_some_and(|by| by > 0)
        };
        let last = step.filter(grows);
        let names = entry.free_vars().into_iter().map(|name| {
            let within = || Expression::var(&Name::from(format!("{name}__within").as_str()));
            let ends = || (last == Some(&name)).then(|| args[0].clone());
            let given = given.get(&name).cloned().or_else(ends);
            (name, given.unwrap_or_else(within))
        });
        entry.substitute(&names.collect())
    };
    for touch in touches(&target.body, &SimplifyCtx::empty()) {
        let index: Vec<Expression> = touch.index.iter().map(spelled).collect();
        match &*touch.stmt {
            Statement::Call(c) => loads_within(&c.target, &index, stored, out),
            _ if stored.contains(&touch.of) => out.push((touch.of, index)),
            _ => {}
        }
    }
    if let Some(seed) = target.seed.as_ref().and_then(Seed::value) {
        let cell: Vec<Expression> = target.axes[1..]
            .iter()
            .map(|axis| spelled(&Expression::var(&axis.name)))
            .collect();
        loads_within(seed, &cell, stored, out);
    }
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
        let mut found: Vec<(Name, bool, usize, Vec<Expression>)> = Vec::new();
        let mut seen = HashSet::new();
        for (at, stmt) in &nest.stmts {
            for touch in touches(&Body::new(vec![stmt.clone()]), &SimplifyCtx::empty()) {
                if let Statement::Call(c) = &*touch.stmt {
                    let mut within = Vec::new();
                    loads_within(&c.target, &c.args, stored, &mut within);
                    let within = within.into_iter();
                    found.extend(within.map(|(buffer, index)| (buffer, false, *at, index)));
                }
                let held = (touch.of, touch.stores, *at, touch.index.to_vec());
                if seen.insert(held.clone()) {
                    found.push(held);
                }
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
                let index: Vec<Expression> = match !stores && stored.contains(&buffer) {
                    true => (index.iter())
                        .map(|entry| unheld(entry).unwrap_or(entry).clone())
                        .collect(),
                    false => index,
                };
                Ok(Access {
                    buffer,
                    stores,
                    at,
                    shapes: index.iter().map(form).collect(),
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
            within,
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

    /// The one step of this nest's state of `extent` rounds.
    fn step_of(&self, extent: Option<&Dim>) -> Option<Coordinate> {
        let mut steps = (self.steps.iter()).filter(|at| self.extent(**at) == extent);
        steps.next().filter(|_| steps.next().is_none()).copied()
    }

    /// The coordinate this nest's store `own` fills at `position` alone, where `load` of the nest `other` reads there
    /// one value and never a later one, and the coordinate of `other` that walks it: the one the load reads by, or,
    /// where it reads at a number, the one this nest fills, if the load is its own.
    fn back(
        &self,
        own: &Access,
        other: &Read,
        load: &Access,
        position: usize,
    ) -> Option<(Coordinate, Option<Coordinate>)> {
        let [(_, held)] = own.shapes[position].roles[..] else {
            return None;
        };
        let facing = load.shapes[position].coordinates().next();
        let one = load.shapes[position].roles.len() < 2
            && load.index[position].free_vars().len() == usize::from(facing.is_some())
            && (self.at != other.at || facing.is_none_or(|at| at == held));
        (one && precedes(&load.index[position], &own.index[position], &self.ctx)).then(|| {
            let own = (self.at == other.at).then_some(held);
            (held, facing.or(own))
        })
    }
}

/// `read` over the coordinate `stored` walks, where `stored` grows with one coordinate and `read` is over one at most.
fn walked(read: &Expression, stored: &Expression) -> Option<Expression> {
    let grows = affine(stored).filter(|sum| sum.terms.values().all(|by| *by > 0))?;
    let names: Vec<Name> = grows.terms.keys().copied().collect();
    let [walked] = names[..] else { return None };
    let theirs: Vec<Name> = read.free_vars().into_iter().collect();
    match theirs[..] {
        [] => Some(read.clone()),
        [other] => Some(read.substitute(&HashMap::from([(other, Expression::var(&walked))]))),
        _ => None,
    }
}

/// Whether `read` is at most `stored`, an index over one coordinate, where both walk it together: what is read there
/// was stored no later.
fn precedes(read: &Expression, stored: &Expression, ctx: &SimplifyCtx) -> bool {
    walked(read, stored).is_some_and(|read| at_most(&read, stored, ctx))
}

/// A store of one nest and a load of another that may read what it stores.
struct Pair<'a> {
    storing: &'a Read,
    own: &'a Access,
    other: &'a Read,
    load: &'a Access,
}

/// Every such pair of the nests.
fn stored_and_loaded(read: &[Read]) -> impl Iterator<Item = Pair<'_>> {
    read.iter().flat_map(move |storing| {
        storing.stores().flat_map(move |own| {
            let others = read.iter().filter(|other| other.at != storing.at);
            others.flat_map(move |other| {
                let loads = other.loads(own.buffer);
                let loads = loads.filter(move |load| !apart((storing, own), (other, load)));
                loads.map(move |load| Pair {
                    storing,
                    own,
                    other,
                    load,
                })
            })
        })
    })
}

/// A kernel stores each cell once: an error where two stores of one buffer are not provably of other cells.
fn stored_once(read: &[Read]) -> Result<()> {
    let stores: Vec<(&Read, &Access)> = (read.iter())
        .flat_map(|nest| nest.stores().map(move |own| (nest, own)))
        .collect();
    for (at, one) in stores.iter().enumerate() {
        let others = stores[at + 1..].iter();
        for other in others.filter(|other| other.1.buffer == one.1.buffer) {
            if !apart(*one, *other) {
                return Err(Error::Value(format!(
                    "two statements store {}, and nothing says they store other cells of it",
                    one.1.buffer
                )));
            }
        }
    }
    Ok(())
}

/// Per nest, the number of the group it is in: nests that read each other's stores, one through another, are one group.
fn cycles(read: &[Read]) -> Vec<usize> {
    let mut before: Behind = vec![HashSet::new(); read.len()];
    for pair in stored_and_loaded(read) {
        before[pair.other.at].insert((pair.storing.at, None));
    }
    let mut group = vec![0; read.len()];
    for nests in mutual((0..read.len()).collect(), &before, &[]) {
        nests.iter().for_each(|nest| group[*nest] = nests[0]);
    }
    group
}

/// The steps of the states the nests store and the cells they mix.
///
/// A state is read back by the nest that stores it, or by one that nest reads (a value of a step in a buffer of its
/// own). Its steps are the coordinates no such load reads a later value of, so their rounds may run in order at any
/// depth. It mixes the other cells a load reads it at another value of.
///
/// A load of the state at one step past the first reads what is stored there only after that step: that coordinate is
/// the step where no other the load moves along is one.
fn read_states(read: &mut [Read]) -> Result<()> {
    let group = cycles(read);
    let mut moved: BTreeSet<Coordinate> = BTreeSet::new();
    let mut later: HashSet<Coordinate> = HashSet::new();
    let mut alike: Vec<(Coordinate, Coordinate)> = Vec::new();
    // The coordinates one load of a nest's own state moves along, where it reads a later value of one.
    let mut carried: Vec<(Name, Vec<Coordinate>)> = Vec::new();
    let mut follow = |storing: &Read, own: &Access, loading: &Read, load: &Access| {
        let one_nest = storing.at == loading.at;
        let mut here: Vec<Coordinate> = Vec::new();
        let mut fixed: Vec<Coordinate> = Vec::new();
        let mut past: Vec<Coordinate> = Vec::new();
        let mut stepped = false;
        for (position, (stored, loaded)) in own.shapes.iter().zip(&load.shapes).enumerate() {
            if faces(stored, loaded) && (!one_nest || stored.coordinates().eq(loaded.coordinates()))
            {
                alike.extend(stored.coordinates().zip(loaded.coordinates()));
                continue;
            }
            here.extend(stored.coordinates());
            match storing.back(own, loading, load, position) {
                Some((held, facing)) => {
                    stepped = true;
                    alike.extend(facing.map(|facing| (held, facing)));
                }
                None if load.index[position].int_literal().is_some() => {
                    fixed.extend(stored.coordinates())
                }
                None => past.extend(stored.coordinates()),
            }
        }
        match &fixed[..] {
            [step] if !stepped => past.extend(here.iter().filter(|at| *at != step)),
            _ => past.extend(&fixed),
        }
        moved.extend(&here);
        // A nest that loads the cell it stores moves along nothing.
        if one_nest && (!past.is_empty() || here.is_empty()) {
            carried.push((own.buffer, here));
        }
        later.extend(past);
    };
    for nest in read.iter() {
        for own in nest.stores() {
            let loads = nest.loads(own.buffer);
            loads
                .filter(|load| !apart((nest, own), (nest, load)))
                .for_each(|load| follow(nest, own, nest, load));
        }
    }
    for pair in stored_and_loaded(read) {
        if group[pair.other.at] == group[pair.storing.at] {
            follow(pair.storing, pair.own, pair.other, pair.load);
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
        if let Some(own) = nest.stores().next()
            && nest.steps.is_empty()
            && !nest.mixed.is_empty()
        {
            carried.push((own.buffer, nest.mixed.iter().copied().collect()));
        }
    }
    let lost = carried
        .into_iter()
        .filter(|(_, here)| !here.iter().any(|at| steps.contains(at)));
    let lost: Vec<Name> = lost.map(|(buffer, _)| buffer).collect();
    match lost.is_empty() {
        true => Ok(()),
        false => Err(circular(lost.into_iter())),
    }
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

/// Whether two accesses, each of its nest, touch other cells whatever the coordinates of the two are: one position of
/// the one stays below the other's (the seed of a state in its first slot, and the slots of its steps). A name bound
/// around both nests has one value in both.
fn apart(one: (&Read, &Access), other: (&Read, &Access)) -> bool {
    let (nest, beside) = (one.0, other.0);
    let theirs = |name: &Name| Name::from(format!("{name}__beside").as_str());
    let own = beside.coordinates.iter().map(|held| held.name);
    let own = own.chain(beside.within.iter().copied());
    let names: HashMap<Name, Expression> = own
        .map(|name| (name, Expression::var(&theirs(&name))))
        .collect();
    let ctx = (beside.coordinates.iter()).fold(nest.ctx.clone(), |ctx, held| {
        extend_simplify_ctx(
            &ctx,
            &Axis::new(&theirs(&held.name), held.extent.clone(), None),
        )
    });
    let below = |low: &Expression, high: &Expression| {
        let next = Expression::binary(Operation::Add, low.clone(), Expression::int(1));
        at_most(&next, high, &ctx)
    };
    one.1.index.iter().zip(&other.1.index).any(|(one, other)| {
        let other = other.substitute(&names);
        below(one, &other) || below(&other, one)
    })
}

/// Which nests each nest must stand behind: the ones that store what it loads. With a class beside the nest, it stands
/// behind it outside the loop of that class alone: a load of an earlier step of a state stands anywhere in the step
/// loop the two share.
type Behind = Vec<HashSet<(usize, Option<usize>)>>;

/// Where a store of one nest and a load of another touch one cell.
#[derive(Clone)]
struct Meeting {
    storing: usize,
    other: usize,
    /// The coordinates by which the two touch one cell, at a step of the state a cell of an earlier step among them.
    pairs: Vec<(Coordinate, Coordinate)>,
    /// The step of the state and the coordinate that walks it, where the load reads what an earlier step stored,
    /// whatever its cell. Where each of the two nests reads what the other stores, the first step reads nothing of the
    /// state: a load there that names a cell has no reader.
    back: Option<(Coordinate, Coordinate)>,
    /// Whether the load stands ahead of the store in the body.
    ahead: bool,
}

impl Meeting {
    fn of(pair: &Pair) -> Meeting {
        let Pair {
            storing,
            own,
            other,
            load,
        } = pair;
        let mut meeting = Meeting {
            storing: storing.at,
            other: other.at,
            pairs: own.facing(load),
            back: None,
            ahead: load.at < own.at,
        };
        if own.index.len() != load.index.len() {
            return meeting;
        }
        for (position, stored) in own.index.iter().enumerate() {
            if faces(&own.shapes[position], &load.shapes[position]) {
                continue;
            }
            let Some((held, facing)) = storing.back(own, other, load, position) else {
                continue;
            };
            // Two nests that read each other's stores run one loop of steps, whatever number a load reads the state at.
            let shared = || match storing.group == other.group {
                true => other.step_of(storing.extent(held)),
                false => None,
            };
            let Some(facing) = facing.or_else(shared) else {
                continue;
            };
            if !storing.steps.contains(&held) {
                continue;
            }
            meeting.pairs.push((held, facing));
            let one = Expression::int(1);
            let past =
                Expression::binary(Operation::Add, load.index[position].clone(), one.clone());
            let first = Expression::binary(Operation::LessEqual, one, stored.clone());
            let after_first = || storing.ctx.assuming(&first, true);
            let back = precedes(&past, stored, &storing.ctx)
                || storing.group == other.group
                    && after_first().is_some_and(|ctx| precedes(&past, stored, &ctx));
            meeting.back = meeting.back.or(back.then_some((held, facing)));
        }
        meeting
    }
}

// --- which coordinates are one ----------------------------------------------------------------------------

/// The coordinates of the nests by the loop they are: `class` per coordinate, and the coordinates of each.
#[derive(Clone)]
struct Shared {
    class: BTreeMap<Coordinate, usize>,
    members: BTreeMap<usize, BTreeSet<Coordinate>>,
    /// The pairs that are not one: a buffer one nest stores and the other touches is touched at another value of them.
    refused: HashSet<(Coordinate, Coordinate)>,
    /// The pairs that are one inside the step loop alone, where what reads the other value reads an earlier step, and
    /// that step.
    inside: HashSet<(Coordinate, Coordinate, Coordinate)>,
    meetings: Vec<Meeting>,
}

impl Shared {
    /// The coordinates of the nests `read` as the loops they are, with the steps of their states ([`read_states`]).
    fn of(read: &mut [Read]) -> Result<Shared> {
        read_states(read)?;
        let read = &*read;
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
            refused: HashSet::new(),
            inside: HashSet::new(),
            meetings: stored_and_loaded(read)
                .map(|pair| Meeting::of(&pair))
                .collect(),
        };
        // The steps of a state first: what may be one inside a step loop follows from which nests run its steps.
        shared.refuse(read);
        let meetings = shared.meetings.iter();
        let pairs: BTreeSet<_> = meetings.flat_map(|met| met.pairs.iter().copied()).collect();
        let steps = |held: &Coordinate| read[held.nest].steps.contains(held);
        // Nests that read each other's stores have no order but in one loop of their steps: no other nest takes it.
        let mutual = |(a, b): &(Coordinate, Coordinate)| read[a.nest].group == read[b.nest].group;
        let of_states = pairs.iter().copied().filter(|(a, _)| steps(a));
        let (ahead, rest): (Vec<_>, Vec<_>) = of_states.partition(mutual);
        for (a, b) in ahead.into_iter().chain(rest) {
            shared.join(read, a, b);
        }
        shared.refuse(read);
        for (a, b) in pairs.into_iter().chain(touched_alike(read)) {
            shared.join(read, a, b);
        }
        by_extent(read, &mut shared);
        Ok(shared)
    }

    fn one(&self, a: Coordinate, b: Coordinate) -> bool {
        self.class[&a] == self.class[&b]
    }

    /// Which pairs are not one, and which are one inside a step loop alone, by the steps made one so far.
    fn refuse(&mut self, read: &[Read]) {
        let (mut refused, mut inside) = (HashSet::new(), HashSet::new());
        for met in &self.meetings {
            let (storing, other) = (&read[met.storing], &read[met.other]);
            let step = met.back.filter(|(held, facing)| self.one(*held, *facing));
            for held in storing.coordinates.iter().map(|held| held.at) {
                for facing in other.coordinates.iter().map(|held| held.at) {
                    match step.filter(|_| !storing.steps.contains(&held)) {
                        _ if met.pairs.contains(&(held, facing)) => {}
                        Some((step, _)) => {
                            inside.insert((held, facing, step));
                        }
                        None => refused.extend([(held, facing), (facing, held)]),
                    }
                }
            }
        }
        (self.refused, self.inside) = (refused, inside);
    }

    /// The step loop a store and a load share where the load reads an earlier step.
    fn earlier(&self, met: &Meeting) -> Option<usize> {
        let step = met.back.filter(|(held, facing)| self.one(*held, *facing));
        step.map(|(held, _)| self.class[&held])
    }

    /// Which nests each nest stands behind.
    fn before(&self, nests: usize) -> Behind {
        let mut before: Behind = vec![HashSet::new(); nests];
        for met in &self.meetings {
            before[met.other].insert((met.storing, self.earlier(met)));
        }
        before
    }

    /// Whether a load of what the kernel stores stands ahead of the store in the body.
    fn loads_ahead(&self) -> bool {
        let mut ahead = self.meetings.iter().filter(|met| met.ahead);
        ahead.any(|met| self.earlier(met).is_none())
    }

    /// The two coordinates made one, with all that are one with either, where nothing speaks against it.
    fn join(&mut self, read: &[Read], a: Coordinate, b: Coordinate) {
        let classes = [self.class[&a], self.class[&b]];
        if classes[0] != classes[1] && self.joins(read, &classes) {
            self.unite(&classes);
        }
    }

    /// The `classes` made one.
    fn unite(&mut self, classes: &[usize]) {
        let one = classes[0];
        for other in &classes[1..] {
            let moved = self.members.remove(other).unwrap_or_default();
            for held in &moved {
                self.class.insert(*held, one);
            }
            self.members.entry(one).or_default().extend(moved);
        }
    }

    /// Whether `classes` may be one: of one extent, with no two coordinates of one nest, none refused, and the loops in
    /// an order then, every loop that stands outside the one around each nest it holds.
    fn joins(&self, read: &[Read], classes: &[usize]) -> bool {
        let held = |class: &usize| {
            let class = *class;
            self.members[&class].iter().map(move |at| (class, *at))
        };
        let all: Vec<(usize, Coordinate)> = classes.iter().flat_map(held).collect();
        let extent = |at: &Coordinate| read[at.nest].extent(*at);
        all.iter().all(|(one, a)| {
            extent(a) == extent(&all[0].1)
                && (all.iter().filter(|(other, _)| other != one))
                    .all(|(_, b)| a.nest != b.nest && !self.refused.contains(&(*a, *b)))
        }) && {
            let class = |at: Coordinate| match self.class[&at] {
                class if classes.contains(&class) => classes[0],
                class => class,
            };
            let has = |nest: usize, outer: usize| {
                let mut coordinates = read[nest].coordinates.iter();
                coordinates.any(|held| class(held.at) == outer)
            };
            let outside = self.outside(read, &class);
            let mut around = outside.iter().filter(|(_, inner)| *inner == classes[0]);
            around.all(|(outer, _)| all.iter().all(|(_, at)| has(at.nest, *outer)))
                && self.have_order(read, &class)
        }
    }

    /// The loops that stand outside another, the coordinates the loops `class` says.
    ///
    /// - A nest runs the steps of its state outside the cells they mix, and what it has in one loop with another nest
    ///   inside the steps alone stands inside them.
    /// - Nests that read each other's stores run their steps together, so the steps stand outside every loop one of
    ///   them lacks.
    fn outside(
        &self,
        read: &[Read],
        class: &dyn Fn(Coordinate) -> usize,
    ) -> BTreeSet<(usize, usize)> {
        let mut out = BTreeSet::new();
        let mut groups: BTreeMap<usize, Vec<&Read>> = BTreeMap::new();
        for nest in read.iter().filter(|nest| !nest.steps.is_empty()) {
            for step in &nest.steps {
                out.extend(nest.mixed.iter().map(|cell| (class(*step), class(*cell))));
            }
            groups.entry(nest.group).or_default().push(nest);
        }
        let inside = self.inside.iter();
        let inside = inside.filter(|(held, facing, _)| class(*held) == class(*facing));
        out.extend(inside.map(|(held, _, step)| (class(*step), class(*held))));
        for nests in groups.values().filter(|nests| nests.len() > 1) {
            let loops = |nest: &Read| -> BTreeSet<usize> {
                let coordinates = nest.coordinates.iter();
                coordinates.map(|held| class(held.at)).collect()
            };
            let has: Vec<BTreeSet<usize>> = nests.iter().map(|nest| loops(nest)).collect();
            let all = |held: &usize| has.iter().all(|has| has.contains(held));
            let steps: BTreeSet<usize> = (nests.iter())
                .flat_map(|nest| nest.steps.iter().map(|step| class(*step)))
                .filter(all)
                .collect();
            for lacked in has.iter().flatten().filter(|held| !all(held)) {
                out.extend(steps.iter().map(|step| (*step, *lacked)));
            }
        }
        out
    }

    /// Whether the loops `class` says have an order.
    fn have_order(&self, read: &[Read], class: &dyn Fn(Coordinate) -> usize) -> bool {
        let mut left = self.outside(read, class);
        while !left.is_empty() {
            let held: BTreeSet<usize> = left.iter().map(|(_, inner)| *inner).collect();
            let count = left.len();
            left.retain(|(outer, _)| held.contains(outer));
            if left.len() == count {
                return false;
            }
        }
        true
    }

    /// The loops, outermost first: those another must stand inside ahead of it ([`Shared::outside`]), and of the ones
    /// that may come next the one most nests have, then a step loop, then in storage order. `None` where the loops have
    /// no order.
    fn order(&self, read: &[Read]) -> Option<Vec<usize>> {
        let outside = self.outside(read, &|at| self.class[&at]);
        let place_of = |class: &usize| {
            let held = &self.members[class];
            let step = held.iter().any(|at| read[at.nest].steps.contains(at));
            (Reverse(held.len()), !step, held.first().copied())
        };
        let mut left: Vec<usize> = self.members.keys().copied().collect();
        left.sort_by_cached_key(place_of);
        let mut out = Vec::with_capacity(left.len());
        while !left.is_empty() {
            let free = |class: &usize| {
                let mut outer = outside.iter().filter(|(_, inner)| inner == class);
                !outer.any(|(outer, _)| left.contains(outer))
            };
            let next = left.iter().position(free)?;
            out.push(left.remove(next));
        }
        Some(out)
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

/// The pairs of coordinates by which two nests load one cell, or store one.
fn touched_alike(read: &[Read]) -> BTreeSet<(Coordinate, Coordinate)> {
    let mut places: BTreeMap<(bool, Place, Vec<String>), BTreeSet<Vec<Coordinate>>> =
        BTreeMap::new();
    for access in read.iter().flat_map(|nest| &nest.accesses) {
        for (position, shape) in access.shapes.iter().enumerate() {
            let (roles, coordinates): (Vec<_>, Vec<_>) = shape.roles.iter().cloned().unzip();
            if !shape.alike() && !roles.is_empty() {
                let place = (access.stores, (access.buffer, position), roles);
                places.entry(place).or_default().insert(coordinates);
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

/// Classes of one extent are one where nothing else could meet them: every class that could be one with one of them can
/// be one with all of them. Where two that could meet one class cannot be one, nothing says which meets it, and each
/// stays apart.
fn by_extent(read: &[Read], shared: &mut Shared) {
    let classes: Vec<usize> = shared.members.keys().copied().collect();
    for class in classes {
        if !shared.members.contains_key(&class) {
            continue;
        }
        let mut met = vec![class];
        let mut at = 0;
        while let Some(here) = met.get(at).copied() {
            at += 1;
            let could = shared
                .members
                .keys()
                .filter(|other| !met.contains(other) && shared.joins(read, &[here, **other]));
            let could: Vec<usize> = could.copied().collect();
            met.extend(could);
        }
        if met.len() > 1 && shared.joins(read, &met) {
            shared.unite(&met);
        }
    }
}

/// Every way the classes [`by_extent`] leaves apart are one by their extent, each into `out`: two classes are made one
/// wherever [`Shared::joins`] lets them, until no two may be. Which of these is the kernel is no rule of the merge: it
/// is the one of the least identity ([`merge_sibling_nests`]). `apart` holds the pairs this way keeps apart.
fn pairings(
    read: &[Read],
    shared: Shared,
    apart: &mut BTreeSet<(Coordinate, Coordinate)>,
    out: &mut Vec<Shared>,
) {
    let classes: Vec<usize> = shared.members.keys().copied().collect();
    let joinable: Vec<[usize; 2]> = (classes.iter().enumerate())
        .flat_map(|(at, one)| classes[at + 1..].iter().map(move |other| [*one, *other]))
        .filter(|pair| shared.joins(read, pair))
        .collect();
    let kept = |pair: &[usize; 2]| {
        let (one, other) = (&shared.members[&pair[0]], &shared.members[&pair[1]]);
        one.iter()
            .any(|a| other.iter().any(|b| apart.contains(&(*a, *b))))
    };
    let Some(pair) = joinable.iter().find(|pair| !kept(pair)) else {
        // A way that keeps apart two classes that may still be one is part of another way, not one of its own.
        if joinable.is_empty() {
            out.push(shared);
        }
        return;
    };
    let first = |class: usize| {
        *shared.members[&class]
            .first()
            .expect("a class holds a coordinate")
    };
    let held = (first(pair[0]), first(pair[1]));
    let mut together = shared.clone();
    together.unite(pair);
    pairings(read, together, apart, out);
    apart.insert(held);
    pairings(read, shared, apart, out);
    apart.remove(&held);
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
    /// The tree, or the nests that wait on each other where no loop holds them.
    fn of(loops: &[Vec<Merged>], before: &Behind) -> std::result::Result<Tree, Vec<usize>> {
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

    /// The scope `around`, in the loops of the classes `inside`, holding `nests`. The nests whose next loop is one
    /// class stand in one loop, as far as none waits on another through a statement outside it. Two that wait on each
    /// other, two states each read by the other's step, stand in one loop or the kernel has no order.
    fn scope(
        &mut self,
        around: Option<usize>,
        nests: Vec<usize>,
        inside: &mut Vec<usize>,
        loops: &[Vec<Merged>],
        before: &Behind,
        made: &mut usize,
    ) -> std::result::Result<(), Vec<usize>> {
        let depth = inside.len();
        let mut groups = mutual(nests, before, inside);
        let class_at = |nest: &usize| loops[*nest].get(depth).map(|held| held.class);
        for group in groups.iter().filter(|group| group.len() > 1) {
            if class_at(&group[0]).is_none()
                || group
                    .iter()
                    .any(|nest| class_at(nest) != class_at(&group[0]))
            {
                return Err(group.clone());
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
            let order = in_order(&waits).ok_or_else(|| groups.concat())?;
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
        let order = in_order(&waits).ok_or_else(|| groups.concat())?;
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
        // What a nest that waits on nothing here reads is computed ahead of the stores: a load of a state's earlier
        // step is one value with the load the step makes.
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
                    // The loop is the first nest's that has it, renamed.
                    let mut of = self.held.iter().enumerate().filter_map(|(nest, held)| {
                        Some((nest, held.iter().position(|at| at == number)?))
                    });
                    let Some((nest, depth)) = of.next() else {
                        continue;
                    };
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
    in0 = load s[0 == a1 ? 0 : a1 - 1, a0]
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
    v0 = in1 + in2
    v1 = acc0 * in2
    s[a0 + 1, a1] = v0
    out[a0, a1] = v1";
        assert_eq!(merged(kernel), shared);
        assert_eq!(merged(shared), shared);
    }

    /// As above, but at the first step the output reads what that step stores: the cells are stored in a loop ahead of
    /// it.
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
        let error = merge_sibling_nests(&body(&kernel("t"))).unwrap_err();
        assert!(error.to_string().contains("every cell of kept ahead"));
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

    /// A value that reads the cell it is stored in is defined by itself.
    #[test]
    fn a_nest_that_loads_the_cell_it_stores_is_an_error() {
        let kernel = "for i in 0..4:
  old = load s[i]
  x = load X[i]
  new = old + x
  s[i] = new";
        let error = merge_sibling_nests(&body(kernel)).unwrap_err().to_string();
        assert!(error.contains("every cell of s ahead"), "{error}");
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

    /// The step loads a value that another nest computes from the step before: the two run in one loop over the steps.
    #[test]
    fn a_state_is_read_back_through_another_nest() {
        let kernel = "for t in 0..8:
  for i in 0..4:
    old = load s[1 <= t ? t - 1 : 0, i]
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
        let shared = "for a0 in 0..4:
  for a1 in 0..8:
    in0 = load s[0 == a1 ? 0 : a1 - 1, a0]
    v0 = exp(in0)
    in1 = load x[a1, a0]
    kept[a1, a0] = v0
    in2 = load kept[a1, a0]
    v1 = in1 + in2
    s[a1, a0] = v1
  in3 = load s[7, a0]
  out[a0] = in3";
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
for a0 in 0..4:
  for a1 in 0..8:
    in0 = load x[a1, a0]
    v0 = exp(in0)
    kept[a1, a0] = v0
  v1 = call s_686e31e34535[kept, start](7, a0)
  out[a0] = v1";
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
    /// cells, however many nests have them. The loop of `p` meets the loop of `out`: the cells of the states stand inside
    /// the steps, which `p` has none of.
    #[test]
    fn two_states_that_read_each_other_run_their_shared_steps_outermost() {
        let kernel = "for t in 0..5:
  for i in 0..8:
    old = load s[1 <= t ? t - 1 : 0, i]
    other = load r[1 <= t ? t - 1 : 0, i]
    sum = old + other
    s[t, i] = sum
  for j in 0..8:
    for k in 0..8:
      one = load s[t, k]
      w = load w[j, k]
      q = one * w
      acc <- add(acc, q) over k
    mine = load r[1 <= t ? t - 1 : 0, j]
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
    in0 = load s[0 == a0 ? 0 : a0 - 1, a1]
    in1 = load r[0 == a0 ? 0 : a0 - 1, a1]
    v0 = in0 + in1
    s[a0, a1] = v0
  for a2 in 0..8:
    for a3 in 0..8:
      in2 = load s[a0, a3]
      in3 = load w[a2, a3]
      v1 = in2 * in3
      acc0 <- add(acc0, v1) over a3
    in4 = load r[0 == a0 ? 0 : a0 - 1, a2]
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
    /// loops of the store and in a loop of its own.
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

    /// `kernels`, spellings of one kernel, all have the form `shared`, and it is final.
    fn one_final_form(kernels: &[String], shared: &str) {
        for kernel in kernels {
            assert_eq!(merged(kernel), shared, "{kernel}");
        }
        crate::memo::clear_all();
        assert_eq!(merged(shared), shared);
    }

    /// Two nests that touch no buffer in common, each with one loop of 8: one is renamed to the other and both bodies
    /// stand in it, whether the kernel is written with two loops or with one.
    #[test]
    fn nests_apart_of_one_extent_share_their_loop() {
        let exp = "  x = load X[i]\n  e = exp(x)\n  P[i] = e\n";
        let twice = "  y = load Y[j]\n  d = 2 * y\n  Q[j] = d\n";
        let one = format!("for i in 0..8:\n{exp}{}", twice.replace('j', "i"));
        let (first, second) = (
            format!("for i in 0..8:\n{exp}"),
            format!("for j in 0..8:\n{twice}"),
        );
        let shared = "for a0 in 0..8:
  in0 = load X[a0]
  v0 = exp(in0)
  in1 = load Y[a0]
  v1 = 2 * in1
  P[a0] = v0
  Q[a0] = v1";
        one_final_form(&[one, first.clone() + &second, second + &first], shared);
    }

    /// Two nests apart, each over a loop of 4 and one of 8: each loop meets the other nest's of its extent, whichever
    /// order each stores its buffer in, whichever nest the kernel writes first, and in one loop nest or two.
    #[test]
    fn nests_apart_of_two_extents_share_both_loops_in_either_order() {
        let index = |swapped: bool| if swapped { "[b, a]" } else { "[a, b]" };
        let stmts = |buffer: &str, swapped: bool| {
            let index = index(swapped);
            format!("    v{buffer} = load {buffer}{index}\n    O{buffer}{index} = v{buffer}\n")
        };
        let nest = |buffer: &str, swapped: bool| {
            format!(
                "for a in 0..4:\n  for b in 0..8:\n{}",
                stmts(buffer, swapped)
            )
        };
        for (one, other) in [(false, false), (false, true), (true, false), (true, true)] {
            let kernels = [
                format!(
                    "for a in 0..4:\n  for b in 0..8:\n{}{}",
                    stmts("X", one),
                    stmts("Y", other)
                ),
                nest("X", one) + &nest("Y", other),
                nest("Y", other) + &nest("X", one),
            ];
            let shared = merged(&kernels[1]);
            assert!(!shared.contains("\nfor "), "{shared}");
            assert_eq!(shared.matches("for ").count(), 2, "{shared}");
            one_final_form(&kernels, &shared);
        }
    }

    /// Where a nest has two loops of the extent of the other's, the other's meets one of them, as the kernel is written
    /// with two nests or one.
    #[test]
    fn a_loop_meets_one_of_two_loops_of_its_extent() {
        let kernel = "for a in 0..8:
  for b in 0..8:
    v = load X[a, b]
    O[a, b] = v
for c in 0..8:
  w = load Y[c]
  P[c] = w";
        let outer = "for a in 0..8:
  w = load Y[a]
  P[a] = w
  for b in 0..8:
    v = load X[a, b]
    O[a, b] = v";
        let shared = merged(kernel);
        assert_eq!(shared.matches("for ").count(), 2, "{shared}");
        one_final_form(&[kernel, outer].map(String::from), &shared);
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

    /// Two nests touch one cell of a buffer at an offset only where the offset is one value: at two values each runs
    /// its own loop, or the load would stand ahead of the store of its cell.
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
    /// The normal form of `source`, which is final.
    fn final_form(source: &str) -> String {
        let once = text(&crate::normalize::normalize_body(&body(source)).unwrap());
        let twice = text(&crate::normalize::normalize_body(&body(&once)).unwrap());
        assert_eq!(once, twice, "not final:\n{source}");
        once
    }

    /// One nest per store over `extents`, the store and its load at `index`, a permutation of the loops.
    fn nest(store: &str, load: &str, loops: &[(&str, i64)], index: &[&str], value: &str) -> String {
        let mut out = String::new();
        for (depth, (name, extent)) in loops.iter().enumerate() {
            out += &format!("{}for {name} in 0..{extent}:\n", "  ".repeat(depth));
        }
        let pad = "  ".repeat(loops.len());
        let at = index.join(", ");
        out + &format!(
            "{pad}x_{store} = load {load}[{at}]\n{pad}y_{store} = {value}\n{pad}{store}[{at}] = y_{store}\n"
        )
    }

    /// The stores of two nests in one nest of `loops`, the second at `index`.
    fn one_nest(loops: &[(&str, i64)], first: &[&str], second: &[&str]) -> String {
        let mut out = String::new();
        for (depth, (name, extent)) in loops.iter().enumerate() {
            out += &format!("{}for {name} in 0..{extent}:\n", "  ".repeat(depth));
        }
        let pad = "  ".repeat(loops.len());
        let (p, q) = (first.join(", "), second.join(", "));
        out + &format!(
            "{pad}x = load X[{p}]\n{pad}e = exp(x)\n{pad}P[{p}] = e\n{pad}y = load Y[{q}]\n{pad}d = 2.0 * y\n{pad}Q[{q}] = d\n"
        )
    }

    /// Every way two nests with no buffer in common may share their loops of one extent is one kernel: the one of
    /// the least identity, however the loops were paired, named or ordered as written, and whichever nest stands
    /// first.
    #[test]
    fn nests_whose_loops_pair_more_than_one_way_take_one_form() {
        let p = nest("P", "X", &[("i", 8), ("j", 8)], &["i", "j"], "exp(x_P)");
        let q = nest("Q", "Y", &[("k", 8), ("l", 8)], &["k", "l"], "2.0 * x_Q");
        let q_turned = nest("Q", "Y", &[("l", 8), ("k", 8)], &["k", "l"], "2.0 * x_Q");
        let q_named = nest("Q", "Y", &[("i", 8), ("j", 8)], &["i", "j"], "2.0 * x_Q");
        let loops = [("i", 8), ("j", 8)];
        let writings = [
            format!("{p}{q}"),
            format!("{q}{p}"),
            format!("{p}{q_turned}"),
            format!("{q_turned}{p}"),
            format!("{p}{q_named}"),
            one_nest(&loops, &["i", "j"], &["i", "j"]),
            one_nest(&loops, &["i", "j"], &["j", "i"]),
            one_nest(&[("j", 8), ("i", 8)], &["i", "j"], &["j", "i"]),
        ];
        let form = final_form(&writings[0]);
        for writing in &writings {
            assert_eq!(final_form(writing), form, "{writing}");
        }
        assert_eq!(form.matches("for ").count(), 2, "{form}");
    }

    /// Three loops of one extent pair six ways; each written by hand is the one kernel.
    #[test]
    fn three_loops_of_one_extent_pair_one_way() {
        let loops = [("a", 4), ("b", 4), ("c", 4)];
        let orders = crate::normalize::testing::permutations(&["a", "b", "c"]);
        let form = final_form(&one_nest(&loops, &["a", "b", "c"], &["a", "b", "c"]));
        for order in &orders {
            assert_eq!(
                final_form(&one_nest(&loops, &["a", "b", "c"], order)),
                form,
                "{order:?}"
            );
        }
        let p = nest(
            "P",
            "X",
            &[("i", 4), ("j", 4), ("k", 4)],
            &["i", "j", "k"],
            "exp(x_P)",
        );
        let q = nest(
            "Q",
            "Y",
            &[("l", 4), ("m", 4), ("n", 4)],
            &["l", "m", "n"],
            "2.0 * x_Q",
        );
        assert_eq!(final_form(&format!("{q}{p}")), form);
        assert_eq!(form.matches("for ").count(), 3, "{form}");
    }

    /// Of three loops two have one extent: the third pairs one way, the two tie.
    #[test]
    fn two_of_three_loops_tie() {
        let loops = [("a", 8), ("b", 4), ("c", 8)];
        let form = final_form(&one_nest(&loops, &["a", "b", "c"], &["a", "b", "c"]));
        assert_eq!(
            final_form(&one_nest(&loops, &["a", "b", "c"], &["c", "b", "a"])),
            form
        );
        let p = nest(
            "P",
            "X",
            &[("i", 8), ("j", 4), ("k", 8)],
            &["i", "j", "k"],
            "exp(x_P)",
        );
        let q = nest(
            "Q",
            "Y",
            &[("l", 8), ("m", 4), ("n", 8)],
            &["l", "m", "n"],
            "2.0 * x_Q",
        );
        assert_eq!(final_form(&format!("{p}{q}")), form);
        assert_eq!(final_form(&format!("{q}{p}")), form);
        assert_eq!(form.matches("for ").count(), 3, "{form}");
    }
}
