//! The parts of a loop, made the one loop they are.
//!
//! A loop may be written in parts: end to end, interleaved, or every trip written out. The parts are one loop where
//! the polyhedron that covers them ([`cover`]) has as many points as the parts have together and no two of them
//! overlap. A point is the cell a part stores together with what its value reads, so two loops that store one row
//! from two places are no parts of one loop. All or nothing: a set of parts that is no loop as a whole is not looked
//! through for some of them that would be one, since there is no one such set.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::behind::{Pair, Site, all, later};
use super::cover::{cover, kept_name};
use super::inner_ctx;
use super::levels::{Reading, Scope, Unit, is_value};
use crate::Name;
use crate::axis::{Axis, Dim};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, LitType, Num, SimplifyCtx, presburger};
use crate::statement::*;
use crate::text::body_text;

/// One part: the units of its scope it is made of, the loops it takes, and what a trip of them all does.
struct Part {
    units: Vec<usize>,
    loops: Vec<Loop>,
    trip: Vec<Arc<Statement>>,
}

/// What a trip of a part does with each index left out, and the indexes: what is left of each without the part's
/// loops, and the row of what each is of them, the cell of the store first.
struct Read {
    what: String,
    row: Vec<Expression>,
}

/// Every load and store of `body` with what `index` makes of its index, in the order they stand.
fn with_indexes(
    body: &Body,
    index: &mut dyn FnMut(&Statement, &[Expression]) -> Vec<Expression>,
) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Load(load) => Arc::new(Statement::Load(Load {
                index: index(stmt, &load.index).into(),
                ..load.clone()
            })),
            Statement::Write(write) => Arc::new(Statement::Write(Write {
                index: index(stmt, &write.index).into(),
                ..write.clone()
            })),
            _ => stmt.clone(),
        })
    })
}

/// An index as a sum of `loops` and what is left of it. One that reads none of them is left whole, and one that is
/// no sum and reads nothing else is no less a part of the row: the cover reads it in digits.
fn split(entry: &Expression, loops: &HashSet<Name>) -> Option<(Expression, Expression)> {
    if let Some(sum) = Affine::of(entry, &|_| true) {
        let (own, rest): (BTreeMap<_, _>, BTreeMap<_, _>) =
            (sum.terms.into_iter()).partition(|(name, _)| loops.contains(name));
        let of = |terms, constant| Affine { terms, constant }.expression();
        return Some((of(own, sum.constant), of(rest, 0)));
    }
    let reads = entry.free_vars();
    match (
        reads.iter().any(|name| loops.contains(name)),
        reads.iter().all(|name| loops.contains(name)),
    ) {
        (false, _) => Some((Expression::int(0), entry.clone())),
        (true, true) => Some((entry.clone(), Expression::int(0))),
        (true, false) => None,
    }
}

impl Part {
    /// The part as it is compared with others. `None` where something besides an index reads its loops, and where the
    /// place it stores at is a value it computes: nothing says which cells those are.
    fn read(&self) -> Option<Read> {
        let loops: HashSet<Name> = self.loops.iter().map(|l| l.axis.name).collect();
        let trip = Body::new(self.trip.clone());
        // Every name the trip binds by the place it is bound at.
        let mut names: HashMap<Name, Name> = HashMap::new();
        for stmt in trip.iter_stmts() {
            for name in stmt.defines().into_iter().chain(stmt.binds_axes()) {
                let place = names.len();
                names
                    .entry(name)
                    .or_insert(Name::new(&format!("_p{place}")));
            }
        }
        let trip = trip.map_each(&mut |stmt| Statement::rename(stmt, &names));
        let bound: HashSet<Name> = names.into_values().collect();
        let (mut cell, mut read, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        let mut told = true;
        let blank = with_indexes(&trip, &mut |stmt, index| {
            for entry in index {
                let computed = matches!(stmt, Statement::Write(_))
                    && entry.free_vars().iter().any(|name| bound.contains(name));
                let Some((own, left)) = split(entry, &loops).filter(|_| !computed) else {
                    told = false;
                    break;
                };
                match stmt {
                    Statement::Write(_) => cell.push(own),
                    _ => read.push(own),
                }
                rest.push(left.text());
            }
            Vec::new()
        });
        if !told || blank.free().iter().any(|name| loops.contains(name)) {
            return None;
        }
        let what = format!("{}\n{}", body_text(&blank).ok()?, rest.join("; "));
        cell.extend(read);
        Some(Read { what, row: cell })
    }

    fn trips(&self) -> Option<i64> {
        (self.loops.iter()).try_fold(1i64, |trips, l| trips.checked_mul(l.walk().trips()?))
    }
}

/// Whether the store of one part and the store of another meet at no cell, and those of one part at no cell in two
/// trips.
fn stores_each_cell_once(units: &[Unit], parts: &[&Part]) -> bool {
    let site = |part: &Part| -> Option<Site> {
        let body = Body::new(vec![units[*part.units.last()?].stmt.clone()]);
        let (mut loads, mut stores) = (Vec::new(), Vec::new());
        super::behind::sites(&body, &mut Vec::new(), &mut loads, &mut stores);
        stores.pop()
    };
    let Some(sites) = parts
        .iter()
        .map(|part| site(part))
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    let never = |pair: Pair, also: Vec<Expression>| {
        let tests = pair.met.into_iter().chain(also).collect();
        presburger::somewhere(&all(tests), &[], &pair.ctx) == Some(false)
    };
    sites.iter().enumerate().all(|(at, one)| {
        let apart = one.loops().map(|l| {
            let here = Expression::var(&l.axis.name);
            Expression::binary(
                Operation::NotEqual,
                here,
                Expression::var(&later(l.axis.name)),
            )
        });
        let fails = Expression::literal(Num::Bool(false), LitType::Bool);
        let two_trips = apart.fold(fails, |held, one| {
            Expression::binary(Operation::LogicalOr, held, one)
        });
        never(Pair::of(one, one), vec![two_trips])
            && (sites[at + 1..].iter()).all(|other| never(Pair::of(one, other), Vec::new()))
    })
}

/// The parts of the scope `units` that store one buffer.
fn parts_of(units: &[Unit], stores: &[usize]) -> Vec<Part> {
    let plain = |l: &Loop| !l.unroll && !l.unrolled && l.step.is_none() && l.axis.window.is_none();
    // The one plain store a unit is, or holds in the innermost loop of its nest.
    let one = |stmts: &[Arc<Statement>]| {
        let held = Body::new(stmts.to_vec());
        let here = (stmts.iter())
            .filter(|stmt| match &***stmt {
                Statement::Write(write) => write.values.len() == 1 && !write.atomic,
                _ => false,
            })
            .count();
        here == 1 && held.writes().len() == 1
    };
    let mut parts = Vec::new();
    // What the stores written out at this scope are computed from here.
    let mut ahead: Vec<HashSet<usize>> = Vec::new();
    for at in stores {
        let unit = &units[*at];
        match unit.chain.last() {
            None if one(std::slice::from_ref(&unit.stmt)) => {
                let mut cone: HashSet<usize> = HashSet::new();
                let mut wanted = unit.reads.clone();
                while let Some(name) = wanted.pop() {
                    let gives = (0..*at).rev().find(|by| units[*by].gives.contains(&name));
                    if let Some(by) =
                        gives.filter(|by| is_value(&units[*by].stmt) && cone.insert(*by))
                    {
                        wanted.extend(units[by].reads.iter().copied());
                    }
                }
                ahead.push(cone);
                parts.push(Part {
                    units: vec![*at],
                    loops: Vec::new(),
                    trip: Vec::new(),
                });
            }
            Some(last) if unit.gives.is_empty() && one(last.l.body.stmts()) => {
                let loops: Vec<Loop> = unit.chain.iter().map(|link| link.l.clone()).collect();
                if loops.iter().all(plain) {
                    let held = unit.chain.iter().flat_map(|link| link.ahead.iter());
                    parts.push(Part {
                        units: vec![*at],
                        loops,
                        trip: held.cloned().collect(),
                    });
                }
            }
            _ => {}
        }
    }
    // What every store written out reads is no part of any: it stays where it is.
    let mut every = ahead.first().cloned().unwrap_or_default();
    match ahead.len() {
        1 => every.clear(),
        _ => every.retain(|at| ahead.iter().all(|cone| cone.contains(at))),
    }
    let mut cones = ahead.into_iter();
    for part in parts.iter_mut().filter(|part| part.loops.is_empty()) {
        let cone = cones.next().unwrap_or_default();
        let mut held: Vec<usize> = cone.into_iter().filter(|at| !every.contains(at)).collect();
        held.sort();
        held.extend(part.units.iter());
        part.trip = held.iter().map(|at| units[*at].stmt.clone()).collect();
        part.units = held;
    }
    parts
}

/// The one nest `parts` are, where they are one, under names of its own.
fn one_nest(
    parts: &[(&Part, Read)],
    units: &[Unit],
    reading: &mut Reading,
) -> Option<Arc<Statement>> {
    let under: Vec<SimplifyCtx> = (parts.iter())
        .map(|(part, _)| {
            (part.loops.iter()).fold(SimplifyCtx::empty(), |ctx, l| {
                inner_ctx(&ctx, &Statement::Loop(l.clone()))
            })
        })
        .collect();
    let table: Vec<(Vec<Expression>, &SimplifyCtx)> = (parts.iter().zip(&under))
        .map(|((_, read), ctx)| (read.row.clone(), ctx))
        .collect();
    let found = cover(&table)?;
    let points = (found.extents.iter()).try_fold(1i64, |all, extent| all.checked_mul(*extent))?;
    let trips = (parts.iter()).try_fold(0i64, |all, (part, _)| all.checked_add(part.trips()?))?;
    let held: Vec<&Part> = parts.iter().map(|(part, _)| *part).collect();
    if points != trips || !stores_each_cell_once(units, &held) {
        return None;
    }
    // A loop stands outside another where it moves the cell further: the store's own coordinates come first in a row.
    let step = |place: &usize| -> Vec<i64> {
        let name = kept_name(*place);
        let by = |entry: &Affine| entry.terms.get(&name).copied().unwrap_or(0);
        found.entries.iter().map(by).collect()
    };
    let mut order: Vec<usize> = (0..found.extents.len()).collect();
    order.sort_by_key(|place| std::cmp::Reverse(step(place)));
    let first = parts[0].0;
    let own: HashSet<Name> = first.loops.iter().map(|l| l.axis.name).collect();
    let called = (first.loops.first()).map_or(Name::from("trip"), |l| l.axis.name);
    let named: HashMap<Name, Name> = (0..order.len())
        .map(|place| (kept_name(place), reading.fresh(called)))
        .collect();
    let mut entries = (found.entries.iter()).map(|entry| Affine {
        terms: (entry.terms.iter())
            .map(|(name, by)| (named[name], *by))
            .collect(),
        constant: entry.constant,
    });
    let cell = first.trip.iter().find_map(|stmt| match &**stmt {
        Statement::Write(write) => Some(write.index.len()),
        _ => None,
    })?;
    let cell: Vec<Affine> = entries.by_ref().take(cell).collect();
    let mut read = entries;
    let trip = with_indexes(&Body::new(first.trip.clone()), &mut |stmt, index| {
        let placed = |entry: &Expression, at: Option<Affine>| -> Expression {
            let (Some(at), Some((_, rest))) = (at, split(entry, &own)) else {
                unreachable!("a row has an entry for each index")
            };
            let sum = Expression::binary(Operation::Add, at.expression(), rest);
            sum.simplify(&SimplifyCtx::empty()).unwrap_or(sum)
        };
        match stmt {
            Statement::Write(_) => (index.iter().zip(&cell))
                .map(|(entry, at)| placed(entry, Some(at.clone())))
                .collect(),
            _ => (index.iter())
                .map(|entry| placed(entry, read.next()))
                .collect(),
        }
    });
    let nest = order.iter().rev().fold(trip, |body, place| {
        let axis = Axis::new(
            &named[&kept_name(*place)],
            Dim::static_(found.extents[*place]),
            None,
        );
        Body::new(vec![Loop::over(axis, body)])
    });
    Some(nest.stmts()[0].clone())
}

/// The scope with the first parts of it that are one loop made that loop, or `None` where there are none.
pub(super) fn one_loop(scope: &Scope, reading: &mut Reading) -> Option<Vec<Arc<Statement>>> {
    let units = &scope.units;
    let mut stores: BTreeMap<Name, Vec<usize>> = BTreeMap::new();
    for (at, unit) in units.iter().enumerate() {
        for buffer in &unit.stores {
            stores.entry(*buffer).or_default().push(at);
        }
    }
    for (buffer, stores) in stores.iter().filter(|(_, stores)| stores.len() > 1) {
        let parts = parts_of(units, stores);
        let mut kinds: BTreeMap<String, Vec<(&Part, Read)>> = BTreeMap::new();
        for part in &parts {
            // A store whose value loads its own buffer is the step of a state, and no part.
            let own = part
                .units
                .iter()
                .any(|at| units[*at].loads.contains(buffer));
            if let Some(read) = part.read().filter(|_| !own) {
                kinds
                    .entry(read.what.clone())
                    .or_default()
                    .push((part, read));
            }
        }
        for parts in kinds.values().filter(|parts| parts.len() > 1) {
            let Some(nest) = one_nest(parts, units, reading) else {
                continue;
            };
            // What something else reads stays beside the loop, which computes it again under names of its own.
            let mut all: Vec<usize> = (parts.iter())
                .flat_map(|(part, _)| part.units.iter().copied())
                .collect();
            all.sort();
            all.dedup();
            let mut gone: HashSet<usize> = all.iter().copied().collect();
            loop {
                let wanted: HashSet<Name> = (units.iter().enumerate())
                    .filter(|(at, _)| !gone.contains(at))
                    .flat_map(|(_, unit)| unit.reads.iter().copied())
                    .collect();
                let before = gone.len();
                gone.retain(|at| units[*at].gives.iter().all(|name| !wanted.contains(name)));
                if gone.len() == before {
                    break;
                }
            }
            let nest = match gone.len() == all.len() {
                true => nest,
                false => reading.named_anew(&nest),
            };
            reading.tie(&Body::new(vec![nest.clone()]));
            let out = scope.placed(vec![(all, nest)], &gone);
            if out.is_some() {
                return out;
            }
        }
    }
    None
}
