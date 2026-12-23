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
use super::outline::{Site, Sites, by_value, outline_value, outline_values};
use super::{canonical_subroutine, folded, without_accum};
use crate::axis::Axis;
use crate::body::Body;
use crate::dtype::DType;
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

/// Who reads the values of one body.
struct Readers {
    /// Per value, each statement that reads it: the value a copy defines, which passes its own readers on, or the
    /// statement's place in the pre-order walk.
    by: HashMap<Name, Vec<Reader>>,
    /// The statements of the body, pre-order.
    stmts: Vec<Arc<Statement>>,
    /// The extent of each coordinate that has a static one.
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
        let extents: HashMap<Name, i64> = stmts
            .iter()
            .flat_map(|stmt| stmt.bound_axes())
            .filter_map(|axis| Some((axis.name, axis.extent.as_static()?)))
            .collect();
        Readers { by, stmts, extents }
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
}

// --- which values are made subroutines ------------------------------------------------------------------

/// The values of `body` that are one computation at two or more places, each group the values that are one
/// subroutine, in the order their first values stand: every one of a group but one is a call of that one
/// ([`by_value`]), the buffers of each its own.
fn heads(body: &Body, states: &InPlace) -> Result<(Vec<Vec<Name>>, Read)> {
    let reading = Readers::of(body);
    // Every value that computes.
    let mut values: Vec<Name> = Vec::new();
    let types = said(body);
    let mut consider = |name: Name, stmt: &Statement| {
        if computes(stmt, &types) {
            values.push(name);
        }
    };
    fn walk(scope: &Body, consider: &mut dyn FnMut(Name, &Statement)) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Loop(l) => {
                    walk(&l.body, consider);
                    // A reduction is read after the loop that folds it. A loop that does not seed its accumulators
                    // folds onto what they held before: no value to name. Nor is an accumulator another statement
                    // reads while it runs.
                    for name in l.body.defined_states().iter().filter(|_| l.seed) {
                        if let Some(accum) = folded(l, *name)
                            && without_accum(stmt, *name).is_some()
                        {
                            consider(*name, &Statement::Accum(accum.clone()));
                        }
                    }
                }
                Statement::Accum(_) => {}
                _ if stmt.nested().is_empty() => {
                    for name in stmt.defines() {
                        consider(name, stmt);
                    }
                }
                // A value under a condition is no subroutine.
                _ => {}
            }
        }
    }
    walk(body, &mut consider);
    // The loops that fold what each value reads.
    let mut loops_of: HashMap<Name, BTreeSet<Name>> = HashMap::new();
    for stmt in reading.stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
        let mut held: BTreeSet<Name> = BTreeSet::new();
        if let Statement::Accum(accum) = &**stmt {
            held.extend(accum.axes.iter().copied());
        }
        for loops in stmt.deps().iter().filter_map(|name| loops_of.get(name)) {
            held.extend(loops.iter().copied());
        }
        for name in stmt.defines() {
            loops_of.insert(name, held.clone());
        }
    }
    // The key: a call is of the value's type, over loops of the same extents. A loop that states its range is as long
    // as the range says, which the solver compares.
    let ranged: HashSet<Name> = (reading.stmts.iter())
        .filter_map(|stmt| match &**stmt {
            Statement::Loop(l) if l.range.is_some() => Some(l.axis.name),
            _ => None,
        })
        .collect();
    let key = |name: &Name| {
        let mut loops: Vec<Option<i64>> = (loops_of[name].iter())
            .map(|axis| {
                reading
                    .extents
                    .get(axis)
                    .copied()
                    .filter(|_| !ranged.contains(axis))
            })
            .collect();
        loops.sort();
        (types.get(name).copied(), loops)
    };
    let mut keyed: Vec<Vec<Name>> = Vec::new();
    let mut at: HashMap<_, usize> = HashMap::new();
    for name in &values {
        let place = *at.entry(key(name)).or_insert(keyed.len());
        match keyed.get_mut(place) {
            Some(held) => held.push(*name),
            None => keyed.push(vec![*name]),
        }
    }
    let mut all: Vec<Vec<Name>> = Vec::new();
    let mut repeated: HashSet<Name> = HashSet::new();
    let sites_of = Sites::of(body, &[]);
    // Each value as it stands: a value that is a call of another is read as that one at its place, so what holds
    // a value and what repeats it are asked of the value itself.
    let mut own: HashMap<Name, Site> = HashMap::new();
    for names in keyed {
        let mut sites = Vec::with_capacity(names.len());
        for name in names {
            sites.extend(sites_of.at(name)?);
        }
        own.extend(sites.iter().map(|site| (site.name(), site.clone())));
        // A value a loop repeats is repeated work at its one place.
        let again = sites.iter().filter(|site| site.repeated());
        repeated.extend(again.map(Site::name));
        // The solver and the proof: which of them is which at another place. A buffer goes with another only for a
        // value that folds, or where one of them is repeated work: an operation on two other buffers is another
        // operation, a reduction over two weights is one reduction bound to each, and a value that computes over a
        // buffer of its own what is repeated work is a call of that.
        let folds = (sites.first()).is_some_and(|site| !loops_of[&site.name()].is_empty())
            || sites.iter().any(|site| repeated.contains(&site.name()));
        // The state of a recurrence is no buffer a caller passes, and goes with itself alone.
        let held = by_value(sites, folds, &|buffer| !states.is_state(buffer))?;
        all.extend(
            held.iter()
                .map(|sites| sites.iter().map(Site::name).collect()),
        );
    }
    let places: HashMap<Name, usize> = values.iter().copied().zip(0..).collect();
    let last = |names: &Vec<Name>| names.iter().map(|name| places[name]).max();
    // The value that reads the others is asked first: what it holds is one computation where it is a subroutine.
    all.sort_by_key(|sites| std::cmp::Reverse(last(sites)));
    // A value is repeated work where it goes into more than one of the computations made of it, the kernel's own nest
    // and each subroutine, or where a loop repeats it in the computation that reads it. The copies of one subroutine
    // are one computation, so of the values they hold alike the ones of one copy count. A part of a value a loop
    // repeats is repeated by that loop too, and is computed once for each time its value is: it is repeated work of
    // its own only where a loop repeats it that does not repeat the value that holds it.
    let mut named: Vec<usize> = Vec::new();
    let mut read = Read::default();
    for (at, names) in all.iter().enumerate() {
        for name in names {
            let mut readers = Vec::new();
            reading.of_value(*name, &mut readers);
            let repeating = own[name].repeating();
            let (mut direct, mut again, mut held) = (false, false, HashSet::new());
            for reader in readers {
                let stmt = &reading.stmts[reader];
                // What the reader computes: the value it defines, or the total it folds into.
                let made: Vec<Name> = match &**stmt {
                    Statement::Accum(accum) => vec![accum.name],
                    _ => stmt.defines(),
                };
                // The subroutines that hold the reader, and of them the one no other of them holds.
                let mut holders: Vec<(usize, &Site)> = Vec::new();
                for group in &named {
                    let copies = all[*group].iter().map(|copy| &own[copy]);
                    let holding = copies.filter(|copy| made.iter().any(|name| copy.holds(*name)));
                    holders.extend(holding.map(|copy| (*group, copy)));
                }
                let innermost = holders.iter().find(|(_, copy)| {
                    let inner = |(_, other): &(usize, &Site)| {
                        other.name() != copy.name() && copy.holds(other.name())
                    };
                    !holders.iter().any(inner)
                });
                match innermost {
                    Some((group, copy)) => {
                        again |= repeating.iter().any(|name| copy.repeats_within(*name));
                        held.extend([(*group, copy.name())]);
                    }
                    None => {
                        again |= !repeating.is_empty();
                        direct = true;
                    }
                }
            }
            read.by
                .insert(*name, (direct, held.into_iter().collect(), again));
        }
        if read.work(names) {
            named.push(at);
        }
    }
    // The values the others read are made first, so a subroutine calls the ones its value reads.
    let mut groups: Vec<Vec<Name>> = named.iter().map(|at| all[*at].clone()).collect();
    groups.sort_by_key(|names| last(names));
    Ok((groups, read))
}

/// What reads each value of a kernel: whether a statement of the kernel's own nest does, the subroutines that do,
/// each a group of values and the copy of it that holds the reader, and whether a loop repeats the value where it is
/// read.
#[derive(Default)]
struct Read {
    by: HashMap<Name, (bool, Vec<(usize, Name)>, bool)>,
}

impl Read {
    /// Whether `values`, one value at their places, are repeated work: a loop repeats one of them, or they go into
    /// more than one computation. The copies of one subroutine are one computation, so of the values they hold alike
    /// the ones of one copy count.
    fn work(&self, values: &[Name]) -> bool {
        let held = values.iter().filter_map(|name| self.by.get(name));
        let (mut own, mut again) = (0, false);
        let mut inside: HashMap<usize, HashMap<Name, usize>> = HashMap::new();
        for (direct, copies, repeated) in held {
            own += usize::from(*direct);
            again |= repeated;
            for (group, copy) in copies {
                *inside.entry(*group).or_default().entry(*copy).or_default() += 1;
            }
        }
        let most = |copies: &HashMap<Name, usize>| copies.values().copied().max().unwrap_or(0);
        again || own + inside.values().map(most).sum::<usize>() > 1
    }
}

/// `body` with the values that are one computation at two or more places made subroutines; `body` itself where it
/// holds none.
fn placed(body: &Body, states: &InPlace) -> Result<Body> {
    let mut out = body.clone();
    let (groups, read) = heads(body, states)?;
    // The values of a group that are one subroutine are asked again: a group can hold two subroutines, each of its
    // own content, and each is kept where it is repeated work.
    for group in groups {
        if let Some((kept, _)) =
            outline_values(&out, &group, &[], &[], &|values| read.work(values))?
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
