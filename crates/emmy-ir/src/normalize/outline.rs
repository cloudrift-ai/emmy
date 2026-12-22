//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinate expressions it reads of what is bound outside it. The inverse of expanding a call
//! ([`super::calls`]): the call written out again stands where the value stood, since each of its statements goes
//! back to the outermost loop that binds what it reads.
//!
//! A parameter is an expression, not a coordinate: a key head read at `h / 2` is a value over the key heads, and a
//! column read at `j + 8` a value over the columns. What an expression is made of is read off each value alone
//! ([`super::arguments`]), and a value that is another at a place of its own is a call of it ([`Site::call`]): one
//! subroutine, called at the place of each, its parameters over what the calls read between them.
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::slice::from_ref;
use std::sync::Arc;

use super::arguments::{Parameter, boxed, levelled, made_of, parameter};
use super::canonical::{AffineTerms, affine_sum, value_canonical};
use super::mapping::mappings;
use super::subroutines::{RETURN, nest};
use super::ties::unranked;
use super::{
    affine_terms, canonical_subroutine, extend_simplify_ctx, folded, inner_ctx, operations,
    with_bodies, without_accum,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, MemoKey, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, Interval, SimplifyCtx, affine_form, gcd};
use crate::field::{Axes, Exprs, Rewriter};
use crate::numbering::{Key, Place, Value, places, reach, role, touches, value_in};
use crate::order::updates_ahead;
use crate::statement::{Call, Roles, Statement};
use crate::{Name, Result};

/// Where a search for a value's definition ended.
enum Search {
    Absent,
    /// It stands where no subroutine can take it from: under a condition, or in a loop that does not seed it.
    Guarded,
    /// The place, in the innermost scope, of the statement that defines it: for a reduction, the loop that folds it.
    At(usize),
}

/// The statement of `scope`, or of a loop in it, that defines `name`; `loops` gains the loops around it, outermost
/// first, each with its place in the scope that holds it.
fn locate(scope: &Body, name: Name, loops: &mut Vec<(usize, Arc<Statement>)>) -> Search {
    for (index, stmt) in scope.stmts().iter().enumerate() {
        match &**stmt {
            Statement::Loop(l) => {
                if folded(l, name).is_some() {
                    // A loop that does not seed its accumulators folds onto what they held before it: no value of
                    // the coordinates alone.
                    return if l.seed {
                        Search::At(index)
                    } else {
                        Search::Guarded
                    };
                }
                loops.push((index, stmt.clone()));
                match locate(&l.body, name, loops) {
                    Search::Absent => loops.pop(),
                    found => return found,
                };
            }
            _ if stmt.defines().contains(&name) => return Search::At(index),
            _ if stmt
                .nested()
                .iter()
                .any(|child| child.defined().contains(&name)) =>
            {
                return Search::Guarded;
            }
            _ => {}
        }
    }
    Search::Absent
}

/// One value of a body as a subroutine would hold it: what it is computed from, with every expression it reads of the
/// coordinates outside it an argument, and what those arguments are made of.
#[derive(Clone)]
pub(super) struct Site {
    name: Name,
    /// The value's cone with each argument a coordinate `_q<n>`, and what it calls the value: a value read as another
    /// has the other's.
    cone: Body,
    result: Name,
    /// The arguments over the parameters they are made of ([`made_of`]), in the order of their roles.
    arguments: Vec<Expression>,
    parameters: Vec<Parameter>,
    /// The ranges of the coordinates around the value.
    ctx: SimplifyCtx,
}

/// How a value is read, which every value of one subroutine has in common: what is computed from its arguments, the
/// arguments over the parameters, and the axis of each parameter that is read as it is.
#[derive(PartialEq)]
struct Way {
    content: Value,
    arguments: Vec<Expression>,
    axes: Vec<Option<Dim>>,
}

impl Site {
    pub(super) fn name(&self) -> Name {
        self.name
    }

    /// How the value is read ([`Way`]), a buffer `renames` takes left unnamed: two values read one way are one
    /// subroutine, called at the place of each.
    fn way(&self, renames: &dyn Fn(Name) -> bool) -> Option<Way> {
        let around: Vec<Name> = (0..self.arguments.len()).map(argument).collect();
        let buffer = |name: &Name| match renames(*name) {
            true => Key::None,
            false => Key::Str(*name),
        };
        Some(Way {
            content: value_in(&self.cone, self.result, &around, &buffer)?,
            arguments: self.arguments.clone(),
            axes: (self.parameters.iter())
                .map(|held| held.axis().map(|(extent, _)| extent.clone()))
                .collect(),
        })
    }
}

/// `index` in the one spelling of a sum ([`terms`]).
pub(crate) fn summed(index: &Expression, ctx: &SimplifyCtx) -> Expression {
    let one = |(terms, offset)| sum_of(terms, offset);
    terms(index, ctx).map_or_else(|_| index.clone(), one)
}

impl Site {
    /// The cone with each parameter what `at` says it is.
    fn at(&self, at: &HashMap<Name, Expression>) -> Body {
        let stated = self.arguments.iter().enumerate();
        let stated = stated.map(|(place, held)| (argument(place), held.substitute(at)));
        substituted(&self.cone, &stated.collect())
    }

    /// What the value passes for each of its parameters.
    #[cfg(test)]
    pub(super) fn passed_values(&self) -> Vec<Expression> {
        self.parameters.iter().map(Parameter::value).collect()
    }

    /// What each parameter is of the coordinates around the value.
    fn passed(&self) -> HashMap<Name, Expression> {
        let places = self.parameters.iter().enumerate();
        places
            .map(|(place, held)| (parameter(place), held.value()))
            .collect()
    }

    /// Whether the parameter at `place` goes by the least step of every argument that reads it: each other parameter
    /// the argument reads goes by a larger one, so the step of this one tells it from none of them.
    fn finest(&self, place: usize) -> bool {
        let name = parameter(place);
        let step = |read: &Name| {
            let at = (0..self.parameters.len()).find(|at| parameter(*at) == *read)?;
            Some(self.parameters[at].step())
        };
        self.arguments.iter().all(|held| {
            if !held.free_vars().contains(&name) {
                return true;
            }
            let mut steps = affine_terms(held, ExprClass::Index).terms.into_iter();
            let steps = steps.try_fold((None, i64::MAX), |(own, least), (times, part)| {
                let by = step(part.as_var()?)?.checked_mul(times.abs() as i64)?;
                Some(match part.as_var() == Some(&name) {
                    true => (Some(by), least),
                    false => (own, least.min(by)),
                })
            });
            matches!(steps, Some((Some(own), least)) if own < least)
        })
    }

    /// `other` as a call of this value at a place of its own: each parameter, or the one digit of each, is what the
    /// accesses of the two say it is where they are one, each buffer with the one of the other it goes with
    /// ([`mappings`]), and that the two compute one thing there is proved: the kernels that store the two over the
    /// other's parameters, the buffers of this one renamed to the other's, have one normal form, exactly. A buffer goes
    /// with another only where `renames` takes both. `None` where `other` is no such call.
    pub(super) fn call(
        &self,
        other: &Site,
        renames: &dyn Fn(Name) -> bool,
    ) -> Result<Option<Site>> {
        // A parameter that stands for a whole axis of symbolic extent is given no place.
        let mut unknowns: Vec<(Name, Interval)> = Vec::new();
        let mut values: HashMap<Name, Expression> = HashMap::new();
        for (place, held) in self.parameters.iter().enumerate() {
            let unknown = Name::new(&format!("_d{place}"));
            let Some((value, ends)) = held.sought(unknown, self.finest(place)) else {
                return Ok(None);
            };
            unknowns.push((unknown, ends));
            values.insert(parameter(place), value);
        }
        // Neither value is computed from the other.
        let reads = |cone: &Body, name: Name| cone.definitions().contains_key(&name);
        if reads(&self.cone, other.name) || reads(&other.cone, self.name) {
            return Ok(None);
        }
        // The other over the coordinates of its subroutine, and the normal form with its literals by their bits: a
        // signed zero is no zero.
        let (extents, stands, places) = parameters_of(&[other]);
        let form = |cone: &Body, result: Name| -> Result<MemoKey> {
            let target = subroutine(cone, result, &extents, kept_name)?;
            Ok(MemoKey(operations(&nest(&target, RETURN))?))
        };
        let theirs = other.at(&stands);
        let (mut wanted, mut proved) = (None, None);
        mappings(
            &self.at(&values),
            &unknowns,
            &theirs,
            &over(&extents),
            renames,
            &mut |at, bound| {
                let at: HashMap<Name, Expression> = (values.iter())
                    .map(|(name, value)| (*name, value.substitute(at)))
                    .collect();
                let wanted = match &wanted {
                    Some(wanted) => wanted,
                    None => wanted.insert(form(&theirs, other.result)?),
                };
                let bound: HashMap<Name, Name> = bound.iter().map(|(a, b)| (*a, *b)).collect();
                let mine = self.at(&at).rename_buffers(&bound);
                let one = form(&mine, self.result)? == *wanted;
                proved = one.then_some(at);
                Ok(one)
            },
        )?;
        let Some(at) = proved else {
            return Ok(None);
        };
        let kept = (0..extents.len()).map(kept_name);
        let passed: HashMap<Name, Expression> = kept.zip(places.into_iter().flatten()).collect();
        let parameters = (0..self.parameters.len())
            .map(|place| Parameter::of(&at[&parameter(place)].substitute(&passed), &other.ctx));
        let Some(parameters) = parameters.collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        Ok(Some(Site {
            name: other.name,
            parameters,
            ctx: other.ctx.clone(),
            ..self.clone()
        }))
    }
}

/// The ranges of the parameters of a subroutine over `extents`, while it is built.
fn over(extents: &[Dim]) -> SimplifyCtx {
    let axes = extents.iter().enumerate();
    axes.fold(SimplifyCtx::empty(), |ctx, (place, extent)| {
        extend_simplify_ctx(&ctx, &Axis::new(&kept_name(place), extent.clone(), None))
    })
}

/// How far the value `site` reads each place of a buffer: `None` where an entry has no ends.
pub(super) fn reached(site: &Site) -> BTreeMap<Place, Option<Interval>> {
    let held = places(touches(&site.at(&site.passed()), &site.ctx));
    held.iter()
        .map(|(place, entries)| (*place, reach(entries)))
        .collect()
}

/// Whether the subroutine of `moved` and of the values `sites`, which are read one way, reads no further than the sites
/// and the values `given`, which `moved` are, do between them: `reached` is how far each of those reads ([`reached`]).
/// Its box spans what each passes, and a cell of the box that none of them is at, or one read under a test that does
/// not hold there, could lie outside the buffer.
pub(super) fn within(
    reached: &[&BTreeMap<Place, Option<Interval>>],
    sites: &[Site],
    moved: &[Site],
) -> bool {
    let all: Vec<&Site> = sites.iter().chain(moved).collect();
    let (extents, stands, _) = parameters_of(&all);
    let whole = places(touches(&sites[0].at(&stands), &over(&extents)));
    whole.iter().all(|(place, whole)| {
        let mut each = reached.iter().filter_map(|held| held.get(place).copied());
        let first = each.next().flatten();
        let each =
            first.and_then(|first| each.try_fold(first, |held, range| Some(held.hull(range?))));
        each.zip(reach(whole))
            .is_some_and(|(each, whole)| each.hull(whole) == each)
    })
}

/// Whether the values `sites`, which are read one way, are at the same cells of the box of their subroutine for each
/// set of buffers `bound` gives a value: a subroutine stands over one box whatever buffers it is bound to. A cell none
/// of its calls is at is the cut's to leave out, which stores a subroutine at the cells its calls read. What a value
/// passes is a run on each side of the box ([`Parameter::run`]); where it is no run, or two sides read one digit,
/// nothing is said of the box.
fn alike(sites: &[&Site], bound: &HashMap<Name, BTreeSet<Name>>) -> bool {
    let mut sets: Vec<&BTreeSet<Name>> = Vec::new();
    let mut set_of: Vec<usize> = Vec::with_capacity(sites.len());
    for site in sites {
        let buffers = &bound[&site.name];
        let at = sets.iter().position(|held| *held == buffers);
        set_of.push(at.unwrap_or(sets.len()));
        sets.extend(at.is_none().then_some(buffers));
    }
    if sets.len() < 2 {
        return true;
    }
    let (extents, _, passed) = parameters_of(sites);
    let mut runs: Vec<Vec<Option<Run>>> = Vec::with_capacity(sites.len());
    for (site, passed) in sites.iter().zip(&passed) {
        if passed.len() != extents.len() {
            return true;
        }
        let mut read: HashSet<Name> = HashSet::new();
        let mut held = Vec::with_capacity(extents.len());
        for (extent, at) in extents.iter().zip(passed) {
            // A side that is an axis read as it is: every value is at each of its cells.
            if !extent.is_static() {
                held.push(None);
                continue;
            }
            let run = Parameter::of(at, &site.ctx).and_then(|at| at.run());
            let Some((least, step, count, digits)) = run else {
                return true;
            };
            if digits.into_iter().any(|digit| !read.insert(digit)) {
                return true;
            }
            held.push(Some((least, step, count)));
        }
        runs.push(held);
    }
    let counts: Vec<i64> = (extents.iter())
        .map(|extent| extent.as_static().unwrap_or(1))
        .collect();
    let all: Vec<usize> = (0..sites.len()).collect();
    shared(&runs, &counts, 0, &all, &set_of, sets.len())
}

/// The cells a value is at on one side of a box: `count` of them from `least`, `step` apart.
type Run = (i64, i64, i64);

/// Whether each cell of the sides from `side` on of a box of `counts` cells a side, where one of the values `alive` is
/// at it, has a value of every one of the `sets` at it: `set_of` says the set of each value. A side is cut where the
/// answer can change: at the ends of each run, and by the steps of the runs together.
fn shared(
    runs: &[Vec<Option<Run>>],
    counts: &[i64],
    side: usize,
    alive: &[usize],
    set_of: &[usize],
    sets: usize,
) -> bool {
    if alive.is_empty() {
        return true;
    }
    if side == counts.len() {
        return (0..sets).all(|set| alive.iter().any(|at| set_of[*at] == set));
    }
    let held: Vec<(usize, Run)> = (alive.iter())
        .filter_map(|at| Some((*at, runs[*at][side]?)))
        .collect();
    if held.len() < alive.len() {
        return shared(runs, counts, side + 1, alive, set_of, sets);
    }
    let last = |(least, step, count): &Run| least + step * (count - 1);
    let every = (held.iter()).fold(1, |every, (_, run)| every / gcd(every, run.1) * run.1);
    let mut cuts: Vec<i64> = vec![0, counts[side]];
    cuts.extend(held.iter().flat_map(|(_, run)| [run.0, last(run) + 1]));
    cuts.retain(|cut| (0..=counts[side]).contains(cut));
    cuts.sort_unstable();
    cuts.dedup();
    cuts.windows(2).all(|ends| {
        (0..every).all(|rest| {
            // The first cell of this stretch that is `rest` past a multiple of every step.
            let first = ends[0] + (rest - ends[0]).rem_euclid(every);
            let at: Vec<usize> = (held.iter())
                .filter(|(_, run)| {
                    run.0 <= first && first <= last(run) && (first - run.0) % run.1 == 0
                })
                .map(|(at, _)| *at)
                .collect();
            first >= ends[1] || shared(runs, counts, side + 1, &at, set_of, sets)
        })
    })
}

/// `sites` by the value each is a call of: the values read one way are calls of one, and so is a value at a place of
/// another ([`Site::call`]) where the subroutine reads no further than its calls between them ([`within`]); a buffer
/// goes with another where `renames` takes both. Either way the values of each set of buffers are at the same cells of
/// their box ([`alike`]). The value the others are calls of is the one that takes the most of them, and of two that
/// take as many the one of more parameters.
pub(super) fn by_value(sites: Vec<Site>, renames: &dyn Fn(Name) -> bool) -> Result<Vec<Vec<Site>>> {
    let way = |site: Site| (site.way(renames), site);
    let mut left: Vec<(Option<Way>, Site)> = sites.into_iter().map(way).collect();
    // No order of the statements decides which value the others are calls of: of as many parameters, the one of the
    // greatest content.
    left.sort_by_cached_key(|(way, site)| {
        let content = way.as_ref().map(|way| way.content.clone());
        (Reverse(site.parameters.len()), Reverse(content))
    });
    // Values read one way are one value at their places: where one is no call of a value, none is of one read as it.
    let mut class: HashMap<Name, usize> = HashMap::new();
    for (at, (way, site)) in left.iter().enumerate() {
        let alike = (0..at).find(|held| way.is_some() && left[*held].0 == *way);
        class.insert(
            site.name,
            alike.map_or(at, |held| class[&left[held].1.name]),
        );
    }
    let reach_of: HashMap<Name, _> = left
        .iter()
        .map(|(_, site)| (site.name, reached(site)))
        .collect();
    let bound: HashMap<Name, BTreeSet<Name>> = left
        .iter()
        .map(|(_, site)| (site.name, site.cone.buffers().0.iter().copied().collect()))
        .collect();
    let with = |group: &[Site], site: &Site| -> bool {
        alike(&group.iter().chain([site]).collect::<Vec<_>>(), &bound)
    };
    let mut groups: Vec<Vec<Site>> = Vec::new();
    // Whether one value is a call of another does not change as the groups are taken: each pair is asked once.
    let mut calls: HashMap<(Name, Name), Option<Site>> = HashMap::new();
    let mut refused: HashSet<(usize, usize)> = HashSet::new();
    while !left.is_empty() {
        let mut groups_of = Vec::with_capacity(left.len());
        for (general, (way, first)) in left.iter().enumerate() {
            let mut group = vec![first.clone()];
            let mut far = vec![reach_of[&first.name].clone()];
            for (held, site) in left.iter().filter(|(_, site)| site.name != first.name) {
                if way.is_some() && held == way {
                    if with(&group, site) {
                        group.push(site.clone());
                        far.push(reach_of[&site.name].clone());
                    }
                    continue;
                }
                let ways = (class[&first.name], class[&site.name]);
                let call = match calls.entry((first.name, site.name)) {
                    Entry::Occupied(held) => held.into_mut(),
                    Entry::Vacant(open) if refused.contains(&ways) => open.insert(None),
                    Entry::Vacant(open) => {
                        let call = first.call(site, renames)?;
                        refused.extend(call.is_none().then_some(ways));
                        open.insert(call)
                    }
                };
                let given: Vec<_> = far.iter().chain([&reach_of[&site.name]]).collect();
                if let Some(moved) = call
                    && within(&given, &group, from_ref(moved))
                    && with(&group, moved)
                {
                    group.push(moved.clone());
                    far.push(reached(moved));
                }
            }
            // A value that takes every other one takes the most, and the first such is the one taken.
            let all = group.len() == left.len();
            groups_of.push((general, group));
            if all {
                break;
            }
        }
        let groups_of = groups_of.into_iter();
        let (_, group) = groups_of
            .max_by_key(|(at, group)| (group.len(), Reverse(*at)))
            .unwrap();
        left.retain(|(_, site)| group.iter().all(|held| held.name != site.name));
        groups.push(group);
    }
    Ok(groups)
}

/// The places of the arguments of the value `name` of `cone`, `count` of them, each a coordinate `_q<n>`, in the order
/// of their roles. An argument's role is the number of the value where that argument is the outer coordinate and one
/// other coordinate stands for all the rest, with every buffer left unnamed: two sites of one computation give their
/// arguments the same roles. The order the cone states them in follows where its statements stand and how its
/// operands were ranked in the kernel, which differs between two sites of one computation. Arguments of one role, the
/// two operands' rows of a product of two matrices, stand in the order the cone states them.
fn by_role(cone: &Body, name: Name, count: usize, known: &mut ArgumentRoles) -> Result<Vec<usize>> {
    let mut order: Vec<usize> = (0..count).collect();
    if count < 2 {
        return Ok(order);
    }
    // The copies of one value state their arguments in one order more often than not, and then the roles are the same.
    let arguments: Vec<Name> = (0..count).map(argument).collect();
    let stated = value_in(cone, name, &arguments, &|_| Key::None);
    let roles = match known.entry(stated) {
        Entry::Occupied(held) => held.into_mut(),
        Entry::Vacant(open) => {
            let role = |place| role(cone, Some(name), &arguments, place, &[]);
            open.insert((0..count).map(role).collect::<Result<_>>()?)
        }
    };
    // Roles are compared by what they hold, which is the same in every process: a name hashes by where it is kept,
    // and no order may follow that.
    order.sort_by_cached_key(|place| roles[*place].clone());
    Ok(order)
}

/// `body` with each name of `at` the expression it maps to, at any depth, all at once: a parameter may take the name
/// another had.
fn substituted(body: &Body, at: &HashMap<Name, Expression>) -> Body {
    body.rebuilt(
        body.stmts()
            .iter()
            .map(|stmt| Statement::substitute(stmt, at))
            .collect(),
    )
}

/// The name of the `position`th parameter of a subroutine over the box of its calls, while it is built.
fn kept_name(position: usize) -> Name {
    Name::new(&format!("_k{position}"))
}

/// The name of the `position`th expression a cone reads of the outside, while a subroutine is built.
fn argument(position: usize) -> Name {
    Name::new(&format!("_q{position}"))
}

/// A value's cone, scope by scope, and the loops around its definition.
type Cone = (Body, Vec<Arc<Statement>>);

/// The roles of the arguments of each value ([`by_role`]), by the number of the value over them in the order it states
/// them.
type ArgumentRoles = HashMap<Option<Value>, Vec<Option<Value>>>;

/// A body with some of its values calls, and each subroutine made with the values that are calls of it.
type Outlined = (Body, Vec<(Arc<Subroutine>, Vec<Name>)>);

/// The cone of the value `name` of `body` ([`Cone`]); `None` where the value is no subroutine (see
/// [`outline_values`]).
fn cone_of(body: &Body, name: Name, around: &[Arc<Axis>]) -> Result<Option<Cone>> {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, &mut loops) else {
        return Ok(None);
    };
    let mut scopes = vec![body.clone()];
    for (_, stmt) in &loops {
        scopes.extend(stmt.nested());
    }
    // The value's cone, scope by scope from the innermost: what it reads of each scope ahead of the loop that leads
    // on to it.
    let mut needed = vec![name];
    let mut parts = Vec::with_capacity(scopes.len());
    for (depth, scope) in scopes.iter().enumerate().rev() {
        let end = loops.get(depth).map_or(at + 1, |(index, _)| *index);
        let part = scope.slice(0, end).cone(&needed)?;
        needed.extend(part.free().iter().copied());
        parts.push(part);
    }
    let cone = Body::new(
        parts
            .iter()
            .rev()
            .flat_map(|part| part.stmts().iter().cloned())
            .collect(),
    );
    let defining = &scopes[loops.len()].stmts()[at];
    let running =
        matches!(**defining, Statement::Loop(_)) && without_accum(defining, name).is_none();
    let recurs = cone
        .iter_stmts()
        .iter()
        .any(|stmt| matches!(**stmt, Statement::Recur(_)));
    let bound: HashSet<Name> = around
        .iter()
        .map(|axis| axis.name)
        .chain(loops.iter().flat_map(|(_, stmt)| stmt.binds_axes()))
        .collect();
    // A name the body defines and the cone does not hold is a value in the making: an accumulator of a loop around.
    let unfinished = cone
        .free()
        .iter()
        .any(|read| !bound.contains(read) && body.defined().contains(read));
    // So is an accumulation the cone holds and does not start, beside the value, in a branch or in a loop that does not
    // seed: the value stands in the loop that folds it and reads it as far as that loop has run, which is no value of the
    // coordinates alone.
    let carried = cone.stmts().iter().any(|stmt| {
        let mut ahead = updates_ahead(stmt).into_iter();
        matches!(**stmt, Statement::Accum(_)) || ahead.any(|name| !starts(&cone, name))
    });
    // And so is an accumulation a later loop goes on folding: the value after its first loop is part of one
    // accumulation, which the kernel holds whole.
    let continued = scopes[loops.len()].stmts()[at + 1..]
        .iter()
        .any(|stmt| matches!(&**stmt, Statement::Loop(later) if folded(later, name).is_some()));
    if running || recurs || unfinished || carried || continued {
        return Ok(None);
    }
    Ok(Some((
        cone,
        loops.into_iter().map(|(_, stmt)| stmt).collect(),
    )))
}

/// Whether a statement of the scope `body` starts the accumulation `name` ahead of the updates beside it.
fn starts(body: &Body, name: Name) -> bool {
    let mut stmts = body.stmts().iter();
    stmts.any(|stmt| matches!(&**stmt, Statement::Init(init) if init.name == name))
}

/// What turns a cone's reads of the coordinates outside it into parameters.
struct Abstraction<'a> {
    /// The coordinates bound outside the cone.
    outside: &'a HashSet<Name>,
    /// Their ranges.
    ctx: &'a SimplifyCtx,
    /// The loops of the cone around the statement at hand: a name one of them binds is the cone's own there, whatever
    /// loop outside spells its axis alike.
    own: Vec<Name>,
    /// Whether a parameter is a whole expression over the outside, or each coordinate alone.
    whole: bool,
    params: Vec<Passed>,
}

/// An expression of the coordinates outside a cone that the cone reads: an argument of it. `level` where tests alone
/// read it, as part of the difference they hold against zero.
#[derive(Clone)]
pub(super) struct Passed {
    pub(super) value: Expression,
    pub(super) level: bool,
}

impl Abstraction<'_> {
    fn outside(&self, name: &Name) -> bool {
        self.outside.contains(name) && !self.own.contains(name)
    }

    /// The argument `expression` is, in the one spelling of a sum: two places may hold one argument with its terms or
    /// its tests in another order, as a coordinate of a subroutine's call is spelled anew and an index is not.
    fn param(&mut self, expression: &Expression, level: bool) -> Expression {
        let value = summed(expression, self.ctx);
        let held = |held: &Passed| held.value == value;
        let position = self.params.iter().position(held).unwrap_or_else(|| {
            self.params.push(Passed { value, level });
            self.params.len() - 1
        });
        self.params[position].level &= level;
        Expression::var(&argument(position))
    }

    /// `expression` with every maximal part that reads the outside coordinates alone an argument. In a sum that reads
    /// the cone's own names too, the terms that read the outside alone are one argument together. A test is no
    /// argument: the difference of what it compares is, so the test moves with its coordinates.
    /// `level` where `expression` is that difference.
    fn lift(&mut self, expression: &Expression, level: bool) -> Expression {
        let free = expression.free_vars();
        if !free.iter().any(|name| self.outside(name)) {
            return expression.clone();
        }
        if matches!(**expression, Expr::Var(_)) {
            return self.param(expression, level);
        }
        let test = expression.operation().filter(|(op, _)| {
            op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        });
        let index = ExprClass::Index.check(expression).is_ok();
        if let (true, Some((op, [left, right]))) = (self.whole && index, test)
            && op.is_comparison()
            && free
                .iter()
                .all(|name| self.outside(name) || self.own.contains(name))
        {
            let (op, difference) = levelled(op, left, right, self.ctx);
            return Expression::binary(op, self.lift(&difference, true), Expression::int(0));
        }
        if !self.whole || !index || test.is_some() {
            return expression.map_children(&mut |child| self.lift(child, false));
        }
        if free.iter().all(|name| self.outside(name)) {
            return self.param(expression, level);
        }
        if let Some((anchor, own)) = affine_form(expression, &|name| !self.outside(&name))
            && !own.is_empty()
            && anchor.free_vars().iter().any(|name| self.outside(name))
        {
            return own
                .into_iter()
                .fold(self.param(&anchor, level), |sum, (name, coefficient)| {
                    let term = match coefficient {
                        1 => Expression::var(&name),
                        other => Expression::binary(
                            Operation::Multiply,
                            Expression::int(other),
                            Expression::var(&name),
                        ),
                    };
                    Expression::binary(Operation::Add, sum, term)
                });
        }
        expression.map_children(&mut |child| self.lift(child, false))
    }

    /// `body`, a scope of the cone, with its reads of the outside parameters. A loop's own range is read outside it.
    fn scope(&mut self, body: &Body) -> Body {
        let stmts = body
            .stmts()
            .iter()
            .map(|stmt| {
                let fields = stmt.rewrite_fields(self);
                let stmt = if fields.same(stmt) {
                    stmt.clone()
                } else {
                    Arc::new(fields)
                };
                let nested = stmt.nested();
                if nested.is_empty() {
                    return stmt;
                }
                let bound = stmt.binds_axes();
                self.own.extend(bound.iter().copied());
                let bodies = nested.iter().map(|child| self.scope(child)).collect();
                self.own.truncate(self.own.len() - bound.len());
                with_bodies(&stmt, bodies)
            })
            .collect();
        body.rebuilt(stmts)
    }
}

impl Rewriter for Abstraction<'_> {
    fn expression(&mut self, _roles: Roles, expression: &Expression) -> Expression {
        self.lift(expression, false)
    }
}

/// A value opened over what it reads ([`opened`]).
type Opened = (Body, Vec<Passed>, HashMap<Name, Arc<Axis>>, SimplifyCtx);

/// The value `name` of `body`, its cone over arguments, what each argument is of the coordinates around the value (a
/// whole expression or, with `whole` off, one coordinate), and those coordinates with their ranges; `None` where it is
/// no subroutine.
fn opened(body: &Body, name: Name, around: &[Arc<Axis>], whole: bool) -> Result<Option<Opened>> {
    let Some((cone, loops)) = cone_of(body, name, around)? else {
        return Ok(None);
    };
    let mut axes: HashMap<Name, Arc<Axis>> = around
        .iter()
        .map(|axis| (axis.name, axis.clone()))
        .collect();
    let mut ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    for stmt in &loops {
        axes.extend(stmt.bound_axes().into_iter().map(|axis| (axis.name, axis)));
        ctx = inner_ctx(&ctx, stmt);
    }
    let outside: HashSet<Name> = axes.keys().copied().collect();
    let mut abstraction = Abstraction {
        outside: &outside,
        ctx: &ctx,
        own: Vec::new(),
        whole,
        params: Vec::new(),
    };
    let cone = abstraction.scope(&cone);
    Ok(Some((cone, abstraction.params, axes, ctx)))
}

/// The values of one body, each as a site.
pub(super) struct Sites<'a> {
    body: &'a Body,
    /// The coordinates the body stands under.
    around: &'a [Arc<Axis>],
    roles: ArgumentRoles,
}

impl<'a> Sites<'a> {
    pub(super) fn of(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            roles: HashMap::new(),
        }
    }

    /// The value `name` as a site; `None` where it is no subroutine ([`outline_values`]).
    pub(super) fn at(&mut self, name: Name) -> Result<Option<Site>> {
        let Some((cone, passed, axes, ctx)) = opened(self.body, name, self.around, true)? else {
            return Ok(None);
        };
        let order = by_role(&cone, name, passed.len(), &mut self.roles)?;
        let places: HashMap<Name, Expression> = order
            .iter()
            .enumerate()
            .map(|(place, held)| (argument(*held), Expression::var(&argument(place))))
            .collect();
        let passed: Vec<Passed> = order.iter().map(|held| passed[*held].clone()).collect();
        let (arguments, parameters) = made_of(&passed, &axes, &ctx);
        let cone = substituted(&cone, &places);
        Ok(Some(Site {
            name,
            cone,
            result: name,
            arguments,
            parameters,
            ctx,
        }))
    }
}

/// The subroutine of `cone` over parameters of `extents`, each named by `named`, called after its value and not yet
/// by its content.
fn subroutine(
    cone: &Body,
    result: Name,
    extents: &[Dim],
    named: impl Fn(usize) -> Name,
) -> Result<Arc<Subroutine>> {
    let axes: Axes = extents
        .iter()
        .enumerate()
        .map(|(position, extent)| Axis::new(&named(position), extent.clone(), None))
        .collect();
    Subroutine::new(result, axes, cone.clone(), result, None)
}

/// The terms of the index `expression`, like terms as one, and its offset: `(multiple, what is multiplied)` each.
pub(super) fn terms(
    expression: &Expression,
    ctx: &SimplifyCtx,
) -> Result<(Vec<(i64, Expression)>, i64)> {
    // In one spelling, the names by their text, so two tests of one bound are one term and so are two clamps of one
    // sum, whatever order of the loops each was spelled under.
    let coordinate = |name: Name| ctx.ranges.contains_key(&name).then_some(0);
    let spelled = value_canonical(
        &expression.simplify(ctx)?,
        &|name| Key::Str(*name),
        ExprClass::Index,
        Some(&coordinate),
        None,
        None,
    );
    let form = affine_terms(&spelled, ExprClass::Index);
    let mut sum: BTreeMap<String, (i64, Expression)> = BTreeMap::new();
    for (scale, operand) in form.terms {
        sum.entry(operand.text()).or_insert((0, operand)).0 += scale as i64;
    }
    sum.retain(|_, (scale, _)| *scale != 0);
    let offset = form.offset as i64;
    Ok((sum.into_values().collect(), offset))
}

/// The sum of `terms` and `offset`, as the normal form spells a sum.
pub(super) fn sum_of(
    terms: impl IntoIterator<Item = (i64, Expression)>,
    offset: i64,
) -> Expression {
    let terms = terms.into_iter();
    let form = AffineTerms {
        terms: terms
            .map(|(scale, operand)| (scale as f64, operand))
            .collect(),
        offset: offset as f64,
        float: false,
    };
    affine_sum(form, &|_| unranked())
}

/// The parameters of the one subroutine of the values `sites`, which are read one way: what each stands over, what each
/// parameter of the way is made of them, and what each site passes. A parameter stands over the values the sites read
/// of it between them ([`boxed`]) and counts them from the first: the body has the least and the step, and a call takes
/// them off.
fn parameters_of(sites: &[&Site]) -> (Vec<Dim>, HashMap<Name, Expression>, Vec<Vec<Expression>>) {
    let first = sites[0];
    let mut extents: Vec<Dim> = Vec::new();
    let mut stands: HashMap<Name, Expression> = HashMap::new();
    let mut passed: Vec<Vec<Expression>> = vec![Vec::new(); sites.len()];
    let kept = |place: usize| Expression::var(&kept_name(place));
    for place in 0..first.parameters.len() {
        let read = sites.iter().map(|site| site.parameters[place].clone());
        if let Some((extent, _)) = first.parameters[place].axis() {
            stands.insert(parameter(place), kept(extents.len()));
            extents.push(extent.clone());
            for (passed, held) in passed.iter_mut().zip(read) {
                passed.extend(held.axis().map(|(_, value)| value.clone()));
            }
            continue;
        }
        let (mut least, mut terms) = (0, Vec::new());
        for side in boxed(read.collect()) {
            least += side.least;
            if side.count == 1 {
                continue;
            }
            terms.push((side.step, kept(extents.len())));
            extents.push(Dim::static_(side.count));
            for ((passed, at), site) in passed.iter_mut().zip(side.at).zip(sites) {
                passed.push(summed(&at, &site.ctx));
            }
        }
        stands.insert(parameter(place), sum_of(terms, least));
    }
    (extents, stands, passed)
}

/// The values `sites`, which are read one way, as calls of one subroutine: the subroutine, canonical, and what each
/// passes.
pub(super) fn one_subroutine(sites: &[&Site]) -> Result<(Arc<Subroutine>, Vec<Exprs>)> {
    let first = sites[0];
    let (extents, stands, passed) = parameters_of(sites);
    let cone = first.at(&stands);
    let target = subroutine(&cone, first.result, &extents, kept_name)?;
    Ok((
        canonical_subroutine(&target)?,
        passed.into_iter().map(Exprs::from).collect(),
    ))
}

/// `body` with the values `names` calls of subroutines, and each subroutine with the values that are calls of it, the
/// first value's first: each value with everything it reads, down to the loads and to the calls of other subroutines,
/// over what it reads of the coordinates bound outside it. What only the values read leaves `body`, which keeps what
/// `roots` and its stores still read. `around` are the coordinates bound around `body`: the parameters of the
/// subroutine it is the body of, none for a kernel's own.
///
/// Values are one subroutine where one is another at a place of its own ([`Site::call`]): no size decides it. The
/// parameters are what the arguments of the first are made of ([`super::arguments`]): a key head read at `h / 2` is a
/// value over the key heads, and a column read at `2 * c + 1` a value over the columns.
///
/// Each subroutine is canonical: named by its content, its parameters in the order its arguments read them, which
/// stand by their roles ([`by_role`]): one order for every site of one computation wherever its statements stand in
/// `body`. [`value_subroutine`] is the layer under this one, the making alone.
///
/// `kept` says whether the values that would be calls of one subroutine are to be: the rule asks whether they are
/// repeated work between them, and a value that is none stays where it is.
///
/// `None` where no value is made a subroutine: the first stands under a condition, it is an accumulator another
/// statement reads while it runs or a later loop goes on folding, it reads such an accumulator as far as its loop
/// has run, it reads a recurrence a step back, which only the recurrence's own body does, or `kept` keeps none.
pub(super) fn outline_values(
    body: &Body,
    names: &[Name],
    around: &[Arc<Axis>],
    roots: &[Name],
    kept: &dyn Fn(&[Name]) -> bool,
) -> Result<Option<Outlined>> {
    let mut sites = Vec::with_capacity(names.len());
    let mut reading = Sites::of(body, around);
    for name in names {
        match reading.at(*name)? {
            Some(site) => sites.push(site),
            None if sites.is_empty() => return Ok(None),
            None => {}
        }
    }
    let groups = by_value(sites, &|_| false)?;
    let mut rewritten = body.clone();
    let mut made = Vec::with_capacity(groups.len());
    for sites in &groups {
        let values: Vec<Name> = sites.iter().map(|site| site.name).collect();
        if !kept(&values) {
            continue;
        }
        let (target, passed) = one_subroutine(&sites.iter().collect::<Vec<_>>())?;
        for (name, args) in values.iter().zip(passed) {
            let call = Call::of(*name, &target, args);
            rewritten = called(&rewritten, *name, call);
        }
        made.push((target, values));
    }
    if made.is_empty() {
        return Ok(None);
    }
    Ok(Some((rewritten.pruned(roots)?, made)))
}

/// The value `name` of `body` as a subroutine over the coordinates it reads of the loops around it, and those
/// coordinates: the value with everything it reads, down to the loads and to the calls of other subroutines. `None`
/// where it is no subroutine ([`outline_values`]).
///
/// It is the first layer of [`outline_values`], the making alone: the parameters are the bare coordinates in the
/// order the value's statements state them, nothing is compared with another value, and the subroutine is called
/// after its value and not by its content. What is written out again at once takes this layer, as each loop of a
/// region fusion joins is: the canonical parameters and the name cost the normal form of the subroutine, which a
/// kernel that keeps it pays once.
pub fn value_subroutine(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    let Some((cone, at, axes, _)) = opened(body, name, around, false)? else {
        return Ok(None);
    };
    let at: Exprs = at.into_iter().map(|held| held.value).collect();
    // A bare coordinate stands over its own axis.
    let own = |held: &Expression| held.as_var().map(|name| axes[name].extent.clone());
    let extents: Vec<Dim> = at.iter().filter_map(own).collect();
    let target = subroutine(&cone, name, &extents, argument)?;
    Ok(Some((target, at)))
}

/// The value `body` stores to `output` as a subroutine over the cells it is stored at, and what else it reads. Its
/// first parameters are the store's index, entry by entry: the coordinate an entry names, or a parameter of one
/// position where the entry names none (the `0` of a size-one dimension). After them come the other coordinates
/// the value reads, returned as they stand. `None` where the value is no subroutine ([`value_subroutine`]), or
/// `body` does not store `output` once, one value a cell.
///
/// A cell the value does not read is a parameter all the same: a call of the subroutine names the cell it reads
/// whatever the value there is computed from, and names it as an index of the buffer does. What tells the states of
/// a chain from one another is the cell each is read at, so the roll ([`super::roll`]) reads a region's loops, and
/// a body's own stores, this way.
pub fn stored_subroutine(body: &Body, output: Name) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    fn stores(
        scope: &Body,
        output: Name,
        around: &mut Vec<Arc<Axis>>,
        found: &mut Vec<(crate::statement::Write, Vec<Arc<Axis>>)>,
    ) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Write(write) if write.output == output => {
                    found.push((write.clone(), around.clone()));
                }
                Statement::Loop(l) => {
                    around.push(l.axis.clone());
                    stores(&l.body, output, around, found);
                    around.pop();
                }
                _ => {}
            }
        }
    }
    let mut found = Vec::new();
    stores(body, output, &mut Vec::new(), &mut found);
    let [(write, around)] = &found[..] else {
        return Ok(None);
    };
    let [value] = &write.values[..] else {
        return Ok(None);
    };
    let Some((target, at)) = value_subroutine(body, *value, &[])? else {
        return Ok(None);
    };
    let read: Vec<Option<Name>> = at.iter().map(|held| held.as_var().copied()).collect();
    let mut taken: Vec<bool> = vec![false; read.len()];
    let mut fresh = target.axes.len();
    let mut axes: Vec<Arc<Axis>> = Vec::with_capacity(write.index.len());
    for entry in write.index.iter() {
        // The coordinate the entry names, once: the parameter the value reads it by, or one it does not read.
        let cell = entry
            .as_var()
            .filter(|name| around.iter().any(|axis| axis.name == **name));
        let held = cell.and_then(|name| {
            read.iter()
                .position(|held| *held == Some(*name))
                .filter(|position| !std::mem::replace(&mut taken[*position], true))
        });
        axes.push(match held {
            Some(position) => target.axes[position].clone(),
            None => {
                let extent = match cell {
                    Some(name) => around
                        .iter()
                        .rfind(|axis| axis.name == *name)
                        .unwrap()
                        .extent
                        .clone(),
                    None => Dim::static_(1),
                };
                fresh += 1;
                Axis::new(&argument(fresh - 1), extent, None)
            }
        });
    }
    let mut others: Vec<Expression> = Vec::new();
    for (position, held) in taken.iter().enumerate() {
        if !held {
            axes.push(target.axes[position].clone());
            others.push(at[position].clone());
        }
    }
    let stored = Subroutine::new(
        target.name,
        axes.into(),
        target.body.clone(),
        target.result,
        None,
    )?;
    Ok(Some((stored, others.into())))
}

/// [`outline_values`] of one value.
pub(super) fn outline_value(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    Ok(outline_values(body, &[name], around, roots, &|_| true)?
        .and_then(|(kept, made)| Some((kept, made.into_iter().next()?.0))))
}

/// `body` with `call` where the value `name` was defined: in place of its definition, or ahead of the loop that
/// folded it, which loses that accumulation.
fn called(body: &Body, name: Name, call: Arc<Statement>) -> Body {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, &mut loops) else {
        return body.clone();
    };
    let mut scopes = vec![body.clone()];
    for (_, stmt) in &loops {
        scopes.extend(stmt.nested());
    }
    let innermost = &scopes[loops.len()];
    let defining = &innermost.stmts()[at];
    let mut stmts = innermost.stmts()[..at].to_vec();
    stmts.push(call);
    if matches!(**defining, Statement::Loop(_)) {
        stmts.extend(without_accum(defining, name));
    }
    stmts.extend(innermost.stmts()[at + 1..].iter().cloned());
    let mut rewritten = Body::new(stmts);
    for (depth, (index, stmt)) in loops.iter().enumerate().rev() {
        let mut stmts = scopes[depth].stmts().to_vec();
        stmts[*index] = with_bodies(stmt, vec![rewritten]);
        rewritten = Body::new(stmts);
    }
    rewritten
}

#[cfg(test)]
mod tests {
    use super::{outline_value, outline_values, value_subroutine};
    use crate::Name;
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::{normalize_body, written_out};
    use crate::statement::Statement;

    /// `given` with `name` outlined, as text, beside `given` written out; the outlined body written out again is
    /// the kernel it was. Two reductions that read buffers of one role stand in the order
    /// they were given in, so the two are held to one identity and not to one text.
    fn outlined(given: &str, name: &str) -> (String, String) {
        let normal = written_out(&body(given)).unwrap();
        let (kept, made) = outline_value(&normal, Name::from(name), &[], &[])
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not outlined in\n{}", text(&normal)));
        assert!(made.canonical.is_some(), "{}", text(&kept));
        // The layer under it makes the same value a subroutine and names nothing.
        let (raw, at) = value_subroutine(&normal, Name::from(name), &[])
            .unwrap()
            .unwrap();
        assert!(raw.canonical.is_none() && at.len() == raw.axes.len());
        let key = |body| canonicalize_identity(body, false, None).unwrap().key;
        let back = written_out(&kept).unwrap();
        assert_eq!(key(&back), key(&normal), "{}", text(&kept));
        (text(&kept), text(&normal))
    }

    #[test]
    fn a_value_two_statements_read_is_a_subroutine_over_the_coordinates_it_reads() {
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    y = exp(x)
    a = y + 1.0
    b = y * a
    out[i, j] = b",
            "v0",
        );
        assert!(normal.contains("v0 = exp(in0)"), "{normal}");
        // Which parameter comes first is their roles' to say.
        assert!(
            kept.contains("(p0 in 0..4, p1 in 0..8) -> v0:")
                || kept.contains("(p0 in 0..8, p1 in 0..4) -> v0:"),
            "{kept}"
        );
        assert!(kept.contains("v0 = call s_"), "{kept}");
        // What only the value read left with it.
        assert_eq!(kept.matches("load X[").count(), 1, "{kept}");
    }

    #[test]
    fn an_argument_spelled_two_ways_is_one_argument() {
        // The second value's call and its index spell one cell under two orders of the loops, the first's under one.
        let given = body(
            "sub f(p0 in 0..8) -> v0:
  in0 = load X[p0]
  v0 = exp(in0)
for a1 in 0..8:
  for a2 in 0..4:
    g = call f[X](a1 + a2 < 3 ? 0 : a1 + a2 - 3)
    y = load Y[a1 + a2 < 3 ? 0 : a1 + a2 - 3]
    v = g * y
    out[a1, a2] = v
for a3 in 0..8:
  for a10 in 0..4:
    h = call f[X](a10 + a3 < 3 ? 0 : a10 + a3 - 3)
    z = load Y[a3 + a10 < 3 ? 0 : a3 + a10 - 3]
    w = h * z
    two[a3, a10] = w",
        );
        let names = [Name::from("v"), Name::from("w")];
        let outlined = outline_values(&given, &names, &[], &[], &|_| true).unwrap();
        let (_, made) = outlined.unwrap();
        assert_eq!(made.len(), 1);
    }

    #[test]
    fn a_reduction_leaves_the_loop_it_shared_with_another() {
        // Two sums over one range are one loop in the normal form, and they read one load.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      g = load G[j, k]
      u = load U[j, k]
      p = x * g
      s <- add(s, p) over k
      q = x * u
      t <- add(t, q) over k
    r = s * t
    out[i, j] = r",
            "acc0",
        );
        assert_eq!(normal.matches("for ").count(), 3, "{normal}");
        // The subroutine holds its own loop and its own read of the shared operand; the kernel keeps the other sum.
        assert_eq!(kept.matches("load X[").count(), 2, "{kept}");
        assert_eq!(kept.matches(" <- add(").count(), 2, "{kept}");
        assert!(kept.contains("acc0 = call s_"), "{kept}");
    }

    #[test]
    fn a_value_a_loop_repeats_is_a_subroutine_over_the_inner_coordinate() {
        // The column's sum reads the column alone, and stands under the loop over rows.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      w = load W[j, k]
      s <- add(s, w) over k
    x = load X[i, j]
    y = x * s
    out[i, j] = y",
            "acc0",
        );
        assert!(kept.contains("(p0 in 0..8) -> acc0:"), "{kept}");
        assert!(kept.contains("](a1)"), "{kept}");
    }

    #[test]
    fn what_a_value_reads_of_an_outer_scope_goes_with_it() {
        // The row's sum stands above the loop over columns, and only the outlined value reads it.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for k in 0..16:
    w = load W[i, k]
    s <- add(s, w) over k
  for j in 0..8:
    x = load X[i, j]
    y = x * s
    z = exp(y)
    a = z + y
    out[i, j] = a",
            "v0",
        );
        assert!(normal.contains("v0 = acc0 * in1"), "{normal}");
        assert!(kept.starts_with("sub s_"), "{kept}");
        // The kernel keeps no loop over the reduce axis: the sum left with its one reader.
        let kernel = kept.split("\nfor ").last().unwrap();
        assert!(!kernel.contains(" <- add("), "{kept}");
    }

    #[test]
    fn a_parameter_is_the_expression_the_value_reads_and_not_the_coordinate() {
        // The statistic of a key head, read by every query head of its pair at `i / 2`, is over the key heads; and
        // the loop it sums over spells its axis as the loop around the product does.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load K[i / 2, j, k]
      sq = x * x
      s <- add(s, sq) over k
    r = rsqrt(s)
    for k in 0..16:
      q = load Q[i, k]
      y = load K[i / 2, j, k]
      n = y * r
      p = q * n
      d <- add(d, p) over k
    out[i, j] = d",
            "v1",
        );
        // Which parameter comes first is their roles' to say.
        assert!(
            kept.contains("(p0 in 0..2, p1 in 0..8) -> v1:") && kept.contains("](a0 / 2, a1)")
                || kept.contains("(p0 in 0..8, p1 in 0..2) -> v1:")
                    && kept.contains("](a1, a0 / 2)"),
            "{kept}"
        );
    }

    #[test]
    fn a_parameter_the_others_give_is_computed_in_the_body() {
        // The flat index is the row and the column again: the subroutine is over those two.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k, j]
      b = load B[8 * i + j + 3]
      y = x + b
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[i, j] = a",
            "acc0",
        );
        // Over the row and the column, whichever of the two its roles put first.
        assert!(
            kept.contains("(p0 in 0..4, p1 in 0..8) -> acc0:")
                && kept.contains("load B[8 * p0 + p1 + 3]")
                || kept.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                    && kept.contains("load B[p0 + 8 * p1 + 3]"),
            "{kept}"
        );
    }

    /// Arguments made of many digits keep each apart: the column's group of 128 and the guarded group a weight is read
    /// at were once one parameter, and the weight was read at another cell.
    #[test]
    fn two_digits_of_two_coordinates_are_two_parameters() {
        let given = body(
            "for i in 0..8:
  for h in 0..3:
    for g in 0..8:
      for c in 0..64:
        for r in 0..5120:
          x = load N[r / 8, r % 8]
          f32 w = load F[r / 128, 128 * ((0 == i ? h + 3 * g : 0) / 3) + c]
          f16 v = w
          p = x * v
          s <- add(s, p) over r
        e = exp(s)
        t <- add(t, e) over c
      O[i, h, g] = t",
        );
        let normal = normalize_body(&given).unwrap();
        assert_eq!(
            text(&written_out(&normal).unwrap()),
            text(&written_out(&given).unwrap())
        );
    }

    #[test]
    fn a_flat_index_beside_its_row_is_the_column() {
        // The row gives the flat index's multiple of eight, so the index is its column: the subroutine is over the
        // rows and the columns, the 32 cells its call reads, and not over 32 flat cells at each of 4 rows.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[8 * i + j, k]
      w = load W[i, k]
      y = x * w
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[i, j] = a",
            "acc0",
        );
        assert!(
            kept.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                && kept.contains("load X[p0 + 8 * p1, a0]")
                || kept.contains("(p0 in 0..4, p1 in 0..8) -> acc0:")
                    && kept.contains("load X[8 * p0 + p1, a0]"),
            "{kept}"
        );
    }

    #[test]
    fn a_flat_index_beside_what_gives_its_group_is_the_column() {
        // The projection's row is read at the head's group of three and a column, beside the head. The head is its
        // group and its place in the group, so the subroutine is over 16 groups, 3 places and 128 columns: the cells
        // its call reads, and not 2048 rows at each head.
        let (kept, _) = outlined(
            "for h in 0..48:
  for c in 0..128:
    for k in 0..8:
      x = load X[h, k]
      w = load W[128 * (h / 3) + c, k]
      y = x * w
      s <- add(s, y) over k
    e = exp(s)
    a = e + s
    out[h, c] = a",
            "acc0",
        );
        assert!(
            kept.contains("(p0 in 0..16, p1 in 0..128, p2 in 0..3) -> acc0:")
                && kept.contains("load W[128 * p0 + p1, a0]")
                && kept.contains("load X[3 * p0 + p2, a0]")
                && kept.contains("](a0 / 3, a1, a0 % 3)"),
            "{kept}"
        );
    }

    #[test]
    fn a_parameter_that_gave_another_is_given_in_turn() {
        // Two loads read one clamped group at two multiples: one parameter, which the head and the row give. The
        // subroutine is over those two, and the group is computed in its body.
        let (kept, _) = outlined(
            "for a in 0..3072:
  for c in 0..64:
    for k in 0..8:
      x = load X[a / 64, k]
      y = load Y[128 * ((c < 16 ? a / 64 : 0) / 3), k]
      z = load Z[16 * ((c < 16 ? a / 64 : 0) / 3), k]
      w = load W[c, k]
      p = x * y
      q = p * z
      r = q * w
      s <- add(s, r) over k
    e = exp(s)
    o = e + s
    out[a, c] = o",
            "acc0",
        );
        assert!(
            kept.contains("(p0 in 0..48, p1 in 0..64) -> acc0:")
                || kept.contains("(p0 in 0..64, p1 in 0..48) -> acc0:"),
            "{kept}"
        );
    }

    #[test]
    fn a_value_under_a_condition_or_read_while_it_folds_is_no_subroutine() {
        let guarded = body(
            "for i in 0..4:
  x = load X[i]
  if x:
    y = exp(x)
    out[i] = y",
        );
        assert!(
            outline_value(&guarded, Name::from("y"), &[], &[])
                .unwrap()
                .is_none()
        );
        let absent = outline_value(&guarded, Name::from("nothing"), &[], &[]).unwrap();
        assert!(absent.is_none());
    }

    #[test]
    fn a_call_the_value_reads_stays_a_call_of_the_subroutine() {
        let given = body(
            "sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  w = load W[t, i]
  v = old * w
for t in 0..4:
  for i in 0..8:
    v = call walk[W, start](t, i)
    y = exp(v)
    a = y + 1.0
    b = y * a
    out[t, i] = b",
        );
        let normal = written_out(&given).unwrap();
        let value = normal
            .iter_stmts()
            .iter()
            .find_map(|stmt| match &**stmt {
                Statement::Assign(a) if a.value.text().starts_with("exp(") => Some(a.name),
                _ => None,
            })
            .unwrap();
        let (kept, target) = outline_value(&normal, value, &[], &[]).unwrap().unwrap();
        // The recurrence is called from the subroutine alone.
        assert!(
            target
                .body
                .iter_stmts()
                .iter()
                .any(|stmt| matches!(**stmt, Statement::Call(_)))
        );
        assert_eq!(text(&kept).matches("call s_").count(), 2, "{}", text(&kept));
    }
}
