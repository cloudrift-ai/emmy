//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinate expressions it reads of what is bound outside it. The inverse of expanding a call
//! ([`super::calls`]): the call written out again stands where the value stood, since each of its statements goes
//! back to the outermost loop that binds what it reads.
//!
//! A parameter is an expression, not a coordinate: a key head read at `h / 2` is a value over the key heads, and a
//! column read at `j + 8` a value over the columns ([`super::arguments`]). Two values are one subroutine where they
//! are one block once their integers are left out, the comparison the roll makes of two steps
//! ([`crate::numbering::Holes`]): an integer that is not the same at each is one more parameter, and each value is a
//! call at its own place ([`at_their_places`]).
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::arguments::{
    Affine, Parameter, Side, Sum, affine, boxed, made_of, parameter, repeated_over,
};
use super::canonical::{AffineTerms, affine_sum, value_canonical};
use super::solve::solve;
use super::ties::unranked;
use super::{
    affine_terms, canonical_subroutine, extend_simplify_ctx, folded, inner_ctx, with_bodies,
    without_accum,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, SimplifyCtx, affine_form};
use crate::field::{Axes, Exprs, Rewriter};
use crate::numbering::{Apart, Holes, Key, Number, Value, moved, places, role, unshared};
use crate::order::updates_ahead;
use crate::statement::{Call, Load, Roles, Select, SelectBranch, Statement};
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
    /// The loops around the value that repeat it: one none of its arguments read, around one they do read, or one
    /// they read as fewer values than it has trips.
    repeated: Vec<Name>,
    /// What each argument is to the value ([`role`]), which their order follows.
    roles: Vec<Option<Value>>,
}

/// How a value is read, which every value of one subroutine has in common: what is computed from its arguments once
/// its integers are left out ([`Apart`]), the arguments over the parameters, the axis of each parameter that is read
/// as it is, and the integers that are no place of a value: the lengths of its own loops, and what is written inside
/// a subroutine it calls.
#[derive(PartialEq)]
struct Way {
    content: Number,
    arguments: Vec<Expression>,
    axes: Vec<Option<Dim>>,
    extents: Vec<i64>,
}

impl Site {
    pub(super) fn name(&self) -> Name {
        self.name
    }

    /// The buffers the value loads itself.
    pub(super) fn loads(&self) -> Vec<Name> {
        let stmts = self.cone.iter_stmts();
        let loads = stmts.iter().filter_map(|stmt| match &**stmt {
            Statement::Load(load) => Some(load.input),
            _ => None,
        });
        loads.collect()
    }

    /// Whether a loop around the value repeats it.
    pub(super) fn repeats(&self) -> bool {
        !self.repeated.is_empty()
    }

    /// The loops around the value that repeat it.
    pub(super) fn repeated_by(&self) -> &[Name] {
        &self.repeated
    }

    /// Whether the value is another at every trip of the loop `name`: it reads the loop, which does not repeat it.
    pub(super) fn moves_with(&self, name: Name) -> bool {
        let reads = |held: &Parameter| held.value().free_vars().contains(&name);
        !self.repeated.contains(&name) && self.parameters.iter().any(reads)
    }

    /// The value as one no loop repeats on its own: its readers are repeated with it, and the repeated work is theirs.
    pub(super) fn goes_with_its_readers(&mut self) {
        self.repeated.clear();
    }

    /// Whether the value computes `name` on its way: a value of its cone, not itself.
    pub(super) fn holds(&self, name: Name) -> bool {
        name != self.name && self.cone.defined().contains(&name)
    }

    /// The places of buffers the value loads at an argument alone, each with which argument, each pair once.
    fn read_by(&self) -> Vec<(Place, usize)> {
        let mut out: Vec<(Place, usize)> = Vec::new();
        for stmt in self.cone.iter_stmts() {
            let Statement::Load(load) = &*stmt else {
                continue;
            };
            for (position, place) in load.index.iter().enumerate() {
                let by = place
                    .as_var()
                    .and_then(|name| (0..self.arguments.len()).find(|at| argument(*at) == *name));
                if let Some(by) = by
                    && !out.contains(&((load.input, position), by))
                {
                    out.push(((load.input, position), by));
                }
            }
        }
        out
    }

    /// Whether the value is read otherwise under `reading`: it loads a place at an integer where another value
    /// loads it at a coordinate, or two places at one argument where another loads them apart.
    pub(super) fn reads_otherwise(&self, reading: &Reading) -> bool {
        let fixed = self.cone.iter_stmts().iter().any(|stmt| match &**stmt {
            Statement::Load(load) => load.index.iter().enumerate().any(|(position, place)| {
                place.int_literal().is_some() && reading.moving.contains(&(load.input, position))
            }),
            _ => false,
        });
        let read = self.read_by();
        let tied = read.iter().any(|(place, by)| {
            let with = read
                .iter()
                .filter(|(other, with)| other > place && with == by);
            with.into_iter()
                .any(|(other, _)| reading.apart.contains(&pair(*place, *other)))
        });
        fixed || tied
    }

    /// How the value is read ([`Way`]), a buffer `renames` takes left unnamed, and the value with its integers apart:
    /// two values read one way are one subroutine, called at the place of each.
    fn way(&self, renames: &dyn Fn(Name) -> bool) -> Option<(Way, Apart)> {
        let around: Vec<Name> = (0..self.arguments.len()).map(argument).collect();
        let buffer = |name: &Name| match renames(*name) {
            true => Key::None,
            false => Key::Str(*name),
        };
        let read = Apart::value(&self.cone, self.result, &around, &buffer)?;
        let mut loops = HashSet::new();
        self.cone.walk(&mut |here| {
            if let Statement::Loop(l) = &**here.stmt() {
                loops.insert(Arc::as_ptr(&l.axis) as usize);
            }
        });
        // An integer of a subroutine the value calls is written nowhere in the value: like a length, it is no place.
        let own = places(&self.cone);
        let fixed = |site: &&crate::numbering::Site| {
            loops.contains(&site.place) || !own.contains(&site.place)
        };
        let lengths = read.integers.iter().filter(fixed);
        let way = Way {
            content: read.number.clone(),
            arguments: self.arguments.clone(),
            axes: (self.parameters.iter())
                .map(|held| held.axis().map(|(extent, _)| extent.clone()))
                .collect(),
            extents: lengths.map(|site| site.value).collect(),
        };
        Some((way, read))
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
}

/// One value among those read one way: the value, what it is with its integers apart whatever buffers it reads, and
/// what tells the buffers it reads.
type Member = (Site, Option<Apart>, Option<Number>);

/// `sites` by the value each is a call of, from one reading of them. The values that are one block once their
/// integers are left out are one computation ([`Site::way`]), each at its own place ([`at_their_places`]); a buffer
/// goes with another where `others` says so. A group is given by the buffers its values read: those that read the
/// same ones are calls of one subroutine, and the others call the same content bound to their own.
pub(super) fn by_value(sites: Vec<Site>, others: bool) -> Result<Vec<Vec<Vec<Site>>>> {
    let read = |site: Site| {
        let any = site.way(&|_| others);
        let own = site.way(&|_| false).map(|(way, _)| way.content);
        (any, own, site)
    };
    let mut left: Vec<_> = sites.into_iter().map(read).collect();
    // No order of the statements decides which group stands first, nor which of its values the others are calls of:
    // of as many parameters, the one of the greatest content, and of those the one at the least integers.
    left.sort_by_cached_key(|(any, _, site)| {
        let content = any.as_ref().map(|(way, _)| way.content.clone());
        let integers = any.as_ref().map(|(_, read)| read.values());
        (Reverse(site.parameters.len()), Reverse(content), integers)
    });
    let mut groups: Vec<(Option<Way>, Vec<Member>)> = Vec::new();
    for (any, own, site) in left {
        let (way, read) = any.map_or((None, None), |(way, read)| (Some(way), Some(read)));
        match (groups.iter_mut()).find(|(held, _)| way.is_some() && *held == way) {
            Some((_, group)) => group.push((site, read, own)),
            None => groups.push((way, vec![(site, read, own)])),
        }
    }
    // The value read at the most places first.
    groups.sort_by_key(|(_, group)| Reverse(group.len()));
    Ok(groups
        .into_iter()
        .map(|(_, group)| at_their_places(group))
        .collect())
}

/// The values of one way, by the buffers they read, each as a call of the first of those that read its buffers. An
/// integer that is not the same at every value of the way is one more parameter of the value they all are, and each
/// passes its own ([`Holes::apart`]): the first with that parameter where the integer stood is the value at any
/// place. The parameters are those of the whole way, so the values over other buffers are one content.
fn at_their_places(group: Vec<Member>) -> Vec<Vec<Site>> {
    let read: Option<Vec<&Apart>> = group.iter().map(|(_, read, _)| read.as_ref()).collect();
    // Values of one way hold their integers alike; were one to hold another count, none of them is a place.
    let holes = read.filter(|read| read.len() > 1).and_then(|read| {
        let mut holes = Holes::of(read[0]);
        let all = read[1..].iter().all(|other| holes.take(other));
        all.then_some(holes)
    });
    let apart = holes.as_ref().map_or(vec![], Holes::apart);
    let mut by_buffers: Vec<(&Option<Number>, Vec<usize>)> = Vec::new();
    for (index, (.., own)) in group.iter().enumerate() {
        match (by_buffers.iter_mut()).find(|(held, _)| own.is_some() && *held == own) {
            Some((_, members)) => members.push(index),
            None => by_buffers.push((own, vec![index])),
        }
    }
    let placed = |members: &Vec<usize>| -> Vec<Site> {
        let (general, read, _) = &group[members[0]];
        let Some(read) = read.as_ref().filter(|_| !apart.is_empty()) else {
            return members.iter().map(|at| group[*at].0.clone()).collect();
        };
        let from = general.arguments.len();
        let more: HashMap<usize, Expression> = (apart.iter().enumerate())
            .map(|(at, (hole, held))| {
                let passed = Expression::var(&argument(from + at));
                let first = Expression::int(held[members[0]]);
                let past = Expression::binary(Operation::Subtract, passed, first);
                (read.integers[*hole].place, past)
            })
            .collect();
        let cone = moved(&general.cone, &|place| more.get(&place).cloned());
        let mut arguments = general.arguments.clone();
        arguments.extend((0..apart.len()).map(|at| Expression::var(&parameter(from + at))));
        let at_its_place = |index: &usize| {
            let site = &group[*index].0;
            let mut parameters = site.parameters.clone();
            parameters.extend((apart.iter()).map(|(_, held)| Parameter::literal(held[*index])));
            Site {
                name: site.name,
                cone: cone.clone(),
                result: general.result,
                arguments: arguments.clone(),
                parameters,
                ctx: site.ctx.clone(),
                repeated: site.repeated.clone(),
                roles: site.roles.clone(),
            }
        };
        members.iter().map(at_its_place).collect()
    };
    by_buffers
        .iter()
        .map(|(_, members)| placed(members))
        .collect()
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

/// A body with some of its values calls, and each subroutine made with the values that are calls of it.
type Outlined = (Body, Vec<(Arc<Subroutine>, Vec<Name>)>);

/// The cone of the value `name` of `body` ([`Cone`]); `None` where the value is no subroutine (see
/// [`outline_values`]).
fn cone_of(body: &Body, name: Name, around: &[Arc<Axis>], step: bool) -> Result<Option<Cone>> {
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
    // A value of a step may read the state a step back: it is then a value of that step, which the step calls.
    if running || (recurs && !step) || unfinished || carried || continued {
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
    /// How the values of the cone's kind read the places of buffers ([`Abstraction::places`]).
    reading: &'a Reading,
    /// The integers made arguments so far: the place, the integer and the argument.
    fixed: Vec<(Place, i64, usize)>,
    /// The values of the cone that are a constant.
    constants: HashSet<Name>,
    /// Whether the cone is of a value of a recurrence's step.
    step: bool,
}

/// A place of a buffer: the buffer and which entry of its index.
type Place = (Name, usize);

/// Two places, the lesser first.
fn pair(one: Place, other: Place) -> (Place, Place) {
    (one.min(other), one.max(other))
}

/// How the values of one kind read the places of buffers between them: what tells which of them is another at a
/// place of its own.
#[derive(Default)]
pub(super) struct Reading {
    /// The places some value loads at an argument.
    moving: HashSet<Place>,
    /// The pairs of places some value loads at two coordinates that are no one coordinate: it is the value at any
    /// two places, and one that loads both at one coordinate is that value at a place where the two are one.
    apart: HashSet<(Place, Place)>,
    /// The pairs some value loads at one argument and none loads apart: an integer at both is one argument too.
    tied: HashSet<(Place, Place)>,
}

impl Reading {
    /// How `sites` read their places.
    pub(super) fn of(sites: &[Site]) -> Reading {
        let mut reading = Reading::default();
        for site in sites {
            let read = site.read_by();
            reading.moving.extend(read.iter().map(|(place, _)| *place));
            for (place, by) in &read {
                for (other, with) in read.iter().filter(|(other, _)| other > place) {
                    let both = pair(*place, *other);
                    if by == with {
                        reading.tied.insert(both);
                    } else if site.parameters[*by].apart_from(&site.parameters[*with]) {
                        reading.apart.insert(both);
                    }
                }
            }
        }
        reading.tied.retain(|both| !reading.apart.contains(both));
        reading
    }
}

/// An expression of the coordinates outside a cone that the cone reads: an argument of it.
#[derive(Clone)]
pub(super) struct Passed {
    pub(super) value: Expression,
}

impl Abstraction<'_> {
    fn outside(&self, name: &Name) -> bool {
        self.outside.contains(name) && !self.own.contains(name)
    }

    /// The argument `expression` is, in the one spelling of a sum.
    fn param(&mut self, expression: &Expression) -> Expression {
        let value = summed(expression, self.ctx);
        let held = |held: &Passed| held.value == value;
        let position = self.params.iter().position(held).unwrap_or_else(|| {
            self.params.push(Passed { value });
            self.params.len() - 1
        });
        Expression::var(&argument(position))
    }

    /// `expression` with every maximal part that reads the outside coordinates alone an argument. In a sum that reads
    /// the cone's own names too, the terms that read the outside alone are one argument together.
    fn lift(&mut self, expression: &Expression) -> Expression {
        let free = expression.free_vars();
        if !free.iter().any(|name| self.outside(name)) {
            return expression.clone();
        }
        if matches!(**expression, Expr::Var(_)) {
            return self.param(expression);
        }
        let test = expression.operation().is_some_and(|(op, _)| {
            op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        });
        let index = ExprClass::Index.check(expression).is_ok();
        if !self.whole || !index || test {
            return expression.map_children(&mut |child| self.lift(child));
        }
        if free.iter().all(|name| self.outside(name)) {
            return self.param(expression);
        }
        if let Some((anchor, own)) = affine_form(expression, &|name| !self.outside(&name))
            && !own.is_empty()
            && anchor.free_vars().iter().any(|name| self.outside(name))
        {
            return own
                .into_iter()
                .fold(self.param(&anchor), |sum, (name, coefficient)| {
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
        expression.map_children(&mut |child| self.lift(child))
    }

    /// `stmt` with what it loads a buffer at an argument, as the values of its kind read those places between them
    /// ([`Reading`]). An integer at a place another value reads by a coordinate is an argument: a row read at 7 is the
    /// value at any row, read at that one. It is the argument of an equal integer at a place tied to its own, and one
    /// of its own otherwise. An expression of the outside at a place some value reads apart from another is an
    /// argument of its own: a value that reads two buffers at one row is the value at any two rows, read at that
    /// one twice.
    fn places(&mut self, stmt: &Arc<Statement>) -> Arc<Statement> {
        let Statement::Load(load) = &**stmt else {
            return stmt.clone();
        };
        let reading = self.reading;
        let mut index = Vec::with_capacity(load.index.len());
        for (position, place) in load.index.iter().enumerate() {
            let at = (load.input, position);
            let read = place.free_vars();
            let outside = !read.is_empty() && read.iter().all(|name| self.outside(name));
            let own = match place.int_literal() {
                Some(fixed) if reading.moving.contains(&at) => {
                    let tied = |(other, held, _): &&(Place, i64, usize)| {
                        *held == fixed && reading.tied.contains(&pair(at, *other))
                    };
                    let with = self.fixed.iter().find(tied).map(|(.., argument)| *argument);
                    let argument = with.unwrap_or(self.params.len());
                    if with.is_none() {
                        self.params.push(Passed {
                            value: place.clone(),
                        });
                    }
                    self.fixed.push((at, fixed, argument));
                    Some(argument)
                }
                None if outside
                    && reading
                        .apart
                        .iter()
                        .any(|(one, other)| *one == at || *other == at) =>
                {
                    let value = summed(place, self.ctx);
                    self.params.push(Passed { value });
                    Some(self.params.len() - 1)
                }
                _ => None,
            };
            index.push(match own {
                Some(at) => Expression::var(&argument(at)),
                None => place.clone(),
            });
        }
        if index
            .iter()
            .zip(load.index.iter())
            .all(|(new, old)| new == old)
        {
            return stmt.clone();
        }
        Arc::new(Statement::Load(Load {
            index: index.into(),
            ..load.clone()
        }))
    }

    /// `apart`, a sum of the coordinates outside the cone that a test bounds, by the arguments the cone has: one of
    /// them or two, each added or taken off, and an integer more. A test moves with what it compares, so how far
    /// apart its sides are is how far apart two places the value reads are, and the integer is the cone's. Of several
    /// ways the one of the fewest arguments, then of the least integer. Where there is none it is an argument of its
    /// own.
    fn told(&mut self, apart: &Expression) -> Expression {
        let Some((own, more)) = affine(apart) else {
            return self.param(apart);
        };
        let held: Vec<(usize, Affine)> = (self.params.iter().enumerate())
            .filter_map(|(at, held)| Some((at, affine(&held.value)?)))
            .filter(|(_, (read, _))| !read.is_empty())
            .collect();
        // What is left of the sum once the arguments `taken`, each with its sign, are taken off: an integer, where
        // they are the whole of what it reads.
        let left = |taken: &[(i64, &(usize, Affine))]| -> Option<i64> {
            let (mut read, mut more) = (own.clone(), more);
            for (times, (_, (other, held))) in taken {
                for (name, each) in other {
                    *read.entry(*name).or_insert(0) -= times * each;
                }
                more -= times * held;
            }
            read.values().all(|times| *times == 0).then_some(more)
        };
        let mut ways: Vec<(usize, i64, Vec<(i64, usize)>)> = Vec::new();
        for (ahead, one) in held.iter().enumerate() {
            for times in [1, -1] {
                if let Some(more) = left(&[(times, one)]) {
                    ways.push((1, more, vec![(times, one.0)]));
                }
                for other in &held[ahead + 1..] {
                    for by in [1, -1] {
                        if let Some(more) = left(&[(times, one), (by, other)]) {
                            ways.push((2, more, vec![(times, one.0), (by, other.0)]));
                        }
                    }
                }
            }
        }
        match ways
            .into_iter()
            .min_by_key(|(count, more, _)| (*count, more.abs()))
        {
            Some((_, more, taken)) => {
                let taken = taken.into_iter();
                sum_of(
                    taken.map(|(times, at)| (times, Expression::var(&argument(at)))),
                    more,
                )
            }
            None => self.param(apart),
        }
    }

    /// `stmt`, a choice of two under a test of integers, read by the bound it is: `e < 0` for the one sum `e` of what
    /// the test compares, so the choice is told by how far apart those are. The normal form spells a test by what the
    /// ranges of its place leave of it, an equality where a bound holds or fails at one point alone, with the sides
    /// of the choice turned, and a coordinate both sides read is gone from it. Two places of one choice spell it two
    /// ways, and the bound is what they share. Of its two readings the one that puts a constant side last is taken,
    /// and of two sides that are both constants or neither, the one an equality holds for.
    fn choice(&mut self, stmt: &Arc<Statement>) -> Arc<Statement> {
        let Statement::Select(select) = &**stmt else {
            return stmt.clone();
        };
        let [one, other] = &select.branches[..] else {
            return stmt.clone();
        };
        let Some((op, [left, right])) = one.select.operation() else {
            return stmt.clone();
        };
        // A test of the coordinates outside the cone alone: they are integers, and their ranges are known. What a
        // test of a value or of a loop of the cone holds for is not read here.
        let read = one.select.free_vars();
        let outside = !read.is_empty() && read.iter().all(|name| self.outside(name));
        let integers = |side: &Expression| ExprClass::Index.check(side).is_ok();
        let tests = outside && integers(left) && integers(right);
        // A value of a recurrence's step keeps its tests as they are spelled: read by their bounds, the steps of the
        // two model bodies were not final.
        if !self.whole || self.step || !other.select.is_truthy() || !tests {
            return stmt.clone();
        }
        let less = |one: &Expression, other: &Expression, more: i64| {
            let apart = Expression::binary(Operation::Subtract, one.clone(), other.clone());
            let apart = Expression::binary(Operation::Add, apart, Expression::int(more));
            summed(&apart, self.ctx)
        };
        // Which way round an equality the ranges leave one side of is a bound.
        let side = || {
            let range = less(left, right, 0).range(self.ctx)?;
            (range.hi <= 0 || range.lo >= 0).then_some(range.hi <= 0)
        };
        // The sum that is below zero where the test holds, and the one that is where it fails.
        let (holds, fails) = match (op, side()) {
            (Operation::Less, _) => (less(left, right, 0), less(right, left, -1)),
            (Operation::LessEqual, _) => (less(left, right, -1), less(right, left, 0)),
            (Operation::Greater, _) => (less(right, left, 0), less(left, right, -1)),
            (Operation::GreaterEqual, _) => (less(right, left, -1), less(left, right, 0)),
            (Operation::Equal, Some(true)) => (less(right, left, -1), less(left, right, 0)),
            (Operation::Equal, Some(false)) => (less(left, right, -1), less(right, left, 0)),
            (Operation::NotEqual, Some(true)) => (less(left, right, 0), less(right, left, -1)),
            (Operation::NotEqual, Some(false)) => (less(right, left, 0), less(left, right, -1)),
            _ => return stmt.clone(),
        };
        let constant = |branch: &SelectBranch| self.constants.contains(&branch.value);
        let turned = match (constant(one), constant(other)) {
            (true, false) => true,
            (false, true) => false,
            _ => op == Operation::Equal,
        };
        let (first, last, apart) = match turned {
            true => (other, one, fails),
            false => (one, other, holds),
        };
        let branch = |value: Name, select: Expression| SelectBranch { value, select };
        let bound = Expression::binary(Operation::Less, self.told(&apart), Expression::int(0));
        Arc::new(Statement::Select(Select {
            name: select.name,
            branches: [
                branch(first.value, bound),
                branch(last.value, other.select.clone()),
            ]
            .into(),
        }))
    }

    /// `body`, a scope of the cone, with its reads of the outside parameters. A loop's own range is read outside it.
    fn scope(&mut self, body: &Body) -> Body {
        let stmts = body
            .stmts()
            .iter()
            .map(|stmt| {
                let stmt = &self.choice(stmt);
                let stmt = &self.places(stmt);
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
        self.lift(expression)
    }
}

/// A value opened over what it reads ([`opened`]).
type Opened = (
    Body,
    Vec<Passed>,
    HashMap<Name, Arc<Axis>>,
    SimplifyCtx,
    Vec<Name>,
);

/// The value `name` of `body`, its cone over arguments, what each argument is of the coordinates around the value (a
/// whole expression or, with `whole` off, one coordinate), those coordinates with their ranges, and the coordinates
/// of the loops around it from the outermost; `None` where it is no subroutine.
fn opened(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    whole: bool,
    step: bool,
    reading: &Reading,
) -> Result<Option<Opened>> {
    let Some((cone, loops)) = cone_of(body, name, around, step)? else {
        return Ok(None);
    };
    let mut axes: HashMap<Name, Arc<Axis>> = around
        .iter()
        .map(|axis| (axis.name, axis.clone()))
        .collect();
    let mut ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    // The coordinates the body stands under are loops around every value of it: the parameters of a step.
    let mut nest: Vec<Name> = around.iter().map(|axis| axis.name).collect();
    for stmt in &loops {
        nest.extend(stmt.binds_axes());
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
        reading,
        fixed: Vec::new(),
        step,
        constants: (cone.iter_stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Let(held) if held.value.as_literal().is_some() => Some(held.name),
                _ => None,
            })
            .collect(),
    };
    let cone = abstraction.scope(&cone);
    Ok(Some((cone, abstraction.params, axes, ctx, nest)))
}

/// The values of one body, each as a site.
pub(super) struct Sites<'a> {
    body: &'a Body,
    /// The coordinates the body stands under.
    around: &'a [Arc<Axis>],
    /// Whether the body is the step of a recurrence, whose values may read the state a step back.
    step: bool,
    /// Whether the coordinates the body stands under are loops, which repeat a value that reads none of them: the
    /// cells of a step are, and the parameters of a subroutine are places its calls name.
    walked: bool,
}

impl<'a> Sites<'a> {
    pub(super) fn of(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: false,
            walked: true,
        }
    }

    /// The values of `body`, the body of a subroutine over `around`.
    pub(super) fn of_subroutine(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: false,
            walked: false,
        }
    }

    /// The values of `body`, the step of a recurrence over `around`.
    pub(super) fn of_step(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: true,
            walked: true,
        }
    }

    /// The value `name` as a site; `None` where it is no subroutine ([`outline_values`]).
    pub(super) fn at(&self, name: Name) -> Result<Option<Site>> {
        self.read_as(name, &Reading::default())
    }

    /// [`Sites::at`] with the value's places read as the values of its kind read them ([`Abstraction::places`]).
    pub(super) fn read_as(&self, name: Name, reading: &Reading) -> Result<Option<Site>> {
        let opened = opened(self.body, name, self.around, true, self.step, reading)?;
        let Some((cone, passed, axes, ctx, nest)) = opened else {
            return Ok(None);
        };
        // The arguments in the order of what each is to the value. The order the cone states them in follows where
        // its statements stand and how its operands were ranked in the kernel, which is no part of the value.
        let stated: Vec<Name> = (0..passed.len()).map(argument).collect();
        let mut roles = vec![None; stated.len()];
        for place in (0..stated.len()).filter(|_| stated.len() > 1) {
            roles[place] = role(&cone, Some(name), &stated, place, &[], &|_| Key::None)?;
        }
        let mut order: Vec<usize> = (0..stated.len()).collect();
        order.sort_by_cached_key(|place| roles[*place].clone());
        let renamed = order.iter().enumerate();
        let renamed = renamed.map(|(new, old)| (stated[*old], Expression::var(&stated[new])));
        let cone = substituted(&cone, &renamed.collect());
        let passed: Vec<Passed> = order.iter().map(|old| passed[*old].clone()).collect();
        let roles: Vec<Option<Value>> = order.iter().map(|old| roles[*old].clone()).collect();
        let Some((arguments, parameters)) = made_of(&passed, &axes, &ctx) else {
            return Ok(None);
        };
        // A loop that none of the value's arguments read, around one they do read, walks it again at every trip: its
        // call stands in the innermost loop it reads, which placement cannot move out of the other.
        let read = |name: &Name| {
            passed
                .iter()
                .any(|held| held.value.free_vars().contains(name))
        };
        let innermost = nest.iter().rposition(read).unwrap_or(0);
        // So does a loop they read through a quotient alone: its trips are fewer values than it has.
        let repeats = |(place, name): &(usize, &Name)| {
            (*place < innermost && !read(name)) || repeated_over(&parameters, **name, &ctx)
        };
        let loops = match self.walked {
            true => 0,
            false => self.around.len(),
        };
        let repeated: Vec<Name> = (nest.iter().enumerate().skip(loops))
            .filter(repeats)
            .map(|(_, name)| *name)
            .collect();
        Ok(Some(Site {
            name,
            // Each node of the cone its own, so an integer of it is one place ([`Site::way`]).
            cone: unshared(&cone),
            result: name,
            arguments,
            parameters,
            ctx,
            repeated,
            roles,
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

/// What a parameter is of another, where the body computes it from that one.
#[derive(Clone)]
enum Relation {
    /// The other at `place` taken `times` times, and `more` added.
    Sum(usize, i64, i64),
    /// An expression of the other at `place`, which stands in it as [`OTHER`].
    Of(usize, Expression),
    /// An expression of several others, each in it by the name of its place ([`parameter`]).
    Over(Expression),
}

/// `e` with every part of it that is `of` named `by`.
fn named(e: &Expression, of: &Expression, by: &Expression) -> Expression {
    match e == of {
        true => by.clone(),
        false => e.map_children(&mut |child| named(child, of, by)),
    }
}

/// What the other parameter is called in the expression a parameter is of it ([`Relation::Of`]).
const OTHER: &str = "_x";

/// What each parameter of the values `sites` is of another, the same at every site ([`Relation`]). Such a parameter
/// is none, and the body computes it from the other. The table of what each parameter is at each site says it. A
/// parameter is one ahead of it taken some integer times with an integer more: a row read at `i` and at `i + 1` is
/// one row ([`Parameter::affine`]). Or it is an expression of the coordinate another parameter is, to an integer: a
/// column read through a clamp, beside a test of the column itself, is the column, and the clamp is the body's. Or it
/// is an expression of several others and of nothing else: a clamp of a quotient, beside the quotient and the column
/// the clamp tests. One that is another at some sites and not at others stays a parameter.
fn related(sites: &[&Site]) -> Vec<Option<Relation>> {
    let count = sites[0].parameters.len();
    let mut sums: Vec<Option<(usize, i64, i64)>> = vec![None; count];
    for place in 0..count {
        let of = |ahead: usize| -> Option<(usize, i64, i64)> {
            let mut read = Vec::with_capacity(sites.len());
            for site in sites {
                read.push((
                    site.parameters[place].parts()?,
                    site.parameters[ahead].parts()?,
                ));
            }
            // How many times: what a site that reads a coordinate says, and once where every site reads an integer.
            let times = read.iter().find_map(|((own, _), (base, _))| {
                let (name, each) = base.iter().next()?;
                Some(own.get(name)? / each)
            });
            let times = times.unwrap_or(1);
            let more = read[0].0.1 - times * read[0].1.1;
            let holds = |((own, last), (base, least)): &(Sum, Sum)| {
                let multiple =
                    |(part, each): (&String, &i64)| own.get(part) == Some(&(each * times));
                own.len() == base.len() && base.iter().all(multiple) && last - times * least == more
            };
            (times != 0 && read.iter().all(holds)).then_some((ahead, times, more))
        };
        let kept = (0..place).filter(|ahead| sums[*ahead].is_none());
        sums[place] = kept.into_iter().find_map(of);
    }
    let mut found: Vec<Option<Relation>> = (sums.iter())
        .map(|held| held.map(|(ahead, times, more)| Relation::Sum(ahead, times, more)))
        .collect();
    // What an expression of another is computed from stays a parameter. What another is a multiple of may be an
    // expression of others itself: a clamped group read at two multiples is computed once, from what it clamps.
    let mut bases: HashSet<usize> = HashSet::new();
    for place in 0..count {
        // The shape of `shapes`, one a site, that is this parameter at every site in the ranges each has, `at` what
        // a site passes for each name of a shape. A test is spelled by what a site's range leaves of it, so the
        // first row's is an equality where another row's is a bound: the same test there. Of several that hold, the
        // least by its text.
        let shape = |shapes: &[Expression],
                     at: &dyn Fn(&Site) -> HashMap<Name, Expression>|
         -> Option<Expression> {
            let holds = |shape: &&Expression| {
                sites.iter().all(|site| {
                    let own = site.parameters[place].value();
                    summed(&shape.substitute(&at(site)), &site.ctx) == summed(own, &site.ctx)
                })
            };
            let first = shapes.first()?;
            match shapes.iter().all(|held| held == first) {
                true => Some(first.clone()),
                false => (shapes.iter().filter(holds))
                    .min_by_key(|shape| shape.text())
                    .cloned(),
            }
        };
        let of = |other: usize| -> Option<Relation> {
            let mut shapes: Vec<Expression> = Vec::with_capacity(sites.len());
            for site in sites {
                // The other is one coordinate and an integer more; this one reads that coordinate alone.
                let own = site.parameters[place].value();
                let (base, more) = site.parameters[other].affine()?;
                let (coordinate, times) = base.iter().next().filter(|_| base.len() == 1)?;
                let read = own.free_vars();
                let alone = !read.is_empty() && read.iter().all(|name| name == coordinate);
                let less = Expression::binary(
                    Operation::Subtract,
                    Expression::var(OTHER),
                    Expression::int(more),
                );
                let here = own.substitute(&HashMap::from([(*coordinate, less)]));
                let here = here.simplify(&SimplifyCtx::empty()).ok()?;
                if *times != 1 || !alone || own.as_var().is_some() {
                    return None;
                }
                shapes.push(here);
            }
            let whole = |site: &Site| {
                HashMap::from([(Name::new(OTHER), site.parameters[other].value().clone())])
            };
            Some(Relation::Of(other, shape(&shapes, &whole)?))
        };
        // Or it is an expression of several others, each where the site passes it, and of nothing else.
        let over = || -> Option<Relation> {
            let others = (0..count).filter(|other| *other != place && found[*other].is_none());
            let others: Vec<usize> = others.collect();
            let passed = |site: &Site| -> Vec<(Name, Expression)> {
                let passed = others.iter();
                let passed = passed
                    .map(|other| (parameter(*other), site.parameters[*other].value().clone()));
                let mut passed: Vec<_> = passed
                    .filter(|(_, held)| !held.free_vars().is_empty())
                    .collect();
                // The longest first: a quotient ahead of the coordinate it divides.
                passed.sort_by_key(|(_, held)| Reverse(held.subterms().len()));
                passed
            };
            let mut shapes: Vec<Expression> = Vec::with_capacity(sites.len());
            for site in sites {
                let own = site.parameters[place].value();
                let here = (passed(site).iter()).fold(own.clone(), |here, (name, held)| {
                    named(&here, held, &Expression::var(name))
                });
                let read = here.free_vars();
                let others = |name: &Name| others.iter().any(|other| *name == parameter(*other));
                if own.as_var().is_some() || read.is_empty() || !read.iter().all(others) {
                    return None;
                }
                shapes.push(here);
            }
            let at = |site: &Site| passed(site).into_iter().collect();
            let shape = shape(&shapes, &at)?;
            // The others stand over a box, and the box holds cells no site is at. The expression is the body's only
            // where it stays, over the whole box, among the values the sites read of this parameter: a row computed
            // at a cell no call is at could lie outside its buffer.
            let ends = |at: usize| -> Option<(i64, i64)> {
                let ends: Option<Vec<(i64, i64)>> = (sites.iter())
                    .map(|site| site.parameters[at].ends())
                    .collect();
                let ends = ends?;
                let least = ends.iter().map(|held| held.0).min()?;
                Some((least, ends.iter().map(|held| held.1).max()?))
            };
            let mut over = SimplifyCtx::empty();
            for other in others
                .iter()
                .filter(|other| shape.reads(parameter(**other)))
            {
                let (least, most) = ends(*other)?;
                (over.ranges).insert(
                    parameter(*other),
                    crate::expr::Interval::new(least.into(), most.into()),
                );
            }
            let (least, most) = ends(place)?;
            let within =
                |range: crate::expr::Interval| range.lo >= least.into() && range.hi <= most.into();
            (shape.range(&over).is_some_and(within)).then_some(Relation::Over(shape))
        };
        // Or it is a part of the other: its quotient by an integer, or what that leaves. A group read beside its
        // head is the head's quotient, whether a site says the head whole or as `6 * group + part`. The integers
        // to try are what a site divides by and the multiples the other is a sum of; the normal form of an
        // expression says whether the part of the other is this one, at every site.
        let part = |other: usize| -> Option<Relation> {
            let divisor = |held: &Expression| match held.operation() {
                Some((Operation::Divide | Operation::Remainder, [_, by])) => by.int_literal(),
                _ => None,
            };
            let mut divisors: Vec<i64> = Vec::new();
            for site in sites {
                let (own, whole) = (
                    site.parameters[place].value(),
                    site.parameters[other].value(),
                );
                let multiples = terms(whole, &site.ctx).map_or_else(
                    |_| Vec::new(),
                    |(parts, _)| parts.iter().map(|(multiple, _)| *multiple).collect(),
                );
                divisors.extend(multiples.iter().copied());
                if let Some(by) = divisor(own) {
                    divisors.push(by);
                    // The quotient of a multiple by as many times the integer, and of a quotient by the rest of it.
                    divisors.extend(multiples.iter().map(|multiple| multiple * by));
                    divisors.extend(
                        divisor(whole)
                            .filter(|under| by % under == 0)
                            .map(|under| by / under),
                    );
                }
            }
            divisors.retain(|by| *by > 1);
            divisors.sort_unstable();
            divisors.dedup();
            // Whether `own` is the part `op` takes of `whole` by `by`, at one site.
            let taken = |site: &Site, op: Operation, by: i64| -> bool {
                let (own, whole) = (
                    site.parameters[place].value(),
                    site.parameters[other].value(),
                );
                let part = Expression::binary(op, whole.clone(), Expression::int(by));
                if summed(&part, &site.ctx) == summed(own, &site.ctx) {
                    return true;
                }
                // A quotient of something is the quotient of its quotient, and of a multiple of it with less than
                // the multiple more: `j / 8` is `(j / 4) / 2`, and `(2 * j + 1) / 16`.
                let (Operation::Divide, Some((Operation::Divide, [of, over]))) =
                    (op, own.operation())
                else {
                    return false;
                };
                let Some(over) = over
                    .int_literal()
                    .filter(|over| *over > 0 && by % over == 0)
                else {
                    return false;
                };
                if let Some((Operation::Divide, [inner, under])) = whole.operation()
                    && inner == of
                    && under.int_literal() == Some(over / by).filter(|_| over % by == 0)
                {
                    return true;
                }
                let times = by / over;
                let multiple =
                    Expression::binary(Operation::Multiply, Expression::int(times), of.clone());
                let rest = Expression::binary(Operation::Subtract, whole.clone(), multiple);
                let within =
                    |range: crate::expr::Interval| range.lo >= 0 && range.hi < i128::from(times);
                summed(&rest, &site.ctx)
                    .range(&site.ctx)
                    .is_some_and(within)
            };
            for by in divisors {
                for op in [Operation::Divide, Operation::Remainder] {
                    if sites.iter().all(|site| taken(site, op, by)) {
                        let part =
                            Expression::binary(op, Expression::var(OTHER), Expression::int(by));
                        return Some(Relation::Of(other, part));
                    }
                }
            }
            None
        };
        if found[place].is_some() || bases.contains(&place) {
            continue;
        }
        let kept = || (0..count).filter(|other| *other != place && found[*other].is_none());
        let relation = kept().find_map(of).or_else(|| kept().find_map(part));
        if let Some(relation) = relation.or_else(over) {
            match &relation {
                Relation::Of(other, _) => drop(bases.insert(*other)),
                Relation::Over(shape) => {
                    let read = shape.free_vars();
                    bases.extend((0..count).filter(|other| read.contains(&parameter(*other))));
                }
                Relation::Sum(..) => {}
            }
            found[place] = Some(relation);
        }
    }
    found
}

/// The parameters of the one subroutine of the values `sites`, which are read one way: what each stands over, what each
/// parameter of the way is made of them, and what each site passes. A parameter stands over the values the sites read
/// of it between them ([`boxed`]) and counts them from the first: the body has the least and the step, and a call takes
/// them off.
fn parameters_of(sites: &[&Site]) -> (Vec<Dim>, HashMap<Name, Expression>, Vec<Vec<Expression>>) {
    if let Some(found) = solved(sites) {
        return found;
    }
    let first = sites[0];
    let (extents, stands, passed, own, relations) = boxes_of(sites);
    // An argument that is an expression of others is the body's, so what each of the others is to the value is read
    // with that expression where the argument stood. A part of another, its quotient or what that leaves, is read
    // as it stands: the two are the digits of one parameter, each a side of its box.
    let stated = |place: usize| Expression::var(&argument(place));
    let part = |shape: &Expression| match shape.operation() {
        Some((Operation::Divide | Operation::Remainder, [of, by])) => {
            of.as_var() == Some(&Name::from(OTHER)) && by.int_literal().is_some()
        }
        _ => false,
    };
    let folded: HashMap<Name, Expression> = (relations.iter().enumerate())
        .filter_map(|(place, relation)| {
            let made = match relation.as_ref()? {
                Relation::Of(_, shape) if part(shape) => return None,
                Relation::Of(other, shape) => {
                    shape.substitute(&HashMap::from([(Name::from(OTHER), stated(*other))]))
                }
                Relation::Over(shape) => {
                    let others =
                        (0..relations.len()).map(|other| (parameter(other), stated(other)));
                    shape.substitute(&others.collect())
                }
                Relation::Sum(..) => return None,
            };
            Some((argument(place), made))
        })
        .collect();
    let roles: Vec<Option<Value>> = match folded.is_empty() {
        true => first.roles.clone(),
        false => {
            let cone = substituted(&first.cone, &folded);
            let names: Vec<Name> = (0..own.len()).map(argument).collect();
            let read = |place: usize| {
                let read = role(&cone, Some(first.result), &names, place, &[], &|_| {
                    Key::None
                });
                read.ok().flatten()
            };
            (0..first.roles.len()).map(read).collect()
        }
    };
    // Arguments of one role stand by what each stands over: the order they were stated in is no part of the value.
    let content = |place: usize| -> Vec<(Option<i64>, String)> {
        let extent = |kept: &usize| {
            let extent = &extents[*kept];
            (extent.as_static(), extent.expression.text())
        };
        own[place].iter().map(extent).collect()
    };
    let mut places: Vec<usize> = (0..own.len()).collect();
    places.sort_by_cached_key(|place| match roles.get(*place) {
        Some(role) => (0, role.clone(), content(*place), 0),
        None => (1, None, Vec::new(), *place),
    });
    let order: Vec<usize> = places
        .iter()
        .flat_map(|place| own[*place].iter().copied())
        .collect();
    let renamed = order.iter().enumerate();
    let renamed: HashMap<Name, Expression> = renamed
        .map(|(new, old)| (kept_name(*old), Expression::var(&kept_name(new))))
        .collect();
    let stands = stands.into_iter();
    let stands = stands.map(|(name, held)| (name, held.substitute(&renamed)));
    let extents = order.iter().map(|old| extents[*old].clone()).collect();
    let passed = passed.into_iter();
    let passed = passed.map(|held| order.iter().map(|old| held[*old].clone()).collect());
    (extents, stands.collect(), passed.collect())
}

/// [`parameters_of`] as the solution of one table ([`solve`]): what each site holds at each parameter of the way is a
/// row of numbers over its own coordinates, the parameters of the subroutine are the coordinates of the site that
/// reads the most, and every other site passes the expressions of its own coordinates those are there. The
/// parameters stand in the order of what each is to the value ([`role`]), then by what each stands over. `None`
/// where the table has no such solution that holds at every site, or a site stands over an extent that is no
/// number: the relations are then looked for one by one.
#[allow(clippy::type_complexity)]
fn solved(
    sites: &[&Site],
) -> Option<(Vec<Dim>, HashMap<Name, Expression>, Vec<Vec<Expression>>)> {
    let first = sites[0];
    let stated = |held: &Parameter| match held.axis() {
        Some((extent, _)) => extent.as_static().is_some(),
        None => true,
    };
    if !sites.iter().all(|site| site.parameters.iter().all(stated)) {
        return None;
    }
    let table: Vec<Vec<Expression>> = (sites.iter())
        .map(|site| site.parameters.iter().map(|held| held.value().clone()).collect())
        .collect();
    let ranges: Vec<&SimplifyCtx> = sites.iter().map(|site| &site.ctx).collect();
    let found = solve(&table, &ranges, &kept_name)?;
    let (stands, passed) = found.written?;
    let sides: Vec<i64> = (found.sides.iter())
        .map(|side| i64::try_from(*side).ok())
        .collect::<Option<_>>()?;
    let stands: HashMap<Name, Expression> = (stands.into_iter().enumerate())
        .map(|(place, held)| (parameter(place), held))
        .collect();
    // The arguments stand by what each is to the value, then by what each stands over, and the parameters by the
    // first argument that reads them: of one argument, the one it takes by the greater number first, the block
    // ahead of the row in it. The order the arguments were stated in is no part of the value.
    let names: Vec<Name> = (0..sides.len()).map(kept_name).collect();
    // An argument the body computes from the parameters, a choice between two of them, places none.
    let taken = |place: usize, at: usize| -> i64 {
        let form = affine_form(&stands[&parameter(place)], &|name| names.contains(&name));
        let by = form.and_then(|form| form.1.get(&names[at]).copied());
        by.map_or(0, i64::abs)
    };
    let over = |place: usize| -> Vec<usize> {
        let mut held: Vec<usize> = (0..names.len())
            .filter(|at| taken(place, *at) != 0)
            .collect();
        held.sort_by_key(|at| (Reverse(taken(place, *at)), *at));
        held
    };
    // An argument the body computes is the body's, so what each of the others is to the value is read with that
    // expression where the argument stood: over the arguments that are a parameter and a number.
    let count = first.parameters.len();
    let of: HashMap<Name, Expression> = (0..count)
        .filter_map(|place| {
            let [at] = over(place)[..] else {
                return None;
            };
            let form = affine_form(&stands[&parameter(place)], &|name| name == names[at])?;
            let more = form.0.int_literal().filter(|_| form.1.get(&names[at]) == Some(&1))?;
            let own = Expression::var(&argument(place));
            let less = Expression::binary(Operation::Subtract, own, Expression::int(more));
            Some((names[at], less))
        })
        .collect();
    let computed: HashMap<Name, Expression> = (0..count)
        .filter(|place| over(*place).is_empty())
        .filter_map(|place| {
            let held = &stands[&parameter(place)];
            let known = held.free_vars().iter().all(|name| of.contains_key(name));
            (known && !held.free_vars().is_empty())
                .then(|| (argument(place), held.substitute(&of)))
        })
        .collect();
    let roles: Vec<Option<Value>> = match computed.is_empty() {
        true => first.roles.clone(),
        false => {
            let cone = substituted(&first.cone, &computed);
            let stated: Vec<Name> = (0..count).map(argument).collect();
            let read = |place: usize| {
                let read = role(&cone, Some(first.result), &stated, place, &[], &|_| {
                    Key::None
                });
                read.ok().flatten()
            };
            (0..first.roles.len()).map(read).collect()
        }
    };
    let mut places: Vec<usize> = (0..count).collect();
    places.sort_by_cached_key(|place| {
        let content: Vec<i64> = over(*place).iter().map(|at| sides[*at]).collect();
        match roles.get(*place) {
            Some(role) => (0, role.clone(), content, 0),
            None => (1, None, Vec::new(), *place),
        }
    });
    let mut order: Vec<usize> = Vec::with_capacity(names.len());
    for at in places.iter().flat_map(|place| over(*place)) {
        if !order.contains(&at) {
            order.push(at);
        }
    }
    order.extend((0..names.len()).filter(|at| !order.contains(at)).collect::<Vec<_>>());
    let renamed: HashMap<Name, Expression> = (order.iter().enumerate())
        .map(|(new, old)| (kept_name(*old), Expression::var(&kept_name(new))))
        .collect();
    let stands = stands.into_iter();
    let stands = stands.map(|(name, held)| (name, held.substitute(&renamed)));
    let extents = order.iter().map(|old| Dim::static_(sides[*old])).collect();
    let passed = passed.into_iter().zip(sites).map(|(held, site)| {
        let held = order.iter().map(|old| summed(&held[*old], &site.ctx));
        held.collect()
    });
    Some((extents, stands.collect(), passed.collect()))
}

/// [`parameters_of`] in the order the arguments stand, and the parameters each argument stands over.
#[allow(clippy::type_complexity)]
fn boxes_of(
    sites: &[&Site],
) -> (
    Vec<Dim>,
    HashMap<Name, Expression>,
    Vec<Vec<Expression>>,
    Vec<Vec<usize>>,
    Vec<Option<Relation>>,
) {
    let first = sites[0];
    let mut own: Vec<Vec<usize>> = vec![Vec::new(); first.parameters.len()];
    let mut extents: Vec<Dim> = Vec::new();
    let mut stands: HashMap<Name, Expression> = HashMap::new();
    let mut passed: Vec<Vec<Expression>> = vec![Vec::new(); sites.len()];
    let kept = |place: usize| Expression::var(&kept_name(place));
    let relations = related(sites);
    // The integer a parameter is read through a quotient or a remainder by, where another is that part of it.
    let divided = |place: usize| -> Option<i64> {
        let by = |shape: &Expression| {
            shape
                .subterms()
                .iter()
                .find_map(|part| match part.operation() {
                    Some((Operation::Divide | Operation::Remainder, [of, by])) => by
                        .int_literal()
                        .filter(|_| of.as_var() == Some(&Name::from(OTHER))),
                    _ => None,
                })
        };
        relations
            .iter()
            .flatten()
            .find_map(|relation| match relation {
                Relation::Of(other, shape) if *other == place => by(shape),
                _ => None,
            })
    };
    for place in 0..first.parameters.len() {
        if relations[place].is_some() {
            continue;
        }
        let read = sites.iter().map(|site| site.parameters[place].clone());
        if let Some((extent, _)) = first.parameters[place].axis() {
            stands.insert(parameter(place), kept(extents.len()));
            own[place].push(extents.len());
            extents.push(extent.clone());
            for (passed, held) in passed.iter_mut().zip(read) {
                passed.extend(held.axis().map(|(_, value)| value.clone()));
            }
            continue;
        }
        let (mut least, mut terms) = (0, Vec::new());
        let mut sides = boxed(read.collect());
        // A parameter read through its quotient by an integer, over whole rows of that many, is a row and a column:
        // the two are the sides of its box, and each site passes its quotient and what that leaves.
        let moving: Vec<&Side> = sides.iter().filter(|side| side.count > 1).collect();
        if let (Some(by), [side]) = (divided(place), &moving[..]) {
            let from: i64 = sides.iter().map(|side| side.least).sum();
            if side.step == 1 && from % by == 0 && side.count % by == 0 && side.count > by {
                let part = |op: Operation| -> Vec<Expression> {
                    let of =
                        |at: &Expression| Expression::binary(op, at.clone(), Expression::int(by));
                    side.at.iter().map(of).collect()
                };
                let (rows, columns) = (part(Operation::Divide), part(Operation::Remainder));
                sides = vec![
                    Side {
                        least: from,
                        step: by,
                        count: side.count / by,
                        at: rows,
                    },
                    Side {
                        least: 0,
                        step: 1,
                        count: by,
                        at: columns,
                    },
                ];
            }
        }
        for side in sides {
            least += side.least;
            if side.count == 1 {
                continue;
            }
            terms.push((side.step, kept(extents.len())));
            own[place].push(extents.len());
            extents.push(Dim::static_(side.count));
            for ((passed, at), site) in passed.iter_mut().zip(side.at).zip(sites) {
                passed.push(summed(&at, &site.ctx));
            }
        }
        stands.insert(parameter(place), sum_of(terms, least));
    }
    // What is computed from another parameter, once every parameter stands.
    for (place, relation) in relations.iter().enumerate() {
        let made = match relation {
            Some(Relation::Sum(ahead, times, more)) => {
                sum_of([(*times, stands[&parameter(*ahead)].clone())], *more)
            }
            Some(Relation::Of(other, shape)) => {
                let other = stands[&parameter(*other)].clone();
                shape.substitute(&HashMap::from([(Name::from(OTHER), other)]))
            }
            Some(Relation::Over(shape)) => shape.substitute(&stands),
            None => continue,
        };
        stands.insert(parameter(place), made);
    }
    (extents, stands, passed, own, relations)
}

/// What the one subroutine of the values `sites` stands over: the box of its parameters, and what each argument of
/// the way is made of them. Values of one way over other buffers are calls of one subroutine where these are one.
pub(super) fn stands_over(sites: &[&Site]) -> (Vec<Dim>, HashMap<Name, Expression>) {
    let (extents, stands, _) = parameters_of(sites);
    (extents, stands)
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
    let reading = Sites::of(body, around);
    for name in names {
        match reading.at(*name)? {
            Some(site) => sites.push(site),
            None if sites.is_empty() => return Ok(None),
            None => {}
        }
    }
    let groups: Vec<Vec<Site>> = by_value(sites, false)?.into_iter().flatten().collect();
    outline_matched(body, &groups, roots, kept)
}

/// `body` with the values of `groups` calls: each group is the values that are calls of one subroutine, as one
/// reading of the body gave them ([`by_value`]), and nothing is matched again here. A value the body no longer holds
/// went into a subroutine made ahead of this one, with the value that alone read it.
pub(super) fn outline_matched(
    body: &Body,
    groups: &[Vec<Site>],
    roots: &[Name],
    kept: &dyn Fn(&[Name]) -> bool,
) -> Result<Option<Outlined>> {
    let mut rewritten = body.clone();
    let mut made = Vec::with_capacity(groups.len());
    for sites in groups {
        let held = |site: &&Site| {
            matches!(
                locate(&rewritten, site.name, &mut Vec::new()),
                Search::At(_)
            )
        };
        let sites: Vec<&Site> = sites.iter().filter(held).collect();
        let values: Vec<Name> = sites.iter().map(|site| site.name).collect();
        if sites.is_empty() || !kept(&values) {
            continue;
        }
        let (target, passed) = one_subroutine(&sites)?;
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
    let plain = Reading::default();
    let Some((cone, at, axes, _, _)) = opened(body, name, around, false, false, &plain)? else {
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
