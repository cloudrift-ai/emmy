//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinate expressions it reads of what is bound outside it. The inverse of expanding a call
//! ([`super::calls`]): the call written out again stands where the value stood, since each of its statements goes
//! back to the outermost loop that binds what it reads.
//!
//! A parameter is an expression, not a coordinate: a key head read at `h / 2` is a value over the key heads, and a
//! column read at `j + 8` a value over the columns. What an expression is made of is read off each value alone
//! ([`super::arguments`]), and values that are one computation read one way are one subroutine, called at the place of
//! each, its parameters over what the calls read between them. So is a value that is another at one place, or at places
//! that move together ([`Site::call`]): the value numbering, with what stands at each place of an index apart, says
//! that the two are one computation and what each passes at each place.
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::slice::from_ref;
use std::sync::Arc;

use super::arguments::{Parameter, boxed, levelled, made_of, parameter};
use super::canonical::{AffineTerms, affine_sum, value_canonical};
use super::mapping::{Accesses, Unknown, mappings};
use super::subroutines::{RETURN, nest};
use super::ties::unranked;
use super::{
    affine_terms, canonical_subroutine, extend_simplify_ctx, folded, inner_ctx, operations,
    with_bodies, without_accum,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, Expression, Interval, SimplifyCtx, affine_form};
use crate::field::{Axes, Exprs, Rewriter};
use crate::numbering::{
    Key, Value, expression_key, places, reach, role, spelled_key, touches, value_in,
};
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
pub(super) struct Way {
    content: Value,
    arguments: Vec<Expression>,
    axes: Vec<Option<Dim>>,
}

impl Site {
    pub(super) fn name(&self) -> Name {
        self.name
    }

    /// How the value is read ([`Way`]), each buffer spelled by `buffer`.
    fn way(&self, buffer: &dyn Fn(&Name) -> Key) -> Option<Way> {
        let around: Vec<Name> = (0..self.arguments.len()).map(argument).collect();
        Some(Way {
            content: value_in(&self.cone, self.result, &around, buffer)?,
            arguments: self.arguments.clone(),
            axes: self
                .parameters
                .iter()
                .map(|held| held.axis().map(|(extent, _)| extent.clone()))
                .collect(),
        })
    }

    /// How the value is read of the buffers it reads: two values that are read one way are one subroutine, called at
    /// the place of each.
    pub(super) fn read(&self) -> Option<Way> {
        self.way(&spelled_key)
    }
}

/// `index` in the one spelling of a sum ([`terms`]).
pub(crate) fn summed(index: &Expression, ctx: &SimplifyCtx) -> Expression {
    let one = |(terms, offset)| sum_of(terms, offset);
    terms(index, ctx).map_or_else(|_| index.clone(), one)
}

impl Site {
    /// How many terms the arguments have: a value that reads each of its parameters plainly has the fewest.
    fn terms_read(&self) -> usize {
        let terms = |held: &Expression| affine_terms(held, ExprClass::Index).terms.len();
        self.arguments.iter().map(terms).sum()
    }

    /// The cone with each parameter what `at` says it is.
    fn at(&self, at: &HashMap<Name, Expression>) -> Body {
        let stated = self.arguments.iter().enumerate();
        let stated = stated.map(|(place, held)| (argument(place), held.substitute(at)));
        substituted(&self.cone, &stated.collect())
    }

    /// What each parameter is of the coordinates around the value.
    fn passed(&self) -> HashMap<Name, Expression> {
        let places = self.parameters.iter().enumerate();
        places
            .map(|(place, held)| (parameter(place), held.value()))
            .collect()
    }

    /// The value as one whose calls are sought: what the mapping is sought over and what it touches. `None` where a
    /// parameter stands for a whole axis of symbolic extent, which is given no place. Each parameter is sought whole, or
    /// its one digit is, so a block read as `8 * b` with a row `i` below 8 is a row of a block wherever it is read.
    fn sought(&self) -> Option<Sought> {
        let mut unknowns: Vec<Unknown> = Vec::new();
        let mut values: HashMap<Name, Expression> = HashMap::new();
        for (place, held) in self.parameters.iter().enumerate() {
            let (value, unknown) = held.sought(Name::new(&format!("_d{place}")))?;
            unknowns.push(unknown);
            values.insert(parameter(place), value);
        }
        let ranges = unknowns
            .iter()
            .fold(SimplifyCtx::empty(), |ctx, (name, least, most)| {
                ctx.extend(name, Interval::new((*least).into(), (*most).into()), None)
            });
        let accesses = Accesses::of(&self.at(&values), &ranges);
        Some(Sought {
            operations: computed(&self.cone),
            unknowns,
            values,
            accesses,
        })
    }

    /// The value as a call: over the coordinates of its own subroutine. `None` where a parameter stands for a whole
    /// axis of symbolic extent.
    fn seen(&self) -> Option<Seen> {
        if self.parameters.iter().any(|held| held.axis().is_some()) {
            return None;
        }
        let (extents, stands, places) = parameters_of(&[self]);
        let cone = self.at(&stands);
        let ctx = over(&extents);
        Some(Seen {
            operations: computed(&cone),
            accesses: Accesses::of(&cone, &ctx),
            form: RefCell::new(None),
            extents,
            places,
            cone,
            ctx,
        })
    }

    /// `other`, `seen` so, as a call of this value, `sought` so, at a place of its own: each parameter is what the
    /// accesses of the two say it is where they are one ([`mappings`]), and that the two compute one thing there is
    /// proved: the kernels that store the two over the other's parameters have one normal form. `None` where `other`
    /// is no such call.
    fn call(&self, sought: &Sought, other: &Site, seen: &Seen) -> Result<Option<Site>> {
        // The value at a place of its own reads no buffer this one does not and computes by no operation more often,
        // and neither is computed from the other.
        let buffers = &self.cone.buffers().0;
        let reads = |cone: &Body, name: Name| cone.definitions().contains_key(&name);
        let more = |(op, count): (&String, &usize)| {
            sought.operations.get(op).is_none_or(|held| held < count)
        };
        if other
            .cone
            .buffers()
            .0
            .iter()
            .any(|held| !buffers.contains(held))
            || seen.operations.iter().any(more)
            || reads(&self.cone, other.name)
            || reads(&other.cone, self.name)
        {
            return Ok(None);
        }
        // The kernel that stores the value over the other's parameters, in the normal form of its operations.
        let form = |cone: &Body, result: Name| {
            operations(&nest(
                &*subroutine(cone, result, &seen.extents, kept_name)?,
                RETURN,
            ))
        };
        let mut proved = None;
        mappings(
            &sought.accesses,
            &sought.unknowns,
            &seen.accesses,
            &seen.ctx,
            &mut |at| {
                let at: HashMap<Name, Expression> = (sought.values.iter())
                    .map(|(name, value)| (*name, value.substitute(at)))
                    .collect();
                if seen.form.borrow().is_none() {
                    *seen.form.borrow_mut() = Some(form(&seen.cone, other.result)?);
                }
                let wanted = seen.form.borrow();
                let one = form(&self.at(&at), self.result)? == *wanted.as_ref().unwrap();
                proved = one.then_some(at);
                Ok(one)
            },
        )?;
        let Some(at) = proved else {
            return Ok(None);
        };
        let kept = (0..seen.extents.len()).map(kept_name);
        let passed: HashMap<Name, Expression> =
            kept.zip(seen.places.iter().flatten().cloned()).collect();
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

/// The operation `stmt` computes its value by, with the constants it applies it to: a fold's, an operation's, or a
/// conversion to its type.
pub(super) fn operation(stmt: &Statement) -> String {
    match stmt {
        Statement::Accum(accum) => format!("{:?}", accum.op),
        Statement::Assign(assign) => match assign.value.operation() {
            Some((op, operands)) => {
                let operand = |operand: &Expression| match operand.as_literal() {
                    Some(_) => operand.text(),
                    None => String::new(),
                };
                let mut operands: Vec<String> = operands.iter().map(operand).collect();
                operands.sort();
                format!("{op:?} {operands:?}")
            }
            None => format!("{:?}", assign.dtype),
        },
        other => format!("{:?}", other.ty()),
    }
}

/// How many statements of `cone` compute their value by each operation ([`operation`]).
fn computed(cone: &Body) -> HashMap<String, usize> {
    let mut out: HashMap<String, usize> = HashMap::new();
    for stmt in cone
        .iter_stmts()
        .iter()
        .filter(|stmt| stmt.nested().is_empty())
    {
        if !matches!(**stmt, Statement::Load(_)) {
            *out.entry(operation(stmt)).or_default() += 1;
        }
    }
    out
}

/// A value as one whose calls are sought ([`Site::sought`]): each parameter's name in the mapping and its range, what
/// each parameter is of those, and what the value touches over them.
struct Sought {
    operations: HashMap<String, usize>,
    unknowns: Vec<Unknown>,
    values: HashMap<Name, Expression>,
    accesses: Accesses,
}

/// A value as a call ([`Site::seen`]): the extents of its own subroutine's parameters, what it passes for them, its
/// cone over them and what that touches, their ranges, and the kernel that stores the cone once it is asked for.
struct Seen {
    operations: HashMap<String, usize>,
    extents: Vec<Dim>,
    places: Vec<Vec<Expression>>,
    cone: Body,
    accesses: Accesses,
    ctx: SimplifyCtx,
    form: RefCell<Option<Body>>,
}

/// The ranges of the parameters of a subroutine over `extents`, while it is built.
fn over(extents: &[Dim]) -> SimplifyCtx {
    let axes = extents.iter().enumerate();
    axes.fold(SimplifyCtx::empty(), |ctx, (place, extent)| {
        extend_simplify_ctx(&ctx, &Axis::new(&kept_name(place), extent.clone(), None))
    })
}

/// Whether the subroutine of `moved` and of the values `sites`, which are read one way, reads no further than the sites
/// and the values `given`, which `moved` are, do between them. Its box spans what each passes, and a cell of the box
/// that none of them is at, or one read under a test that does not hold there, could lie outside the buffer.
fn within(sites: &[Site], given: &[Site], moved: &[Site]) -> bool {
    let each = sites.iter().chain(given);
    let each = places(each.flat_map(|site| touches(&site.at(&site.passed()), &site.ctx)));
    let all: Vec<&Site> = sites.iter().chain(moved).collect();
    let (extents, stands, _) = parameters_of(&all);
    let whole = places(touches(&sites[0].at(&stands), &over(&extents)));
    whole.iter().all(|(place, whole)| {
        let each = each.get(place).and_then(|each| reach(each));
        each.zip(reach(whole))
            .is_some_and(|(each, whole)| each.hull(whole) == each)
    })
}

/// `sites` by the value each is a call of: the values read one way are calls of one, and so is a value at a place of
/// another ([`Site::call`]) where the subroutine reads no further than its calls between them ([`within`]). The value
/// the others are calls of is the one that takes the most of them, and of two that take as many the one of more
/// parameters, read more plainly. The first value's first.
pub(super) fn by_value(sites: Vec<Site>) -> Result<Vec<Vec<Site>>> {
    let order: HashMap<Name, usize> = sites.iter().map(Site::name).zip(0..).collect();
    let several = sites.len() > 1;
    let way = |site: Site| {
        let way = several.then(|| site.read()).flatten();
        (site, way)
    };
    let mut left: Vec<(Site, Option<Way>)> = sites.into_iter().map(way).collect();
    // No order of the statements decides which value the others are calls of: of as many parameters read as plainly,
    // the one of the greatest content, as the grouping before this one took.
    left.sort_by_cached_key(|(site, way)| {
        let content = way.as_ref().map(|way| way.content.clone());
        (
            Reverse(site.parameters.len()),
            site.terms_read(),
            Reverse(content),
        )
    });
    // Whether one value is a call of another does not change as the groups are taken: each pair is asked once, and
    // each value is read as the one whose calls are sought, or as a call, once.
    let mut calls: HashMap<(Name, Name), Option<Site>> = HashMap::new();
    let (mut sought, mut seen) = (HashMap::new(), HashMap::new());
    let mut groups: Vec<Vec<Site>> = Vec::new();
    while !left.is_empty() {
        let mut taken: Option<Vec<Site>> = None;
        for (general, (first, way)) in left.iter().enumerate() {
            // A call of the value that takes the most so far takes no more: what is a call of it is one of that value.
            if (taken.iter().flatten()).any(|held| held.name == first.name) {
                continue;
            }
            let mut group = vec![first.clone()];
            for (_, (site, held)) in left.iter().enumerate().filter(|(at, _)| *at != general) {
                if way.is_some() && held == way {
                    group.push(site.clone());
                    continue;
                }
                let call = match calls.entry((first.name, site.name)) {
                    Entry::Occupied(held) => held.into_mut(),
                    Entry::Vacant(open) => {
                        let mine = sought.entry(first.name).or_insert_with(|| first.sought());
                        let theirs = seen.entry(site.name).or_insert_with(|| site.seen());
                        let call = match (mine, theirs) {
                            (Some(mine), Some(theirs)) => first.call(mine, site, theirs)?,
                            _ => None,
                        };
                        open.insert(call)
                    }
                };
                if let Some(moved) = call
                    && within(&group, from_ref(site), from_ref(moved))
                {
                    group.push(moved.clone());
                }
            }
            // A value that takes every other one takes the most, and the first such is the one taken.
            let all = group.len() == left.len();
            if taken.as_ref().is_none_or(|held| group.len() > held.len()) {
                taken = Some(group);
            }
            if all {
                break;
            }
        }
        let group = taken.unwrap();
        left.retain(|(site, _)| group.iter().all(|held| held.name != site.name));
        groups.push(group);
    }
    groups.sort_by_key(|sites| sites.iter().map(|site| order[&site.name]).min());
    Ok(groups)
}

/// What values that are read one way have in common with those of a subroutine over other buffers: how they are read
/// whatever the buffers are called, how many those are, what each parameter stands over, and whether one of the values
/// is part of a recurrence's step.
pub(super) type Shape = (Way, usize, Vec<Dim>, bool);

/// The [`Shape`] of the values `sites`, which are read one way. The state of a recurrence is no buffer a caller passes:
/// a subroutine computes it by a call, or is part of its step and reads the step before. `in_its_step` says which a
/// value does of a buffer that is a state ([`InPlace::in_its_step`](super::in_place::InPlace::in_its_step)).
pub(super) fn shape(
    sites: &[&Site],
    in_its_step: &dyn Fn(Name, Name) -> Option<bool>,
) -> Option<Shape> {
    let value = sites[0].name;
    let way = sites[0].way(&|buffer| match in_its_step(value, *buffer) {
        Some(_) => Key::Str(*buffer),
        None => Key::None,
    })?;
    let (extents, _, _) = parameters_of(sites);
    let buffers = &sites[0].cone.buffers().0;
    let of_a_step = sites
        .iter()
        .any(|site| (buffers.iter()).any(|buffer| in_its_step(site.name, *buffer) == Some(true)));
    Some((way, buffers.len(), extents, of_a_step))
}

/// The places of the arguments `passed` of the value `name` of `cone`, each a coordinate `_q<n>`, in the order of their
/// roles. An argument's role is the number of the value where that argument is the outer coordinate and one other
/// coordinate stands for all the rest, with every buffer left unnamed: two sites of one computation give their
/// arguments the same roles. The order the cone states them in follows where its statements stand and how its
/// operands were ranked in the kernel, which differs between two sites of one computation. Arguments of one role, the
/// two operands' rows of a product of two matrices, are told apart by the buffers they index, in the order `ranks`
/// the body first reads those. Arguments that neither tells apart are the computation's to swap, one row read at two
/// offsets: they stand in the order of what the site passes for them, so no order the kernel states them in is read.
/// The offset is compared last and as a number, so a site some rows on has its arguments in the same order.
fn by_role(
    cone: &Body,
    name: Name,
    passed: &[Passed],
    ranks: &HashMap<Name, usize>,
    known: &mut ArgumentRoles,
) -> Result<Vec<usize>> {
    let count = passed.len();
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
    let indexed = |place: usize| {
        let name = argument(place);
        let mut buffers: Vec<usize> = cone
            .iter_stmts()
            .iter()
            .filter(|stmt| stmt.nested().is_empty())
            .filter(|stmt| {
                stmt.own_expressions()
                    .iter()
                    .any(|expression| expression.free_vars().contains(&name))
            })
            .flat_map(|stmt| stmt.external_reads())
            .filter_map(|buffer| ranks.get(&buffer).copied())
            .collect();
        buffers.sort_unstable();
        buffers
    };
    // Roles are compared by what they hold, which is the same in every process: a name hashes by where it is kept,
    // and no order may follow that.
    order.sort_by_cached_key(|place| {
        let form = affine_terms(&passed[*place].value, ExprClass::Index);
        let terms = form.terms.into_iter();
        let moved = sum_of(terms.map(|(by, term)| (by as i64, term)), 0);
        (
            roles[*place].clone(),
            indexed(*place),
            expression_key(&moved, &mut |_| None),
            form.offset as i64,
        )
    });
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
    // So is an accumulation the cone holds beside the value and not under a loop of its own: the value stands in
    // the loop that folds it and reads it as far as that loop has run, which is no value of the coordinates alone.
    let carried = parts.iter().any(|part| {
        part.stmts()
            .iter()
            .any(|stmt| matches!(**stmt, Statement::Accum(_)))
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
    /// The order the body first reads its buffers in.
    ranks: HashMap<Name, usize>,
    roles: ArgumentRoles,
}

impl<'a> Sites<'a> {
    pub(super) fn of(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            ranks: body.buffers().0.iter().copied().zip(0..).collect(),
            roles: HashMap::new(),
        }
    }

    /// The value `name` as a site; `None` where it is no subroutine ([`outline_values`]).
    pub(super) fn at(&mut self, name: Name) -> Result<Option<Site>> {
        let Some((cone, passed, axes, ctx)) = opened(self.body, name, self.around, true)? else {
            return Ok(None);
        };
        let order = by_role(&cone, name, &passed, &self.ranks, &mut self.roles)?;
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
/// A quotient beside its remainder is what was divided, and what was divided less either is the other
/// (`x - 128 * (x / 128)` is `x % 128`), so a flat index less its row's cells is its column however it is written.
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
    // `x` is `k * (x / k) + x % k`: two of the three, where their multiples say so, are the third.
    let held = |part: &Expression| sum.get(&part.text()).map_or(0, |(scale, _)| *scale);
    let paired = sum.values().find_map(|(scale, operand)| {
        let (op, whole, by) = operand.as_binary()?;
        let by = by.int_literal().filter(|by| *by > 0)?;
        let part = |op| Expression::binary(op, whole.clone(), Expression::int(by));
        let (other, third, multiple) = match op {
            Operation::Divide
                if scale % by == 0 && held(&part(Operation::Remainder)) == scale / by =>
            {
                (part(Operation::Remainder), whole.clone(), scale / by)
            }
            Operation::Divide if scale % by == 0 && held(whole) == -scale / by => {
                (whole.clone(), part(Operation::Remainder), -scale / by)
            }
            Operation::Remainder if held(whole) == -scale => {
                (whole.clone(), part(Operation::Divide), -scale * by)
            }
            _ => return None,
        };
        Some(([operand.text(), other.text()], third, multiple))
    });
    if let Some((gone, third, multiple)) = paired {
        for part in gone {
            sum.remove(&part);
        }
        let rest = sum.into_values().chain([(multiple, third)]);
        return terms(&sum_of(rest, offset), ctx);
    }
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
/// Values are one subroutine where they are read one way ([`Way`]), which is told from each alone, or where one is
/// another at a place of its own ([`Site::call`]): no order of them and no size decides it. The parameters are what the arguments of the way are made of ([`super::arguments`]): a key
/// head read at `h / 2` is a value over the key heads, and a column read at `2 * c + 1` a value over the columns.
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
    let groups = by_value(sites)?;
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
