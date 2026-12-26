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

use std::cell::{OnceCell, RefCell};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use super::arguments::{Parameter, made_of, parameter};
use super::canonical::{
    AffineTerms, affine_sum, known_types, rename_ssa_sequential, unranked, value_canonical,
};
use super::digits::number_itself;
use super::subroutines::{RETURN, storing_nest};
use super::{
    affine_terms, canonical_subroutine, extend_simplify_ctx, folded, inner_ctx, operations,
    with_bodies, without_accum,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, MemoKey, Subroutine, free_names};
use crate::dtype::DType;
use crate::elementwise::{ElementwiseOp, Operation};
use crate::expr::{
    Affine, Digit, Digits, Expr, ExprClass, Expression, Interval, Num, SimplifyCtx, affine_form,
};
use crate::field::{Axes, Exprs, Rewriter};
use crate::numbering::{
    Apart, Holes, Key, Number, SINGLED, Told, Value, at_its_nodes, places, role, singled_values,
    unshared,
};
use crate::order::updates_ahead;
use crate::solver::digits::in_their_digits;
use crate::solver::{kept_name, solve};
use crate::statement::{Call, Load, Roles, Select, SelectBranch, Statement};
use crate::{Error, Name, Result};

/// Where a search for a value's definition ended.
enum Search {
    Absent,
    /// It stands where no subroutine can take it from: under a condition, or in a loop that does not seed it.
    Guarded,
    /// The place, in the innermost scope, of the statement that defines it: for a reduction, the loop that folds it.
    At(usize),
}

/// The loops around a statement, outermost first, each with its place in the scope that holds it.
type Loops = Vec<(usize, Arc<Statement>)>;

/// Which places of a scope a search for the definition of a name looks at, in order.
type Among<'a> = &'a dyn Fn(&Body, &Name) -> Vec<usize>;

/// Every place of a scope.
const EVERY: Among = &|scope, _| (0..scope.len()).collect();

/// The statement of `scope`, or of a loop in it, that defines `name`; `loops` gains the loops around it, outermost
/// first, each with its place in the scope that holds it. `among` gives the places of a scope to look at: every one,
/// or the ones its index says ([`Body::defining`]) where many values of one body are looked for.
fn locate(scope: &Body, name: Name, among: Among, loops: &mut Loops) -> Search {
    for index in among(scope, &name) {
        let stmt = &scope.stmts()[index];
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
                match locate(&l.body, name, among, loops) {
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
    /// What the value passes at each place of a buffer it loads at the coordinates outside it alone. The cone writes
    /// each as an integer at a node of its own, so the places stand among its integers, which the values of one way
    /// hold alike: which of them are arguments is said once every value of the way is known ([`at_their_places`]).
    places: Vec<Parameter>,
    /// The nodes of the cone that are places, each with which of `places` it is: a place is told by its node, and
    /// the integer written there says nothing.
    marks: HashMap<usize, usize>,
    /// Which arguments take a role ([`role`]) in the order of the parameters: one that is an integer at every value
    /// of the way takes none, and stands last.
    ranked: Vec<bool>,
    /// The values it computes on its way. Its cone is the first's of its way once the way is known, so they are
    /// kept as they were read.
    computes: Arc<[Name]>,
    /// The value with its integers apart, its buffers left unnamed or not ([`Site::way`]): what the cone, the result
    /// and the marks say, read once for every value that holds them.
    read: Arc<[OnceLock<Option<ReadApart>>; 2]>,
}

/// A value with its integers apart, and which of them are no place of it: the length of a loop, or what is written
/// nowhere in the value, as the extent of a loop put around it to read it.
struct ReadApart {
    read: Apart,
    lengths: Vec<usize>,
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

    /// The value under another name: what tells it from a value of another body that is called the same.
    pub(super) fn named(mut self, name: Name) -> Site {
        self.name = name;
        self
    }

    /// How many statements the value is computed with.
    pub(super) fn size(&self) -> usize {
        self.cone.statement_count()
    }

    /// The buffers the value loads, itself or by a subroutine it calls: a sum of calls reads the buffers its calls
    /// are bound to, as a sum of loads reads its own.
    pub(super) fn loads(&self) -> Vec<Name> {
        let mut loads = Vec::new();
        for stmt in self.cone.iter_stmts() {
            match &*stmt {
                Statement::Load(load) => loads.push(load.input),
                Statement::Call(call) => loads.extend(call.target.0.buffers.iter().copied()),
                _ => {}
            }
        }
        loads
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
        let mut passed = self.parameters.iter().chain(&self.places);
        !self.repeated.contains(&name) && passed.any(reads)
    }

    /// The value as one no loop repeats on its own: its readers are repeated with it, and the repeated work is theirs.
    pub(super) fn goes_with_its_readers(&mut self) {
        self.repeated.clear();
    }

    /// Whether the value computes `name` on its way: a value of its cone, not itself.
    pub(super) fn holds(&self, name: Name) -> bool {
        name != self.name && self.computes.contains(&name)
    }

    /// The values it computes on its way, by the names its body has for them.
    pub(super) fn computed(&self) -> &[Name] {
        &self.computes
    }

    /// The coordinates around the value that it reads.
    pub(super) fn reads(&self) -> BTreeSet<Name> {
        let passed = self.parameters.iter().chain(&self.places);
        passed.flat_map(|held| held.value().free_vars()).collect()
    }

    /// The first and the last value the coordinate `name` takes around the value.
    pub(super) fn range_of(&self, name: &Name) -> Option<(i64, i64)> {
        let range = self.ctx.ranges.get(name)?;
        Some((i64::try_from(range.lo).ok()?, i64::try_from(range.hi).ok()?))
    }

    /// The value `other`, which is this one where `coordinate` is `at`, as this one read there: this value's cone
    /// and arguments, each parameter what it is at that integer, under the name and among the values of `other`.
    /// The two are then one way, and a call of one subroutine each ([`by_value`]).
    pub(super) fn put_at(&self, other: &Site, coordinate: Name, at: i64) -> Site {
        let held: HashMap<Name, Expression> = [(coordinate, Expression::int(at))].into();
        let there = |passed: &Parameter| passed.at(&held, &other.ctx);
        Site {
            name: other.name,
            parameters: self.parameters.iter().map(there).collect(),
            places: self.places.iter().map(there).collect(),
            ctx: other.ctx.clone(),
            repeated: other.repeated.clone(),
            computes: other.computes.clone(),
            ..self.clone()
        }
    }

    /// How many expressions of the coordinates around it the value reads, each once.
    fn passed(&self) -> usize {
        let held = self.parameters.iter().chain(&self.places);
        let held: HashSet<String> = held.map(|held| held.value().text()).collect();
        held.len()
    }

    /// What the value passes at the integer `held` of its cone: the place that node is, or the integer.
    fn passed_at(&self, held: &crate::numbering::Site) -> Parameter {
        let place = self
            .marks
            .get(&held.place)
            .and_then(|at| self.places.get(*at));
        place
            .cloned()
            .unwrap_or_else(|| Parameter::literal(held.value))
    }

    /// How the value is read ([`Way`]), its buffers left unnamed where `others`, and the value with its integers
    /// apart: two values read one way are one subroutine, called at the place of each.
    fn way(&self, others: bool) -> Result<(Way, Apart)> {
        let ReadApart { read, lengths } = self.apart(others)?;
        let lengths = lengths.iter().map(|at| read.integers[*at].value);
        let way = Way {
            content: read.number.clone(),
            arguments: self.arguments.clone(),
            // The axis of a place it marks is the way's too, in the order the integers stand.
            axes: (self.parameters.iter().cloned())
                .chain(read.integers.iter().map(|site| self.passed_at(site)))
                .map(|held| held.axis().map(|(extent, _)| extent.clone()))
                .collect(),
            extents: lengths.collect(),
        };
        Ok((way, read.clone()))
    }

    /// The value with its integers apart, its buffers left unnamed where `others`.
    fn apart(&self, others: bool) -> Result<&ReadApart> {
        let apart = || {
            let around: Vec<Name> = (0..self.arguments.len()).map(argument).collect();
            let buffer = |name: &Name| match others {
                true => Key::None,
                false => Key::Str(*name),
            };
            let marked: HashSet<usize> = self.marks.keys().copied().collect();
            let read = Apart::value(&self.cone, self.result, &around, &buffer, &marked)?;
            let mut own = places(&self.cone);
            self.cone.walk(&mut |here| {
                if let Statement::Loop(l) = &**here.stmt() {
                    own.remove(&(Arc::as_ptr(&l.axis) as usize));
                }
            });
            let lengths = (read.integers.iter().enumerate())
                .filter(|(_, site)| !own.contains(&site.place))
                .map(|(at, _)| at)
                .collect();
            Some(ReadApart { read, lengths })
        };
        let read = self.read[usize::from(others)].get_or_init(apart).as_ref();
        read.ok_or_else(|| Error::Value("the cone of a value does not define it".into()))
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
        self.cone.substitute(&stated.collect())
    }
}

/// One value among those read one way: the value, and what it is with its integers apart whatever buffers it reads.
type Member = (Site, Apart);

/// What each value of `group` is with its integers apart and the buffers it reads named, where another cone among them
/// reads the same buffers: `None` where none does, and the value is one with the values of its own cone alone.
fn with_buffers_named(group: &[Member]) -> Result<Vec<Option<Apart>>> {
    let cone = |site: &Site| Arc::as_ptr(&site.read) as usize;
    let mut over: BTreeMap<BTreeSet<Name>, BTreeSet<usize>> = BTreeMap::new();
    let mut read: HashMap<usize, BTreeSet<Name>> = HashMap::new();
    for (site, _) in group {
        let buffers = || site.cone.buffers().0.iter().copied().collect();
        let buffers = read.entry(cone(site)).or_insert_with(buffers);
        if let Some(cones) = over.get_mut(buffers) {
            cones.insert(cone(site));
        } else {
            over.insert(buffers.clone(), [cone(site)].into());
        }
    }
    let named = |(site, _): &Member| {
        let another = over[&read[&cone(site)]].len() > 1;
        let named = another.then(|| Ok(site.apart(false)?.read.clone()));
        named.transpose()
    };
    group.iter().map(named).collect()
}

/// The integers of the values of one way, `group`, those of values over the same buffers in one order, `named` what
/// each is with the buffers named ([`with_buffers_named`]). With the buffers left unnamed the two factors of
/// `K[i] * V[j]` are alike, and which of their places stands first is no part of the value. With the buffers named
/// each has its own, so the values that read the same ones are matched by those.
fn in_one_order(group: &mut [Member], named: &[Option<Apart>]) {
    for index in 1..group.len() {
        let Some(own) = &named[index] else {
            continue;
        };
        let told = (0..index).find_map(|at| {
            let named = named[at].as_ref()?;
            (named.number == own.number).then_some((at, named))
        });
        let Some((at, named)) = told else {
            continue;
        };
        let (ahead, rest) = group.split_at_mut(index);
        let (_, first) = &ahead[at];
        let (_, read) = &mut rest[0];
        let mut left: Vec<usize> = (0..named.integers.len()).collect();
        let mut taken = |place: usize| -> Option<crate::numbering::Site> {
            let at = (left.iter()).position(|at| named.integers[*at].place == place)?;
            own.integers.get(left.remove(at)).copied()
        };
        let ordered: Option<Vec<_>> = (first.integers.iter())
            .map(|held| taken(held.place))
            .collect();
        if let Some(ordered) = ordered {
            read.integers = ordered;
        }
    }
}

/// `sites` by the value each is a call of, from one reading of them. The values that are one block once their
/// integers are left out are one computation ([`Site::way`]), each at its own place ([`at_their_places`]); a buffer
/// goes with another where `others` says so. A group is given by the buffers its values read: those that read the
/// same ones are calls of one subroutine, and the others call the same content bound to their own.
pub(super) fn by_value(sites: Vec<Site>, others: bool) -> Result<Vec<Vec<Vec<Site>>>> {
    let read = |site: Site| -> Result<(Way, Member)> {
        let (way, read) = site.way(others)?;
        Ok((way, (site, read)))
    };
    let mut left: Vec<(Way, Member)> = sites.into_iter().map(read).collect::<Result<_>>()?;
    // No order of the statements decides which group stands first, nor which of its values the others are calls of:
    // of as many parameters, the one of the greatest content, and of those the one at the least integers.
    left.sort_by_cached_key(|(way, (site, read))| {
        let content = Reverse(way.content.clone());
        (Reverse(site.passed()), content, read.values())
    });
    let mut groups: Vec<(Way, Vec<Member>)> = Vec::new();
    for (way, member) in left {
        match (groups.iter_mut()).find(|(held, _)| *held == way) {
            Some((_, group)) => group.push(member),
            None => groups.push((way, vec![member])),
        }
    }
    // The value read at the most places first.
    groups.sort_by_key(|(_, group)| Reverse(group.len()));
    groups
        .into_iter()
        .map(|(_, group)| at_their_places(group))
        .collect()
}

/// The values of one way, by the buffers they read, each as a call of the first of those that read its buffers. An
/// integer that is not the same at every value of the way, or that marks a place a value reads at its coordinates
/// ([`Site::places`]), is one more parameter of the value they all are, and each passes its own ([`Holes::apart`]):
/// the first with that parameter where the integer stood is the value at any place. Every place is a parameter
/// here, and what the places are of each other is the solved table's to say ([`solve`]). The parameters are those
/// of the whole way, so the values over other buffers are one content.
fn at_their_places(mut group: Vec<Member>) -> Result<Vec<Vec<Site>>> {
    let named = with_buffers_named(&group)?;
    in_one_order(&mut group, &named);
    let mut by_buffers: Vec<Vec<usize>> = Vec::new();
    for index in 0..group.len() {
        let alike = |members: &&mut Vec<usize>| match (&named[members[0]], &named[index]) {
            (Some(one), Some(other)) => one.number == other.number,
            _ => Arc::ptr_eq(&group[members[0]].0.read, &group[index].0.read),
        };
        match by_buffers.iter_mut().find(alike) {
            Some(members) => members.push(index),
            None => by_buffers.push(vec![index]),
        }
    }
    let mut holes = Holes::of(&group[0].1);
    if !group[1..].iter().all(|(_, read)| holes.take(read)) {
        return Err(Error::Value(
            "two values of one content hold another count of integers".into(),
        ));
    }
    // Whether a value of the way holds a place at the integer `hole`: a hole then, whatever integer stands there.
    let place = |index: usize, hole: usize| {
        let (site, read) = &group[index];
        site.marks.contains_key(&read.integers[hole].place)
    };
    let marked = |hole: usize| (0..group.len()).any(|index| place(index, hole));
    let apart = holes.apart(&marked);
    let placed = |members: &Vec<usize>| -> Vec<Site> {
        let (general, read) = &group[members[0]];
        if apart.is_empty() {
            return members.iter().map(|at| group[*at].0.clone()).collect();
        }
        let from = general.arguments.len();
        // A place the first marks is its argument, and an integer of the first moves by what the argument is past it.
        let stated = |at: usize| Expression::var(&argument(from + at));
        let (places, integers): (Vec<_>, Vec<_>) =
            (apart.iter().enumerate()).partition(|(_, (hole, _))| place(members[0], *hole));
        let places: HashMap<usize, Expression> = (places.into_iter())
            .map(|(at, (hole, _))| (read.integers[*hole].place, stated(at)))
            .collect();
        let more: HashMap<usize, Expression> = (integers.into_iter())
            .map(|(at, (hole, held))| {
                let first = Expression::int(held[members[0]]);
                let past = Expression::binary(Operation::Subtract, stated(at), first);
                (read.integers[*hole].place, past)
            })
            .collect();
        let cone = at_its_nodes(&general.cone, &|node| places.get(&node).cloned(), &|node| {
            more.get(&node).cloned()
        });
        let mut arguments = general.arguments.clone();
        arguments.extend((0..apart.len()).map(|at| Expression::var(&parameter(from + at))));
        let at_its_place = |index: &usize| {
            let (site, read) = &group[*index];
            let mut parameters = site.parameters.clone();
            let passes = |hole: &usize| site.passed_at(&read.integers[*hole]);
            parameters.extend((apart.iter()).map(|(hole, _)| passes(hole)));
            let mut ranked = site.ranked.clone();
            ranked.extend((apart.iter()).map(|(hole, _)| marked(*hole)));
            Site {
                name: site.name,
                cone: cone.clone(),
                result: general.result,
                arguments: arguments.clone(),
                parameters,
                ctx: site.ctx.clone(),
                repeated: site.repeated.clone(),
                places: Vec::new(),
                marks: HashMap::new(),
                ranked,
                computes: site.computes.clone(),
                read: Arc::default(),
            }
        };
        members.iter().map(at_its_place).collect()
    };
    Ok(by_buffers.iter().map(placed).collect())
}

/// The name of the `position`th expression a cone reads of the outside, while a subroutine is built.
fn argument(position: usize) -> Name {
    Name::new(&format!("_q{position}"))
}

/// A value's cone, scope by scope, and the loops around its definition.
type Cone = (Body, Vec<Arc<Statement>>);

/// The cone of the value `name` of `body` ([`Cone`]); `None` where the value is no subroutine (see
/// [`outline_value`]).
fn cone_of(body: &Body, name: Name, around: &[Arc<Axis>], step: bool) -> Result<Option<Cone>> {
    let mut loops = Vec::new();
    let indexed: Among = &|scope, name| scope.defining(name).to_vec();
    let Search::At(at) = locate(body, name, indexed, &mut loops) else {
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
        let part = scope.cone_ahead(end, &needed)?;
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
    // seed: the value stands in the loop that folds it and reads it as far as that loop has run, which is no value of
    // the coordinates alone.
    let carried = cone.stmts().iter().any(|stmt| {
        let mut ahead = updates_ahead(stmt).into_iter();
        matches!(**stmt, Statement::Accum(_)) || ahead.any(|name| !starts(&cone, name))
    });
    // And so is an accumulation a later loop goes on folding: the value after its first loop is part of one
    // accumulation, which the kernel holds whole.
    let scope = &scopes[loops.len()];
    let later = scope.defining(&name).iter().filter(|place| **place > at);
    let mut later = later.map(|place| &*scope.stmts()[*place]);
    let continued =
        later.any(|stmt| matches!(stmt, Statement::Loop(later) if folded(later, name).is_some()));
    // A value of a step may read the state a step back: it is then a value of that step, which the step calls.
    if running || (recurs && !step) || unfinished || carried || continued {
        return Ok(None);
    }
    Ok(Some((
        cone,
        loops.into_iter().map(|(_, stmt)| stmt).collect(),
    )))
}

/// One value of a body as the kernel that stores it alone: what it is computed from, and the loops around it that
/// it reads, by their coordinates.
pub(super) struct Alone {
    name: Name,
    cone: Body,
    axes: BTreeMap<Name, Arc<Axis>>,
    /// What it computes with ([`computed_with`]), read once for every value it is asked against.
    with: OnceCell<BTreeMap<Key, usize>>,
    /// What it reads of a coordinate that takes the integers to a last one ([`Alone::read_of`]), read once too.
    read: RefCell<HashMap<(Name, i64), Rc<ReadOf>>>,
}

/// What a value reads of one coordinate, with the coordinate in its digits ([`in_their_digits`]).
struct ReadOf {
    /// The digits, the least significant first: the name of each, what it is taken by, how many values it takes,
    /// and whether a statement of the value reads it. None where nothing cuts the coordinate.
    cut: Vec<(Name, i64, i64, bool)>,
    /// Each expression of the value that reads the coordinate, by how it stands, as its digits spell it.
    held: HashMap<Expression, Expression>,
}

impl ReadOf {
    /// The expressions `held` read of the coordinate `at`, which takes the integers from zero to `last`; `whole`
    /// where something reads the coordinate through no expression, and it is cut by nothing.
    fn of(held: Vec<Expression>, whole: bool, at: Name, last: i64) -> ReadOf {
        let mut ctx = SimplifyCtx::empty();
        ctx.ranges.insert(at, Interval::new(0, last.into()));
        let read = in_their_digits(&held, &ctx, true);
        let names: HashSet<Name> = (read.held.iter())
            .flat_map(|held| held.free_vars())
            .collect();
        match read.cut.get(&at).filter(|_| !whole) {
            Some(cut) => ReadOf {
                cut: (cut.iter())
                    .map(|digit| {
                        (
                            digit.name,
                            digit.by,
                            digit.extent,
                            names.contains(&digit.name),
                        )
                    })
                    .collect(),
                held: held.into_iter().zip(read.held).collect(),
            },
            None => ReadOf {
                cut: Vec::new(),
                held: HashMap::new(),
            },
        }
    }
}

impl Alone {
    /// The value `name` of `body`, which stands under `around`; `None` where it is no subroutine ([`cone_of`]) or
    /// reads a coordinate no loop binds.
    pub(super) fn of(body: &Body, name: Name, around: &[Arc<Axis>]) -> Result<Option<Alone>> {
        let Some((cone, loops)) = cone_of(body, name, around, false)? else {
            return Ok(None);
        };
        let looped = loops.iter().filter_map(|stmt| match &**stmt {
            Statement::Loop(l) => Some(l.axis.clone()),
            _ => None,
        });
        let bound: BTreeMap<Name, Arc<Axis>> = (around.iter().cloned())
            .chain(looped)
            .map(|axis| (axis.name, axis))
            .collect();
        let around = loops.iter().flat_map(|stmt| stmt.binds_axes());
        if around.into_iter().any(|name| !bound.contains_key(&name)) {
            return Ok(None);
        }
        let read = cone.free();
        let axes = (bound.into_iter())
            .filter(|(name, _)| read.contains(name))
            .collect();
        Ok(Some(Alone {
            name,
            cone,
            axes,
            with: OnceCell::new(),
            read: RefCell::new(HashMap::new()),
        }))
    }

    /// What the normal form tells of the kernel that stores the value at the coordinates it reads, in the order of
    /// their names, the coordinate `held` names at the integer it gives and no loop of the kernel. A value at one
    /// integer is simplified there: a test one value passes is an equality, a sum with zero is its other term. So
    /// whether a value is another put at an integer is asked of the normal form of both, and of nothing else.
    pub(super) fn told(&self, held: Option<(Name, i64)>) -> Result<Told> {
        let cone = match held {
            Some((name, at)) => self.cone.substitute(&[(name, Expression::int(at))].into()),
            None => self.cone.clone(),
        };
        let axes: Vec<Arc<Axis>> = (self.axes.iter())
            .filter(|(name, _)| held.is_none_or(|(fixed, _)| fixed != **name))
            .map(|(_, axis)| axis.clone())
            .collect();
        let stored = storing_nest(cone.stmts().to_vec(), &axes, self.name, RETURN);
        Ok(operations(&stored)?.pruned(&[])?.told())
    }
}

impl Alone {
    fn computed_with(&self) -> &BTreeMap<Key, usize> {
        self.with.get_or_init(|| computed_with(&self.cone))
    }

    /// What this value reads of the coordinate `at`, which takes the integers from zero to `last`: the digits every
    /// expression of it that reads the coordinate cuts it into, and each of those expressions in them.
    fn read_of(&self, at: Name, last: i64) -> Rc<ReadOf> {
        if let Some(found) = self.read.borrow().get(&(at, last)) {
            return found.clone();
        }
        let reads = |held: &&Expression| held.free_vars().contains(&at);
        let (mut held, mut whole) = (Vec::new(), false);
        for stmt in self.cone.iter_stmts() {
            let own = stmt.own_expressions();
            let before = held.len();
            held.extend(own.iter().filter(reads).cloned());
            whole |= held.len() == before && stmt.deps().contains(&at);
        }
        let found = Rc::new(ReadOf::of(held, whole, at, last));
        self.read.borrow_mut().insert((at, last), found.clone());
        found
    }

    /// The digits of the coordinate `at`, which takes the integers to `last`, that a statement of this value reads,
    /// each by what it is taken by and how many values it takes ([`Alone::read_of`]): the value at an integer is
    /// the value at those digits of it, whatever the others are. A coordinate nothing cuts is one digit.
    pub(super) fn digits_read(&self, at: Name, last: i64) -> Vec<(i64, i64)> {
        let read = self.read_of(at, last);
        match read.cut.is_empty() {
            true => vec![(1, i64::MAX)],
            false => (read.cut.iter())
                .filter(|(.., read)| *read)
                .map(|(_, by, extent, _)| (*by, *extent))
                .collect(),
        }
    }

    /// The integers of `first..=last` at which the coordinate `at` may stand for this value to be `other` there, as
    /// far as their loads say; `None` where the loads say nothing, and every integer is to be asked of the normal
    /// form ([`Alone::told`]).
    ///
    /// Each load of `other` is a load of this value at that integer, so the two read one cell of one buffer at each
    /// of `points`, which give a value to every other coordinate the two read. An entry of an index says so where it
    /// is closed there in both. One of this value that reads a loop of its own says between which cells that loop takes
    /// it, and one of the other says nothing. A load the two hold is the same load in both, and is none of the others. What a subroutine loads is no load of the value that calls it: the
    /// normal form of the operations keeps the calls it is given, so a call is never read as a load.
    pub(super) fn where_loads_allow(
        &self,
        other: &Alone,
        at: Name,
        (first, last): (i64, i64),
        points: &[HashMap<Name, Num>],
    ) -> Option<Vec<i64>> {
        // A value at an integer is simplified there, and computes with nothing more than it does at every integer:
        // no function, reduction or subroutine the other has more of.
        let with = self.computed_with();
        let more = |(held, times): (&Key, &usize)| with.get(held).is_none_or(|ours| ours < times);
        if other.computed_with().iter().any(more) {
            return Some(Vec::new());
        }
        let loads = |value: &Alone| -> HashMap<Name, Place> {
            let mut loads = HashMap::new();
            places_loaded(&value.cone, &mut Vec::new(), &mut loads);
            loads
        };
        let (mut ours, mut theirs) = (loads(self), loads(other));
        // Where no statement of this value but a load reads the coordinate, nothing but the place a load reads
        // changes at an integer of it: every load stays, and the other loads the buffers this one does.
        let reads = |stmt: &Arc<Statement>| {
            let read = |held: &Expression| held.free_vars().contains(&at);
            stmt.deps().contains(&at) || stmt.own_expressions().iter().any(read)
        };
        let loaded = |stmt: &Arc<Statement>| matches!(**stmt, Statement::Load(_));
        let stays = (self.cone.iter_stmts().iter()).all(|stmt| loaded(stmt) || !reads(stmt));
        // The same holds of the place a call names. And where no two reads come to one place at an integer, no value
        // of this one goes: the other then computes with the functions, the reductions and the subroutines it does.
        let called = |stmt: &Arc<Statement>| matches!(**stmt, Statement::Call(_));
        let placed = |stmt: &Arc<Statement>| loaded(stmt) || called(stmt) || !reads(stmt);
        if self.cone.iter_stmts().iter().all(placed)
            && self.computed_with() != other.computed_with()
            && never_one_place(&self.cone, at)
        {
            return Some(Vec::new());
        }
        let buffers = |loads: &HashMap<Name, Place>| -> BTreeSet<Name> {
            loads.values().map(|place| place.buffer).collect()
        };
        if stays && buffers(&ours) != buffers(&theirs) {
            return Some(Vec::new());
        }
        ours.retain(|name, _| theirs.remove(name).is_none());
        let mut theirs: Vec<(Name, Place)> = theirs.into_iter().collect();
        theirs.sort_by_key(|(name, _)| *name);
        // What the loads ask of an integer: from each point and for each load of theirs, that a load of ours reads
        // the cell it reads there.
        let mut asked: Vec<Cell> = Vec::new();
        for point in points {
            // The cells each load of ours reaches from the point, over its own loops and every integer.
            let one = |(name, held): (&Name, &Num)| Some((*name, held.int()?));
            let held: HashMap<Name, i64> = point.iter().filter_map(one).collect();
            let mut from = SimplifyCtx::empty();
            from.ranges = (held.iter())
                .map(|(name, held)| (*name, Interval::new((*held).into(), (*held).into())))
                .collect();
            from.ranges
                .insert(at, Interval::new(first.into(), last.into()));
            let held: HashMap<Name, Expression> = (held.into_iter())
                .map(|(name, held)| (name, Expression::int(held)))
                .collect();
            let mut reached: HashMap<Name, Vec<Option<Interval>>> = HashMap::new();
            for (_, their) in &theirs {
                let cell: Vec<Option<Num>> = (their.index.iter())
                    .map(|entry| entry.eval(point).ok())
                    .collect();
                let mut reaches = |name: &Name, place: &Place| {
                    let reached = reached.entry(*name).or_insert_with(|| place.reached(&from));
                    reached.iter().zip(&cell).all(|(reached, theirs)| {
                        let theirs = theirs.and_then(|cell| cell.int()).map(i128::from);
                        let apart = |(reached, cell): (&Interval, i128)| {
                            cell < reached.lo || reached.hi < cell
                        };
                        !reached.as_ref().zip(theirs).is_some_and(apart)
                    })
                };
                let same = (ours.iter())
                    .filter(|(_, held)| {
                        held.buffer == their.buffer && held.index.len() == cell.len()
                    })
                    .filter(|(name, held)| reaches(name, held))
                    .map(|(_, held)| &held.index);
                let moves =
                    |entries: &&Exprs| entries.iter().any(|entry| entry.free_vars().contains(&at));
                let (moving, still): (Vec<&Exprs>, Vec<&Exprs>) = same.partition(moves);
                // A load of ours that reads no such coordinate is theirs at every integer or at none.
                let is = |entries: &Exprs| {
                    entries.iter().zip(&cell).all(|(entry, theirs)| {
                        let ours = entry.eval(point).ok();
                        ours.is_none() || theirs.is_none() || ours == *theirs
                    })
                };
                if still.into_iter().any(is) {
                    continue;
                }
                asked.push((cell, moving, held.clone()));
            }
        }
        if asked.is_empty() {
            return None;
        }
        // Where every integer is allowed the loads say nothing.
        let read = self.read_of(at, last);
        integers_read(&asked, at, (first, last), &read)
            .filter(|held| (held.len() as i64) <= last - first)
    }
}

/// A cell a load reads, each entry of it a number where it is known, with the loads that may read it, each by its
/// index, which reads one coordinate, and the point they read it from: a number for each other coordinate.
type Cell<'a> = (Vec<Option<Num>>, Vec<&'a Exprs>, HashMap<Name, Expression>);

/// The integers of `first..=last` the coordinate `at` takes at which every cell of `asked` is read by one of its
/// loads: each entry of the load is the entry of the cell beside it there, and one that is not known says nothing.
/// The entries are read with the coordinate in its digits, as `read` holds them, and a digit is tried at each value
/// it takes while every cell has a load left that the digits set do not rule out. So a coordinate that is a whole
/// nest is asked at the cells its digits leave and not at each of its own. A digit no statement of the value reads
/// is set at zero: the integers it tells apart are one to the value, and the least of them stands for all. `None`
/// where a digit takes more values than are tried one by one.
fn integers_read(
    asked: &[Cell],
    at: Name,
    (first, last): (i64, i64),
    read: &ReadOf,
) -> Option<Vec<i64>> {
    const FEW: i64 = 1 << 10;
    const MOST: i64 = 1 << 23;
    // A digit by what it is taken by and the values it takes.
    type Digit = (Name, i64, (i64, i64));
    // An entry of a load: the load, the digits left to set when every one it reads is set, what it holds and the
    // number it is asked to be.
    type Entry = (usize, usize, Expression, Num);
    fn tried(
        digits: &[Digit],
        entries: &[Entry],
        asked: &[std::ops::Range<usize>],
        gone: &[bool],
        value: i64,
        there: &mut HashMap<Name, Num>,
        out: &mut Vec<i64>,
    ) {
        let mut gone = gone.to_vec();
        for (load, after, entry, cell) in entries {
            let other = |ours: Num| ours != *cell;
            if *after == digits.len() && !gone[*load] && entry.eval(there).is_ok_and(other) {
                gone[*load] = true;
            }
        }
        if asked
            .iter()
            .any(|loads| loads.clone().all(|load| gone[load]))
        {
            return;
        }
        let Some(((name, by, (first, last)), set)) = digits.split_last() else {
            return out.push(value);
        };
        for digit in *first..=*last {
            there.insert(*name, Num::Int(digit));
            tried(set, entries, asked, &gone, value + digit * by, there, out);
        }
    }
    // A coordinate of few values is tried whole, which costs less than its digits; so is one nothing cuts. A loop
    // that starts past zero has the digits of the one that starts there, and fewer of the integers: every digit of
    // it is tried, since the least integer of a digit that is set at zero may be one the loop does not take.
    let whole = last - first < FEW || read.cut.is_empty() || first < 0;
    let digits: Vec<Digit> = match whole {
        true => vec![(at, 1, (first, last))],
        false => (read.cut.iter())
            .map(|(name, by, extent, read)| match *read || first > 0 {
                true => (*name, *by, (0, extent - 1)),
                false => (*name, *by, (0, 0)),
            })
            .collect(),
    };
    if (digits.iter()).any(|(.., (first, last))| last - first >= MOST) {
        return None;
    }
    // Every entry of every load, from the point of its cell, with the load it is of and the entry of the cell beside
    // it; the loads are counted through the cells.
    let (mut held, mut of, mut cells, mut loads) = (Vec::new(), Vec::new(), Vec::new(), 0);
    for (cell, reading, point) in asked {
        cells.push(loads..loads + reading.len());
        for entries in reading {
            let spelled = |entry: &Expression| match whole {
                true => entry.substitute(point),
                false => read.held.get(entry).unwrap_or(entry).substitute(point),
            };
            held.extend(entries.iter().map(spelled));
            of.extend(cell.iter().map(|cell| (loads, cell)));
            loads += 1;
        }
    }
    // The digits are set from the last of them, so an entry waits for the first one it reads.
    let after = |entry: &Expression| {
        let names = entry.free_vars();
        let first = digits.iter().position(|(name, ..)| names.contains(name));
        first.unwrap_or(digits.len())
    };
    let entries: Vec<Entry> = (held.iter().zip(of))
        .filter_map(|(entry, (load, cell))| Some((load, after(entry), entry.clone(), (*cell)?)))
        .collect();
    let mut out = Vec::new();
    let (gone, mut there) = (vec![false; loads], HashMap::new());
    tried(&digits, &entries, &cells, &gone, 0, &mut there, &mut out);
    out.retain(|integer| (first..=last).contains(integer));
    Some(out)
}

/// What the statements of `cone` compute with that the normal form spells one way wherever it stands, each as often as
/// it does: the functions, the reductions, and the subroutines they call. A sum, a product or a choice has more
/// spellings than one, and is none of these.
fn computed_with(cone: &Body) -> BTreeMap<Key, usize> {
    fn functions(value: &Expression, out: &mut Vec<Key>) {
        if let Expr::Apply(op, _) = &**value
            && op.known().is_none_or(|op| op.infix().is_none())
            && !matches!(op.known(), Some(Operation::Negative | Operation::Where))
        {
            out.push(Key::str(op.name()));
        }
        value.each_child(&mut |child| functions(child, out));
    }
    let mut held = Vec::new();
    for stmt in cone.iter_stmts() {
        match &*stmt {
            Statement::Assign(assign) => functions(&assign.value, &mut held),
            Statement::Accum(accum) => {
                held.push(Key::tuple([Key::None, Key::str(accum.op.name())]));
            }
            // The operations of a kernel give a recurrence the cells its reads leave.
            Statement::Call(call) if !call.target.is_recurrence() => {
                held.push(Key::Num(call.target.number()));
            }
            _ => {}
        }
    }
    let mut out = BTreeMap::new();
    for with in held {
        *out.entry(with).or_insert(0) += 1;
    }
    out
}

/// Whether no two loads of one buffer in `cone`, and no two calls of one subroutine, come to one place at an integer
/// of `at` that are two places now: of the two, an entry that does not read `at` is another at each, or reads a loop
/// of the value at one alone.
fn never_one_place(cone: &Body, at: Name) -> bool {
    type Read = (Key, Exprs);
    fn reads(body: &Body, own: &mut Vec<Name>, out: &mut Vec<Read>) {
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Load(load) => out.push((Key::Str(load.input), load.index.clone())),
                Statement::Call(call) => {
                    out.push((Key::Num(call.target.number()), call.args.clone()));
                }
                _ => {}
            }
            own.extend(stmt.binds_axes());
            for inner in stmt.nested() {
                reads(&inner, own, out);
            }
        }
    }
    let (mut own, mut held) = (Vec::new(), Vec::new());
    reads(cone, &mut own, &mut held);
    let moves = |entry: &Expression| entry.free_vars().contains(&at);
    let loops = |entry: &Expression| entry.free_vars().iter().any(|name| own.contains(name));
    let apart = |one: &Exprs, other: &Exprs| {
        one.iter().zip(other.iter()).any(|(one, other)| {
            loops(one) != loops(other) || !moves(one) && !moves(other) && one != other
        })
    };
    held.iter().enumerate().all(|(place, (what, one))| {
        let mut others = held[place + 1..].iter();
        let same = |other: &&Read| other.0 == *what;
        others.by_ref().filter(same).all(|(_, other)| {
            let moving = one.iter().chain(other.iter()).any(moves);
            !moving || apart(one, other)
        })
    })
}

/// Where a value loads a buffer: the entries of the index, and the loops of the value around the load.
struct Place {
    buffer: Name,
    index: Exprs,
    loops: Vec<Arc<Statement>>,
}

impl Place {
    /// The least and the greatest cell each entry that reads a loop of the value takes, under the ranges `from` of
    /// the coordinates around it; `None` for one that reads none, or has no known range.
    fn reached(&self, from: &SimplifyCtx) -> Vec<Option<Interval>> {
        let own: Vec<Name> = self.loops.iter().flat_map(|l| l.binds_axes()).collect();
        let reads = |entry: &&Expression| entry.free_vars().iter().any(|name| own.contains(name));
        if !self.index.iter().any(|entry| reads(&entry)) {
            return vec![None; self.index.len()];
        }
        let within = (self.loops.iter()).fold(from.clone(), |ctx, stmt| inner_ctx(&ctx, stmt));
        let entries = self.index.iter();
        entries
            .map(|entry| Some(entry).filter(reads)?.range(&within))
            .collect()
    }
}

/// Where the statements of `body` load, each by the first name it gives; `loops` are the ones around the body.
fn places_loaded(body: &Body, loops: &mut Vec<Arc<Statement>>, out: &mut HashMap<Name, Place>) {
    for stmt in body.stmts() {
        if let Statement::Load(load) = &**stmt {
            let place = Place {
                buffer: load.input,
                index: load.index.clone(),
                loops: loops.clone(),
            };
            out.extend(load.names.first().map(|name| (*name, place)));
        }
        loops.push(stmt.clone());
        for inner in stmt.nested() {
            places_loaded(&inner, loops, out);
        }
        loops.pop();
    }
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
    /// What the cone passes at each place of a buffer it loads at the outside alone ([`Abstraction::places`]).
    places: Vec<Passed>,
    /// The values of the cone that are a constant.
    constants: HashSet<Name>,
    /// The expressions of the scope in the one spelling of a sum, each spelled once for every value that reads it.
    spelled: &'a RefCell<HashMap<Expression, Expression>>,
}

/// An expression of the coordinates outside a cone that the cone reads: an argument of it.
#[derive(Clone)]
pub(super) struct Passed {
    pub(super) value: Expression,
    /// Whether the cone reads it only as the bound of a test, and at no place of a buffer.
    pub(super) tested: bool,
    /// Where the cone holds it, where it is a place: the load that reads there and which entry of its index.
    at: Option<(Name, usize)>,
}

impl Abstraction<'_> {
    fn outside(&self, name: &Name) -> bool {
        self.outside.contains(name) && !self.own.contains(name)
    }

    /// `expression`, which reads the outside alone, in the one spelling of a sum ([`summed`]).
    fn summed(&self, expression: &Expression) -> Expression {
        let spelled = self.spelled.borrow().get(expression).cloned();
        spelled.unwrap_or_else(|| {
            let sum = summed(expression, self.ctx);
            (self.spelled.borrow_mut()).insert(expression.clone(), sum.clone());
            sum
        })
    }

    /// The argument `expression` is, in the one spelling of a sum; `tested` where it is read as the bound of a test.
    fn param(&mut self, expression: &Expression, tested: bool) -> Expression {
        let value = self.summed(expression);
        let held = |held: &Passed| held.value == value;
        let position = self.params.iter().position(held).unwrap_or_else(|| {
            let at = None;
            self.params.push(Passed { value, tested, at });
            self.params.len() - 1
        });
        self.params[position].tested &= tested;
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
            return self.param(expression, false);
        }
        let test = expression.operation().is_some_and(|(op, _)| {
            op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        });
        let index = ExprClass::Index.check(expression).is_ok();
        if !self.whole || !index || test {
            return expression.map_children(&mut |child| self.lift(child));
        }
        if free.iter().all(|name| self.outside(name)) {
            return self.param(expression, false);
        }
        if let Some((anchor, own)) = affine_form(expression, &|name| !self.outside(&name))
            && !own.is_empty()
            && anchor.free_vars().iter().any(|name| self.outside(name))
        {
            return own
                .into_iter()
                .fold(self.param(&anchor, false), |sum, (name, coefficient)| {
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

    /// `stmt` with each place it loads a buffer at the outside alone marked: an integer at a node of its own, told
    /// by the load and the entry it stands at. A place is no argument yet. It stands among the integers of the cone, so
    /// a row read at 7 and a row read at a coordinate are one value at two places, and a value that reads two buffers
    /// at one row is the value at any two rows. Which places are arguments, and what they are of each other, is said
    /// for all the values of the way at once ([`at_their_places`], [`solve`]).
    fn places(&mut self, stmt: &Arc<Statement>) -> Arc<Statement> {
        let Statement::Load(load) = &**stmt else {
            return stmt.clone();
        };
        if !self.whole {
            return stmt.clone();
        }
        let mut index = Vec::with_capacity(load.index.len());
        for place in load.index.iter() {
            let read = place.free_vars();
            let outside = !read.is_empty() && read.iter().all(|name| self.outside(name));
            index.push(match outside {
                true => {
                    let value = self.summed(place);
                    self.places.push(Passed {
                        value,
                        tested: false,
                        at: Some((load.names[0], index.len())),
                    });
                    Expression::int(0)
                }
                false => place.clone(),
            });
        }
        Arc::new(Statement::Load(Load {
            index: index.into(),
            ..load.clone()
        }))
    }

    /// `stmt`, a choice of two under a test of integers, read by the bound it is: `e < 0` for the one sum `e` of what
    /// the test compares, so the choice is told by how far apart those are. The normal form spells a test by what the
    /// ranges of its place leave of it, an equality where a bound holds or fails at one point alone, with the sides
    /// of the choice turned, and a coordinate both sides read is gone from it. Two places of one choice spell it two
    /// ways, and the bound is what they share. Of its two readings the one that puts a constant side last is taken,
    /// and of two sides that are both constants or neither, the one an equality holds for. The bound is an argument
    /// of its own, which reads no buffer: what it is of the others is the solved table's to say ([`solve`]).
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
        if !self.whole || !other.select.is_truthy() || !tests {
            return stmt.clone();
        }
        let less = |one: &Expression, other: &Expression, more: i64| {
            let apart = Expression::binary(Operation::Subtract, one.clone(), other.clone());
            let apart = Expression::binary(Operation::Add, apart, Expression::int(more));
            self.summed(&apart)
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
        let bound = Expression::binary(
            Operation::Less,
            self.param(&apart, true),
            Expression::int(0),
        );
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
    Vec<Passed>,
    HashMap<Name, Arc<Axis>>,
    SimplifyCtx,
    Vec<Name>,
    Scope,
);

/// The scope of a body a value stands in: the innermost loop around it, by the object it is, or the body itself.
type Scope = Option<usize>;

/// The expressions of one scope in the one spelling of a sum ([`Abstraction::summed`]).
type Spelled = Rc<RefCell<HashMap<Expression, Expression>>>;

/// The value `name` of `body`, its cone over arguments, what each argument is of the coordinates around the value (a
/// whole expression or, with `whole` off, one coordinate), those coordinates with their ranges, the coordinates of the
/// loops around it from the outermost, and the scope it stands in; `None` where it is no subroutine. `spelled` holds
/// what the other values of the body spelled.
fn opened(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    whole: bool,
    step: bool,
    spelled: &RefCell<HashMap<Scope, Spelled>>,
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
    let scope = loops.last().map(|stmt| Arc::as_ptr(stmt) as usize);
    let spelled = spelled.borrow_mut().entry(scope).or_default().clone();
    let mut abstraction = Abstraction {
        outside: &outside,
        ctx: &ctx,
        own: Vec::new(),
        whole,
        params: Vec::new(),
        places: Vec::new(),
        spelled: &spelled,
        constants: (cone.iter_stmts().iter())
            .filter_map(|stmt| match &**stmt {
                Statement::Let(held) if held.value.as_literal().is_some() => Some(held.name),
                _ => None,
            })
            .collect(),
    };
    let cone = abstraction.scope(&cone);
    Ok(Some((
        cone,
        abstraction.params,
        abstraction.places,
        axes,
        ctx,
        nest,
        scope,
    )))
}

/// The expressions a value passes, each with whether it is only the bound of a test.
type Asked = Vec<(Expression, bool)>;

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
    /// The cones read so far ([`Reading`]).
    read: RefCell<HashMap<(MemoKey, Name, Marked), Arc<Reading>>>,
    /// What each expression is to the values of a scope, as far as it was asked ([`ScopeRoles`]).
    roles: RefCell<HashMap<Scope, ScopeRoles>>,
    spelled: RefCell<HashMap<Scope, Spelled>>,
    /// The loops that repeat a value of a scope through the expressions it passes, by those.
    through: RefCell<HashMap<(Scope, Asked), Vec<Name>>>,
}

/// What the expressions the values of one scope read are to them ([`role`]). A value read in two others is one
/// statement of the scope over the same expressions in both, so what an expression is to it is said once: each
/// statement is numbered once with every coordinate alike, and once for each expression it is computed from.
#[derive(Default)]
struct ScopeRoles {
    /// The values with every expression alike.
    alike: HashMap<Name, Value>,
    /// Per expression, the values computed from it with that one told from the others.
    singled: HashMap<Expression, HashMap<Name, Value>>,
}

impl ScopeRoles {
    /// What each argument `asked` of the value `name` is to it: what [`role`] says of each. The value is computed by
    /// `cone` over `count` arguments, and each one asked for is told by its place among them and the expression it is.
    fn of(
        &mut self,
        cone: &Body,
        name: Name,
        count: usize,
        asked: &[(usize, &Expression)],
    ) -> Result<Vec<Option<Value>>> {
        if let Some(roles) = self.shared(cone, name, count, asked) {
            return Ok(roles);
        }
        let stated: Vec<Name> = (0..count).map(argument).collect();
        let alone = |place| role(cone, Some(name), &stated, place, &[], &|_| Key::None);
        asked.iter().map(|(place, _)| alone(*place)).collect()
    }

    /// [`ScopeRoles::of`] by the statements of the scope; `None` where one of the cone is not read alone.
    fn shared(
        &mut self,
        cone: &Body,
        name: Name,
        count: usize,
        asked: &[(usize, &Expression)],
    ) -> Option<Vec<Option<Value>>> {
        if !read_alone(cone) {
            return None;
        }
        let stated: Vec<Name> = (0..count).map(argument).collect();
        let mut types = known_types(cone, &stated);
        let [own, rest] = SINGLED.map(Name::from);
        types.extend([(own, DType::I32), (rest, DType::I32)]);
        // What each statement gives the ones after it, and what it reads of the ones ahead.
        let gives = |stmt: &Arc<Statement>| match &**stmt {
            Statement::Loop(l) => l.body.escaping_states().into_iter().collect(),
            _ => stmt.defines(),
        };
        let reads: Vec<(Vec<Name>, Vec<Name>)> = (cone.stmts().iter())
            .map(|stmt| (gives(stmt), free_names(stmt)))
            .collect();
        // The values of `stmts`, with the argument `singled` told from the others.
        let numbered =
            |stmts: Body, singled: Option<usize>, held: &dyn Fn(&Name) -> Option<Value>| {
                let ahead = stmts.free().iter();
                let ahead = ahead.filter_map(|name| Some((*name, held(name)?)));
                let stands = stated.iter().enumerate().map(|(at, name)| {
                    let stands = if singled == Some(at) { own } else { rest };
                    (*name, Expression::var(&stands))
                });
                let stmts = stmts.substitute(&stands.collect());
                singled_values(&stmts, &types, &ahead.collect())
            };
        let lacks = |held: &HashMap<Name, Value>, place: usize| {
            (reads[place].0.iter()).any(|name| !held.contains_key(name))
        };
        let new = (cone.stmts().iter().enumerate()).filter(|(place, _)| lacks(&self.alike, *place));
        let new: Vec<Arc<Statement>> = new.map(|(_, stmt)| stmt.clone()).collect();
        if !new.is_empty() {
            let alike = numbered(Body::new(new), None, &|name| self.alike.get(name).cloned())?;
            self.alike.extend(alike);
        }
        let alike = &self.alike;
        let mut roles = Vec::with_capacity(asked.len());
        for (at, of) in asked.iter().copied() {
            let held = self.singled.entry(of.clone()).or_default();
            // The statements computed from the argument, in the order they stand.
            let mut from: HashSet<Name> = [stated[at]].into();
            let mut new = Vec::new();
            for (place, stmt) in cone.stmts().iter().enumerate() {
                let (gives, reads) = &reads[place];
                if reads.iter().any(|name| from.contains(name)) {
                    if lacks(held, place) {
                        new.extend(computed_from(stmt, &mut from));
                    }
                    from.extend(gives);
                }
            }
            if !new.is_empty() {
                let ahead = |name: &Name| {
                    let read = from.contains(name).then(|| held.get(name)).flatten();
                    read.or_else(|| alike.get(name)).cloned()
                };
                let made = numbered(Body::new(new), Some(at), &ahead)?;
                held.extend(made);
            }
            roles.push(held.get(&name).cloned());
        }
        Some(roles)
    }
}

/// `stmt` without the statements inside it that are computed from none of the names `from`, which gains the values the
/// others define; `None` where nothing is left. A loop that stays keeps every reduction it folds.
fn computed_from(stmt: &Arc<Statement>, from: &mut HashSet<Name>) -> Option<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        let read = free_names(stmt).iter().any(|name| from.contains(name));
        if read {
            from.extend(stmt.defines());
        }
        return (read || matches!(**stmt, Statement::Accum(_))).then(|| stmt.clone());
    };
    // Whether anything in the loop is computed from them is said by what it reads, so a loop that is left whole is
    // not walked. One that goes on with a sum around it is part of that sum's loop.
    if l.seed && !free_names(stmt).iter().any(|name| from.contains(name)) {
        return None;
    }
    // A reduction is told by how the loops it folds over walk, so one that walks as far as a name says stays whole.
    let walks = |held: &Expression| held.free_vars().iter().any(|name| from.contains(name));
    if stmt.own_expressions().iter().any(walks) {
        from.extend(l.body.defined());
        return Some(stmt.clone());
    }
    let kept = l.body.stmts().iter();
    let kept = kept.filter_map(|stmt| computed_from(stmt, from)).collect();
    Some(with_bodies(stmt, vec![l.body.rebuilt(kept)]))
}

/// Whether what each statement of `cone` computes is said by it and the values it reads: every accumulator is updated
/// at one place, starts from nothing the cone says, and nothing in the cone is under a condition.
fn read_alone(cone: &Body) -> bool {
    let mut updated = HashSet::new();
    cone.iter_stmts().iter().all(|stmt| match &**stmt {
        Statement::Accum(accum) => {
            accum.base.as_ref().is_none_or(|base| *base == accum.name) && updated.insert(accum.name)
        }
        Statement::Load(_)
        | Statement::Let(_)
        | Statement::Assign(_)
        | Statement::Select(_)
        | Statement::Call(_)
        | Statement::Recur(_)
        | Statement::Loop(_) => true,
        _ => false,
    })
}

/// Where a cone holds each place it reads at the coordinates outside it: the load and which entry of its index.
type Marked = Vec<Option<(Name, usize)>>;

/// A cone as every value that is it reads it. One value at many places is one cone once its statements are named in
/// the order they stand, so the cone is read once, and each value takes the reading to its own place.
struct Reading {
    /// The arguments in the order of their roles, by where the cone stated each.
    order: Vec<usize>,
    /// The cone over its arguments in that order, each node its own.
    cone: Body,
    marks: HashMap<usize, usize>,
    read: Arc<[OnceLock<Option<ReadApart>>; 2]>,
}

impl Reading {
    /// `cone`, over as many arguments as `roles` says a role of, which holds the places `marked`.
    fn of(cone: &Body, roles: &[Option<Value>], marked: &Marked) -> Reading {
        let count = roles.len();
        // The arguments in the order of what each is to the value. The order the cone states them in follows where
        // its statements stand and how its operands were ranked in the kernel, which is no part of the value.
        let stated: Vec<Name> = (0..count).map(argument).collect();
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|place| &roles[*place]);
        let renamed = order.iter().enumerate();
        let renamed = renamed.map(|(new, old)| (stated[*old], Expression::var(&stated[new])));
        // Each node of the cone its own, so an integer of it is one place ([`Site::way`]), and a place is its node.
        let cone = unshared(&cone.substitute(&renamed.collect()));
        let mut marks = HashMap::new();
        cone.walk(&mut |here| {
            if let Statement::Load(load) = &**here.stmt() {
                for (entry, held) in load.index.iter().enumerate() {
                    let stands =
                        |place: &Option<(Name, usize)>| *place == Some((load.names[0], entry));
                    if let Some(at) = marked.iter().position(stands) {
                        marks.insert(Arc::as_ptr(&held.0) as usize, at);
                    }
                }
            }
        });
        Reading {
            order,
            cone,
            marks,
            read: Arc::default(),
        }
    }
}

impl<'a> Sites<'a> {
    pub(super) fn of(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: false,
            walked: true,
            read: RefCell::default(),
            roles: RefCell::default(),
            spelled: RefCell::default(),
            through: RefCell::default(),
        }
    }

    /// The values of `body`, the body of a subroutine over `around`.
    pub(super) fn of_subroutine(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: false,
            walked: false,
            read: RefCell::default(),
            roles: RefCell::default(),
            spelled: RefCell::default(),
            through: RefCell::default(),
        }
    }

    /// The values of `body`, the step of a recurrence over `around`.
    pub(super) fn of_step(body: &'a Body, around: &'a [Arc<Axis>]) -> Sites<'a> {
        Sites {
            body,
            around,
            step: true,
            walked: true,
            read: RefCell::default(),
            roles: RefCell::default(),
            spelled: RefCell::default(),
            through: RefCell::default(),
        }
    }

    /// What each argument of the value `name` of `scope` is to it, `cone` over `passed` ([`role`]); one argument
    /// alone needs no role.
    fn roles_of(
        &self,
        cone: &Body,
        name: Name,
        passed: &[Passed],
        scope: Scope,
    ) -> Result<Vec<Option<Value>>> {
        if passed.len() < 2 {
            return Ok(vec![None; passed.len()]);
        }
        let mut roles = self.roles.borrow_mut();
        let asked: Vec<(usize, &Expression)> = (passed.iter().enumerate())
            .map(|(place, held)| (place, &held.value))
            .collect();
        (roles.entry(scope).or_default()).of(cone, name, passed.len(), &asked)
    }

    /// The value `name` as a site; `None` where it is no subroutine ([`outline_value`]).
    pub(super) fn at(&self, name: Name) -> Result<Option<Site>> {
        let opened = opened(self.body, name, self.around, true, self.step, &self.spelled)?;
        let Some((cone, passed, placed, axes, ctx, nest, scope)) = opened else {
            return Ok(None);
        };
        // The cone under the names its statements take in the order they stand, which every copy of the value shares.
        let named = rename_ssa_sequential(&cone);
        let (given, taken) = (cone.iter_stmts(), named.iter_stmts());
        let to: HashMap<Name, Name> = (given.iter().zip(&taken))
            .flat_map(|(given, taken)| given.defines().into_iter().zip(taken.defines()))
            .collect();
        let marked: Marked = (placed.iter())
            .map(|held| held.at.map(|(load, entry)| (to[&load], entry)))
            .collect();
        let key = (MemoKey(named.clone()), to[&name], marked);
        let held = self.read.borrow().get(&key).cloned();
        let shared = match held {
            Some(shared) => shared,
            None => {
                let roles = self.roles_of(&cone, name, &passed, scope)?;
                let shared = Arc::new(Reading::of(&named, &roles, &key.2));
                self.read.borrow_mut().insert(key.clone(), shared.clone());
                shared
            }
        };
        let passed: Vec<Passed> = (shared.order.iter())
            .map(|old| passed[*old].clone())
            .collect();
        let Some((arguments, parameters)) = made_of(&passed, &axes, &ctx) else {
            return Ok(None);
        };
        let Some((_, places)) = made_of(&placed, &axes, &ctx) else {
            return Ok(None);
        };
        // A loop that none of the value's arguments read, around one they do read, walks it again at every trip: its
        // call stands in the innermost loop it reads, which placement cannot move out of the other.
        let read = |name: &Name| {
            (passed.iter().chain(&placed)).any(|held| held.value.free_vars().contains(name))
        };
        let innermost = nest.iter().rposition(read).unwrap_or(0);
        // The cells of a step are no loops one inside another: the order they stand in is the recurrence's to
        // choose, and a cell a value of the step does not read repeats it wherever it stands among the others.
        let cell = |place: usize| self.step && place < self.around.len() && nest.iter().any(read);
        let loops = match self.walked {
            true => 0,
            false => self.around.len(),
        };
        // So do the loops a value reads where the box of its parameters holds fewer cells than they have trips: it
        // reads them through a quotient, a choice or a sum that takes fewer values, and is computed again where
        // those come round. The box is the solved table's of this one value. A loop a parameter is, alone and
        // whole, repeats nothing.
        let walked: &[Name] = &nest[loops.min(nest.len())..];
        // A value that loads a buffer the body stores is another value each time the buffer has been stored: the
        // same row read at two trips is two contents, and no loop repeats it, whatever the value passes.
        let stored = &self.body.buffers().1;
        let mut settled = true;
        cone.walk(&mut |here| {
            if let Statement::Load(load) = &**here.stmt() {
                settled &= !stored.contains(&load.input);
            }
        });
        let through = || -> Option<Vec<Name>> {
            let held: Vec<&Passed> = passed.iter().chain(&placed).collect();
            let table: Vec<Expression> = held.iter().map(|held| held.value.clone()).collect();
            // A value that takes other arguments at every cell of the loops it reads is repeated by none of them:
            // whatever its box is, it holds a cell for each.
            if apart_at_every_cell(&table, walked, &ctx) {
                return Some(Vec::new());
            }
            let found = solve(&[table], &[&ctx], &|hole| held[hole].tested)?;
            let reads = |passes: &Expression| -> Vec<Name> {
                let read = passes.free_vars().into_iter();
                read.filter(|name| walked.contains(name)).collect()
            };
            let moving: Vec<(usize, Vec<Name>)> = (found.passed[0].iter().enumerate())
                .map(|(param, passes)| (param, reads(passes)))
                .filter(|(_, read)| !read.is_empty())
                .collect();
            let cells: std::collections::BTreeSet<Name> =
                moving.iter().flat_map(|(_, read)| read.clone()).collect();
            let taken = (moving.iter()).try_fold(1u128, |taken, (param, _)| {
                taken.checked_mul(found.sides[*param])
            })?;
            let trips = cells.iter().try_fold(1u128, |trips, name| {
                let range = ctx.ranges.get(name)?;
                trips.checked_mul(u128::try_from(range.hi - range.lo + 1).ok()?)
            })?;
            // A parameter that is one coordinate, each of its values once.
            let is = |passes: &Expression, name: &Name| {
                let whole = Affine::of(passes, &|read| read == *name);
                passes.free_vars() == [*name]
                    && whole.is_some_and(|whole| whole.terms.get(name).is_some_and(|by| *by != 0))
            };
            let kept = |name: &Name| found.passed[0].iter().any(|passes| is(passes, name));
            Some(match taken < trips {
                true => cells.into_iter().filter(|name| !kept(name)).collect(),
                false => Vec::new(),
            })
        };
        // The box is what these expressions are over the loops of the scope: values that pass the same ask it once.
        let held = passed.iter().chain(&placed);
        let held = held.map(|held| (held.value.clone(), held.tested));
        let asked = (scope, held.collect());
        let known = self.through.borrow().get(&asked).cloned();
        let through = known.unwrap_or_else(|| {
            let through = through().unwrap_or_default();
            (self.through.borrow_mut()).insert(asked, through.clone());
            through
        });
        let repeats = |(place, name): &(usize, &Name)| {
            let unread = (*place < innermost || cell(*place)) && !read(name);
            settled && (unread || through.contains(name))
        };
        let repeated: Vec<Name> = (nest.iter().enumerate().skip(loops))
            .filter(repeats)
            .map(|(_, name)| *name)
            .collect();
        Ok(Some(Site {
            name,
            cone: shared.cone.clone(),
            result: key.1,
            arguments,
            parameters,
            ctx,
            repeated,
            places,
            marks: shared.marks.clone(),
            ranked: vec![true; passed.len()],
            computes: cone.defined().iter().copied().collect(),
            read: shared.read.clone(),
        }))
    }
}

/// Whether the expressions `held` take another tuple of values at every cell of the loops of `walked` they read, a
/// name those loops do not bind at the least value of its range. It is asked cell by cell, and only of many
/// expressions over few cells, where the search for a box ([`solve`]) is slow to say the same: `false` where it is
/// not asked, or a name has no range.
fn apart_at_every_cell(held: &[Expression], walked: &[Name], ctx: &SimplifyCtx) -> bool {
    const FEWEST: usize = 8;
    const MOST_CELLS: i128 = 4096;
    let mut distinct: Vec<&Expression> = Vec::new();
    for value in held {
        if !distinct.contains(&value) {
            distinct.push(value);
        }
    }
    if distinct.len() < FEWEST {
        return false;
    }
    let names: BTreeSet<Name> = distinct.iter().flat_map(|held| held.free_vars()).collect();
    let span = |name: &Name| -> Option<(i64, i64)> {
        let range = ctx.ranges.get(name)?;
        Some((i64::try_from(range.lo).ok()?, i64::try_from(range.hi).ok()?))
    };
    let Some(spans) = names.iter().map(span).collect::<Option<Vec<_>>>() else {
        return false;
    };
    let cells: Vec<usize> = (0..spans.len())
        .filter(|at| walked.contains(names.iter().nth(*at).unwrap()))
        .collect();
    let trips = cells.iter().try_fold(1i128, |trips, at| {
        trips.checked_mul(i128::from(spans[*at].1) - i128::from(spans[*at].0) + 1)
    });
    if !trips.is_some_and(|trips| trips <= MOST_CELLS) {
        return false;
    }
    // The host evaluates no negation, and an integer's is nought less it.
    let less = |held: Expression| match &*held {
        Expr::Apply(ElementwiseOp::Known(Operation::Negative), of) if of.len() == 1 => {
            Expression::binary(Operation::Subtract, Expression::int(0), of[0].clone())
        }
        _ => held,
    };
    let distinct: Vec<Expression> = (distinct.iter())
        .map(|held| held.rebuild(&mut |part| less(part)))
        .collect();
    let mut at: Vec<i64> = spans.iter().map(|(least, _)| *least).collect();
    let mut seen: HashSet<Vec<crate::expr::Num>> = HashSet::new();
    loop {
        let env: HashMap<Name, crate::expr::Num> = (names.iter().zip(&at))
            .map(|(name, value)| (*name, crate::expr::Num::Int(*value)))
            .collect();
        let taken: Result<Vec<_>> = distinct.iter().map(|held| held.eval(&env)).collect();
        if !taken.is_ok_and(|taken| seen.insert(taken)) {
            return false;
        }
        // The next cell: the first loop that has a trip left takes it, and those before it start again.
        let Some(next) = cells.iter().find(|cell| at[**cell] < spans[**cell].1) else {
            return true;
        };
        for cell in cells.iter().take_while(|cell| *cell != next) {
            at[*cell] = spans[*cell].0;
        }
        at[*next] += 1;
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
/// parameter of the way is made of them, and what each site passes. They are the solution of one table ([`solve`]):
/// what each site holds at each parameter of the way is a row of numbers over its own coordinates, the parameters of
/// the subroutine are the arguments and the digits of them with the smallest box, and each site passes the expressions
/// of its own coordinates those are there. The parameters stand in the order of what each is to the value ([`role`]),
/// then by what each stands over.
#[allow(clippy::type_complexity)]
fn parameters_of(
    sites: &[&Site],
) -> Result<(Vec<Dim>, HashMap<Name, Expression>, Vec<Vec<Expression>>)> {
    let first = sites[0];
    let mut table: Vec<Vec<Expression>> = (sites.iter())
        .map(|site| {
            site.parameters
                .iter()
                .map(|held| held.value().clone())
                .collect()
        })
        .collect();
    let ranges: Vec<&SimplifyCtx> = sites.iter().map(|site| &site.ctx).collect();
    // A site reads no parameter without a range ([`made_of`]), so the table has an answer.
    let unsolved =
        || Error::Value("the parameters of a subroutine take no range a kernel has".into());
    // The bound of a test reads no buffer, so the body computes it from the others wherever the box takes it.
    let tested = |hole: usize| sites.iter().all(|site| site.parameters[hole].tested());
    // A value that is the same with two of its operands changed over is each site's either way round. Each site
    // after the first is read the way that leaves the fewest parameters, then the least box, with the sites ahead
    // of it as they were read: which operand a site wrote first is no part of the value.
    let ways = turned(first)?;
    for place in (1..table.len()).filter(|_| !ways.is_empty()) {
        let box_of = |table: &[Vec<Expression>]| {
            let found = solve(&table[..=place], &ranges[..=place], &tested);
            found.map_or((usize::MAX, u128::MAX), |found| {
                (found.sides.len(), found.sides.iter().product())
            })
        };
        let stated = table[place].clone();
        let mut least = (box_of(&table), stated.clone());
        for way in &ways {
            table[place] = way.iter().map(|at| stated[*at].clone()).collect();
            let held = box_of(&table);
            if held < least.0 {
                least = (held, table[place].clone());
            }
        }
        table[place] = least.1;
    }
    let found = solve(&table, &ranges, &tested).ok_or_else(unsolved)?;
    let (stands, passed) = (found.stands, found.passed);
    let sides: Vec<i64> = (found.sides.iter())
        .map(|side| i64::try_from(*side).map_err(|_| unsolved()))
        .collect::<Result<_>>()?;
    // A parameter every site passes a coordinate of one axis of symbolic extent for stands over that axis.
    let over_axis = |at: usize| -> Dim {
        let axis = |(held, site): (&Vec<Expression>, &&Site)| {
            let own = site.parameters.iter().filter_map(Parameter::axis);
            let own = own.filter(|(_, value)| **value == summed(&held[at], &site.ctx));
            own.map(|(extent, _)| extent.clone()).next()
        };
        let read: Option<Vec<Dim>> = passed.iter().zip(sites).map(axis).collect();
        match read.as_deref() {
            Some([first, rest @ ..]) if rest.iter().all(|other| other == first) => first.clone(),
            _ => Dim::static_(sides[at]),
        }
    };
    let extents: Vec<Dim> = (0..sides.len()).map(over_axis).collect();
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
            let sum = Affine::of(&stands[&parameter(place)], &|name| name == names[at])?;
            let more = (sum.terms.get(&names[at]) == Some(&1)).then_some(sum.constant)?;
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
            (known && !held.free_vars().is_empty()).then(|| (argument(place), held.substitute(&of)))
        })
        .collect();
    let cone = first.cone.substitute(&computed);
    let stated: Vec<Name> = (0..count).map(argument).collect();
    // Arguments that are one expression of the parameters are one argument: what it is to the value is read once,
    // with every place it stands at. One that reads no parameter places none, and is not read.
    let mut alike: Vec<(String, Vec<usize>)> = Vec::new();
    for place in (0..count).filter(|place| first.ranked[*place]) {
        let held = stands[&parameter(place)].text();
        match alike.iter_mut().find(|(other, _)| *other == held) {
            Some((_, places)) => places.push(place),
            None => alike.push((held, vec![place])),
        }
    }
    let mut one: HashMap<Name, Expression> = HashMap::new();
    for (_, places) in &alike {
        let first = Expression::var(&stated[places[0]]);
        one.extend((places[1..].iter()).map(|place| (stated[*place], first.clone())));
    }
    let cone = cone.substitute(&one);
    let own: Vec<Expression> = stated.iter().map(|name| Expression::var(name)).collect();
    let asked: Vec<(usize, &Expression)> = (alike.iter())
        .map(|(_, places)| (places[0], &own[places[0]]))
        .filter(|(place, _)| !over(*place).is_empty())
        .collect();
    let read = ScopeRoles::default().of(&cone, first.result, count, &asked)?;
    let mut roles: Vec<Option<Option<Value>>> = vec![None; count];
    for (_, places) in &alike {
        let read = asked.iter().zip(&read).find(|(at, _)| at.0 == places[0]);
        for place in places {
            roles[*place] = Some(read.and_then(|(_, role)| role.clone()));
        }
    }
    let mut places: Vec<usize> = (0..count).collect();
    places.sort_by_cached_key(|place| {
        let extent = |at: &usize| (extents[*at].as_static(), extents[*at].expression.text());
        let content: Vec<(Option<i64>, String)> = over(*place).iter().map(extent).collect();
        match &roles[*place] {
            Some(role) => (0, role.clone(), content, 0),
            None => (1, None, Vec::new(), *place),
        }
    });
    // Of two parameters an argument takes alike, the one an argument ahead reads alone stands first: the order the
    // table made them in is no part of the value.
    let read: Vec<Vec<usize>> = places.iter().map(|place| over(*place)).collect();
    let alone = |at: &usize| read.iter().position(|held| held[..] == [*at]);
    let mut order: Vec<usize> = Vec::with_capacity(names.len());
    for (place, held) in places.iter().zip(&read) {
        let mut held = held.clone();
        held.sort_by_key(|at| {
            (
                Reverse(taken(*place, *at)),
                alone(at).unwrap_or(read.len()),
                *at,
            )
        });
        for at in held {
            if !order.contains(&at) {
                order.push(at);
            }
        }
    }
    order.extend(
        (0..names.len())
            .filter(|at| !order.contains(at))
            .collect::<Vec<_>>(),
    );
    let renamed: HashMap<Name, Expression> = (order.iter().enumerate())
        .map(|(new, old)| (kept_name(*old), Expression::var(&kept_name(new))))
        .collect();
    let stands = stands.into_iter();
    let stands = stands.map(|(name, held)| (name, held.substitute(&renamed)));
    let extents = order.iter().map(|old| extents[*old].clone()).collect();
    let passed = passed.into_iter().zip(sites).map(|(held, site)| {
        let held = order.iter().map(|old| summed(&held[*old], &site.ctx));
        held.collect()
    });
    Ok((extents, stands.collect(), passed.collect()))
}

/// The ways the arguments of `site` change places and leave the value what it is, each the argument every place
/// then takes. The ways tried are the two loads of a buffer the value loads twice with their arguments changed over,
/// entry by entry, and all such buffers at once: the two operands of a product of one buffer are one value whichever
/// is which. A way is kept where the value has one number either way round, each argument a coordinate of its own,
/// so no way is kept that the value is not.
fn turned(site: &Site) -> Result<Vec<Vec<usize>>> {
    let count = site.arguments.len();
    let stated: Vec<Name> = (0..count).map(argument).collect();
    let argument_at = |held: &Expression| {
        let name = held.as_var()?;
        stated.iter().position(|other| other == name)
    };
    let mut loads: BTreeMap<Name, Vec<Exprs>> = BTreeMap::new();
    for stmt in site.cone.iter_stmts() {
        if let Statement::Load(load) = &*stmt {
            loads
                .entry(load.input)
                .or_default()
                .push(load.index.clone());
        }
    }
    let same: Vec<usize> = (0..count).collect();
    let mut ways: Vec<Vec<usize>> = Vec::new();
    for both in loads.values() {
        let [one, other] = &both[..] else {
            continue;
        };
        let mut way = same.clone();
        let mut alike = one.len() == other.len();
        for (held, with) in one.iter().zip(other.iter()) {
            match (argument_at(held), argument_at(with)) {
                (Some(held), Some(with)) => way.swap(held, with),
                _ => alike = alike && held == with,
            }
        }
        if alike && way != same {
            ways.push(way);
        }
    }
    if ways.len() > 1 {
        let all = ways.iter().fold(same.clone(), |all, way| {
            all.iter().map(|at| way[*at]).collect()
        });
        ways.push(all);
    }
    if ways.is_empty() {
        return Ok(ways);
    }
    let number = |way: &[usize]| -> Result<Option<Value>> {
        let to: HashMap<Name, Expression> = (0..count)
            .map(|at| (stated[at], Expression::var(&stated[way[at]])))
            .collect();
        let cone = site.cone.substitute(&to);
        role(&cone, Some(site.result), &[], 0, &stated, &|name| {
            Key::Str(*name)
        })
    };
    let own = number(&same)?;
    let mut kept = Vec::with_capacity(ways.len());
    for way in ways {
        if own.is_some() && number(&way)? == own {
            kept.push(way);
        }
    }
    Ok(kept)
}

/// What the one subroutine of the values `sites` stands over: the box of its parameters, and what each argument of
/// the way is made of them. Values of one way over other buffers are calls of one subroutine where these are one.
pub(super) fn stands_over(sites: &[&Site]) -> Result<(Vec<Dim>, HashMap<Name, Expression>)> {
    let (extents, stands, _) = parameters_of(sites)?;
    Ok((extents, stands))
}

/// The values `sites`, which are read one way, as calls of one subroutine: the subroutine, canonical, and what each
/// passes.
pub(super) fn one_subroutine(sites: &[&Site]) -> Result<(Arc<Subroutine>, Vec<Exprs>)> {
    let first = sites[0];
    let (extents, stands, passed) = parameters_of(sites)?;
    let cone = first.at(&stands);
    let target = subroutine(&cone, first.result, &extents, kept_name)?;
    Ok((
        canonical_subroutine(&target)?,
        passed.into_iter().map(Exprs::from).collect(),
    ))
}

/// `body` with the value `name` a call of a subroutine, and that subroutine: the value with everything it reads, down
/// to the loads and to the calls of other subroutines, over what it reads of the coordinates bound outside it. What
/// only the value read leaves `body`, which keeps what `roots` and its stores still read. `around` are the
/// coordinates bound around `body`: the parameters of the subroutine it is the body of, none for a kernel's own.
///
/// The parameters are what the arguments are made of ([`super::arguments`]): a key head read at `h / 2` is a value
/// over the key heads, and a column read at `2 * c + 1` a value over the columns. The subroutine is canonical: named
/// by its content, its parameters in the order its arguments read them, which stand by their roles ([`role`]): one
/// order for every site of one computation wherever its statements stand in `body`. [`value_subroutine`] is the
/// layer under this one, the making alone.
///
/// `None` where the value is no subroutine: it stands under a condition, it is an accumulator another statement
/// reads while it runs or a later loop goes on folding, it reads such an accumulator as far as its loop has run, or
/// it reads a recurrence a step back, which only the recurrence's own body does.
pub(super) fn outline_value(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    let Some(site) = Sites::of(body, around).at(name)? else {
        return Ok(None);
    };
    let groups: Vec<Vec<Site>> = by_value(vec![site], false)?.into_iter().flatten().collect();
    let made = outline_matched(body, &groups, roots)?;
    Ok(made.and_then(|(kept, made)| Some((kept, made.into_iter().next()?))))
}

/// `body` with the values of `groups` calls, and the subroutines they are calls of: each group is the values that are
/// calls of one subroutine, as one reading of the body gave them ([`by_value`]), and nothing is matched again here. A
/// value the body no longer holds went into a subroutine made ahead of this one, with the value that alone read it.
/// `None` where the body holds none of them.
pub(super) fn outline_matched(
    body: &Body,
    groups: &[Vec<Site>],
    roots: &[Name],
) -> Result<Option<(Body, Vec<Arc<Subroutine>>)>> {
    let mut rewritten = body.clone();
    let mut made = Vec::with_capacity(groups.len());
    for sites in groups {
        let held = |site: &&Site| {
            matches!(
                locate(&rewritten, site.name, EVERY, &mut Vec::new()),
                Search::At(_)
            )
        };
        let sites: Vec<&Site> = sites.iter().filter(held).collect();
        if sites.is_empty() {
            continue;
        }
        let (target, passed) = one_subroutine(&sites)?;
        for (site, args) in sites.iter().zip(passed) {
            let call = Call::of(site.name, &target, args);
            rewritten = called(&rewritten, site.name, call);
        }
        made.push(target);
    }
    if made.is_empty() {
        return Ok(None);
    }
    Ok(Some((rewritten.pruned(roots)?, made)))
}

/// The value `name` of `body` as a subroutine over the coordinates it reads of the loops around it, and those
/// coordinates: the value with everything it reads, down to the loads and to the calls of other subroutines. `None`
/// where it is no subroutine ([`outline_value`]).
///
/// It is the first layer of [`outline_value`], the making alone: the parameters are the bare coordinates in the
/// order the value's statements state them, nothing is compared with another value, and the subroutine is called
/// after its value and not by its content. What is written out again at once takes this layer, as each loop of a
/// region fusion joins is: the canonical parameters and the name cost the normal form of the subroutine, which a
/// kernel that keeps it pays once.
pub fn value_subroutine(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
) -> Result<Option<(Arc<Subroutine>, Exprs)>> {
    let Some((cone, at, _, axes, ..)) =
        opened(body, name, around, false, false, &RefCell::default())?
    else {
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
///
/// An entry that is the digits of loops around the store, `64 * a0 + a2` with `a2` over 64 values, names one cell
/// a trip all the same: its parameter is the flat coordinate, and the value reads each loop as its digit of it. The
/// other way round, entries that are the digits of one loop, `a0 / 8` and `a0 % 8`, name one cell a trip too: each is
/// a parameter, and the value reads the loop as their sum. A loop that stands in two entries as it is, a store on a
/// diagonal, stores no value at the cells beside it, and is none.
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
    // The index is read in its digits, as the solver reads a place: a loop it reads through a quotient or a
    // remainder is the sum of its digits, and each digit is a loop of its own to the index and to the value.
    let ranges = (around.iter()).fold(SimplifyCtx::empty(), |ctx, axis| {
        extend_simplify_ctx(&ctx, axis)
    });
    let index = in_their_digits(&write.index, &ranges, false);
    let mut fresh = target.axes.len();
    let (mut parameters, mut at_digits) = (Vec::new(), Vec::new());
    let mut whole: HashMap<Name, Expression> = HashMap::new();
    for (parameter, held) in target.axes.iter().zip(at.iter()) {
        let Some(cut) = held.as_var().and_then(|name| index.cut.get(name)) else {
            parameters.push(parameter.clone());
            at_digits.push(held.clone());
            continue;
        };
        let mut sum = Expression::int(0);
        for digit in cut.iter() {
            fresh += 1;
            let own = Axis::new(&argument(fresh - 1), Dim::static_(digit.extent), None);
            let taken = Expression::binary(
                Operation::Multiply,
                Expression::int(digit.by),
                Expression::var(&own.name),
            );
            sum = Expression::binary(Operation::Add, sum, taken);
            parameters.push(own);
            at_digits.push(Expression::var(&digit.name));
        }
        whole.insert(parameter.name, sum);
    }
    let target = match whole.is_empty() {
        true => target,
        false => Subroutine::new(
            target.name,
            parameters.into(),
            target.body.substitute(&whole),
            target.result,
            None,
        )?,
    };
    let (at, back) = (at_digits, index.back());
    let digit_loops = |axis: &Arc<Axis>| match index.cut.get(&axis.name) {
        Some(cut) => (cut.iter())
            .map(|digit| Axis::new(&digit.name, Dim::static_(digit.extent), None))
            .collect(),
        None => vec![axis.clone()],
    };
    let around: &Vec<Arc<Axis>> = &around.iter().flat_map(digit_loops).collect();
    // One value a cell: no loop, and no digit of one, stands in two entries.
    let mut named: HashSet<Name> = HashSet::new();
    if !(index.held.iter())
        .all(|entry| entry.free_vars().into_iter().all(|name| named.insert(name)))
    {
        return Ok(None);
    }
    let read: Vec<Option<Name>> = at.iter().map(|held| held.as_var().copied()).collect();
    let mut taken: Vec<bool> = vec![false; read.len()];
    let mut axes: Vec<Arc<Axis>> = Vec::with_capacity(write.index.len());
    // The loops an entry reads as the digits of one coordinate, each as its digit of the entry's parameter.
    let mut digits: HashMap<Name, Expression> = HashMap::new();
    for entry in index.held.iter() {
        if entry.as_var().is_none() && entry.int_literal().is_none() {
            let Some((extent, loops)) = digits_of_one_cell(entry, around) else {
                return Ok(None);
            };
            fresh += 1;
            let flat = Axis::new(&argument(fresh - 1), Dim::static_(extent), None);
            for Digit {
                name,
                by,
                extent: over,
            } in loops.iter().copied()
            {
                let Some(position) = read.iter().position(|held| *held == Some(name)) else {
                    continue;
                };
                if std::mem::replace(&mut taken[position], true) {
                    return Ok(None);
                }
                let quotient = Expression::binary(
                    Operation::FloorDivide,
                    Expression::var(&flat.name),
                    Expression::int(by),
                );
                let digit =
                    Expression::binary(Operation::Remainder, quotient, Expression::int(over));
                digits.insert(target.axes[position].name, digit);
            }
            axes.push(flat);
            continue;
        }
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
            others.push(at[position].substitute(&back));
        }
    }
    let stored = Subroutine::new(
        target.name,
        axes.into(),
        match digits.is_empty() {
            true => target.body.clone(),
            false => target.body.substitute(&digits),
        },
        target.result,
        None,
    )?;
    Ok(Some((stored, others.into())))
}

/// `entry`, an entry of a store's index, as the digits of loops `around` the store, with the extent of the one
/// coordinate they spell: the entry is that coordinate in its digits ([`number_itself`]), as `64 * a0 + a2` with `a2`
/// over 64 values. `None` for any other entry.
fn digits_of_one_cell(entry: &Expression, around: &[Arc<Axis>]) -> Option<(i64, Digits)> {
    let extent = |name: Name| {
        let axis = around.iter().rfind(|axis| axis.name == name)?;
        axis.extent.as_static().filter(|_| axis.window.is_none())
    };
    let sum = Affine::of(entry, &|name| extent(name).is_some())?;
    let digits = number_itself(&sum, &extent).filter(|digits| digits.len() > 1)?;
    Some((digits.extent()?, digits))
}

/// `body` with `call` where the value `name` was defined: in place of its definition, or ahead of the loop that
/// folded it, which loses that accumulation.
pub(super) fn called(body: &Body, name: Name, call: Arc<Statement>) -> Body {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, EVERY, &mut loops) else {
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
    use super::{Sites, by_value, outline_value, turned, value_subroutine};
    use crate::Name;
    use crate::expr::SimplifyCtx;
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::{digits, normalize_body, regions, written_out};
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

    /// The two operands of a product of one buffer change over and leave the sum what it is; those of a difference
    /// do not, and no way round is kept for them.
    #[test]
    fn the_operands_of_a_product_change_over_and_those_of_a_difference_do_not() {
        let ways = |sign: &str| {
            let given = format!(
                "for i in 0..8:
  for j in 0..8:
    for k in 0..16:
      a = load X[i, k]
      b = load X[j, k]
      p = a {sign} b
      s <- add(s, p) over k
    out[i, j] = s"
            );
            let normal = written_out(&body(&given)).unwrap();
            let site = Sites::of(&normal, &[]).at(Name::from("acc0")).unwrap();
            let read = by_value(vec![site.unwrap()], false).unwrap();
            turned(&read[0][0][0]).unwrap()
        };
        assert_eq!(ways("*"), [vec![1, 0]]);
        assert!(ways("-").is_empty());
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

    /// The cells and the other parameters of what `given` stores to `t`, by how many values each takes, where that is
    /// a subroutine over its cells.
    fn stored_over(given: &str) -> Option<Vec<i64>> {
        let (target, _) = super::stored_subroutine(&body(given), Name::from("t")).unwrap()?;
        let extents = target
            .axes
            .iter()
            .map(|axis| axis.extent.as_static().unwrap());
        Some(extents.collect())
    }

    /// A kernel that is one loop stores at the digits of that loop: each digit is a cell coordinate, whatever digits
    /// the value reads the loop in, and a digit the index does not name is a parameter after the cells.
    #[test]
    fn a_store_at_the_digits_of_one_loop_is_one_value_a_cell() {
        let stored = |index: &str, read: &str| {
            let given =
                format!("for a in 0..32:\n  x = load X[{read}]\n  y = exp(x)\n  t[{index}] = y");
            stored_over(&given)
        };
        assert_eq!(stored("a / 8, a % 8", "a / 8, a % 8"), Some(vec![4, 8]));
        assert_eq!(stored("a / 8, a % 8", "a"), Some(vec![4, 8]));
        assert_eq!(stored("a / 8, a % 8", "a / 4, a % 4"), Some(vec![4, 8]));
        assert_eq!(stored("a / 16, a / 4 % 4, a % 4", "a"), Some(vec![2, 4, 4]));
        assert_eq!(stored("a / 8", "a"), Some(vec![4, 8]));
    }

    /// A loop that stands in two entries as it is stores on a diagonal, and the cells beside it hold no value.
    #[test]
    fn a_store_on_a_diagonal_is_no_value_a_cell() {
        let given = "for i in 0..4:\n  x = load X[i]\n  t[i, i] = x";
        assert_eq!(stored_over(given), None);
        let digits = "for a in 0..32:\n  x = load X[a]\n  t[a / 8, a / 8] = x";
        assert_eq!(stored_over(digits), None);
    }

    /// The integers at which the loads of a value read the cells asked of them are solved over the digits of the
    /// coordinate. Over 4,096 values read by 512 and by 64: one integer where every digit is set; each value of a
    /// digit the value reads and no load does; the least integer for a digit nothing reads, and for the short block at
    /// the end of a range; every integer of a loop that starts past zero; none where an entry is another number. A
    /// coordinate of few values is tried whole: a cell two loads may read is read at the integers of either, and two
    /// cells at those of both.
    #[test]
    fn the_integers_loads_read_their_cells_at_are_those_the_digits_leave() {
        use super::{Cell, ReadOf, integers_read};
        use crate::expr::{Expression, Num, parse};
        use crate::field::Exprs;
        let a = Name::from("a");
        let exprs =
            |read: &[&str]| -> Exprs { read.iter().map(|held| parse(held).unwrap()).collect() };
        // The integers of `range` at which each cell is read by one of its loads, in a value that also reads `more`.
        let read = |asked: &[(&[&[&str]], &[i64])], range: (i64, i64), more: &[&str]| -> Vec<i64> {
            let loads: Vec<Vec<Exprs>> = (asked.iter())
                .map(|(loads, _)| loads.iter().map(|load| exprs(load)).collect())
                .collect();
            let held: Vec<Expression> = (loads.iter().flatten())
                .flat_map(|load| load.iter().cloned())
                .chain(exprs(more).iter().cloned())
                .collect();
            let cells: Vec<Cell> = (asked.iter().zip(&loads))
                .map(|((_, cell), loads)| {
                    let cell = cell.iter().map(|at| Some(Num::Int(*at))).collect();
                    (cell, loads.iter().collect(), Default::default())
                })
                .collect();
            integers_read(&cells, a, range, &ReadOf::of(held, false, a, range.1)).unwrap()
        };
        let one = |load: &[&str], cell: &[i64], range: (i64, i64), more: &[&str]| {
            read(&[(&[load], cell)], range, more)
        };
        let all = (0, 4095);
        assert_eq!(
            one(&["a / 512", "a / 64 % 8", "a % 64"], &[1, 2, 3], all, &[]),
            [643]
        );
        let rows: Vec<i64> = (0..8).map(|row| 515 + 64 * row).collect();
        assert_eq!(
            one(&["a / 512", "a % 64"], &[1, 3], all, &["a / 64 % 8"]),
            rows
        );
        assert_eq!(one(&["a / 512"], &[1], all, &[]), [512]);
        assert_eq!(one(&["a / 512"], &[9], (0, 4999), &[]), [4608]);
        let past: Vec<i64> = (600..1024).collect();
        assert_eq!(one(&["a / 512"], &[1], (600, 4095), &[]), past);
        assert_eq!(one(&["a / 512", "5"], &[1, 4], all, &[]), [0i64; 0]);
        assert_eq!(one(&["a + 2"], &[7], (0, 1 << 20), &[]), [5]);
        assert_eq!(
            one(&["a / 32", "a % 8"], &[1, 3], (0, 255), &[]),
            [35, 43, 51, 59]
        );
        let either: &[&[&str]] = &[&["a / 32", "a % 32"], &["a % 32", "a / 32"]];
        assert_eq!(read(&[(either, &[1, 2])], (0, 255), &[]), [34, 65]);
        assert_eq!(
            read(&[(either, &[1, 2]), (&[&["a % 2"]], &[1])], (0, 255), &[]),
            [65]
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
        // The normal form writes the kernel's loops its own way, which the kernel written out does not: the same two
        // steps are taken of the kernel written out, with no subroutine made of it.
        let mut plain = written_out(&given).unwrap();
        loop {
            let joined = digits::nests_as_one_loop(&plain, &SimplifyCtx::empty()).unwrap();
            let next = match joined == plain {
                true => regions::by_region(&plain).unwrap(),
                false => joined,
            };
            if next == plain {
                break;
            }
            plain = written_out(&next).unwrap();
        }
        assert_eq!(text(&written_out(&normal).unwrap()), text(&plain));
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
