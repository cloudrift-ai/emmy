//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinate expressions it reads of what is bound outside it. The inverse of expanding a call
//! ([`super::calls`]): the call written out again stands where the value stood, since each of its statements goes
//! back to the outermost loop that binds what it reads.
//!
//! A parameter is an expression, not a coordinate: a key head read at `h / 2` is a value over the key heads, and a
//! column read at `j + 8` a value over the columns ([`super::arguments`]). What a value reads of the coordinates
//! outside it is taken out of it whole: an entry of an index, an argument of a call or a side of a choice keeps what
//! it reads of the value's own loops, and what the outside adds to that, coordinates and number together, is a
//! place ([`Abstraction::lift`]); a test is how far apart its two sides are. Two values are one subroutine where
//! they are one block once those places and their integers are left out ([`crate::numbering::Holes`]): what is not
//! the same at each is one more parameter, each value is a call at its own place ([`at_their_places`]), and what the
//! parameters are is the solved table's to say ([`crate::solver`]), the pairing of alike operands with it
//! ([`paired`]).
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use super::arguments::{Parameter, made_of, parameter};
use super::canonical::{AffineTerms, affine_sum, rename_ssa_sequential, unranked, value_canonical};
use super::digits::number_itself;
use super::{
    affine_terms, canonical_subroutine, extend_simplify_ctx, folded, inner_ctx, with_bodies,
    without_accum,
};
use crate::axis::{Axis, Dim};
use crate::body::{Body, MemoKey, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{
    Affine, Digit, Digits, Expr, ExprClass, Expression, SimplifyCtx, affine_form, presburger, probe,
};
use crate::field::{Axes, Exprs, Rewriter};
use crate::numbering::{Apart, Holes, Key, Number, Value, at_its_nodes, places, role};
use crate::order::updates_ahead;
use crate::solver::digits::in_their_digits;
use crate::solver::{dump, kept_name, solve_with_tests};
use crate::statement::{Call, Load, Roles, Statement};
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
    /// Whether the loops around the value repeat it: the box of its parameters holds fewer cells than they have
    /// trips.
    repeated: bool,
    /// What the value passes at each place: where an integer it reads is of the coordinates outside it, or adds them
    /// to its own ([`Abstraction::lift`]). The cone writes each as an integer at a node of its own, so the places
    /// stand among its integers, which the values of one way hold alike: which of them are arguments is said once
    /// every value of the way is known ([`at_their_places`]).
    places: Vec<Parameter>,
    /// The nodes of the cone that are places, each with which of `places` it is: a place is told by its node, and
    /// the integer written there says nothing.
    marks: HashMap<usize, usize>,
    /// The nodes of the cone that hold how far apart the two sides of a test are ([`Abstraction::test_apart`]).
    tests: Arc<HashSet<usize>>,
    /// Which of `parameters` is how far apart the two sides of a test are: read at no cell of a buffer.
    test: Vec<bool>,
    /// Which arguments take a role ([`role`]) in the order of the parameters: one that is an integer at every value
    /// of the way takes none, and stands last.
    ranked: Vec<bool>,
    /// The values it computes on its way. Its cone is the first's of its way once the way is known, so they are
    /// kept as they were read.
    computes: Arc<[Name]>,
    /// The cell a store writes the value at, entry by entry, where the site is a store ([`Sites::stored`]): what the
    /// place passes for each. The cone reads none of them. Once the values of a way are known they are its last
    /// arguments, from `cell_at` on ([`at_their_places`]).
    cell: Vec<Parameter>,
    cell_at: Option<usize>,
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

    /// The ranges of the coordinates around the value.
    pub(super) fn ranges(&self) -> &SimplifyCtx {
        &self.ctx
    }

    /// Whether a loop around the value repeats it.
    pub(super) fn repeats(&self) -> bool {
        self.repeated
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

/// The values of one way, `group`, each with its alike operands read in the order that leaves the fewest parameters.
/// Two operands of a value that are alike once their integers are left out (`X[r] * X[s]`) have no order of their
/// own: which of them goes with which operand of another value is a choice, and the table says which is best. Each
/// value past the first has two of its alike operands read one for the other wherever the solved table then has
/// fewer parameters, or as many over a smaller box ([`solve`]).
fn paired(group: &mut [Member]) {
    if !group.iter().skip(1).any(|(_, read)| !read.ties.is_empty()) {
        return;
    }
    let solved = |group: &[Member]| -> Option<(usize, u128)> {
        let row = |(site, read): &Member| -> Vec<Expression> {
            let stated = site.parameters.iter().map(|held| held.value().clone());
            let held = read
                .integers
                .iter()
                .map(|held| site.passed_at(held).value().clone());
            let cell = site.cell.iter().map(|held| held.value().clone());
            stated.chain(held).chain(cell).collect()
        };
        let table: Vec<Vec<Expression>> = group.iter().map(row).collect();
        let ranges: Vec<&SimplifyCtx> = group.iter().map(|(site, _)| &site.ctx).collect();
        let (first, read) = &group[0];
        let tested = read
            .integers
            .iter()
            .map(|held| first.tests.contains(&held.place));
        let tests: Vec<bool> = (first.test.iter().copied()).chain(tested).collect();
        let found = solve_with_tests(&table, &ranges, &tests)?;
        let cells = found
            .sides
            .iter()
            .fold(1u128, |cells, side| cells.saturating_mul(*side));
        Some((found.sides.len(), cells))
    };
    let Some(mut best) = solved(group) else {
        return;
    };
    for index in 1..group.len() {
        let ties = group[index].1.ties.clone();
        for run in &ties {
            for one in 0..run.len() {
                for other in one + 1..run.len() {
                    let swap = |group: &mut [Member]| {
                        let held = &mut group[index].1.integers;
                        for (a, b) in run[one].iter().zip(&run[other]) {
                            let at =
                                |node: &usize| held.iter().position(|site| site.place == *node);
                            if let (Some(a), Some(b)) = (at(a), at(b)) {
                                held.swap(a, b);
                            }
                        }
                    };
                    swap(group);
                    match solved(group) {
                        Some(now) if now < best => best = now,
                        _ => swap(group),
                    }
                }
            }
        }
    }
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
    paired(&mut group);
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
    // The cell each store writes at is an argument of its own, entry by entry, that the cone does not read.
    let cells = group[0].0.cell.len();
    if group.iter().any(|(site, _)| site.cell.len() != cells) {
        return Err(Error::Value(
            "two stores of one way write at cells of another count of entries".into(),
        ));
    }
    let placed = |members: &Vec<usize>| -> Vec<Site> {
        let (general, read) = &group[members[0]];
        if apart.is_empty() && cells == 0 {
            return members.iter().map(|at| group[*at].0.clone()).collect();
        }
        let from = general.arguments.len();
        // A place the first marks is its argument, and an integer of the first moves by what the argument is past it.
        let stated = |at: usize| Expression::var(&argument(from + at));
        let (places, integers): (Vec<_>, Vec<_>) =
            (apart.iter().enumerate()).partition(|(_, (hole, _))| place(members[0], *hole));
        // A place is added where it stands: to the nought of a whole entry, or to what an entry reads of the cone's
        // own coordinates.
        let added =
            (places.into_iter()).map(|(at, (hole, _))| (read.integers[*hole].place, stated(at)));
        let more: HashMap<usize, Expression> = (integers.into_iter())
            .map(|(at, (hole, held))| {
                let first = Expression::int(held[members[0]]);
                let past = Expression::binary(Operation::Subtract, stated(at), first);
                (read.integers[*hole].place, past)
            })
            .chain(added)
            .collect();
        let cone = at_its_nodes(&general.cone, &|node| more.get(&node).cloned());
        let mut arguments = general.arguments.clone();
        let more = apart.len() + cells;
        arguments.extend((0..more).map(|at| Expression::var(&parameter(from + at))));
        let at_its_place = |index: &usize| {
            let (site, read) = &group[*index];
            let mut parameters = site.parameters.clone();
            let passes = |hole: &usize| site.passed_at(&read.integers[*hole]);
            parameters.extend((apart.iter()).map(|(hole, _)| passes(hole)));
            let mut ranked = site.ranked.clone();
            ranked.extend((apart.iter()).map(|(hole, _)| marked(*hole)));
            let mut test = site.test.clone();
            let tested = |hole: &usize| site.tests.contains(&read.integers[*hole].place);
            test.extend((apart.iter()).map(|(hole, _)| tested(hole)));
            parameters.extend(site.cell.iter().cloned());
            ranked.extend(vec![true; cells]);
            test.extend(vec![false; cells]);
            Site {
                name: site.name,
                cone: cone.clone(),
                result: general.result,
                arguments: arguments.clone(),
                parameters,
                ctx: site.ctx.clone(),
                repeated: site.repeated,
                places: Vec::new(),
                marks: HashMap::new(),
                tests: Arc::default(),
                test,
                ranked,
                computes: site.computes.clone(),
                cell: site.cell.clone(),
                cell_at: (cells > 0).then_some(from + apart.len()),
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
    /// Whether the statement at hand holds its integers where a place can stand: a load, a value computed, a choice
    /// and a call do. The range of a loop, a constant and the test of a branch do not, and what they read of the
    /// outside is an argument.
    placed: bool,
    params: Vec<Passed>,
    /// What the cone passes at each place of a buffer it loads at the outside alone ([`Abstraction::places`]).
    places: Vec<Passed>,
}

/// An expression of the coordinates outside a cone that the cone reads: an argument of it.
#[derive(Clone)]
pub(super) struct Passed {
    pub(super) value: Expression,
}

/// The integer that stands where a cone holds a place, from this one on in the order the places are met, until the
/// cone is read ([`Reading::of`]): a place is told by its node, and a node is told only once every node is its own.
const PLACE: i64 = 1 << 52;

/// Which place the integer `e` stands for, where it is one.
fn place_of(e: &Expression) -> Option<usize> {
    let held = e.int_literal().filter(|held| *held >= PLACE)?;
    usize::try_from(held - PLACE).ok()
}

impl Abstraction<'_> {
    fn outside(&self, name: &Name) -> bool {
        self.outside.contains(name) && !self.own.contains(name)
    }

    /// `expression`, which reads the outside alone, in the one spelling of a sum ([`summed`]).
    fn summed(&self, expression: &Expression) -> Expression {
        summed(expression, self.ctx)
    }

    /// The argument `expression` is, in the one spelling of a sum.
    fn param(&mut self, expression: &Expression) -> Expression {
        let value = self.summed(expression);
        let held = |held: &Passed| held.value == value;
        let position = self.params.iter().position(held).unwrap_or_else(|| {
            self.params.push(Passed { value });
            self.params.len() - 1
        });
        Expression::var(&argument(position))
    }

    /// The place `outside` is, an expression of the coordinates outside alone: the integer that stands for it in the
    /// cone ([`PLACE`]).
    fn place(&mut self, outside: &Expression) -> Expression {
        let value = self.summed(outside);
        self.places.push(Passed { value });
        Expression::int(PLACE + self.places.len() as i64 - 1)
    }

    /// `expression` with what it reads of the coordinates outside taken out of it. An integer of coordinates is a
    /// place where it reads the outside alone, and where it adds the outside to the cone's own coordinates what it
    /// adds is a place ([`Abstraction::added`]): the cone keeps what it reads of its own loops, and what the outside
    /// adds, coordinates and number together, is what a value passes there. A test of two integers reads only how
    /// far apart they are, so it is one such sum against nought. Whatever else reads the outside, a coordinate read
    /// as a value, is an argument.
    fn lift(&mut self, expression: &Expression) -> Expression {
        self.lifted(expression, false)
    }

    /// [`Abstraction::lift`], `entry` where the expression stands as an integer of coordinates.
    fn lifted(&mut self, expression: &Expression, entry: bool) -> Expression {
        let whole = self.whole && self.placed;
        if whole && let Some(apart) = self.test_apart(expression) {
            return apart;
        }
        let free = expression.free_vars();
        if !free.iter().any(|name| self.outside(name)) {
            return expression.clone();
        }
        if matches!(**expression, Expr::Var(_)) {
            return match whole && entry {
                true => self.place(expression),
                false => self.param(expression),
            };
        }
        let test = expression.operation().is_some_and(|(op, _)| {
            op.is_comparison() || matches!(op, Operation::LogicalAnd | Operation::LogicalOr)
        });
        let index = ExprClass::Index.check(expression).is_ok();
        if !self.whole || !index || test {
            return expression.map_children(&mut |child| self.lifted(child, false));
        }
        if free.iter().all(|name| self.outside(name)) {
            return match whole {
                true => self.place(expression),
                false => self.param(expression),
            };
        }
        if let Some((added, Some(own))) = self.added(expression) {
            let added = match whole {
                true => self.place(&added),
                false => self.param(&added),
            };
            return Expression::binary(Operation::Add, added, own);
        }
        // A factor of a product is no node of its own once it is a number: the product is one sum with it, so what a
        // factor reads of the outside stays an argument.
        let product = matches!(expression.operation(), Some((Operation::Multiply, _)));
        let placed = self.placed;
        self.placed = placed && !product;
        let lifted = expression.map_children(&mut |child| self.lifted(child, whole && !product));
        self.placed = placed;
        lifted
    }

    /// The test `expression` of two integers of coordinates as how far apart they are against nought: what the two
    /// read of the cone's own coordinates, and what the outside and the numbers add, which is a place where it
    /// reads the outside. `i + a < j + 3` and `a < 5` are then one test at two places. `None` for any other
    /// expression, and for a test that is no such sum.
    fn test_apart(&mut self, expression: &Expression) -> Option<Expression> {
        let (op, [left, right]) = expression.operation()? else {
            return None;
        };
        if !op.is_comparison() {
            return None;
        }
        ExprClass::Index.check(left).ok()?;
        ExprClass::Index.check(right).ok()?;
        let integers = |side: &Expression| {
            let read = side.free_vars();
            read.iter()
                .all(|name| self.ctx.ranges.contains_key(name) || self.own.contains(name))
        };
        if !integers(left) || !integers(right) {
            return None;
        }
        // Two integers are one whichever is taken from the other. A test of that is spelled with the innermost
        // coordinate it reads on its right, as it is, so the right less the left reads that one not negated.
        let negated = matches!(op, Operation::Equal | Operation::NotEqual);
        let (left, right) = match negated {
            true => (right, left),
            false => (left, right),
        };
        let apart = Expression::binary(Operation::Subtract, left.clone(), right.clone());
        let (added, own) = self.added(&apart)?;
        let outside = added.free_vars().iter().any(|name| self.outside(name));
        let added = match outside {
            true => self.place(&added),
            false => added,
        };
        let apart = match own {
            Some(own) if added.int_literal() == Some(0) => own,
            Some(own) => Expression::binary(Operation::Add, own, added),
            None if outside => added,
            None => return None,
        };
        Some(Expression::binary(op, apart, Expression::int(0)))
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
                true => self.place(place),
                // What an entry adds to the cone's own coordinates is a place too: the entry stands without it, and
                // the integer it adds is the node of the place.
                false => match self.added(place) {
                    Some((added, Some(own)))
                        if added.free_vars().iter().any(|name| self.outside(name)) =>
                    {
                        Expression::binary(Operation::Add, own, self.place(&added))
                    }
                    _ => place.clone(),
                },
            });
        }
        Arc::new(Statement::Load(Load {
            index: index.into(),
            ..load.clone()
        }))
    }

    /// What `entry` adds to the cone's own coordinates, a sum of the coordinates outside and a number, and the entry
    /// without it, where it reads any of its own: `8 * i` and `k`, of `8 * i + k` under a loop `i` outside. `None`
    /// where it is no sum of its own coordinates and one of the outside alone.
    fn added(&self, entry: &Expression) -> Option<(Expression, Option<Expression>)> {
        ExprClass::Index.check(entry).ok()?;
        let (added, own) = affine_form(entry, &|name| !self.outside(&name))?;
        if !added.free_vars().iter().all(|name| self.outside(name)) {
            return None;
        }
        let terms = own.into_iter().map(|(name, by)| match by {
            1 => Expression::var(&name),
            by => Expression::binary(
                Operation::Multiply,
                Expression::int(by),
                Expression::var(&name),
            ),
        });
        let own = terms.reduce(|sum, term| Expression::binary(Operation::Add, sum, term));
        Some((added, own))
    }

    /// `body`, a scope of the cone, with its reads of the outside parameters. A loop's own range is read outside it.
    fn scope(&mut self, body: &Body) -> Body {
        let stmts = body
            .stmts()
            .iter()
            .map(|stmt| {
                let stmt = &self.places(stmt);
                self.placed = matches!(
                    **stmt,
                    Statement::Load(_)
                        | Statement::Assign(_)
                        | Statement::Select(_)
                        | Statement::Call(_)
                );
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
);

/// The value `name` of `body`, its cone over arguments, what each argument is of the coordinates around the value (a
/// whole expression or, with `whole` off, one coordinate), those coordinates with their ranges, the coordinates of the
/// loops around it from the outermost; `None` where it is no subroutine.
fn opened(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    whole: bool,
    step: bool,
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
        placed: true,
        params: Vec::new(),
        places: Vec::new(),
    };
    let cone = abstraction.scope(&cone);
    Ok(Some((
        cone,
        abstraction.params,
        abstraction.places,
        axes,
        ctx,
        nest,
    )))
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
    /// The cones read so far ([`Reading`]).
    read: RefCell<HashMap<(MemoKey, Name), Arc<Reading>>>,
}

/// What each argument of `asked` is to the value `name` ([`role`]), which `cone` computes over `count` arguments.
fn roles(cone: &Body, name: Name, count: usize, asked: &[usize]) -> Result<Vec<Option<Value>>> {
    let stated: Vec<Name> = (0..count).map(argument).collect();
    let alone = |place: &usize| role(cone, Some(name), &stated, *place, &[], &|_| Key::None);
    asked.iter().map(alone).collect()
}

/// `cone` with every node its own and each place the nought it adds ([`PLACE`]), and the nodes that may tell each
/// place: the nought, and the sum it is added in.
fn places_read(cone: &Body) -> (Body, HashMap<usize, usize>, HashSet<usize>) {
    type Read = (HashMap<usize, usize>, HashSet<usize>);
    fn fresh(e: &Expression, read: &RefCell<Read>) -> Expression {
        let node = |e: &Expression| Arc::as_ptr(&e.0) as usize;
        let made = within(e, read);
        // A test against nought holds how far apart its sides are on its left: at the sum, or at what it adds.
        if let Some((op, [left, right])) = made.operation()
            && op.is_comparison()
            && right.int_literal() == Some(0)
        {
            let tests = &mut read.borrow_mut().1;
            tests.insert(node(left));
            if let Some((Operation::Add, sides)) = left.operation() {
                tests.extend(sides.iter().map(node));
            }
        }
        made
    }
    fn within(e: &Expression, marks: &RefCell<Read>) -> Expression {
        let mark = |own: Expression, at: usize| {
            marks
                .borrow_mut()
                .0
                .insert(Arc::as_ptr(&own.0) as usize, at);
            own
        };
        if let Some(at) = place_of(e) {
            return mark(Expression::int(0), at);
        }
        // What a place is added to keeps the nought it adds. The integer of the sum is told at the sum where that is
        // a sum of coordinates or a choice with a number added, and at the nought otherwise: both are marked.
        if let Some((Operation::Add, [one, other])) = e.operation() {
            let held = match (place_of(one), place_of(other)) {
                (None, Some(at)) => Some((one, at)),
                (Some(at), None) => Some((other, at)),
                _ => None,
            };
            if let Some((own, at)) = held {
                let nought = mark(Expression::int(0), at);
                let sum = Expression::binary(Operation::Add, fresh(own, marks), nought);
                return mark(sum, at);
            }
        }
        let over = e.map_children(&mut |child| fresh(child, marks));
        Expression::new(over.0.expr.clone())
    }
    let held = RefCell::new(Read::default());
    let read = body_read(cone, &mut |e| fresh(e, &held));
    let (marks, tests) = held.into_inner();
    (read, marks, tests)
}

/// `cone` with every expression what `read` gives and every loop axis its own.
fn body_read(cone: &Body, read: &mut dyn FnMut(&Expression) -> Expression) -> Body {
    cone.map(&mut |stmt| {
        let stmt = Statement::copy_expressions(stmt, &mut |e| read(e));
        Some(vec![match &*stmt {
            Statement::Loop(l) => Arc::new(Statement::Loop(crate::statement::Loop {
                axis: Arc::new((*l.axis).clone()),
                ..l.clone()
            })),
            _ => stmt,
        }])
    })
}

/// A cone as every value that is it reads it. One value at many places is one cone once its statements are named in
/// the order they stand, so the cone is read once, and each value takes the reading to its own place.
struct Reading {
    /// The arguments in the order of their roles, by where the cone stated each.
    order: Vec<usize>,
    /// The cone over its arguments in that order, each node its own.
    cone: Body,
    marks: HashMap<usize, usize>,
    tests: Arc<HashSet<usize>>,
    read: Arc<[OnceLock<Option<ReadApart>>; 2]>,
}

impl Reading {
    /// `cone`, over as many arguments as `roles` says a role of, which holds the places `marked`.
    fn of(cone: &Body, roles: &[Option<Value>]) -> Reading {
        let count = roles.len();
        // The arguments in the order of what each is to the value. The order the cone states them in follows where
        // its statements stand and how its operands were ranked in the kernel, which is no part of the value.
        let stated: Vec<Name> = (0..count).map(argument).collect();
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by_key(|place| &roles[*place]);
        let renamed = order.iter().enumerate();
        let renamed = renamed.map(|(new, old)| (stated[*old], Expression::var(&stated[new])));
        // Each node of the cone its own, so an integer of it is one place ([`Site::way`]), and a place is its node.
        let (cone, marks, tests) = places_read(&cone.substitute(&renamed.collect()));
        Reading {
            order,
            cone,
            marks,
            tests: Arc::new(tests),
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
        }
    }

    /// The value `name` as a site; `None` where it is no subroutine ([`outline_value`]).
    pub(super) fn at(&self, name: Name) -> Result<Option<Site>> {
        self.site(name, &[])
    }

    /// A store of the value `name` at the cell `index`, as a site called `label`: the value, and what the place
    /// passes for each entry of the cell. Two stores are then one computation at two places where their values are,
    /// and the table of what each passes holds the cells beside what the values read.
    pub(super) fn stored(
        &self,
        name: Name,
        index: &[Expression],
        label: Name,
    ) -> Result<Option<Site>> {
        Ok(self.site(name, index)?.map(|site| Site {
            name: label,
            ..site
        }))
    }

    /// [`Sites::at`], stored at the cell `index` where that is one.
    fn site(&self, name: Name, index: &[Expression]) -> Result<Option<Site>> {
        let opened = opened(self.body, name, self.around, true, self.step)?;
        let Some((cone, passed, placed, axes, ctx, nest)) = opened else {
            return Ok(None);
        };
        // The cone under the names its statements take in the order they stand, which every copy of the value shares.
        let named = rename_ssa_sequential(&cone);
        let (given, taken) = (cone.iter_stmts(), named.iter_stmts());
        let to: HashMap<Name, Name> = (given.iter().zip(&taken))
            .flat_map(|(given, taken)| given.defines().into_iter().zip(taken.defines()))
            .collect();
        let key = (MemoKey(named.clone()), to[&name]);
        let held = self.read.borrow().get(&key).cloned();
        let shared = match held {
            Some(shared) => shared,
            None => {
                // One argument alone needs no role.
                let asked: Vec<usize> = (0..passed.len()).collect();
                let roles = match passed.len() < 2 {
                    true => vec![None; passed.len()],
                    false => roles(&places_read(&cone).0, name, passed.len(), &asked)?,
                };
                let shared = Arc::new(Reading::of(&named, &roles));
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
        let loops = match self.walked {
            true => 0,
            false => self.around.len(),
        };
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
        // The loops around a value, as far in as the innermost it reads, repeat it where two of their trips pass it
        // the same arguments: it reads one of them not at all, or through a quotient, a choice or a sum that is one
        // number at both, and is computed again there. That is a test of whole-number sums, asked of the trips and of
        // the trips again ([`presburger::somewhere`]). No cells and no trips are counted, so a range that follows
        // another coordinate, a guard and a size that is a name are read as they are, and the answer is of the value
        // alone, whatever box its table is solved to. One that reads no loop is moved out of them all by placement.
        let repeats = || -> Option<bool> {
            let held = passed.iter().chain(&placed);
            let table: Vec<Expression> = held.map(|held| held.value.clone()).collect();
            let read = |name: &Name| table.iter().any(|held| held.free_vars().contains(name));
            let walked = &walked[..=walked.iter().rposition(read)?];
            let again = |name: &Name| Name::new(&format!("_again_{name}"));
            let to: HashMap<Name, Expression> = (walked.iter())
                .map(|name| (*name, Expression::var(&again(name))))
                .collect();
            let mut both = ctx.clone();
            for name in walked {
                both.ranges.insert(again(name), *ctx.ranges.get(name)?);
                if let Some(bound) = ctx.bounds.get(name) {
                    both.bounds.insert(again(name), bound.substitute(&to));
                }
            }
            let joined = |by: Operation, tests: Vec<Expression>| {
                let both = |one, other| Expression::binary(by, one, other);
                tests.into_iter().reduce(both)
            };
            let moved = |name: &Name| {
                let (one, other) = (Expression::var(name), Expression::var(&again(name)));
                Expression::binary(Operation::NotEqual, one, other)
            };
            let apart = joined(Operation::LogicalOr, walked.iter().map(moved).collect())?;
            let moving: Vec<&Expression> = (table.iter())
                .filter(|held| held.free_vars().iter().any(|name| walked.contains(name)))
                .collect();
            let alike = moving.iter().map(|held| {
                Expression::binary(Operation::Equal, (*held).clone(), held.substitute(&to))
            });
            let test = joined(
                Operation::LogicalAnd,
                std::iter::once(apart).chain(alike).collect(),
            )?;
            let ask = || presburger::somewhere(&test, &both);
            probe::repeated_work(walked, &moving, &ctx, ask)
        };
        if !settled {
            probe::tally(|| "repeated work: not asked, it loads a buffer the body stores".into());
        }
        let repeated = settled && repeats().unwrap_or(false);
        let cell: Vec<Passed> = (index.iter())
            .map(|entry| Passed {
                value: summed(entry, &ctx),
            })
            .collect();
        let Some((_, cell)) = made_of(&cell, &axes, &ctx) else {
            return Ok(None);
        };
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
            tests: shared.tests.clone(),
            test: vec![false; passed.len()],
            ranked: vec![true; passed.len()],
            computes: cone.defined().iter().copied().collect(),
            cell,
            cell_at: None,
            read: shared.read.clone(),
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
    let table: Vec<Vec<Expression>> = (sites.iter())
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
    let found = solve_with_tests(&table, &ranges, &first.test).ok_or_else(unsolved)?;
    dump::keep();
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
    let asked: Vec<usize> = (alike.iter())
        .map(|(_, places)| places[0])
        .filter(|place| !over(*place).is_empty())
        .collect();
    let read = roles(&cone, first.result, count, &asked)?;
    let mut roles: Vec<Option<Option<Value>>> = vec![None; count];
    for (_, places) in &alike {
        let read = asked.iter().zip(&read).find(|(at, _)| **at == places[0]);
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

/// What the one subroutine of the values `sites` stands over: the box of its parameters, and what each argument of
/// the way is made of them. Values of one way over other buffers are calls of one subroutine where these are one.
pub(super) fn stands_over(sites: &[&Site]) -> Result<(Vec<Dim>, HashMap<Name, Expression>)> {
    let (extents, stands, _) = parameters_of(sites)?;
    Ok((extents, stands))
}

/// The values `sites`, which are read one way, as one value over the box of their parameters: the first's cone with
/// each argument what it is of the parameters, the name the cone gives the value, the parameters, each a coordinate
/// over what it stands over, and the cell the value is stored at where the sites are stores.
#[allow(clippy::type_complexity)]
pub(super) fn over_one_box(
    sites: &[&Site],
) -> Result<(Body, Name, Vec<Arc<Axis>>, Vec<Expression>)> {
    let first = sites[0];
    let (extents, stands, _) = parameters_of(sites)?;
    let axes = (extents.iter().enumerate())
        .map(|(position, extent)| Axis::new(&kept_name(position), extent.clone(), None))
        .collect();
    let cell = first.cell_at.into_iter().flat_map(|from| {
        let entries = &first.arguments[from..from + first.cell.len()];
        entries.iter().map(|entry| entry.substitute(&stands))
    });
    Ok((first.at(&stands), first.result, axes, cell.collect()))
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
    let made = outline_matched(body, &groups, roots, &|_| true)?;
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
    alone: &dyn Fn(&Site) -> bool,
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
        // Values at several places are one subroutine only where their calls fill its box: as many calls as it has
        // cells. Places that fill no box are computations of their own, alike and no more. Where all of them fill
        // none, the first two that fill one are its calls, and the others are read again.
        let filled = |some: &[&Site]| -> Result<Option<(Arc<Subroutine>, Vec<Exprs>)>> {
            let (target, passed) = one_subroutine(some)?;
            let cells = (target.axes.iter()).try_fold(1u128, |cells, axis| {
                cells.checked_mul(u128::try_from(axis.extent.as_static()?).ok()?)
            });
            let calls = |(site, args): (&&Site, &Exprs)| -> Option<u128> {
                let read: BTreeSet<Name> = args.iter().flat_map(|held| held.free_vars()).collect();
                read.iter().try_fold(1u128, |calls, name| {
                    let range = site.ctx.ranges.get(name)?;
                    calls.checked_mul(u128::try_from(range.hi - range.lo + 1).ok()?)
                })
            };
            let calls: Option<u128> = some.iter().zip(&passed).map(calls).sum();
            let short =
                some.len() > 1 && cells.zip(calls).is_some_and(|(cells, calls)| calls < cells);
            if some.len() > 1 {
                let args: Vec<Vec<Expression>> = passed.iter().map(|held| held.to_vec()).collect();
                let over = target.axes.iter().map(|axis| axis.extent.expression.text());
                let given: Vec<&SimplifyCtx> = some.iter().map(|site| &site.ctx).collect();
                let over: Vec<String> = over.collect();
                dump::decided("fills", [cells, calls], !short, &args, &over, &given);
            }
            Ok((!short).then_some((target, passed)))
        };
        let pairs =
            (0..sites.len()).flat_map(|one| (one + 1..sites.len()).map(move |other| (one, other)));
        let pairs = pairs.map(|(one, other)| vec![sites[one], sites[other]]);
        // And a value that is a subroutine at its one place is one where it fills a box with no other.
        let singles = sites
            .iter()
            .filter(|site| alone(site))
            .map(|site| vec![*site]);
        let (mut taken, mut asked) = (None, None);
        for some in [sites.clone()].into_iter().chain(pairs).chain(singles) {
            let made = filled(&some)?;
            asked.get_or_insert_with(dump::kept);
            if let Some((target, passed)) = made {
                taken = Some((some, target, passed));
                break;
            }
        }
        let (stood, sides) = match &taken {
            None => (Vec::new(), Vec::new()),
            Some((some, target, _)) => (
                (some.iter())
                    .filter_map(|site| sites.iter().position(|held| held.name == site.name))
                    .collect(),
                (target.axes.iter())
                    .map(|axis| axis.extent.as_static())
                    .collect(),
            ),
        };
        let ask = asked.unwrap_or_default();
        dump::grouped(ask, sites.len(), &stood, &sides);
        let Some((sites, target, passed)) = taken else {
            continue;
        };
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
    let Some((cone, at, _, axes, ..)) = opened(body, name, around, false, false)? else {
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
    use super::{outline_value, value_subroutine};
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
