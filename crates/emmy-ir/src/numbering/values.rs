//! The value numbering: every statement's number and parameters, by its ordinal in the pre-order walk.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Key, Number, Param, Tag, block_number, expression_key, hash_parts, params_key};
use crate::Name;
use crate::body::{Body, Seed, StmtRef, Subroutine, ordered_sibling_defs};
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expr, ExprClass, ExprType, Expression, Num};
use crate::hash::{WordMap, WordSet};
use crate::normalize::subroutines::{RETURN, nest};
use crate::normalize::{affine_node, affine_terms};
use crate::order::{commuting_runs, is_protocol};
use crate::statement::Statement;
use crate::text::structural_text;
use crate::types::value_types;

/// One body's numbering, by statement ordinal in pre-order.
#[derive(Default, Debug)]
pub struct Numbering {
    /// Statement (by its position) → ordinal.
    index: WordMap<StmtRef, usize>,
    pub refs: Vec<StmtRef>,
    /// Leaf statement → (number, parameters).
    pub numbers: Vec<Option<Value>>,
    /// Block statement → (header, parameters).
    pub blocks: Vec<Option<(Key, Vec<Param>)>>,
    /// Statement → the statements defining the names it reads.
    pub sources: Vec<Vec<usize>>,
    /// The ordinals of the statements under each block: its own past it, up to this one.
    pub ends: Vec<usize>,
    pub touching: HashMap<Name, Vec<usize>>,
    pub buffers: Vec<Name>,
    /// The accumulators whose value of the step before is read, by a statement ahead of their update or by an update
    /// that goes on from it, each once.
    pub states: Vec<Name>,
    /// Name → the value it holds last.
    pub values: HashMap<Name, Value>,
    /// The integers taken apart ([`numbered`]), in the order they were met: a parameter names one by
    /// its place in this list.
    pub sites: Vec<Site>,
    /// The operands of one commutative node that are alike once their integers are left out, where there are two or
    /// more: for each, the integers it holds, in one order. Which of them stands first is no part of the value, so
    /// the integers of one may be read as those of another.
    pub ties: Vec<Vec<Vec<i64>>>,
}

/// One integer [`numbered`] took apart: the node that holds it — the affine coordinate expression that
/// adds it, or the axis of the loop whose static extent it is — and its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub place: usize,
    pub value: i64,
}

impl Numbering {
    pub fn ordinal(&self, here: &StmtRef) -> usize {
        self.index[here]
    }
}

/// What a value is: its number, and the coordinate expressions the number is applied to, shared by all that hold it.
pub type Value = (Number, Arc<[Param]>);

/// The values in scope, with every change since a scope opened undone when it closes: a journal of each changed
/// name's previous value, so a block costs what it changes rather than a copy of every value defined ahead of it.
#[derive(Default)]
struct ScopedValues {
    values: WordMap<Name, Value>,
    journal: Vec<(Name, Option<Value>)>,
}

impl ScopedValues {
    fn get(&self, name: &Name) -> Option<&Value> {
        self.values.get(name)
    }

    fn contains_key(&self, name: &Name) -> bool {
        self.values.contains_key(name)
    }

    fn insert(&mut self, name: Name, value: Value) {
        let previous = self.values.insert(name, value);
        self.journal.push((name, previous));
    }

    fn remove(&mut self, name: &Name) {
        if let Some(previous) = self.values.remove(name) {
            self.journal.push((*name, Some(previous)));
        }
    }

    /// Where a scope opens: [`ScopedValues::close`] undoes every change made after it.
    fn open(&self) -> usize {
        self.journal.len()
    }

    fn close(&mut self, opened: usize) {
        while self.journal.len() > opened {
            let Some((name, previous)) = self.journal.pop() else {
                break;
            };
            match previous {
                Some(value) => self.values.insert(name, value),
                None => self.values.remove(&name),
            };
        }
    }
}

/// How a chain of one associative commutative operation is keyed: as one node over every term (`Flat`: two
/// associations of one sum number alike, which the normal form's order needs, since it orders a sum's terms by the
/// ranks the numbering gives), or as the tree it is spelled as (`Kept`: the clustered identity spells every FMA-class
/// tree as a chain of one representative, and which operand each term was is the tree's shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chains {
    Flat,
    Kept,
}

struct Context<'a> {
    out: Numbering,
    resource_key: &'a dyn Fn(&Name) -> Key,
    chains: Chains,
    env: ScopedValues,
    axes: WordMap<Name, Key>,
    loops: Vec<Name>,
    /// The loop depth each state was last seeded at by an `init`: a fold with no axes of its own at that depth is a
    /// step on the value its own trip seeded, which the loop around it does not carry.
    seeded_at: WordMap<Name, usize>,
    /// What each state held where the loop that goes on with it was entered.
    entered: ScopedValues,
    /// The number each state an `init` started holds, as long as nothing updated it.
    fresh: WordMap<Name, f64>,
    /// How many updates the run of commuting ones each state is in the middle of has, those in its loops counted.
    together: WordMap<Name, usize>,
    /// The states a statement reads ahead of their update; an update that goes on from the step before is no such read.
    read_ahead: WordSet<Name>,
    path: Vec<usize>,
    carried: WordSet<Name>,
    steps: &'a WordMap<Name, State>,
    binding: Vec<Name>,
    /// The statements whose value a read of each name takes: every update of a run behind one.
    defined_by: WordMap<Name, Vec<usize>>,
    depths_of: WordMap<Param, Vec<usize>>,
    /// Whether the integer a coordinate expression adds is a parameter of its own ([`Apart`](super::Apart)).
    apart: bool,
    /// The nodes that are places: what one adds is no number the body spells, and where two operands are otherwise
    /// alike it stands behind every number, in the order the places are met.
    places: &'a HashSet<usize>,
    /// Whether an integer written inside a subroutine the body calls is apart too ([`numbered_at`]).
    inside_calls: bool,
    /// With integers apart, the static extent of each loop around the statement: a parameter of what folds over the
    /// loop and of what is stored in it.
    extents: WordMap<Name, Param>,
    /// What each buffer holds that the body has stored to: a read of it behind a store is another value than one ahead.
    stored: WordMap<Name, Number>,
    /// The stores to each buffer so far, each by what it stores and where. A kernel stores a cell once, so they are a
    /// set: which of two stores stands first says nothing.
    stores: WordMap<Name, Vec<Key>>,
    /// The buffers the body stores to.
    written: WordSet<Name>,
    /// The barriers ahead of the statement: statements that name nothing, each told by what was stored ahead of it.
    behind: Option<Number>,
    /// The conditions around the statement.
    guards: Vec<Key>,
    /// The body numbered, and its value types once a scope asks for them: the runs of commuting updates read them.
    kernel: &'a Body,
    types: std::cell::OnceCell<HashMap<Name, DType>>,
}

/// An accumulator as a read of it ahead of its update sees it: the value of the step before.
struct State {
    /// Whether its loop starts it from nothing but what the operation says. One seeded elsewhere is told by its name.
    seeded: bool,
    /// How many updates it has.
    updates: usize,
    /// What its update computes, as far as that is known.
    update: Option<Value>,
}

/// A run of commuting updates of one accumulator while the numbering stands in it.
#[derive(Clone, Default)]
struct Run {
    /// What the accumulator holds ahead of the run.
    ahead: Option<Value>,
    /// What each update makes of that.
    members: Vec<Value>,
    /// The statements the accumulator is updated at.
    sources: Vec<usize>,
    /// The updates of the run around this one ([`Context::together`]).
    around: Option<usize>,
}

/// How many updates of the accumulator `name` `stmt` holds.
fn updates_of(stmt: &Statement, name: &Name) -> usize {
    match stmt {
        Statement::Accum(a) => (a.name == *name) as usize,
        _ => {
            let bodies = stmt.nested();
            let held = bodies.iter().flat_map(|body| body.stmts());
            held.map(|stmt| updates_of(stmt, name)).sum()
        }
    }
}

/// The accumulators of `body`, none of their updates known yet.
fn states_of(body: &Body) -> WordMap<Name, State> {
    fn walk(body: &Body, seeds: bool, out: &mut WordMap<Name, State>) {
        for stmt in body.stmts() {
            let inner = match &**stmt {
                Statement::Accum(a) => {
                    let held = out.entry(a.name).or_insert(State {
                        seeded: seeds,
                        updates: 0,
                        update: None,
                    });
                    held.seeded &= seeds;
                    held.updates += 1;
                    continue;
                }
                Statement::Init(init) => {
                    let held = out.entry(init.name).or_insert(State {
                        seeded: false,
                        updates: 0,
                        update: None,
                    });
                    held.seeded = false;
                    continue;
                }
                Statement::Loop(l) => l.seed,
                _ => seeds,
            };
            for child in stmt.nested() {
                walk(&child, inner, out);
            }
        }
    }
    let mut out = WordMap::default();
    walk(body, false, &mut out);
    out
}

/// What an axis is: its extent and, where it walks a window, the axis it windows.
fn axis_key(axis: &crate::axis::Axis) -> Key {
    let window = match &axis.window {
        None => Key::None,
        Some(window) => Key::tuple([
            Key::Bool(window.partition),
            window
                .parent
                .as_ref()
                .map_or(Key::None, |parent| axis_key(parent)),
        ]),
    };
    Key::tuple([
        expression_key(&axis.extent.expression, &mut |_| None),
        window,
    ])
}

/// What a statement says of an axis it binds, beside what its bodies do with it.
pub fn descriptor(axis: &crate::axis::Axis, stmt: &Statement) -> Key {
    let flags = match stmt {
        Statement::Loop(l) => Key::tuple([Key::Bool(l.unroll), Key::Bool(l.seed)]),
        other => Key::str(other.ty().name()),
    };
    Key::tuple([axis_key(axis), flags])
}

/// `plain`, what a loop says of its axis, and for a loop that walks a range or takes a step those too, spelled by
/// `spell`: how the loop walks, beside what its body does. A loop with neither keys as it always did.
pub fn walked(l: &crate::statement::Loop, plain: Key, spell: &dyn Fn(&Expression) -> Key) -> Key {
    let mut parts = vec![plain];
    if let Some((start, end)) = &l.range {
        parts.extend([spell(start), spell(end)]);
    }
    if let Some(step) = &l.step {
        parts.extend([Key::str("step"), spell(step)]);
    }
    match parts.len() {
        1 => parts.remove(0),
        _ => Key::tuple(parts),
    }
}

fn depths(key: &Key, out: &mut Vec<usize>) {
    if let Key::Tuple(parts) = key {
        if let [Key::Str(tag), Key::Int(depth)] = &parts[..]
            && &**tag == ExprType::Var.text()
        {
            out.push(*depth as usize);
            return;
        }
        for part in parts {
            depths(part, out);
        }
    }
}

impl Context<'_> {
    /// [`descriptor`], and for a loop that walks a range or takes a step those too, every coordinate around the
    /// loop spelled by its binding depth. A loop with neither keys as it always did.
    fn descriptor(&self, axis: &crate::axis::Axis, stmt: &Statement) -> Key {
        let mut plain = descriptor(axis, stmt);
        let Statement::Loop(l) = stmt else {
            return plain;
        };
        // With integers apart a loop's static extent is one more integer: the loop keys by the rest.
        if self.apart
            && Context::static_extent(axis).is_some()
            && let Key::Tuple(parts) = &mut plain
        {
            let window = match &parts[0] {
                Key::Tuple(axis) => axis[1].clone(),
                _ => Key::None,
            };
            parts[0] = Key::tuple([Key::str(OFFSET), window]);
        }
        walked(l, plain, &|e| self.by_depth(e))
    }

    fn static_extent(axis: &crate::axis::Axis) -> Option<i64> {
        axis.extent.expression.as_literal()?.value.int()
    }

    /// The parameter an integer taken apart is, and its record among the numbering's sites.
    fn site(&mut self, place: usize, value: i64) -> Param {
        let at = self.out.sites.len() as i64;
        self.out.sites.push(Site { place, value });
        let held = match self.places.contains(&place) {
            true => Key::tuple([Key::Int(at)]),
            false => Key::literal(value),
        };
        Param::new(Key::tuple([
            Key::tag(Tag::Expr),
            Key::tuple([Key::str(OFFSET), held, Key::literal(at)]),
        ]))
    }

    fn depth_of(&self, name: Name) -> Option<usize> {
        self.binding.iter().rposition(|bound| *bound == name)
    }

    fn reads_axis(&self, e: &Expression) -> bool {
        match &**e {
            Expr::Var(name) => self.axes.contains_key(name),
            Expr::Literal(_) | Expr::Builtin(_) => false,
            _ => e.children().iter().any(|c| self.reads_axis(c)),
        }
    }

    fn coordinate_only(&self, e: &Expression) -> bool {
        match &**e {
            Expr::Var(name) => self.axes.contains_key(name),
            Expr::Literal(_) | Expr::Builtin(_) => true,
            _ => e.children().iter().all(|c| self.coordinate_only(c)),
        }
    }

    /// A coordinate expression with every bound axis spelled by its binding depth, and every sum of coordinates in it
    /// as its affine form ([`Context::affine`]).
    fn by_depth(&self, e: &Expression) -> Key {
        expression_key(e, &mut |e| match self.affine(e) {
            Some((terms, offset)) => Some(Key::tuple([terms, Key::literal(offset)])),
            None => match &**e {
                Expr::Var(name) => self.depth_of(*name).map(bound_axis),
                _ => None,
            },
        })
    }

    /// The affine form of a coordinate expression that reads an axis: every axis with its multiple, the axes by
    /// binding depth, and the integer it adds. One and zero are written as any other multiple and offset are, so two
    /// reads of one shape are one shape whatever they are. `None` for an expression with no affine form over the
    /// axes, or one whose constant part is no integer.
    fn affine(&self, e: &Expression) -> Option<(Key, i64)> {
        if !self.reads_axis(e) || !self.coordinate_only(e) {
            return None;
        }
        let sum = Affine::of(e, &|name| self.axes.contains_key(&name))?;
        let mut terms = Vec::with_capacity(sum.terms.len());
        for (name, coeff) in sum.terms {
            terms.push((self.depth_of(name)?, coeff));
        }
        terms.sort_unstable();
        let terms = terms
            .into_iter()
            .map(|(depth, coeff)| Key::tuple([bound_axis(depth), Key::literal(coeff)]));
        Some((Key::tuple(terms), sum.constant))
    }

    /// A value expression as digest material: `abstract_`, with a commutative node's operands in the order of what
    /// they compute rather than how they are spelled, so two spellings of one value number alike. A chain of one
    /// associative commutative operation is one node over every term it sums, so two associations of one sum number
    /// alike too: the normal form orders a sum's terms by ranks the numbering gives, and a number that read the
    /// association would move with the order it decides.
    fn value_key(&mut self, e: &Expression, params: &mut Vec<Param>, ops: &mut Vec<Value>) -> Key {
        // A sum is one node over its affine form: every term with its coefficient, and the offset. The normal form
        // writes a sum's terms by sign and by ranks the numbering gives, so a number that read the order of the
        // terms, or which of them carries the negation, would move with the order it decides.
        let affine = match e.operation() {
            Some((op, args))
                if self.chains == Chains::Flat
                    && affine_node(op, args, ExprClass::Value)
                    && !(self.reads_axis(e) && self.coordinate_only(e)) =>
            {
                // A node the form does not take apart is its own single term, and is keyed as the operation it is.
                Some(affine_terms(e, ExprClass::Value))
                    .filter(|form| !form.terms.iter().any(|(_, term)| term == e))
            }
            _ => None,
        };
        let node = match (affine, e.operation()) {
            (Some(form), _) => Some((
                Key::tuple([
                    Key::str("Affine"),
                    Key::float(form.offset),
                    Key::Int(i64::from(form.float)),
                ]),
                form.terms
                    .into_iter()
                    .map(|(coefficient, term)| (Key::float(coefficient), term))
                    .collect::<Vec<_>>(),
            )),
            (None, Some((op, args))) if op.info().commutative && args.len() == 2 => {
                let terms = if op.info().associative && self.chains == Chains::Flat {
                    e.chain(op)
                } else {
                    args.to_vec()
                };
                Some((
                    Key::str(op.text()),
                    terms.into_iter().map(|term| (Key::None, term)).collect(),
                ))
            }
            _ => None,
        };
        if let Some((head, terms)) = node {
            // Each side is keyed once, into parameter, operand and resource lists of its own, and the sides are
            // laid into this node's lists in the order of what they compute: a parameter or resource first met
            // inside the node takes the index the content order gives it, not the one the spelling would.
            let mut sides: Vec<Side> = terms
                .iter()
                .map(|(weight, side)| {
                    let (mut params, mut ops) = (Vec::new(), Vec::new());
                    let key = self.value_key(side, &mut params, &mut ops);
                    Side {
                        order: Key::tuple([by_content(&key, &ops, &params), weight.clone()]),
                        weight: weight.clone(),
                        key,
                        ops,
                        params,
                    }
                })
                .collect();
            sides.sort_by(|a, b| a.order.cmp(&b.order));
            if self.apart {
                self.tied(&sides);
            }
            let mut keys = Vec::new();
            for side in sides {
                let placed: Vec<usize> = side
                    .params
                    .iter()
                    .map(|param| match params.iter().position(|p| p == param) {
                        Some(index) => index,
                        None => {
                            params.push(param.clone());
                            params.len() - 1
                        }
                    })
                    .collect();
                keys.push(Key::tuple([
                    side.weight,
                    relabeled(&side.key, ops.len() as i64, &placed),
                ]));
                ops.extend(side.ops);
            }
            return Key::tuple([Key::str(ExprType::Apply.text()), head, Key::Tuple(keys)]);
        }
        match &**e {
            Expr::Apply(..) | Expr::Ternary(..) | Expr::Cast(..) | Expr::FlatIndex(..)
                if !(self.reads_axis(e) && self.coordinate_only(e)) =>
            {
                let children: Vec<Key> = e
                    .children()
                    .iter()
                    .map(|child| self.value_key(child, params, ops))
                    .collect();
                let head = match &**e {
                    Expr::Apply(op, _) => {
                        vec![Key::str(ExprType::Apply.text()), Key::str(op.name())]
                    }
                    Expr::Ternary(..) => vec![Key::str(ExprType::Ternary.text())],
                    Expr::Cast(target, _) => vec![
                        Key::str(ExprType::Cast.text()),
                        Key::str(&target.to_string()),
                    ],
                    Expr::FlatIndex(buffer, _) => {
                        vec![Key::str(ExprType::FlatIndex.text()), Key::Str(*buffer)]
                    }
                    _ => vec![],
                };
                Key::tuple(head.into_iter().chain([Key::Tuple(children)]))
            }
            _ => self.abstract_(e, params, ops),
        }
    }

    /// Records the runs of `sides`, the operands of one commutative node in their order, that are alike once their
    /// integers are left out ([`Numbering::ties`]).
    fn tied(&mut self, sides: &[Side]) {
        let shape = |side: &Side| {
            let left_out = |param: &Param| match set_apart_of(param) {
                Some(_) => Key::None,
                None => Key::Param(param.clone()),
            };
            let shape = by_content_as(&side.key, &side.ops, &side.params, &left_out);
            Key::tuple([shape, side.weight.clone()])
        };
        let held = |side: &Side| -> Vec<i64> {
            let own = side.params.iter().filter_map(offset_of);
            let read = side
                .ops
                .iter()
                .flat_map(|value| value.1.iter().filter_map(offset_of));
            own.chain(read).collect()
        };
        let mut runs: Vec<(Key, Vec<Vec<i64>>)> = Vec::new();
        for side in sides {
            let (shape, held) = (shape(side), held(side));
            match runs.iter_mut().find(|(other, _)| *other == shape) {
                Some((_, run)) => run.push(held),
                None => runs.push((shape, vec![held])),
            }
        }
        for (_, run) in runs {
            let alike = run.iter().all(|held| held.len() == run[0].len());
            let apart = run
                .iter()
                .enumerate()
                .all(|(at, held)| !run[..at].contains(held));
            if run.len() > 1 && !run[0].is_empty() && alike && apart {
                self.out.ties.push(run);
            }
        }
    }

    /// The expression with every maximal coordinate-only subexpression a parameter and every SSA read an operand.
    fn abstract_(&mut self, e: &Expression, params: &mut Vec<Param>, ops: &mut Vec<Value>) -> Key {
        self.abstract_under(e, None, params, ops)
    }

    /// [`Context::abstract_`], with the node at `kept` keyed by its parts: the choice [`Context::added`] leaves.
    fn abstract_under(
        &mut self,
        e: &Expression,
        kept: Option<usize>,
        params: &mut Vec<Param>,
        ops: &mut Vec<Value>,
    ) -> Key {
        expression_key(e, &mut |e| {
            if self.apart && self.coordinate_only(e) {
                if kept == Some(Arc::as_ptr(&e.0) as usize) {
                    return None;
                }
                if let Some(key) = self.offset_apart(e, params) {
                    return Some(key);
                }
                if let (term, offset) = Context::added(e)
                    && Context::is_choice(term)
                {
                    // An integer coordinate with no affine form is a term of its own, its parts keyed one by one.
                    let at = Some(Arc::as_ptr(&term.0) as usize);
                    let term = self.abstract_under(term, at, params, ops);
                    return Some(self.with_added(term, e, offset, params));
                }
                // No affine form: its parts are keyed one by one, each with its own integer apart.
                if !matches!(&**e, Expr::Var(_) | Expr::Literal(_) | Expr::Builtin(_)) {
                    return None;
                }
            }
            if self.reads_axis(e) && self.coordinate_only(e) {
                let key = Param::new(Key::tuple([Key::tag(Tag::Expr), self.by_depth(e)]));
                let index = match params.iter().position(|p| *p == key) {
                    Some(index) => index,
                    None => {
                        params.push(key);
                        params.len() - 1
                    }
                };
                return Some(Key::tuple([
                    Key::tag(Tag::Coordinate),
                    Key::Int(index as i64),
                ]));
            }
            match &**e {
                Expr::Var(name) => Some(self.operand(name, ops)),
                _ => None,
            }
        })
    }

    /// An entry of an index or an argument of a call: [`Context::abstract_`], with the integer a loaded value adds
    /// apart as a coordinate's is.
    fn entry(&mut self, e: &Expression, params: &mut Vec<Param>, ops: &mut Vec<Value>) -> Key {
        if !self.apart || self.coordinate_only(e) {
            return self.abstract_(e, params, ops);
        }
        let (term, offset) = Context::added(e);
        let term = self.abstract_(term, params, ops);
        self.with_added(term, e, offset, params)
    }

    /// The key of `e`, the `term` with `offset` added, the integer apart.
    fn with_added(
        &mut self,
        term: Key,
        e: &Expression,
        offset: i64,
        params: &mut Vec<Param>,
    ) -> Key {
        params.push(self.site(Arc::as_ptr(&e.0) as usize, offset));
        let integer = Key::tuple([Key::tag(Tag::Coordinate), Key::Int(params.len() as i64 - 1)]);
        Key::tuple([Key::str("apart"), term, integer])
    }

    /// `e` as a term and the integer added to it, zero where none is written.
    fn added(e: &Expression) -> (&Expression, i64) {
        let Some((Operation::Add, [one, other])) = e.operation() else {
            return (e, 0);
        };
        match (one.int_literal(), other.int_literal()) {
            (_, Some(added)) => (one, added),
            (Some(added), _) => (other, added),
            _ => (e, 0),
        }
    }

    /// Whether `e`, an integer coordinate expression, is a choice between coordinates (`c ? i : 0`) or a digit of one
    /// (`i % 8`, `i / 8`), which have no affine form.
    fn is_choice(e: &Expression) -> bool {
        match e.operation() {
            Some((Operation::Remainder | Operation::Divide, [_, by])) => by.int_literal().is_some(),
            _ => matches!(&**e, Expr::Ternary(..)),
        }
    }

    /// An affine coordinate expression with the integer it adds taken apart: the form is every axis with its
    /// coefficient, the axes by binding depth, shared by every expression of that form as a parameter is; the
    /// integer is a parameter of its own at every place one is written, zero where none is. Two bodies that differ
    /// only in such integers then number alike, statement by statement, and differ in those parameters. `None` for
    /// an expression with no affine form over the axes, or one whose constant part is no integer.
    fn offset_apart(&mut self, e: &Expression, params: &mut Vec<Param>) -> Option<Key> {
        let mut parts = vec![Key::str("apart")];
        let offset = match &**e {
            Expr::Literal(lit) => lit.value.int()?,
            _ => {
                let (terms, offset) = self.affine(e)?;
                let key = Param::new(Key::tuple([Key::tag(Tag::Expr), terms]));
                let index = match params.iter().position(|p| *p == key) {
                    Some(index) => index,
                    None => {
                        params.push(key);
                        params.len() - 1
                    }
                };
                parts.push(Key::tuple([
                    Key::tag(Tag::Coordinate),
                    Key::Int(index as i64),
                ]));
                offset
            }
        };
        params.push(self.site(Arc::as_ptr(&e.0) as usize, offset));
        parts.push(Key::tuple([
            Key::tag(Tag::Coordinate),
            Key::Int(params.len() as i64 - 1),
        ]));
        Some(Key::Tuple(parts))
    }

    fn operand(&mut self, name: &Name, ops: &mut Vec<Value>) -> Key {
        if self.env.get(name).is_none() && self.carried.contains(name) {
            self.read_ahead.insert(*name);
        }
        self.held_here(name, ops)
    }

    /// What `name` holds where the statement stands, as an operand.
    fn held_here(&mut self, name: &Name, ops: &mut Vec<Value>) -> Key {
        if let Some(value) = self.env.get(name).cloned() {
            let value = self.running(name, value);
            ops.push(value);
            return Key::tuple([Key::tag(Tag::Operand), Key::Int(ops.len() as i64 - 1)]);
        }
        if self.carried.contains(name) {
            // A read of a carried state ahead of its update in the loop: the previous step's value.
            let Some(value) = self.before(name) else {
                return Key::tuple([Key::tag(Tag::State), (self.resource_key)(name)]);
            };
            ops.push(value);
            return Key::tuple([Key::tag(Tag::Operand), Key::Int(ops.len() as i64 - 1)]);
        }
        Key::tuple([Key::tag(Tag::Free), Key::Str(*name)])
    }

    /// The loops around this place that carry the accumulator `name` from one trip to the next, the outermost first:
    /// each one that updates it, in from the one that starts it. The value `name` holds here is the one of their step.
    fn carrying(&self, name: &Name) -> Vec<Name> {
        let mut carrying = Vec::new();
        for block in self.path.iter().rev() {
            let Statement::Loop(l) = &**self.out.refs[*block].stmt() else {
                continue;
            };
            let started = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Init(init) if init.name == *name);
            if l.body.stmts().iter().any(started) {
                break;
            }
            if l.body.escaping_states().contains(name) {
                carrying.push(l.axis.name);
                if l.seed {
                    break;
                }
            }
        }
        carrying.reverse();
        carrying
    }

    /// What a read of `name`, which holds `value`, takes. Inside the loops that carry an accumulator that is the sum up
    /// to their step, and behind them the whole of it.
    fn running(&mut self, name: &Name, value: Value) -> Value {
        if !self.steps.contains_key(name) {
            return value;
        }
        let depths = self.step_of(name);
        if depths.is_empty() {
            return value;
        }
        let (number, params) = value;
        let steps = depths.into_iter().map(bare);
        let params = params.iter().cloned().chain(steps).collect();
        (hash_parts([Key::tag(Tag::State), Key::Num(number)]), params)
    }

    /// The depths of the loops that carry the accumulator `name` here ([`Context::carrying`]).
    fn step_of(&self, name: &Name) -> Vec<usize> {
        (self.carrying(name).iter())
            .filter_map(|axis| self.depth_of(*axis))
            .collect()
    }

    /// The accumulator `name` read ahead of its update: what that computes, at the step the read stands at. `None` for
    /// storage a statement updates in place, which is no value of a step.
    fn before(&mut self, name: &Name) -> Option<Value> {
        let state = self.steps.get(name)?;
        if !self.out.states.contains(name) {
            self.out.states.push(*name);
        }
        let mut params: Vec<Param> = (self.step_of(name).into_iter()).map(bare).collect();
        let seed = match state.seeded {
            true => Key::None,
            false => (self.resource_key)(name),
        };
        let update = state.update.as_ref().map_or(Key::None, |(number, its)| {
            params.extend(its.iter().cloned());
            Key::Num(number.clone())
        });
        Some((
            hash_parts([Key::tag(Tag::State), seed, update]),
            params.into(),
        ))
    }

    /// The buffer `name`, as the caller spells it.
    fn resource(&mut self, name: &Name, touched: &mut Vec<Name>) -> Key {
        if !self.out.buffers.contains(name) {
            self.out.buffers.push(*name);
        }
        touched.push(*name);
        Key::tuple([Key::tag(Tag::Buffer), (self.resource_key)(name)])
    }

    /// What `buffer` holds where the statement stands: what was stored to it, and behind which barriers. It is the last
    /// thing two reads are told apart by.
    fn held(&self, buffer: &Name) -> Key {
        // A barrier says nothing of what nothing stores to.
        let behind = self.behind.as_ref();
        let behind = behind.filter(|_| self.written.contains(buffer));
        let held = [self.stored.get(buffer), behind];
        Key::tuple(held.map(|held| held.cloned().map_or(Key::None, Key::Num)))
    }

    /// A subroutine a call names: what it is, whatever its buffers are called, and the buffers it is bound to. With
    /// integers apart it is what it is once its own are left out, and those are parameters of the call: two bodies
    /// that call one computation at two places are one block at two places, with no call written out.
    fn callee(
        &mut self,
        target: &Subroutine,
        touched: &mut Vec<Name>,
        params: &mut Vec<Param>,
    ) -> Key {
        let buffers: Vec<Key> = target
            .buffers
            .iter()
            .map(|name| self.resource(name, touched))
            .collect();
        let held = target.buffers.iter().map(|name| self.held(name)).collect();
        let number = match self.apart && self.inside_calls {
            false => target.number(),
            true => {
                let (number, integers) = target.apart();
                // An integer of what is called is written nowhere in this body, and says so: no node of this body
                // is its place. Where it was written in the subroutine is no fact that outlives its reading. Every
                // call passes them: were they the first call's alone, which call stands first would be read.
                for site in integers {
                    let integer = self.site(INSIDE_A_CALL, site.value);
                    params.push(integer);
                }
                number.clone()
            }
        };
        Key::tuple([Key::Num(number), Key::Tuple(buffers), Key::Tuple(held)])
    }

    fn param_depths(&mut self, param: &Param) -> Vec<usize> {
        if let Some(found) = self.depths_of.get(param) {
            return found.clone();
        }
        let mut found = Vec::new();
        if let Key::Tuple(parts) = param.key()
            && parts.len() == 2
        {
            depths(&parts[1], &mut found);
        }
        found.sort_unstable();
        found.dedup();
        self.depths_of.insert(param.clone(), found.clone());
        found
    }

    /// The parent's parameters (`params` first, then each operand's in order) and each operand's map onto them.
    fn laid_out(ops: &[Value], params: &[Param]) -> (Arc<[Param]>, Vec<Key>) {
        let mut parent: Vec<Param> = params.to_vec();
        // Where each parameter first stands in the parent: a value with its integers apart carries one for every
        // integer it is computed from, so no parameter is looked for among the others one by one.
        let mut places: WordMap<&Param, usize> = WordMap::default();
        places.reserve(params.len());
        for (place, param) in params.iter().enumerate() {
            places.entry(param).or_insert(place);
        }
        let mut mapped = Vec::with_capacity(ops.len());
        for (number, its) in ops {
            let positions: Box<[u32]> = (its.iter())
                .map(|param| {
                    let place = *places.entry(param).or_insert_with(|| {
                        parent.push(param.clone());
                        parent.len() - 1
                    });
                    place as u32
                })
                .collect();
            mapped.push(Key::tuple([
                Key::Num(number.clone()),
                Key::Places(positions),
            ]));
        }
        // The first operand's parameters are the parent's where nothing stands ahead of them or adds to them.
        let parent = match ops {
            [(_, first), ..] if params.is_empty() && first.len() == parent.len() => first.clone(),
            _ => parent.into(),
        };
        (parent, mapped)
    }

    /// Number `tag`/`payload` over `ops`, unifying parameters by their expression; `bound` axes reduce.
    fn compose(
        &mut self,
        tag: Tag,
        payload: Key,
        ops: Vec<Value>,
        params: &[Param],
        bound: &[Name],
    ) -> Value {
        let (parent, mapped) = Context::laid_out(&ops, params);
        let mut reduced = Key::Tuple(vec![]);
        let mut left = parent.clone();
        if !bound.is_empty() {
            let mut bound_depths: Vec<usize> = bound
                .iter()
                .filter_map(|name| self.depth_of(*name))
                .collect();
            bound_depths.sort_unstable();
            bound_depths.dedup();
            let reads_bound = |this: &mut Context, param: &Param| {
                this.param_depths(param)
                    .iter()
                    .any(|d| bound_depths.contains(d))
            };
            let reduced_indices: Vec<usize> = (0..parent.len())
                .filter(|&i| reads_bound(self, &parent[i]))
                .collect();
            let mut kept: Vec<Param> = parent
                .iter()
                .filter(|param| !reads_bound(self, param))
                .cloned()
                .collect();
            for param in parent.iter() {
                if reads_bound(self, param) {
                    // A bound composite still reads its free coordinates: they stay as bare parameters of the reduce.
                    for depth in self.param_depths(param) {
                        if !bound_depths.contains(&depth) {
                            let free = bare(depth);
                            if !kept.contains(&free) {
                                kept.push(free);
                            }
                        }
                    }
                }
            }
            fn bound_form(value: &Key, bound_depths: &[usize], kept: &[Param]) -> Key {
                if let Key::Tuple(parts) = value {
                    if let [Key::Str(tag), Key::Int(depth)] = &parts[..]
                        && &**tag == ExprType::Var.text()
                    {
                        let depth = *depth as usize;
                        if let Some(position) = bound_depths.iter().position(|d| *d == depth) {
                            return Key::tuple([Key::tag(Tag::Bound), Key::Int(position as i64)]);
                        }
                        let bare = Param::new(Key::tuple([Key::tag(Tag::Expr), value.clone()]));
                        let position = kept
                            .iter()
                            .position(|p| *p == bare)
                            .map_or(-1, |p| p as i64);
                        return Key::tuple([Key::tag(Tag::Parameter), Key::Int(position)]);
                    }
                    return Key::Tuple(
                        parts
                            .iter()
                            .map(|part| bound_form(part, bound_depths, kept))
                            .collect(),
                    );
                }
                value.clone()
            }
            reduced = Key::Tuple(
                reduced_indices
                    .iter()
                    .map(|&index| {
                        let form = match parent[index].key() {
                            Key::Tuple(parts) if parts.len() == 2 => &parts[1],
                            other => other,
                        };
                        Key::tuple([
                            Key::Int(index as i64),
                            bound_form(form, &bound_depths, &kept),
                        ])
                    })
                    .collect(),
            );
            left = kept.into();
        }
        let number = hash_parts([Key::tag(tag), payload, Key::Tuple(mapped), reduced]);
        (number, left)
    }

    fn define(&mut self, ordinal: usize, stmt: &Statement, names: &[Name], value: Value) {
        self.out.sources[ordinal] = stmt
            .deps()
            .iter()
            .flat_map(|name| self.defined_by.get(name).cloned().unwrap_or_default())
            .collect();
        // Two names one statement defines are two values (a vector load's lanes, a row reduce's top and bottom
        // halves): each is the statement's value at its position.
        for (position, name) in names.iter().enumerate() {
            let own = if names.len() > 1 {
                (
                    hash_parts([Key::Num(value.0.clone()), Key::Int(position as i64)]),
                    value.1.clone(),
                )
            } else {
                value.clone()
            };
            self.out.values.insert(*name, own.clone());
            self.env.insert(*name, own);
            self.defined_by.insert(*name, vec![ordinal]);
        }
        self.out.numbers[ordinal] = Some(value);
    }

    /// Any statement type: its shape with names abstracted, its expressions as parameters and operands.
    fn generic(
        &mut self,
        stmt: &Arc<Statement>,
        ops: &mut Vec<Value>,
        params: &mut Vec<Param>,
        touched: &mut Vec<Name>,
    ) -> Key {
        let expressions: Vec<Key> = stmt
            .expressions()
            .iter()
            .map(|e| self.abstract_(e, params, ops))
            .collect();
        let mut names: HashMap<Name, Name> = HashMap::new();
        // The shell is the statement without its bodies and with one mark for each expression, which are keyed above.
        // It is printed with a stand-in name per operand, and the operands stand beside the text.
        let nested = stmt.nested();
        let shell = if nested.is_empty() {
            stmt.clone()
        } else {
            Statement::rebuild_bodies(stmt, nested.iter().map(|_| Body::empty()).collect())
        };
        let marker = Expression::var("$expr");
        let shell = Statement::map_expressions(&shell, &mut |_| marker.clone());
        names.insert("$expr".into(), "$expr".into());
        let mut operands: Vec<Key> = Vec::new();
        let defined: Vec<Name> = stmt
            .defines()
            .into_iter()
            .chain(stmt.local_decls())
            .collect();
        for (index, name) in defined.iter().enumerate() {
            names.insert(*name, format!("$d{index}").into());
        }
        // A name the statement both reads and defines is updated in place (a shuffle's state, a fragment an MMA
        // accumulates into): it is spelled as the definition, and the value it read is an operand of its own.
        let mut in_place: Vec<Key> = Vec::new();
        for name in shell.deps() {
            if names.contains_key(&name) {
                if defined.contains(&name) {
                    in_place.push(self.operand(&name, ops));
                }
                continue;
            }
            let key = self.operand(&name, ops);
            names.insert(name, placeholder(&mut operands, key));
        }
        for name in self.axes.keys() {
            names.entry(*name).or_insert_with(|| "$axis".into());
        }
        for (index, axis) in stmt.bound_axes().iter().enumerate() {
            names.insert(axis.name, format!("$b{index}").into());
        }
        for name in stmt
            .external_reads()
            .into_iter()
            .chain(stmt.external_writes())
        {
            if names.contains_key(&name) {
                continue;
            }
            let key = if self.env.contains_key(&name) {
                self.operand(&name, ops)
            } else {
                self.resource(&name, touched)
            };
            names.insert(name, placeholder(&mut operands, key));
        }
        let shell = Statement::rename(&shell, &names);
        let text = structural_text(&Statement::rename_buffers(&shell, &names));
        Key::tuple([
            Key::text(text),
            Key::Tuple(expressions),
            Key::Tuple(operands),
            Key::Tuple(in_place),
        ])
    }

    /// The runs of two or more commuting updates of one accumulator in the scope `body`
    /// ([`commuting_runs`](crate::order::commuting_runs)): none where no state is updated by two of its statements.
    fn runs(&self, body: &Body) -> Vec<(Name, Vec<usize>)> {
        let mut seen = HashSet::new();
        let mut twice = (body.stmts().iter()).flat_map(|stmt| ordered_sibling_defs(stmt));
        match twice.any(|name| body.defined_states().contains(&name) && !seen.insert(name)) {
            true => commuting_runs(body, self.types.get_or_init(|| value_types(self.kernel))),
            false => Vec::new(),
        }
    }

    /// Updates that commute are a set: each reads the accumulator as it stood ahead of its run, and behind the run the
    /// accumulator is every update's value, in the order of what each computes.
    fn visit(&mut self, body: &Body) {
        self.carried.extend(body.defined_states().iter().cloned());
        let runs = self.runs(body);
        // A loop that updates two accumulators is one update in a run of each.
        let mut runs_at: HashMap<usize, Vec<usize>> = HashMap::new();
        for (run, (_, sites)) in runs.iter().enumerate() {
            for site in sites {
                runs_at.entry(*site).or_default().push(run);
            }
        }
        let mut held = vec![Run::default(); runs.len()];
        for index in 0..body.len() {
            let here = runs_at.remove(&index).unwrap_or_default();
            for &run in &here {
                let (name, sites) = &runs[run];
                if sites[0] == index {
                    held[run].ahead = self.env.get(name).cloned();
                    let within = sites
                        .iter()
                        .map(|site| updates_of(&body.stmts()[*site], name));
                    let around = self.together.get(name).copied();
                    held[run].around = around;
                    let most = within.sum::<usize>().max(around.unwrap_or(0));
                    self.together.insert(*name, most);
                } else if let Some(ahead) = held[run].ahead.clone() {
                    self.env.insert(*name, ahead);
                } else {
                    self.env.remove(name);
                }
            }
            self.visit_statement(body, index);
            for run in here {
                let (name, sites) = &runs[run];
                held[run].members.extend(self.env.get(name).cloned());
                let sources = self.defined_by.get(name).cloned().unwrap_or_default();
                held[run].sources.extend(sources);
                if sites.last() != Some(&index) {
                    continue;
                }
                let Run {
                    mut members,
                    mut sources,
                    around,
                    ..
                } = std::mem::take(&mut held[run]);
                match around {
                    Some(around) => self.together.insert(*name, around),
                    None => self.together.remove(name),
                };
                members.sort_by_cached_key(|value| {
                    Key::tuple([Key::Num(value.0.clone()), params_key(&value.1)])
                });
                let numbers = members.iter().map(|value| Key::Num(value.0.clone()));
                let number = hash_parts([Key::tag(Tag::Reduce), Key::tuple(numbers)]);
                let params = members.iter().flat_map(|value| value.1.iter().cloned());
                let params: Arc<[Param]> = params.collect();
                self.out
                    .values
                    .insert(*name, (number.clone(), params.clone()));
                self.env.insert(*name, (number, params));
                sources.sort_unstable();
                sources.dedup();
                self.defined_by.insert(*name, sources);
            }
        }
    }

    fn visit_statement(&mut self, body: &Body, index: usize) {
        {
            let here = body.at(index);
            let stmt = here.stmt().clone();
            let ordinal = self.out.refs.len();
            self.out.index.insert(here.clone(), ordinal);
            self.out.refs.push(here);
            self.out.numbers.push(None);
            self.out.blocks.push(None);
            self.out.ends.push(ordinal + 1);
            self.out.sources.push(Vec::new());
            let mut touched: Vec<Name> = Vec::new();
            let mut params: Vec<Param> = Vec::new();
            let mut ops: Vec<Value> = Vec::new();
            match &*stmt {
                Statement::Load(s) => {
                    let index: Vec<Key> = s
                        .index
                        .iter()
                        .map(|e| self.entry(e, &mut params, &mut ops))
                        .collect();
                    let buffer = if self.env.contains_key(&s.input) {
                        self.operand(&s.input, &mut ops)
                    } else {
                        self.resource(&s.input, &mut touched)
                    };
                    // A load's type is its buffer's fact, which the buffer's key holds: a load that says it and one
                    // that does not are one value.
                    let payload = Key::tuple([
                        buffer,
                        Key::Tuple(index),
                        Key::Str(s.carried),
                        Key::Int(s.names.len() as i64),
                        self.held(&s.input),
                    ]);
                    let value = self.compose(Tag::Load, payload, ops, &params, &[]);
                    let names = s.names.to_vec();
                    self.define(ordinal, &stmt, &names, value);
                }
                Statement::Assign(s) => {
                    let payload = Key::tuple([
                        Key::option(s.dtype.as_ref().map(|d| d.text())),
                        self.value_key(&s.value, &mut params, &mut ops),
                    ]);
                    let value = self.compose(Tag::Assign, payload, ops, &params, &[]);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Init(s) => {
                    let payload = Key::tuple([Key::float(s.identity.0), Key::str(s.dtype.text())]);
                    let value = self.compose(Tag::Init, payload, vec![], &[], &[]);
                    self.seeded_at.insert(s.name, self.loops.len());
                    self.fresh.insert(s.name, s.identity.0);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Accum(s) => {
                    let redirected = s.base.as_ref().is_some_and(|base| *base != s.name);
                    let value_key = self.value_key(&s.value, &mut params, &mut ops);
                    // A fold the back edge of its loop seeds (the first update of a state its loop carries, read as
                    // the step before) is the whole reduction of its value. A fold whose state already holds a value
                    // here (a seed in its own scope, an update ahead of it: an unrolled loop's copies, a merge of
                    // partials after their loop) is one step on that value, and its number keeps it.
                    let base_key = match &s.base {
                        Some(base) if redirected => self.operand(base, &mut ops),
                        _ if self.env.contains_key(&s.name) => self.operand(&s.name, &mut ops),
                        // In a loop that does not start it, the sum goes on from what it held ahead of the loop, unless
                        // that is what the operation starts from anyway.
                        _ if let Some(ahead) = self.entered.get(&s.name)
                            && (self.fresh.get(&s.name))
                                .is_none_or(|held| s.op.seed() != Some(*held)) =>
                        {
                            ops.push(ahead.clone());
                            Key::tuple([Key::tag(Tag::Operand), Key::Int(ops.len() as i64 - 1)])
                        }
                        // An update goes on from what the others left the step before, where it is not in one run
                        // with all of them.
                        _ if (self.steps.get(&s.name)).is_some_and(|state| {
                            state.updates > self.together.get(&s.name).copied().unwrap_or(1)
                        }) =>
                        {
                            self.held_here(&s.name, &mut ops)
                        }
                        _ => Key::None,
                    };
                    // A fold with no axes of its own folds over the loop around it, which carries its state, unless its
                    // state was seeded in that loop's own trip: then it is one step on that seed (an unrolled copy),
                    // and its value reads whatever coordinate its operand does.
                    let own_trip = self.seeded_at.get(&s.name) == Some(&self.loops.len());
                    let bound: Vec<Name> = if !s.axes.is_empty() {
                        s.axes.to_vec()
                    } else if own_trip {
                        Vec::new()
                    } else {
                        self.loops.last().cloned().into_iter().collect()
                    };
                    let descriptors: Vec<Key> = bound
                        .iter()
                        .map(|axis| self.axes.get(axis).cloned().unwrap_or(Key::None))
                        .collect();
                    params.extend(
                        bound
                            .iter()
                            .filter_map(|axis| self.extents.get(axis).cloned()),
                    );
                    let payload = Key::tuple([
                        Key::str(s.op.name()),
                        Key::option(s.dtype.as_ref().map(|d| d.text())),
                        Key::Tuple(descriptors),
                        Key::tuple([value_key, base_key]),
                        Key::Tuple(self.guards.clone()),
                    ]);
                    self.fresh.remove(&s.name);
                    let value = self.compose(Tag::Reduce, payload, ops, &params, &bound);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Select(s) => {
                    let mut payload = Vec::new();
                    for branch in s.branches.iter() {
                        let value = self.operand(&branch.value, &mut ops);
                        let select = self.abstract_(&branch.select, &mut params, &mut ops);
                        payload.push(Key::tuple([value, select]));
                    }
                    let value = self.compose(Tag::Select, Key::Tuple(payload), ops, &params, &[]);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Call(s) => {
                    let target = self.callee(&s.target.0, &mut touched, &mut params);
                    // The recurrence a value of a step reads is part of what it computes.
                    let recur = match &s.recur {
                        Some(held) => self.callee(&held.0, &mut touched, &mut params),
                        None => Key::None,
                    };
                    let args: Vec<Key> = s
                        .args
                        .iter()
                        .map(|e| self.entry(e, &mut params, &mut ops))
                        .collect();
                    let payload = Key::tuple([target, recur, Key::Tuple(args)]);
                    let value = self.compose(Tag::Call, payload, ops, &params, &[]);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Write(s) => {
                    let index: Vec<Key> = s
                        .index
                        .iter()
                        .map(|e| self.entry(e, &mut params, &mut ops))
                        .collect();
                    let values: Vec<Key> = s
                        .values
                        .iter()
                        .map(|name| self.operand(name, &mut ops))
                        .collect();
                    let buffer = if self.env.contains_key(&s.output) {
                        self.operand(&s.output, &mut ops)
                    } else {
                        self.resource(&s.output, &mut touched)
                    };
                    let around = self.loops.iter();
                    params.extend(around.filter_map(|axis| self.extents.get(axis).cloned()));
                    let payload = Key::tuple([
                        buffer,
                        Key::Tuple(index),
                        Key::Tuple(values),
                        Key::option(s.value_dtype.as_ref().map(|d| d.text())),
                        Key::Bool(s.atomic),
                        Key::Str(s.swizzle),
                        // It stores in every loop around it, whichever its index reads.
                        Key::tuple(self.loops.iter().map(|axis| self.axes[axis].clone())),
                        Key::Tuple(self.guards.clone()),
                        // The stores ahead of it are no part of a store: only the barriers it stands behind.
                        (self.behind.clone()).map_or(Key::None, Key::Num),
                    ]);
                    let value = self.compose(Tag::Store, payload, ops, &params, &[]);
                    self.define(ordinal, &stmt, &[], value.clone());
                    // What a later load of the buffer reads is what was stored, not where: an integer set apart
                    // is told by the place it is written at, which moves with the order of the statements.
                    let said = value.1.iter().map(|param| match offset_of(param) {
                        Some(_) => Key::None,
                        None => Key::Param(param.clone()),
                    });
                    let this = hash_parts([Key::Num(value.0), Key::Tuple(said.collect())]);
                    let held = self.stores.entry(s.output).or_default();
                    held.push(Key::Num(this));
                    held.sort();
                    let now = hash_parts([Key::Tuple(held.clone())]);
                    self.stored.insert(s.output, now);
                }
                _ if !stmt.nested().is_empty() => {
                    let header = match &*stmt {
                        Statement::Loop(l) => {
                            if let (true, Some(extent)) =
                                (self.apart, Context::static_extent(&l.axis))
                            {
                                let site = self.site(Arc::as_ptr(&l.axis) as usize, extent);
                                self.extents.insert(l.axis.name, site);
                            }
                            Key::tuple([Key::tag(Tag::Loop), self.descriptor(&l.axis, &stmt)])
                        }
                        Statement::Cond(c) => {
                            let cond = self.abstract_(&c.cond, &mut params, &mut ops);
                            let (number, kept) =
                                self.compose(Tag::Cond, Key::tuple([cond]), ops, &params, &[]);
                            params = kept.to_vec();
                            Key::tuple([Key::tag(Tag::Cond), Key::Num(number)])
                        }
                        _ => {
                            let shape = self.generic(&stmt, &mut ops, &mut params, &mut touched);
                            let (number, kept) = self.compose(Tag::Block, shape, ops, &params, &[]);
                            params = kept.to_vec();
                            Key::tuple([Key::tag(Tag::Block), Key::Num(number)])
                        }
                    };
                    let is_loop = matches!(&*stmt, Statement::Loop(_));
                    if !is_loop {
                        self.guards
                            .push(Key::tuple([header.clone(), params_key(&params)]));
                    }
                    self.out.blocks[ordinal] = Some((header, params));
                    self.out.sources[ordinal] = stmt
                        .deps()
                        .iter()
                        .flat_map(|name| self.defined_by.get(name).cloned().unwrap_or_default())
                        .collect();
                    let bound = stmt.bound_axes();
                    let opened = self.env.open();
                    let saved_axes: Vec<(Name, Option<Key>)> = bound
                        .iter()
                        .map(|axis| (axis.name, self.axes.get(&axis.name).cloned()))
                        .collect();
                    for axis in &bound {
                        let key = self.descriptor(axis, &stmt);
                        self.axes.insert(axis.name, key);
                        self.binding.push(axis.name);
                    }
                    let entered = self.entered.open();
                    if let Statement::Loop(l) = &*stmt {
                        self.loops.push(bound[0].name);
                        // A state the loop updates is read inside it as the step before, whatever bound it ahead of
                        // the loop (an `init` seed): the back edge carries it.
                        for child in stmt.nested() {
                            for name in child.defined_states() {
                                if l.seed {
                                    self.entered.remove(name);
                                } else if let Some(ahead) = self.env.get(name).cloned() {
                                    self.entered.insert(*name, ahead);
                                }
                                self.env.remove(name);
                            }
                        }
                    }
                    self.path.push(ordinal);
                    // Each branch of a condition starts from what the names held ahead of it, under a guard of its own.
                    let mut exported: Vec<(Name, Value)> = Vec::new();
                    for (place, child) in stmt.nested().iter().enumerate() {
                        if let (Some(guard), 1) = (self.guards.last_mut(), place) {
                            *guard = Key::tuple([Key::tag(Tag::State), guard.clone()]);
                        }
                        let branch = self.env.open();
                        self.visit(child);
                        for name in child.defined_states() {
                            let Some(value) = self.env.get(name).cloned() else {
                                continue;
                            };
                            match exported.iter_mut().find(|(held, _)| held == name) {
                                None => exported.push((*name, value)),
                                Some((_, held)) => {
                                    let both =
                                        [&*held, &value].map(|side| Key::Num(side.0.clone()));
                                    let number =
                                        hash_parts([Key::tag(Tag::State), Key::tuple(both)]);
                                    held.0 = number;
                                    held.1 = held.1.iter().chain(&*value.1).cloned().collect();
                                }
                            }
                        }
                        self.env.close(branch);
                    }
                    self.path.pop();
                    self.out.ends[ordinal] = self.out.refs.len();
                    let keep = self.binding.len() - bound.len();
                    self.binding.truncate(keep);
                    match is_loop {
                        true => drop(self.loops.pop()),
                        false => drop(self.guards.pop()),
                    }
                    self.entered.close(entered);
                    self.env.close(opened);
                    for (name, value) in exported {
                        self.env.insert(name, value);
                    }
                    for (name, previous) in saved_axes {
                        match previous {
                            None => {
                                self.axes.remove(&name);
                            }
                            Some(key) => {
                                self.axes.insert(name, key);
                            }
                        }
                    }
                }
                _ => {
                    let shape = self.generic(&stmt, &mut ops, &mut params, &mut touched);
                    let defined: Vec<Name> = stmt
                        .defines()
                        .into_iter()
                        .chain(stmt.local_decls())
                        .collect();
                    let shape = match is_protocol(&stmt) {
                        false => shape,
                        true => {
                            let mut stored: Vec<Key> =
                                self.stored.values().cloned().map(Key::Num).collect();
                            stored.sort();
                            let ahead = self.behind.take().map_or(Key::None, Key::Num);
                            let here = Key::tuple([shape, ahead, Key::Tuple(stored)]);
                            self.behind = Some(hash_parts([here.clone()]));
                            here
                        }
                    };
                    let value = self.compose(Tag::Other, shape, ops, &params, &[]);
                    self.define(ordinal, &stmt, &defined, value);
                }
            }
            for name in touched {
                self.out.touching.entry(name).or_default().push(ordinal);
            }
        }
    }
}

/// The axis bound at `depth`, as an expression's key spells it.
fn bound_axis(depth: usize) -> Key {
    Key::tuple([Key::str(ExprType::Var.text()), Key::Int(depth as i64)])
}

/// Number every statement of `body`; `resource_key` spells a buffer or carried state in a payload.
pub fn value_numbers(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
) -> Numbering {
    numbered(body, resource_key, chains, false)
}

/// The coordinate bound at `depth` as a parameter.
fn bare(depth: usize) -> Param {
    Param::new(Key::tuple([Key::tag(Tag::Expr), bound_axis(depth)]))
}

/// The place of an integer that stands inside a subroutine a body calls: no node of the body, so nothing writes it.
const INSIDE_A_CALL: usize = 0;

/// What marks a parameter as the integer a coordinate expression adds, beside the integer and the place it is
/// written at ([`numbered`]).
const OFFSET: &str = "offset";

/// What a parameter of [`numbered`] that is an integer set apart is told by, and which of the numbering's sites it
/// is, in the order the body's statements are numbered: the integer, or for a place where it stands among the
/// places. `None` for a parameter that is a coordinate form.
fn set_apart_of(param: &Param) -> Option<(&Key, i64)> {
    match param.key() {
        Key::Tuple(parts) => match &parts[..] {
            [_, Key::Tuple(held)] => match &held[..] {
                [Key::Str(mark), told, Key::Literal(Num::Int(site))] if &**mark == OFFSET => {
                    Some((told, *site))
                }
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// Which of the numbering's sites a parameter of [`numbered`] that is an integer set apart is, in the order the
/// body's statements are numbered; `None` for a parameter that is a coordinate form.
pub(super) fn offset_of(param: &Param) -> Option<i64> {
    Some(set_apart_of(param)?.1)
}

/// [`value_numbers`], and where `apart`, with the integer every affine coordinate expression adds and every static
/// extent a parameter of its own: the copies of one step, which read at successive offsets and mask at successive
/// bounds, number alike and differ in those parameters.
pub(super) fn numbered(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
    apart: bool,
) -> Numbering {
    numbered_at(
        body,
        resource_key,
        chains,
        apart,
        &HashSet::new(),
        true,
        &HashMap::new(),
    )
}

/// [`numbered`] where the nodes `places` are places: each an integer set apart that is no number the body spells.
/// With `inside_calls` off a call is told by the subroutine it calls, whole. Two steps of a chain call two
/// subroutines that are one computation at two places, and the integers inside those are apart with their own. A
/// value of a kernel calls the subroutine the rule made of what it holds, the same one at every place: there the
/// integers inside say nothing more, and a value would carry those of everything it reaches. `ahead` are the values of
/// the names the body reads and does not define.
pub(super) fn numbered_at(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
    apart: bool,
    places: &HashSet<usize>,
    inside_calls: bool,
    ahead: &HashMap<Name, Value>,
) -> Numbering {
    // What a state holds is what its update computes, which may read another state so: the body is numbered again under
    // what the states were found to be, twice for each of them, as many times as it takes to tell two bodies of that
    // many states apart. An update that goes on from what the others left needs fewer: once a round tells no more
    // states apart than the one before it, no later one does.
    let mut steps = states_of(body);
    let (mut round, mut apart_before) = (0, 1);
    loop {
        let mut context = Context {
            out: Numbering::default(),
            resource_key,
            chains,
            env: ScopedValues {
                values: ahead
                    .iter()
                    .map(|(name, held)| (*name, held.clone()))
                    .collect(),
                journal: Vec::new(),
            },
            axes: WordMap::default(),
            loops: Vec::new(),
            seeded_at: WordMap::default(),
            entered: ScopedValues::default(),
            fresh: WordMap::default(),
            together: WordMap::default(),
            read_ahead: WordSet::default(),
            path: Vec::new(),
            carried: WordSet::default(),
            steps: &steps,
            binding: Vec::new(),
            defined_by: WordMap::default(),
            depths_of: WordMap::default(),
            apart,
            places,
            inside_calls,
            extents: WordMap::default(),
            stored: WordMap::default(),
            stores: WordMap::default(),
            written: body.buffers().1.iter().copied().collect(),
            behind: None,
            guards: Vec::new(),
            kernel: body,
            types: std::cell::OnceCell::new(),
        };
        context.visit(body);
        let (out, read_ahead) = (context.out, context.read_ahead);
        let ahead = out.states.iter().filter(|name| read_ahead.contains(name));
        let held: HashSet<_> = out.states.iter().map(|name| out.values.get(name)).collect();
        let settled = round >= 2 * ahead.count() && held.len() == apart_before;
        if round == 2 * out.states.len() || settled {
            return out;
        }
        apart_before = held.len();
        round += 1;
        for name in &out.states {
            let held = steps
                .get_mut(name)
                .expect("a state read is one of the body's");
            held.update = out.values.get(name).cloned();
        }
    }
}

/// What a subroutine is once its integers are left out, and those integers ([`Apart`](super::Apart)), its own and
/// those of what it calls: [`subroutine_number`] of the block read so.
pub fn subroutine_apart(sub: &Subroutine) -> (Number, Vec<Site>) {
    let place = |name: &Name| match sub.buffers.iter().position(|held| held == name) {
        Some(place) => Key::Int(place as i64),
        None => Key::Str(*name),
    };
    let stored = super::Apart::of(&nest(sub, RETURN), &place);
    let seed = match &sub.seed {
        Some(Seed::Value(seed)) => Key::tuple([
            Key::Num(seed.number()),
            Key::tuple(seed.buffers.iter().map(place)),
        ]),
        Some(Seed::Number(number)) => expression_key(
            &Expression::literal(number.value, number.dtype),
            &mut |_| None,
        ),
        None => Key::None,
    };
    let number = hash_parts([Key::tag(Tag::Call), Key::Num(stored.number), seed]);
    (number, stored.integers)
}

/// What a subroutine is: the block that stores it at its parameters and the seed it starts from, its buffers by their
/// places, so one definition bound to other buffers keeps its number.
pub fn subroutine_number(sub: &Subroutine) -> Number {
    let place = |name: &Name| match sub.buffers.iter().position(|held| held == name) {
        Some(place) => Key::Int(place as i64),
        None => Key::Str(*name),
    };
    let stored = block_number(&nest(sub, RETURN), &place);
    let seed = match &sub.seed {
        Some(Seed::Value(seed)) => Key::tuple([
            Key::Num(seed.number()),
            Key::tuple(seed.buffers.iter().map(place)),
        ]),
        Some(Seed::Number(number)) => expression_key(
            &Expression::literal(number.value, number.dtype),
            &mut |_| None,
        ),
        None => Key::None,
    };
    hash_parts([Key::tag(Tag::Call), Key::Num(stored), seed])
}

/// The stand-in name of the operand `key` in a shell's text: one name for one key, of a bounded set.
fn placeholder(operands: &mut Vec<Key>, key: Key) -> Name {
    let at = operands.iter().position(|held| *held == key);
    if at.is_none() {
        operands.push(key);
    }
    Name::new(&format!("$o{}", at.unwrap_or(operands.len() - 1)))
}

/// The key of a parameter whatever place it is written at: an integer taken apart is its value.
fn unplaced(param: &Param) -> Key {
    match set_apart_of(param) {
        Some((told, _)) => told.clone(),
        None => Key::Param(param.clone()),
    }
}

/// `key` with every operand placeholder replaced by the number of the value it stands for, and every coordinate
/// placeholder by its parameter: what an operand computes, for ordering two operands of one commutative node.
fn by_content(key: &Key, ops: &[Value], params: &[Param]) -> Key {
    by_content_as(key, ops, params, &unplaced)
}

/// [`by_content`], each parameter as `told` says.
fn by_content_as(key: &Key, ops: &[Value], params: &[Param], told: &dyn Fn(&Param) -> Key) -> Key {
    match key {
        Key::Tuple(parts) => match &parts[..] {
            // The whole value, its parameters with its number: two operands that tie on the number alone can still
            // differ in what they bind, and the material the digest keeps carries both.
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Operand) => {
                ops.get(*index as usize).map_or_else(
                    || key.clone(),
                    |value| {
                        let params = value.1.iter().map(told).collect();
                        Key::tuple([Key::Num(value.0.clone()), Key::Tuple(params)])
                    },
                )
            }
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Coordinate) => params
                .get(*index as usize)
                .map_or_else(|| key.clone(), told),
            _ => Key::Tuple(
                parts
                    .iter()
                    .map(|part| by_content_as(part, ops, params, told))
                    .collect(),
            ),
        },
        other => other.clone(),
    }
}

/// One side of a commutative node, keyed on lists of its own before the sides are laid in content order.
struct Side {
    order: Key,
    /// The term's coefficient in an affine form; nothing for an operand of any other node.
    weight: Key,
    key: Key,
    ops: Vec<Value>,
    params: Vec<Param>,
}

/// `key` with its operand indices shifted by `ops` and its coordinate indices mapped through `params`: a side keyed
/// on lists of its own, spelled against the node's.
fn relabeled(key: &Key, ops: i64, params: &[usize]) -> Key {
    match key {
        Key::Tuple(parts) => match &parts[..] {
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Operand) => {
                Key::tuple([tag.clone(), Key::Int(index + ops)])
            }
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Coordinate) => Key::tuple([
                tag.clone(),
                Key::Int(params.get(*index as usize).map_or(*index, |at| *at as i64)),
            ]),
            _ => Key::Tuple(
                parts
                    .iter()
                    .map(|part| relabeled(part, ops, params))
                    .collect(),
            ),
        },
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chain_of_one_associative_operation_numbers_alike_under_every_association() {
        // The normal form orders a sum's terms by ranks this numbering gives: a number that read the association
        // would move with the order it decides, and the form would never settle.
        let parse = |sum: &str| {
            crate::text::parse_body(&format!(
                "x = load p[0]\ny = load q[0]\nz = load r[0]\nv = {sum}\nout[0] = v"
            ))
            .unwrap()
        };
        let numbered = |sum: &str| {
            let body = parse(sum);
            let numbering = value_numbers(&body, &|name| Key::Str(*name), Chains::Flat);
            numbering.numbers[3].clone().unwrap()
        };
        let reference = numbered("(x + y) + z");
        for spelling in ["x + (y + z)", "(x + z) + y", "z + (y + x)", "y + x + z"] {
            assert_eq!(numbered(spelling), reference, "{spelling}");
        }
        assert_ne!(numbered("(x - y) + z"), reference);
        assert_ne!(numbered("(x + y) * z"), reference);
        // Kept, the two associations are two trees.
        let kept = |sum: &str| {
            value_numbers(&parse(sum), &|name| Key::Str(*name), Chains::Kept).numbers[3]
                .clone()
                .unwrap()
        };
        assert_ne!(kept("(x + y) + z"), kept("x + (y + z)"));
    }

    /// A fold whose state already holds a value is one step on that value: two states seeded alike that fold one
    /// value last hold two values when an earlier step differs (an unrolled loop's last copies, where one state's
    /// lane ran past the row and folds the seed). A fold its loop's back edge seeds keeps the number of its value's
    /// whole reduction.
    #[test]
    fn a_fold_on_a_held_value_numbers_with_that_value() {
        let body = crate::text::parse_body(
            "init f32 p = -1e+30\ninit f32 q = -1e+30\nf32 a = load A[0]\nf32 b = load A[1]\n\
             f32 p <- maximum(p, a)\nf32 q <- maximum(q, b)\nf32 p <- maximum(p, b)\nf32 q <- maximum(q, b)\n\
             f32 O[0] = p\nf32 O[1] = q",
        )
        .unwrap();
        let numbering = value_numbers(&body, &|name| Key::Str(*name), Chains::Flat);
        assert_ne!(numbering.numbers[6], numbering.numbers[7]);
        let looped = |seed: &str| {
            let body = crate::text::parse_body(&format!(
                "{seed}for k in 0..4:\n  f32 x = load A[k]\n  f32 s <- add(s, x)\nf32 O[0] = s"
            ))
            .unwrap();
            let numbering = value_numbers(&body, &|name| Key::Str(*name), Chains::Flat);
            numbering.numbers.iter().rev().nth(1).cloned().unwrap()
        };
        assert_eq!(looped(""), looped("init f32 s = 0\n"));
    }

    /// A loop that updates two sums stands in a run of each, whichever run is met first.
    #[test]
    fn a_loop_in_the_runs_of_two_sums_numbers_alike_every_time() {
        let body = crate::text::parse_body(
            "for a in 0..3:
  for b in 0..3:
    f32 x = load X[a, b]
    s <- add(s, x) over b
    f32 y = load Y[a, b]
    t <- maximum(t, y) over b
    for c in 0..3 seed=false:
      f32 z = load X[a, c]
      s <- add(s, z) over b, c
      f32 w = load Y[a, c]
      t <- maximum(t, w) over b, c
  O[a] = s
  P[a] = t",
        )
        .unwrap();
        let of = || value_numbers(&body, &crate::numbering::spelled_key, Chains::Flat).values;
        let first = of();
        for _ in 0..32 {
            assert_eq!(of(), first);
        }
    }

    /// Each side of a commutative node is keyed once: a chain the clustered identity keeps as a tree is linear in
    /// its depth, not doubled at every level.
    #[test]
    fn a_deep_commutative_tree_is_keyed_once_per_node() {
        let mut sum = String::from("x0");
        let mut loads = vec!["x0 = load p[0]".to_string()];
        for i in 1..40 {
            loads.push(format!("x{i} = load p[{i}]"));
            sum = format!("({sum} + x{i})");
        }
        let body = crate::text::parse_body(&format!("{}\nv = {sum}\nout[0] = v", loads.join("\n")))
            .unwrap();
        let start = std::time::Instant::now();
        let numbering = value_numbers(&body, &|name| Key::Str(*name), Chains::Kept);
        assert!(numbering.numbers[40].is_some());
        assert!(
            start.elapsed() < std::time::Duration::from_millis(500),
            "{:?}",
            start.elapsed()
        );
    }
}
