//! The value numbering: every statement's number and parameters, by its ordinal in the pre-order walk.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Key, Number, Param, Tag, expression_key, hash_parts, params_key};
use crate::Name;
use crate::body::{Body, StmtRef, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{Expr, ExprClass, ExprType, Expression, affine_form};
use crate::field::SubroutineRef;
use crate::normalize::{affine_node, affine_terms};
use crate::statement::{Call, Statement};
use crate::text::{body_lines, definitions_text, structural_text};

/// One body's numbering, by statement ordinal in pre-order.
#[derive(Default, Debug)]
pub struct Numbering {
    /// Statement (by its position) → ordinal.
    pub index: HashMap<StmtRef, usize>,
    pub refs: Vec<StmtRef>,
    /// Leaf statement → (number, parameters).
    pub numbers: Vec<Option<(Number, Vec<Param>)>>,
    /// Block statement → (header, parameters).
    pub blocks: Vec<Option<(Key, Vec<Param>)>>,
    /// Statement → the statements defining the names it reads.
    pub sources: Vec<Vec<usize>>,
    pub stores: Vec<(Number, Vec<Param>)>,
    pub touch: HashMap<Name, Vec<Key>>,
    pub touching: HashMap<Name, Vec<usize>>,
    pub buffers: Vec<Name>,
    pub states: Vec<Name>,
    pub operands: HashMap<Number, Vec<Number>>,
    /// The integers taken apart ([`value_numbers_apart`]), in the order they were met: a parameter names one by
    /// its place in this list.
    pub sites: Vec<Site>,
    pub(super) trees: std::sync::Mutex<HashMap<usize, Vec<Number>>>,
}

/// One integer [`value_numbers_apart`] took apart: the node that holds it — the affine coordinate expression that
/// adds it, or the axis of the loop whose static extent it is — and its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Site {
    pub place: usize,
    pub extent: bool,
    pub value: i64,
}

impl Numbering {
    pub fn ordinal(&self, here: &StmtRef) -> usize {
        self.index[here]
    }

    pub fn ordinal_of(&self, here: &StmtRef) -> Option<usize> {
        self.index.get(here).copied()
    }

    /// The number applied to its coordinate expressions as spelled.
    pub fn instance(&self, ordinal: usize) -> Option<&(Number, Vec<Param>)> {
        self.numbers[ordinal].as_ref()
    }

    /// A leaf's number or a block's header value: what a resource's touch records.
    fn touch_key(&self, ordinal: usize) -> Key {
        match &self.numbers[ordinal] {
            Some((number, _)) => Key::Num(*number),
            None => match &self.blocks[ordinal] {
                Some((Key::Tuple(header), _)) => header[1].clone(),
                _ => Key::None,
            },
        }
    }
}

type Value = (Number, Vec<Param>);

/// The values in scope, with every change since a scope opened undone when it closes: a journal of each changed
/// name's previous value, so a block costs what it changes rather than a copy of every value defined ahead of it.
#[derive(Default)]
struct ScopedValues {
    values: HashMap<Name, Value>,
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

/// Each subroutine called, by object and by the stand-ins of its buffers: itself bound to them, and the text of the
/// definitions under it ([`Context::call_text`]).
type Definitions = HashMap<(usize, Vec<Name>), (Arc<Subroutine>, Option<String>)>;

struct Context<'a> {
    out: Numbering,
    resource_key: &'a dyn Fn(&Name) -> Key,
    chains: Chains,
    env: ScopedValues,
    axes: HashMap<Name, Key>,
    loops: Vec<Name>,
    /// The loop depth each state was last seeded at by an `init`: a fold with no axes of its own at that depth is a
    /// step on the value its own trip seeded, which the loop around it does not carry.
    seeded_at: HashMap<Name, usize>,
    path: Vec<usize>,
    carried: HashSet<Name>,
    binding: Vec<Name>,
    defined_by: HashMap<Name, usize>,
    depths_of: HashMap<Param, Vec<usize>>,
    /// The number of each shared key a shell's text spelled ([`Context::spelling`]).
    shared: HashMap<Param, Number>,
    definitions: Definitions,
    /// Whether the integer a coordinate expression adds is a parameter of its own ([`value_numbers_apart`]).
    apart: bool,
}

fn descriptor(axis: &crate::axis::Axis, stmt: &Statement) -> Key {
    let extent = Key::str(&axis.extent.expression.text());
    let window = match &axis.window {
        None => Key::None,
        Some(window) => Key::tuple([
            Key::Bool(window.partition),
            match &window.parent {
                None => Key::None,
                Some(parent) => Key::str(&parent.extent.expression.text()),
            },
        ]),
    };
    let flags = match stmt {
        Statement::Loop(l) => Key::tuple([Key::Bool(l.unroll), Key::Bool(l.seed)]),
        other => Key::str(other.ty().name()),
    };
    Key::tuple([extent, window, flags])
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
        // With offsets apart a loop's static extent is one more integer: the loop keys by the rest, and the extent
        // is a parameter of the loop ([`Context::extent_apart`]).
        if self.apart
            && Context::static_extent(axis).is_some()
            && let Key::Tuple(parts) = &mut plain
        {
            parts[0] = Key::str(OFFSET);
        }
        let mut parts = vec![plain];
        if let Some((start, end)) = &l.range {
            parts.extend([self.by_depth(start), self.by_depth(end)]);
        }
        if let Some(step) = &l.step {
            parts.extend([Key::str("step"), self.by_depth(step)]);
        }
        match parts.len() {
            1 => parts.remove(0),
            _ => Key::tuple(parts),
        }
    }

    fn static_extent(axis: &crate::axis::Axis) -> Option<i64> {
        axis.extent.expression.as_literal()?.value.int()
    }

    /// With offsets apart, the static extent of a loop as a parameter of the loop: a reduction over one more
    /// element than the last is the same loop a step later.
    fn extent_apart(&mut self, axis: &Arc<crate::axis::Axis>, params: &mut Vec<Param>) {
        if let (true, Some(extent)) = (self.apart, Context::static_extent(axis)) {
            params.push(self.site(Arc::as_ptr(axis) as usize, true, extent));
        }
    }

    /// The parameter an integer taken apart is, and its record among the numbering's sites.
    fn site(&mut self, place: usize, extent: bool, value: i64) -> Param {
        let at = self.out.sites.len() as i64;
        self.out.sites.push(Site {
            place,
            extent,
            value,
        });
        Param::new(Key::tuple([
            Key::tag(Tag::Expr),
            Key::tuple([Key::str(OFFSET), Key::Int(value), Key::Int(at)]),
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

    /// A rendered expression with every bound axis spelled by its binding depth.
    fn by_depth(&self, e: &Expression) -> Key {
        expression_key(e, &mut |e| match &**e {
            Expr::Var(name) => self
                .depth_of(*name)
                .map(|depth| Key::tuple([Key::str(ExprType::Var.text()), Key::Int(depth as i64)])),
            _ => None,
        })
    }

    /// A value expression as digest material: `abstract_`, with a commutative node's operands in the order of what
    /// they compute rather than how they are spelled, so two spellings of one value number alike. A chain of one
    /// associative commutative operation is one node over every term it sums, so two associations of one sum number
    /// alike too: the normal form orders a sum's terms by ranks the numbering gives, and a number that read the
    /// association would move with the order it decides.
    fn value_key(
        &mut self,
        e: &Expression,
        params: &mut Vec<Param>,
        ops: &mut Vec<Value>,
        touched: &mut Vec<Name>,
    ) -> Key {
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
                    let marks = (self.out.buffers.len(), self.out.states.len());
                    let (mut params, mut ops, mut touched) = (Vec::new(), Vec::new(), Vec::new());
                    let key = self.value_key(side, &mut params, &mut ops, &mut touched);
                    let whole = by_content(&key, &ops, &params, &|param| Key::Param(param.clone()));
                    // With integers apart the order reads them last: the copies of one step lay their sides alike.
                    let first = if self.apart {
                        by_content(&key, &ops, &params, &ordered)
                    } else {
                        Key::None
                    };
                    Side {
                        order: Key::tuple([first, whole, weight.clone()]),
                        weight: weight.clone(),
                        key,
                        ops,
                        params,
                        touched,
                        buffers: self.out.buffers.split_off(marks.0),
                        states: self.out.states.split_off(marks.1),
                    }
                })
                .collect();
            sides.sort_by(|a, b| a.order.cmp(&b.order));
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
                touched.extend(side.touched);
                for (held, met) in [
                    (&mut self.out.buffers, side.buffers),
                    (&mut self.out.states, side.states),
                ] {
                    for name in met {
                        if !held.contains(&name) {
                            held.push(name);
                        }
                    }
                }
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
                    .map(|child| self.value_key(child, params, ops, touched))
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
            _ => self.abstract_(e, params, ops, touched),
        }
    }

    /// The expression with every maximal coordinate-only subexpression a parameter and every SSA read an operand.
    fn abstract_(
        &mut self,
        e: &Expression,
        params: &mut Vec<Param>,
        ops: &mut Vec<Value>,
        touched: &mut Vec<Name>,
    ) -> Key {
        self.abstract_under(e, None, params, ops, touched)
    }

    /// [`Context::abstract_`], with the node at `kept` keyed by its parts: the term [`Context::term_apart`] found.
    fn abstract_under(
        &mut self,
        e: &Expression,
        kept: Option<usize>,
        params: &mut Vec<Param>,
        ops: &mut Vec<Value>,
        touched: &mut Vec<Name>,
    ) -> Key {
        expression_key(e, &mut |e| {
            if self.apart && self.coordinate_only(e) {
                if kept == Some(Arc::as_ptr(&e.0) as usize) {
                    return None;
                }
                if let Some(key) = self.offset_apart(e, params) {
                    return Some(key);
                }
                if let Some((term, offset)) = Context::term_apart(e) {
                    // An integer coordinate with no affine form is a term of its own, its parts keyed one by one,
                    // and the integer added to it is apart as an affine form's is: zero where none is written.
                    let at = Some(Arc::as_ptr(&term.0) as usize);
                    let term = self.abstract_under(term, at, params, ops, touched);
                    params.push(self.site(Arc::as_ptr(&e.0) as usize, false, offset));
                    let integer =
                        Key::tuple([Key::tag(Tag::Coordinate), Key::Int(params.len() as i64 - 1)]);
                    return Some(Key::tuple([Key::str("apart"), term, integer]));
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
                Expr::Var(name) => Some(self.operand(name, ops, touched)),
                _ => None,
            }
        })
    }

    /// An integer coordinate expression with no affine form as its term and the integer added to it: a choice
    /// between coordinates (`c ? i : 0`) or a digit of one (`i % 8`, `i / 8`), alone or under a sum with one
    /// integer. `None` for any other expression.
    fn term_apart(e: &Expression) -> Option<(&Expression, i64)> {
        let integer = |e: &Expression| match &**e {
            Expr::Literal(lit) => lit.value.int(),
            _ => None,
        };
        let choice = |e: &Expression| match e.operation() {
            Some((Operation::Remainder | Operation::Divide, [_, by])) => integer(by).is_some(),
            _ => matches!(&**e, Expr::Ternary(..)),
        };
        match e.operation() {
            Some((Operation::Add, [term, added])) | Some((Operation::Add, [added, term]))
                if choice(term) && integer(added).is_some() =>
            {
                Some((term, integer(added)?))
            }
            _ => choice(e).then_some((e, 0)),
        }
    }

    /// An affine coordinate expression with the integer it adds taken apart: the form is every axis with its
    /// coefficient, the axes by binding depth, shared by every expression of that form as a parameter is; the
    /// integer is a parameter of its own at every place one is written, zero where none is. Two bodies that differ
    /// only in such integers then number alike, statement by statement, and differ in those parameters. `None` for
    /// an expression with no affine form over the axes, or one whose constant part is no integer.
    fn offset_apart(&mut self, e: &Expression, params: &mut Vec<Param>) -> Option<Key> {
        let integer = |e: &Expression| match &**e {
            Expr::Literal(lit) => lit.value.int(),
            _ => None,
        };
        let (offset, mut terms) = match integer(e) {
            Some(value) => (value, Vec::new()),
            None if self.reads_axis(e) => {
                let (anchor, coeffs) = affine_form(e, &|name| self.axes.contains_key(&name))?;
                let mut terms = Vec::with_capacity(coeffs.len());
                for (name, coeff) in coeffs {
                    terms.push((self.depth_of(name)?, coeff));
                }
                // The anchor comes as it was summed (`0 + 4`): its value is the integer.
                (anchor.eval(&HashMap::new()).ok()?.int()?, terms)
            }
            None => return None,
        };
        terms.sort_unstable();
        let mut parts = vec![Key::str("apart")];
        if !terms.is_empty() {
            let form = Key::Tuple(
                terms
                    .into_iter()
                    .map(|(depth, coeff)| {
                        let axis =
                            Key::tuple([Key::str(ExprType::Var.text()), Key::Int(depth as i64)]);
                        Key::tuple([axis, Key::Int(coeff)])
                    })
                    .collect(),
            );
            let key = Param::new(Key::tuple([Key::tag(Tag::Expr), form]));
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
        }
        params.push(self.site(Arc::as_ptr(&e.0) as usize, false, offset));
        parts.push(Key::tuple([
            Key::tag(Tag::Coordinate),
            Key::Int(params.len() as i64 - 1),
        ]));
        Some(Key::Tuple(parts))
    }

    fn operand(&mut self, name: &Name, ops: &mut Vec<Value>, touched: &mut Vec<Name>) -> Key {
        if let Some(value) = self.env.get(name) {
            ops.push(value.clone());
            return Key::tuple([Key::tag(Tag::Operand), Key::Int(ops.len() as i64 - 1)]);
        }
        if self.carried.contains(name) {
            // A read of a carried state ahead of its update in the loop: the previous step's value.
            return self.resource(name, Tag::State, touched);
        }
        Key::tuple([Key::tag(Tag::Free), Key::Str(*name)])
    }

    fn resource(&mut self, name: &Name, tag: Tag, touched: &mut Vec<Name>) -> Key {
        let held = if tag == Tag::State {
            &mut self.out.states
        } else {
            &mut self.out.buffers
        };
        if !held.contains(name) {
            held.push(*name);
        }
        touched.push(*name);
        Key::tuple([Key::tag(tag), (self.resource_key)(name)])
    }

    /// A key as a shell's text spells it: its debug text, a shared key in it as its number, taken once in a
    /// numbering. A buffer's cell of use is shared: every statement downstream of the buffer, which the text of each
    /// of its readers would repeat.
    fn spelling(&mut self, key: &Key) -> String {
        format!("{:?}", self.unshared(key))
    }

    fn unshared(&mut self, key: &Key) -> Key {
        match key {
            Key::Param(shared) => {
                let number = self.shared.entry(shared.clone());
                Key::Num(*number.or_insert_with(|| shared.key().hash()))
            }
            Key::Tuple(parts) => Key::Tuple(parts.iter().map(|part| self.unshared(part)).collect()),
            other => other.clone(),
        }
    }

    /// `given` bound to the stand-ins `names` gives its buffers, and the text of its definitions: printed once in a
    /// numbering for each binding of them. `None` where the definitions have no text (two subroutines not yet
    /// named by their content share a name).
    fn definitions_of(
        &mut self,
        given: &Arc<Subroutine>,
        names: &HashMap<Name, Name>,
    ) -> (Arc<Subroutine>, Option<String>) {
        let buffers: Vec<Name> = given
            .buffers
            .iter()
            .map(|name| names.get(name).copied().unwrap_or(*name))
            .collect();
        self.definitions
            .entry((Arc::as_ptr(given) as usize, buffers))
            .or_insert_with_key(|(_, buffers)| {
                let target = if buffers[..] == given.buffers[..] {
                    given.clone()
                } else {
                    given.with_buffers(buffers.clone().into())
                };
                // A definition is keyed as its loads' buffers key it: a load's type is no part of its text here.
                let definitions = definitions_text(&target.without_load_types()).ok();
                (target, definitions)
            })
            .clone()
    }

    /// The text of a call's shell, `names` its buffers' stand-ins: the definitions under its target, printed once in
    /// a numbering for each binding of them, then the call. The recurrence a call names is part of what it
    /// computes: its definitions stand ahead, under the same stand-ins.
    fn call_text(&mut self, call: &Call, names: &HashMap<Name, Name>) -> String {
        let given = &call.target.0;
        let (recur, named) = match &call.recur {
            Some(held) => {
                let (bound, definitions) = self.definitions_of(&held.0, names);
                (Some(SubroutineRef(bound)), definitions)
            }
            None => (None, Some(String::new())),
        };
        // A canonical subroutine that is no recurrence is spelled by its name, the digest of its content, which
        // names what it calls in turn: a kernel's subroutines call one another a hundred deep, and spelled out each
        // call would print everything under it. The name leaves out what an identity does: a size hint, and the
        // type a load says. A recurrence is spelled out. A kernel written out calls nothing else, and its identity
        // reads that spelling.
        if given.canonical.is_some()
            && !given.is_recurrence()
            && let Some(named) = &named
        {
            // A buffer is a stand-in here, spelled between backticks as the printed text spells one: the caller
            // puts what it stands for back ([`spelled_out`]), which is what tells two calls of one subroutine over
            // other buffers apart.
            let spell = |sub: &Subroutine| -> String {
                let buffers: Vec<String> = sub
                    .buffers
                    .iter()
                    .map(|name| format!("`{}`", names.get(name).copied().unwrap_or(*name)))
                    .collect();
                format!("{}[{}]", sub.name, buffers.join(", "))
            };
            let args: Vec<String> = call.args.iter().map(Expression::text).collect();
            let read = match &call.recur {
                Some(held) => format!(" recur {}", spell(held)),
                None => String::new(),
            };
            return format!(
                "{named}{} = call {}({}){read}",
                call.name,
                spell(given),
                args.join(", "),
            );
        }
        let (target, definitions) = self.definitions_of(given, names);
        let shell = Arc::new(Statement::Call(Call {
            target: SubroutineRef(target),
            recur,
            ..call.clone()
        }));
        let mut line = Vec::new();
        match (
            definitions,
            named,
            body_lines(&Body::new(vec![shell.clone()]), "", &mut line),
        ) {
            (Some(definitions), Some(named), Ok(())) => {
                format!("{named}{definitions}\n{}", line.join("\n"))
            }
            // Definitions with no text (two subroutines not yet named by their content share a name): the call is
            // told by its subroutine's object, so it equals no call of another.
            _ => format!("{shell:?} of {:p}", Arc::as_ptr(given)),
        }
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
    fn laid_out(ops: &[Value], params: &[Param]) -> (Vec<Param>, Vec<Key>) {
        let mut parent: Vec<Param> = params.to_vec();
        let mut mapped = Vec::with_capacity(ops.len());
        for (number, its) in ops {
            for param in its {
                if !parent.contains(param) {
                    parent.push(param.clone());
                }
            }
            let positions = its.iter().map(|param| {
                Key::Int(
                    parent
                        .iter()
                        .position(|p| p == param)
                        .map_or(-1, |p| p as i64),
                )
            });
            mapped.push(Key::tuple([Key::Num(*number), Key::tuple(positions)]));
        }
        (parent, mapped)
    }

    /// Number `tag`/`payload` over `ops`, unifying parameters by their expression; `bound` axes reduce.
    fn compose(
        &mut self,
        tag: Tag,
        payload: Key,
        mut ops: Vec<Value>,
        params: &[Param],
        bound: &[Name],
        commutative: bool,
    ) -> Value {
        if commutative {
            ops.sort_by_key(|op| op.0);
            let mut groups: Vec<Vec<Value>> = Vec::new();
            for value in ops {
                match groups.last_mut() {
                    Some(group) if group[0].0 == value.0 => group.push(value),
                    _ => groups.push(vec![value]),
                }
            }
            ops = least_layout(&groups, params);
        }
        let (parent, mapped) = Context::laid_out(&ops, params);
        let mut reduced = Key::Tuple(vec![]);
        let mut kept: Vec<Param> = parent.clone();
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
            kept = parent
                .iter()
                .filter(|param| !reads_bound(self, param))
                .cloned()
                .collect();
            for param in &parent {
                if reads_bound(self, param) {
                    // A bound composite still reads its free coordinates: they stay as bare parameters of the reduce.
                    for depth in self.param_depths(param) {
                        if !bound_depths.contains(&depth) {
                            let bare = Param::new(Key::tuple([
                                Key::tag(Tag::Expr),
                                Key::tuple([
                                    Key::str(ExprType::Var.text()),
                                    Key::Int(depth as i64),
                                ]),
                            ]));
                            if !kept.contains(&bare) {
                                kept.push(bare);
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
        }
        // A value is a function of its coordinates whatever their range; a store's sweep is its domain.
        let mut domain = Vec::new();
        if tag == Tag::Store {
            for param in &kept {
                for depth in self.param_depths(param) {
                    domain.push(match self.binding.get(depth) {
                        Some(name) => self.axes.get(name).cloned().unwrap_or(Key::None),
                        None => Key::None,
                    });
                }
            }
        }
        let number = hash_parts([
            Key::tag(tag),
            payload,
            Key::Tuple(mapped),
            reduced,
            Key::Tuple(domain),
        ]);
        self.out
            .operands
            .entry(number)
            .or_insert_with(|| ops.iter().map(|(n, _)| *n).collect());
        (number, kept)
    }

    fn define(&mut self, ordinal: usize, stmt: &Statement, names: &[Name], value: Value) {
        self.out.sources[ordinal] = stmt
            .deps()
            .iter()
            .filter_map(|name| self.defined_by.get(name).copied())
            .collect();
        // Two names one statement defines are two values (a vector load's lanes, a row reduce's top and bottom
        // halves): each is the statement's value at its position.
        for (position, name) in names.iter().enumerate() {
            let own = if names.len() > 1 {
                (
                    hash_parts([Key::Num(value.0), Key::Int(position as i64)]),
                    value.1.clone(),
                )
            } else {
                value.clone()
            };
            self.env.insert(*name, own);
            self.defined_by.insert(*name, ordinal);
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
            .map(|e| self.abstract_(e, params, ops, touched))
            .collect();
        let mut names: HashMap<Name, Name> = HashMap::new();
        // An operand's spelling is the debug text of its value key, which holds a value number: the shell is printed
        // with a stand-in name per operand and the spelling put back in the text, so no such text is interned.
        let mut spellings: Vec<(Name, String)> = Vec::new();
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
        for name in stmt.deps() {
            if names.contains_key(&name) {
                if defined.contains(&name) {
                    in_place.push(self.operand(&name, ops, touched));
                }
                continue;
            }
            let key = self.operand(&name, ops, touched);
            names.insert(name, placeholder(&mut spellings, self.spelling(&key)));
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
                self.operand(&name, ops, touched)
            } else {
                self.resource(&name, Tag::Buffer, touched)
            };
            names.insert(name, placeholder(&mut spellings, self.spelling(&key)));
        }
        let nested = stmt.nested();
        let shell = if nested.is_empty() {
            stmt.clone()
        } else {
            Statement::rebuild_bodies(stmt, nested.iter().map(|_| Body::empty()).collect())
        };
        let marker = Expression::var("$expr");
        let shell = Statement::map_expressions(&shell, &mut |_| marker.clone());
        let shell = Statement::rename(&shell, &names);
        let text = match &*shell {
            Statement::Call(call) => self.call_text(call, &names),
            _ => structural_text(&Statement::rename_buffers(&shell, &names)),
        };
        let text = spelled_out(&text, &spellings);
        if in_place.is_empty() {
            Key::tuple([Key::text(text), Key::Tuple(expressions)])
        } else {
            Key::tuple([
                Key::text(text),
                Key::Tuple(expressions),
                Key::Tuple(in_place),
            ])
        }
    }

    fn visit(&mut self, body: &Body) {
        self.carried.extend(body.defined_states().iter().cloned());
        for index in 0..body.len() {
            let here = body.at(index);
            let stmt = here.stmt().clone();
            let ordinal = self.out.refs.len();
            self.out.index.insert(here.clone(), ordinal);
            self.out.refs.push(here);
            self.out.numbers.push(None);
            self.out.blocks.push(None);
            self.out.sources.push(Vec::new());
            let mut touched: Vec<Name> = Vec::new();
            let mut params: Vec<Param> = Vec::new();
            let mut ops: Vec<Value> = Vec::new();
            match &*stmt {
                Statement::Load(s) => {
                    let index: Vec<Key> = s
                        .index
                        .iter()
                        .map(|e| self.abstract_(e, &mut params, &mut ops, &mut touched))
                        .collect();
                    let buffer = if self.env.contains_key(&s.input) {
                        self.operand(&s.input, &mut ops, &mut touched)
                    } else {
                        self.resource(&s.input, Tag::Buffer, &mut touched)
                    };
                    // A load's type is its buffer's fact, which the buffer's key holds: a load that says it and one
                    // that does not are one value. The place it once filled stays, so every kernel keys as it did.
                    let payload = Key::tuple([
                        buffer,
                        Key::Tuple(index),
                        Key::None,
                        Key::Str(s.carried),
                        Key::Int(s.names.len() as i64),
                    ]);
                    let value = self.compose(Tag::Load, payload, ops, &params, &[], false);
                    let names = s.names.to_vec();
                    self.define(ordinal, &stmt, &names, value);
                }
                Statement::Assign(s) => {
                    let payload = Key::tuple([
                        Key::option(s.dtype.as_ref().map(|d| d.text())),
                        self.value_key(&s.value, &mut params, &mut ops, &mut touched),
                    ]);
                    let value = self.compose(Tag::Assign, payload, ops, &params, &[], false);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Init(s) => {
                    let payload = Key::tuple([Key::float(s.identity.0), Key::str(s.dtype.text())]);
                    let value = self.compose(Tag::Init, payload, vec![], &[], &[], false);
                    self.seeded_at.insert(s.name, self.loops.len());
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Accum(s) => {
                    let redirected = s.base.as_ref().is_some_and(|base| *base != s.name);
                    let value_key = self.value_key(&s.value, &mut params, &mut ops, &mut touched);
                    // A fold the back edge of its loop seeds (the first update of a state its loop carries, read as
                    // the step before) is the whole reduction of its value. A fold whose state already holds a value
                    // here (a seed in its own scope, an update ahead of it: an unrolled loop's copies, a merge of
                    // partials after their loop) is one step on that value, and its number keeps it.
                    let base_key = match &s.base {
                        Some(base) if redirected => self.operand(base, &mut ops, &mut touched),
                        _ if self.env.contains_key(&s.name) => {
                            self.operand(&s.name, &mut ops, &mut touched)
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
                    let payload = Key::tuple([
                        Key::str(s.op.name()),
                        Key::option(s.dtype.as_ref().map(|d| d.text())),
                        Key::Tuple(descriptors),
                        Key::tuple([value_key, base_key]),
                    ]);
                    let value = self.compose(Tag::Reduce, payload, ops, &params, &bound, false);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Select(s) => {
                    let mut payload = Vec::new();
                    for branch in s.branches.iter() {
                        let value = self.operand(&branch.value, &mut ops, &mut touched);
                        let select =
                            self.abstract_(&branch.select, &mut params, &mut ops, &mut touched);
                        payload.push(Key::tuple([value, select]));
                    }
                    let value =
                        self.compose(Tag::Select, Key::Tuple(payload), ops, &params, &[], false);
                    self.define(ordinal, &stmt, std::slice::from_ref(&s.name), value);
                }
                Statement::Write(s) => {
                    let index: Vec<Key> = s
                        .index
                        .iter()
                        .map(|e| self.abstract_(e, &mut params, &mut ops, &mut touched))
                        .collect();
                    let values: Vec<Key> = s
                        .values
                        .iter()
                        .map(|name| self.operand(name, &mut ops, &mut touched))
                        .collect();
                    let buffer = if self.env.contains_key(&s.output) {
                        self.operand(&s.output, &mut ops, &mut touched)
                    } else {
                        self.resource(&s.output, Tag::Buffer, &mut touched)
                    };
                    let payload = Key::tuple([
                        buffer,
                        Key::Tuple(index),
                        Key::Tuple(values),
                        Key::option(s.value_dtype.as_ref().map(|d| d.text())),
                        Key::Bool(s.atomic),
                        Key::Str(s.swizzle),
                    ]);
                    let value = self.compose(Tag::Store, payload, ops, &params, &[], false);
                    self.define(ordinal, &stmt, &[], value.clone());
                    self.out.stores.push(value);
                }
                _ if !stmt.nested().is_empty() => {
                    let header = match &*stmt {
                        Statement::Loop(l) => {
                            self.extent_apart(&l.axis, &mut params);
                            Key::tuple([Key::tag(Tag::Loop), self.descriptor(&l.axis, &stmt)])
                        }
                        Statement::Cond(c) => {
                            let cond = self.abstract_(&c.cond, &mut params, &mut ops, &mut touched);
                            let (number, kept) = self.compose(
                                Tag::Cond,
                                Key::tuple([cond]),
                                ops,
                                &params,
                                &[],
                                false,
                            );
                            params = kept;
                            Key::tuple([Key::tag(Tag::Cond), Key::Num(number)])
                        }
                        _ => {
                            let shape = self.generic(&stmt, &mut ops, &mut params, &mut touched);
                            let (number, kept) =
                                self.compose(Tag::Block, shape, ops, &params, &[], false);
                            params = kept;
                            Key::tuple([Key::tag(Tag::Block), Key::Num(number)])
                        }
                    };
                    self.out.blocks[ordinal] = Some((header, params));
                    self.out.sources[ordinal] = stmt
                        .deps()
                        .iter()
                        .filter_map(|name| self.defined_by.get(name).copied())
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
                    let is_loop = matches!(&*stmt, Statement::Loop(_));
                    if is_loop {
                        self.loops.push(bound[0].name);
                        // A state the loop updates is read inside it as the step before, whatever bound it ahead of
                        // the loop (an `init` seed): the back edge carries it.
                        for child in stmt.nested() {
                            for name in child.defined_states() {
                                self.env.remove(name);
                            }
                        }
                    }
                    self.path.push(ordinal);
                    for child in stmt.nested() {
                        self.visit(&child);
                    }
                    self.path.pop();
                    let keep = self.binding.len() - bound.len();
                    self.binding.truncate(keep);
                    if is_loop {
                        self.loops.pop();
                    }
                    let mut exported: Vec<(Name, Value)> = Vec::new();
                    for child in stmt.nested() {
                        for name in child.defined_states() {
                            if let Some(value) = self.env.get(name) {
                                exported.push((*name, value.clone()));
                            }
                        }
                    }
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
                    let value = self.compose(Tag::Other, shape, ops, &params, &[], false);
                    self.define(ordinal, &stmt, &defined, value);
                }
            }
            for name in touched {
                let key = self.out.touch_key(ordinal);
                self.out.touch.entry(name).or_default().push(key);
                self.out.touching.entry(name).or_default().push(ordinal);
            }
        }
    }
}

/// How many orders of one operation's operands are tried for the least layout before the order is built position by
/// position.
const EXHAUSTIVE_LAYOUTS: usize = 5040;

/// The operands of a commutative operation, grouped by number, in the order whose layout key is least. Every order
/// is tried while the groups allow at most [`EXHAUSTIVE_LAYOUTS`] of them; a larger operation, an unrolled window
/// sum over eight or more shifted reads, takes the order built position by position: canonical and independent of the
/// input order like the full search's, but not always its minimum.
fn least_layout(groups: &[Vec<Value>], params: &[Param]) -> Vec<Value> {
    if groups.iter().all(|group| group.len() <= 1) {
        return groups.iter().flatten().cloned().collect();
    }
    let arrangements = groups
        .iter()
        .try_fold(1usize, |n, group| n.checked_mul(factorial(group.len())?));
    match arrangements {
        Some(n) if n <= EXHAUSTIVE_LAYOUTS => exhaustive_layout(groups, params),
        _ => greedy_layout(groups, params),
    }
}

fn factorial(n: usize) -> Option<usize> {
    (1..=n).try_fold(1usize, |acc, k| acc.checked_mul(k))
}

/// The least layout key over every order of every group.
fn exhaustive_layout(groups: &[Vec<Value>], params: &[Param]) -> Vec<Value> {
    let mut groups = groups.to_vec();
    let mut best: Option<(Vec<Key>, Vec<Value>)> = None;
    for_each_arrangement(&mut groups, 0, &mut |arranged| {
        let order: Vec<Value> = arranged.iter().flatten().cloned().collect();
        let (parent, mapped) = Context::laid_out(&order, params);
        let key = vec![Key::Tuple(mapped), params_key(&parent)];
        if best.as_ref().is_none_or(|(best_key, _)| key < *best_key) {
            best = Some((key, order));
        }
    });
    best.map_or_else(
        || groups.iter().flatten().cloned().collect(),
        |(_, order)| order,
    )
}

/// Every order of every group from `at` on, each given to `f` in place: a group of k costs k! swaps (Heap's
/// algorithm), not k! copies.
fn for_each_arrangement(groups: &mut [Vec<Value>], at: usize, f: &mut dyn FnMut(&[Vec<Value>])) {
    if at == groups.len() {
        f(groups);
        return;
    }
    let n = groups[at].len();
    let mut counts = vec![0usize; n];
    for_each_arrangement(groups, at + 1, f);
    let mut i = 1;
    while i < n {
        if counts[i] < i {
            let j = if i.is_multiple_of(2) { 0 } else { counts[i] };
            groups[at].swap(j, i);
            for_each_arrangement(groups, at + 1, f);
            counts[i] += 1;
            i = 1;
        } else {
            counts[i] = 0;
            i += 1;
        }
    }
}

/// The order built position by position: each position takes the remaining operand of its group whose layout entry,
/// then whose new parameters, are least. Two operands that tie on both are equal and interchangeable.
fn greedy_layout(groups: &[Vec<Value>], params: &[Param]) -> Vec<Value> {
    let mut parent: Vec<Param> = params.to_vec();
    let mut order: Vec<Value> = Vec::new();
    for group in groups {
        let mut remaining: Vec<Value> = group.clone();
        while !remaining.is_empty() {
            let mut best: Option<(Vec<Key>, Vec<Param>, usize)> = None;
            for (index, (_, its)) in remaining.iter().enumerate() {
                let mut appended: Vec<Param> = Vec::new();
                let mut positions: Vec<Key> = Vec::with_capacity(its.len());
                for param in its {
                    let position = match parent.iter().position(|p| p == param) {
                        Some(p) => p,
                        None => match appended.iter().position(|p| p == param) {
                            Some(p) => parent.len() + p,
                            None => {
                                appended.push(param.clone());
                                parent.len() + appended.len() - 1
                            }
                        },
                    };
                    positions.push(Key::Int(position as i64));
                }
                if best
                    .as_ref()
                    .is_none_or(|(entry, added, _)| (&positions, &appended) < (entry, added))
                {
                    best = Some((positions, appended, index));
                }
            }
            let Some((_, appended, index)) = best else {
                break;
            };
            parent.extend(appended);
            order.push(remaining.remove(index));
        }
    }
    order
}

/// Number every statement of `body`; `resource_key` spells a buffer or carried state in a payload.
pub fn value_numbers(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
) -> Numbering {
    numbered(body, resource_key, chains, false)
}

/// What marks a parameter as the integer a coordinate expression adds, beside the integer and the place it is
/// written at ([`value_numbers_apart`]).
const OFFSET: &str = "offset";

/// The integer a parameter of [`value_numbers_apart`] stands for and the place it is written at, in the order the
/// body's statements are numbered; `None` for a parameter that is a coordinate form.
pub fn offset_of(param: &Param) -> Option<(i64, i64)> {
    match param.key() {
        Key::Tuple(parts) => match &parts[..] {
            [_, Key::Tuple(held)] => match &held[..] {
                [Key::Str(mark), Key::Int(offset), Key::Int(site)] if &**mark == OFFSET => {
                    Some((*offset, *site))
                }
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// [`value_numbers`] with the integer every affine coordinate expression adds taken apart, as a parameter of its
/// own: the copies of one step, which read at successive offsets and mask at successive bounds, number alike and
/// differ in those parameters. No identity reads these numbers.
pub fn value_numbers_apart(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
) -> Numbering {
    numbered(body, resource_key, chains, true)
}

pub(super) fn numbered(
    body: &Body,
    resource_key: &dyn Fn(&Name) -> Key,
    chains: Chains,
    apart: bool,
) -> Numbering {
    let mut context = Context {
        out: Numbering::default(),
        resource_key,
        chains,
        env: ScopedValues::default(),
        axes: HashMap::new(),
        loops: Vec::new(),
        seeded_at: HashMap::new(),
        path: Vec::new(),
        carried: HashSet::new(),
        binding: Vec::new(),
        defined_by: HashMap::new(),
        depths_of: HashMap::new(),
        shared: HashMap::new(),
        definitions: HashMap::new(),
        apart,
    };
    context.visit(body);
    context.out
}

/// The stand-in name for the `index`th spelling a shell replaces an operand's name with: a bounded set, which the
/// printed text spells between backticks like the spelling it stands for.
fn placeholder(spellings: &mut Vec<(Name, String)>, spelling: String) -> Name {
    let stand_in = Name::new(&format!("$o{}", spellings.len()));
    spellings.push((stand_in, spelling));
    stand_in
}

/// `text` with every stand-in of [`placeholder`] replaced by the spelling it stands for, in one pass.
fn spelled_out(text: &str, spellings: &[(Name, String)]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("`$o") {
        let (head, tail) = rest.split_at(at + 1);
        out.push_str(head);
        let digits = &tail[2..];
        let end = digits.bytes().take_while(u8::is_ascii_digit).count();
        let spelling = digits[..end]
            .parse::<usize>()
            .ok()
            .filter(|_| digits[end..].starts_with('`'))
            .and_then(|index| spellings.get(index));
        rest = match spelling {
            Some((_, spelling)) => {
                out.push_str(spelling);
                &digits[end..]
            }
            None => tail,
        };
    }
    out.push_str(rest);
    out
}

/// The terms a chain of the associative operation `op` combines, in spelled order: the operands of every nested
/// `op` node, left to right.
/// `key` with every operand placeholder replaced by the number of the value it stands for, and every coordinate
/// placeholder by its parameter: what an operand computes, for ordering two operands of one commutative node.
fn by_content(key: &Key, ops: &[Value], params: &[Param], read: &dyn Fn(&Param) -> Key) -> Key {
    match key {
        Key::Tuple(parts) => match &parts[..] {
            // The whole value, its parameters with its number: two operands that tie on the number alone can still
            // differ in what they bind, and the material the digest keeps carries both.
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Operand) => {
                ops.get(*index as usize).map_or_else(
                    || key.clone(),
                    |value| {
                        let bound = Key::Tuple(value.1.iter().map(read).collect());
                        Key::tuple([Key::Num(value.0), bound])
                    },
                )
            }
            [tag, Key::Int(index)] if *tag == Key::tag(Tag::Coordinate) => params
                .get(*index as usize)
                .map_or_else(|| key.clone(), read),
            _ => Key::Tuple(
                parts
                    .iter()
                    .map(|part| by_content(part, ops, params, read))
                    .collect(),
            ),
        },
        other => other.clone(),
    }
}

/// A parameter as the content order of a commutative node reads it first: itself, and an integer taken apart as one
/// mark whatever it is and wherever it is written, so the copies of one step lay their sides in one order. Two
/// sides that differ in such integers alone are then ordered by them.
fn ordered(param: &Param) -> Key {
    match offset_of(param) {
        Some(_) => Key::str(OFFSET),
        None => Key::Param(param.clone()),
    }
}

/// `key` with every operand placeholder moved `by` positions: a side's operands appended after the other side's.
/// One side of a commutative node, keyed on lists of its own before the sides are laid in content order.
struct Side {
    order: Key,
    /// The term's coefficient in an affine form; nothing for an operand of any other node.
    weight: Key,
    key: Key,
    ops: Vec<Value>,
    params: Vec<Param>,
    touched: Vec<Name>,
    buffers: Vec<Name>,
    states: Vec<Name>,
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

    fn operand(number: u128, params: &[i64]) -> Value {
        (
            number,
            params
                .iter()
                .map(|p| Param::new(Key::tuple([Key::str(ExprType::Var.text()), Key::Int(*p)])))
                .collect(),
        )
    }

    #[test]
    fn the_greedy_layout_of_shifted_reads_is_the_one_every_order_gives() {
        // Six reads of one buffer at six coordinates, scrambled: the least layout reads them in coordinate order.
        let coordinates = [3, 1, 5, 0, 2, 4];
        let groups = vec![
            vec![operand(2, &[9])],
            coordinates.iter().map(|c| operand(7, &[*c])).collect(),
        ];
        let params = vec![Param::new(Key::tuple([
            Key::str(ExprType::Var.text()),
            Key::Int(9),
        ]))];
        let greedy = greedy_layout(&groups, &params);
        assert_eq!(greedy, exhaustive_layout(&groups, &params));
        assert_eq!(greedy, least_layout(&groups, &params));
    }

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

    #[test]
    fn sixteen_operands_of_one_number_are_laid_out_at_once() {
        let group: Vec<Value> = (0..16).rev().map(|i| operand(7, &[i])).collect();
        let start = std::time::Instant::now();
        let order = least_layout(&[group], &[]);
        assert!(start.elapsed() < std::time::Duration::from_millis(100));
        let sorted: Vec<Value> = (0..16).map(|i| operand(7, &[i])).collect();
        assert_eq!(order, sorted);
    }
}
