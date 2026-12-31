//! Whether two terms are one value, with every name fixed.
//!
//! A parameter of a lift is a link to the operand it is bound to, and no name: where the comparison comes to one, it
//! goes on into that operand. Every name that is left, a coordinate, a buffer or a size, is matched to itself, but for
//! the axes two folds bind, which are matched as a pair for what is inside them. So nothing is searched, no term is
//! lowered to a body, and no canonical form is made. Two operands of an operation with no order take the first free
//! partner that is the same: with names fixed "the same" is an equivalence, so any partner that fits is as good.
//!
//! A sum or a product inside a sum or a product of the same stated type is read as one collection, so three summands
//! in another order are one value. No other law is applied: `p + 2p` and `3p` are two values here.
//!
//! A constant that has a name is read as the literal it holds, where the literal reads through as itself
//! (`emmy_ir::types::literal_binding`), and a value that reads it in its spelling over that literal: a mean that
//! divides by `n = 1024.0` is the one that divides by `1024.0`.
//!
//! A statement the reader does not know is refused by name (`NotTold`), and the term then stays alone.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use emmy_ir::axis::{Axis, spell_extent, spell_window};
use emmy_ir::dtype::DType;
use emmy_ir::expr::{Expr, Expression};
use emmy_ir::normalize::canonical_values;
use emmy_ir::statement::Statement;
use emmy_ir::types::literal_binding;
use emmy_ir::{Error, Name, Result};

use crate::fold::Fold;
use crate::lambda::Lambda;

/// A value of a term's graph.
enum Node {
    /// A coordinate or a size.
    Name(Name),
    /// A literal, a builtin: told by its text.
    Leaf(String),
    /// A value given by its place: a state of a fold where its observer reads it, a parameter of a lambda compared
    /// alone.
    State(usize),
    Load {
        buffer: Name,
        dtype: Option<DType>,
        carried: Name,
        width: usize,
        component: usize,
        index: Vec<Rc<Node>>,
    },
    Op {
        op: String,
        dtype: Option<DType>,
        unordered: bool,
        operands: Vec<Rc<Node>>,
    },
    /// Component `component` of what the fold `term` leaves.
    Fold { term: Fold, component: usize },
}

type Env = HashMap<Name, Rc<Node>>;

fn refused<T>(what: &str) -> Result<T> {
    Err(Error::NotTold(format!(
        "two terms are not told apart: {what}"
    )))
}

/// The graph of one side's terms. A parameter bound to an operand IS the operand's node.
#[derive(Default)]
struct Reader {
    values: HashMap<(usize, usize), Rc<Node>>,
    lifts: HashMap<usize, Rc<Vec<Rc<Node>>>>,
    /// Every value a term's lift names, its parameters among them.
    envs: HashMap<usize, Rc<Env>>,
    /// The terms read, held so that no address is given to another term while the comparison runs.
    held: Vec<Fold>,
}

impl Reader {
    /// Component `component` of `term`: a term with no axis is read through to its lift's result.
    fn value(&mut self, term: &Fold, component: usize) -> Result<Rc<Node>> {
        let key = (term.address(), component);
        if let Some(found) = self.values.get(&key) {
            return Ok(found.clone());
        }
        let node = match term.axis() {
            None => {
                let lift = self.lift(term)?;
                let Some(found) = lift.get(component) else {
                    return refused("a component a term does not have");
                };
                found.clone()
            }
            Some(_) => {
                self.held.push(term.clone());
                Rc::new(Node::Fold {
                    term: term.clone(),
                    component,
                })
            }
        };
        self.values.insert(key, node.clone());
        Ok(node)
    }

    /// The results of `term`'s lift, each parameter the value it is bound to.
    fn lift(&mut self, term: &Fold) -> Result<Rc<Vec<Rc<Node>>>> {
        if let Some(found) = self.lifts.get(&term.address()) {
            return Ok(found.clone());
        }
        self.held.push(term.clone());
        let mut env = Env::new();
        for binding in term.bindings() {
            let operand = &term.operands()[binding.operand];
            env.insert(binding.param, self.value(operand, binding.component)?);
        }
        let (out, env) = self.body(term.lift(), env)?;
        let out = Rc::new(out);
        self.lifts.insert(term.address(), out.clone());
        self.envs.insert(term.address(), Rc::new(env));
        Ok(out)
    }

    /// The value `name` stands for in `term`'s lift: what a statement defines, the operand a parameter is bound to,
    /// or the name itself, a coordinate.
    fn named(&mut self, term: &Fold, name: Name) -> Result<Rc<Node>> {
        self.lift(term)?;
        Ok(named(&self.envs[&term.address()], name))
    }

    /// The results of `lambda` over `env`, and `env` with every value the body names.
    fn body(&mut self, lambda: &Lambda, mut env: Env) -> Result<(Vec<Rc<Node>>, Env)> {
        // A literal that reads through as itself is one written in place, whatever names it: the values that read it
        // are spelled as they are over the literal (`g / c` over `c = 1024.0` is `g * 2^-10`).
        let literals: HashMap<Name, Expression> = (lambda.body().stmts().iter())
            .filter_map(|stmt| literal_binding(stmt))
            .map(|(name, literal)| (*name, literal.clone()))
            .collect();
        let mut stated = lambda.body().clone();
        if !literals.is_empty() {
            let through = stated.map_each(&mut |stmt| Statement::substitute(stmt, &literals));
            stated = canonical_values(&through, lambda.params());
        }
        for stmt in stated.stmts() {
            match &**stmt {
                Statement::Load(load) => {
                    let index: Vec<Rc<Node>> = (load.index.iter())
                        .map(|at| self.expr(at, &env, None))
                        .collect();
                    for (component, name) in load.names.iter().enumerate() {
                        let node = Node::Load {
                            buffer: load.input,
                            dtype: load.dtype,
                            carried: load.carried,
                            width: load.names.len(),
                            component,
                            index: index.clone(),
                        };
                        env.insert(*name, Rc::new(node));
                    }
                }
                Statement::Assign(assign) => {
                    let value = self.expr(&assign.value, &env, assign.dtype);
                    env.insert(assign.name, value);
                }
                Statement::Let(bound) => {
                    let dtype = bound.dtype.filter(|_| literal_binding(stmt).is_none());
                    let value = self.expr(&bound.value, &env, dtype);
                    env.insert(bound.name, value);
                }
                Statement::Select(select) => {
                    let mut operands = Vec::new();
                    for branch in select.branches.iter() {
                        operands.push(self.expr(&branch.select, &env, None));
                        operands.push(named(&env, branch.value));
                    }
                    let node = Node::Op {
                        op: "select".into(),
                        dtype: None,
                        unordered: false,
                        operands,
                    };
                    env.insert(select.name, Rc::new(node));
                }
                other => return refused(&format!("a {} in a lambda", other.ty())),
            }
        }
        let results = (lambda.results().iter())
            .map(|result| named(&env, *result))
            .collect();
        Ok((results, env))
    }

    /// `expression` over `env`, stated at `dtype` where a statement states one.
    fn expr(&mut self, expression: &Expression, env: &Env, dtype: Option<DType>) -> Rc<Node> {
        let op = |op: String, unordered: bool, operands: Vec<Rc<Node>>| {
            Rc::new(Node::Op {
                op,
                dtype,
                unordered,
                operands,
            })
        };
        // A name or a literal stated at a type is that value converted.
        let stated = |value: Rc<Node>| match dtype {
            None => value,
            Some(_) => op("to".into(), false, vec![value]),
        };
        match &**expression {
            Expr::Var(name) => stated(named(env, *name)),
            Expr::Literal(_) | Expr::Builtin(_) => {
                stated(Rc::new(Node::Leaf(expression.to_string())))
            }
            Expr::Apply(operation, args) => {
                let operands = args.iter().map(|arg| self.expr(arg, env, None)).collect();
                op(operation.name().into(), operation.commutative(), operands)
            }
            Expr::Ternary(cond, if_true, if_false) => {
                let operands = [cond, if_true, if_false].map(|part| self.expr(part, env, None));
                op("?".into(), false, operands.into())
            }
            Expr::Cast(target, inner) => {
                let operands = vec![self.expr(inner, env, None)];
                op(format!("cast {target:?}"), false, operands)
            }
            Expr::FlatIndex(buffer, index) => {
                let operands = index.iter().map(|at| self.expr(at, env, None)).collect();
                op(format!("flat {buffer}"), false, operands)
            }
        }
    }
}

fn named(env: &Env, name: Name) -> Rc<Node> {
    (env.get(&name).cloned()).unwrap_or_else(|| Rc::new(Node::Name(name)))
}

/// Pairs of axes two folds bind, the innermost last.
type Bound = Vec<(Name, Name)>;

/// The comparison of two sides' graphs. It keeps what it read and what it told, so a caller that asks of many values
/// of two terms asks one comparison.
pub struct Same<'a> {
    /// The axes each side's folds bind.
    axes: [&'a [Arc<Axis>]; 2],
    sides: [Reader; 2],
    memo: HashMap<(usize, usize, Bound), bool>,
    free: [HashMap<usize, Rc<HashSet<Name>>>; 2],
    /// Every node compared, held for the same reason a reader holds its terms.
    held: Vec<Rc<Node>>,
}

impl<'a> Same<'a> {
    /// A comparison that read nothing yet. `axes` declares the axes the folds of each side bind, one table for two
    /// terms of one kernel.
    pub fn of(axes: [&'a [Arc<Axis>]; 2]) -> Self {
        Same {
            axes,
            sides: [Reader::default(), Reader::default()],
            memo: HashMap::new(),
            free: [HashMap::new(), HashMap::new()],
            held: Vec::new(),
        }
    }

    /// Whether the value `x.1` names in the lift of `x.0` is the value `y.1` names in the lift of `y.0`, as [`same`]
    /// compares two terms. The axis of a fold is a coordinate to a value inside its lift, so a caller that asks of
    /// two folds' lifts pairs their axes in `start`.
    pub fn values(
        &mut self,
        x: (&Fold, Name),
        y: (&Fold, Name),
        start: &[(Name, Name)],
    ) -> Result<bool> {
        let (u, v) = (
            self.sides[0].named(x.0, x.1)?,
            self.sides[1].named(y.0, y.1)?,
        );
        self.same(&u, &v, &start.to_vec())
    }

    /// What is declared of the axis `name` of one side: its extent and its window.
    fn declared(&self, side: usize, name: Name) -> Result<(String, String)> {
        match self.axes[side].iter().find(|axis| axis.name == name) {
            Some(axis) => Ok((
                spell_extent(&axis.extent)?,
                spell_window(axis.window.as_ref())?,
            )),
            None => refused(&format!("an axis `{name}` that is not declared")),
        }
    }

    /// The names `node` reads from around it.
    fn names(&mut self, node: &Rc<Node>, side: usize) -> Result<Rc<HashSet<Name>>> {
        let key = Rc::as_ptr(node) as usize;
        if let Some(found) = self.free[side].get(&key) {
            return Ok(found.clone());
        }
        let mut out = HashSet::new();
        match &**node {
            Node::Name(name) => {
                out.insert(*name);
            }
            Node::Leaf(_) | Node::State(_) => {}
            Node::Load { index: parts, .. }
            | Node::Op {
                operands: parts, ..
            } => {
                for part in parts {
                    out.extend(self.names(part, side)?.iter().copied());
                }
            }
            Node::Fold { term, .. } => {
                for result in self.sides[side].lift(term)?.iter() {
                    out.extend(self.names(result, side)?.iter().copied());
                }
                out.remove(&term.axis().expect("a fold binds an axis"));
                if let Some((start, end)) = term.range() {
                    out.extend(start.free_vars());
                    out.extend(end.free_vars());
                }
            }
        }
        let out = Rc::new(out);
        self.held.push(node.clone());
        self.free[side].insert(key, out.clone());
        Ok(out)
    }

    fn same(&mut self, u: &Rc<Node>, v: &Rc<Node>, bound: &Bound) -> Result<bool> {
        if heads_differ(u, v) {
            return Ok(false);
        }
        // Only the pairs that bind a name one of the two reads tell anything of them. The names a value reads are
        // those of everything below it, so they are asked for where a pair is bound and the two may be one.
        let mut bound = bound.clone();
        if !bound.is_empty() {
            let (read, other) = (self.names(u, 0)?, self.names(v, 1)?);
            bound.retain(|(a, b)| read.contains(a) || other.contains(b));
        }
        let key = (Rc::as_ptr(u) as usize, Rc::as_ptr(v) as usize, bound);
        if let Some(found) = self.memo.get(&key) {
            return Ok(*found);
        }
        let found = self.compared(u, v, &key.2)?;
        self.held.extend([u.clone(), v.clone()]);
        self.memo.insert(key, found);
        Ok(found)
    }

    fn all(&mut self, us: &[Rc<Node>], vs: &[Rc<Node>], bound: &Bound) -> Result<bool> {
        if us.len() != vs.len() {
            return Ok(false);
        }
        for (u, v) in us.iter().zip(vs) {
            if !self.same(u, v, bound)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn compared(&mut self, u: &Rc<Node>, v: &Rc<Node>, bound: &Bound) -> Result<bool> {
        match (&**u, &**v) {
            (Node::Name(a), Node::Name(b)) => {
                // The innermost pair that holds either name decides.
                for (left, right) in bound.iter().rev() {
                    if left == a || right == b {
                        return Ok(left == a && right == b);
                    }
                }
                Ok(a == b)
            }
            (Node::Leaf(a), Node::Leaf(b)) => Ok(a == b),
            (Node::State(a), Node::State(b)) => Ok(a == b),
            (Node::Load { index, .. }, Node::Load { index: index2, .. }) => {
                self.all(index, index2, bound)
            }
            (
                Node::Op {
                    op,
                    dtype,
                    unordered,
                    operands,
                },
                Node::Op {
                    operands: operands2,
                    ..
                },
            ) => {
                // A sum is its summands with their signs, however it is cut into operations.
                if is_sum(op) {
                    let (mut left, mut right) = (Vec::new(), Vec::new());
                    summands(u, *dtype, false, true, &mut left);
                    summands(v, *dtype, false, true, &mut right);
                    if left.len() != right.len() {
                        return Ok(false);
                    }
                    for (minus, part) in &left {
                        let mut partner = None;
                        for (at, (other_minus, other)) in right.iter().enumerate() {
                            if minus == other_minus && self.same(part, other, bound)? {
                                partner = Some(at);
                                break;
                            }
                        }
                        match partner {
                            Some(at) => right.remove(at),
                            None => return Ok(false),
                        };
                    }
                    return Ok(true);
                }
                let joined = op == "multiply";
                let parts = |operands: &[Rc<Node>]| match joined {
                    true => (operands.iter())
                        .flat_map(|part| collected(part, op, *dtype))
                        .collect(),
                    false => operands.to_vec(),
                };
                let (left, mut right): (Vec<_>, Vec<_>) = (parts(operands), parts(operands2));
                if !unordered {
                    return self.all(&left, &right, bound);
                }
                if left.len() != right.len() {
                    return Ok(false);
                }
                for part in &left {
                    let mut partner = None;
                    for (at, other) in right.iter().enumerate() {
                        if self.same(part, other, bound)? {
                            partner = Some(at);
                            break;
                        }
                    }
                    match partner {
                        Some(at) => right.remove(at),
                        None => return Ok(false),
                    };
                }
                Ok(true)
            }
            (
                Node::Fold { term, component },
                Node::Fold {
                    term: term2,
                    component: component2,
                },
            ) => self.folds((term, *component), (term2, *component2), bound),
            _ => Ok(false),
        }
    }

    fn folds(&mut self, f: (&Fold, usize), g: (&Fold, usize), bound: &Bound) -> Result<bool> {
        let ((f, c), (g, d)) = (f, g);
        // Two states of one fold are compared as any two are: a kernel written out folds one value once for each reader,
        // and those sums share their loop.
        if f.ptr_eq(g) && c == d && bound.iter().all(|(a, b)| a == b) {
            return Ok(true);
        }
        let axes = (
            f.axis().expect("a fold binds an axis"),
            g.axis().expect("a fold binds an axis"),
        );
        // In one table one name is one axis, declared or not.
        let one_table = std::ptr::eq(self.axes[0], self.axes[1]) && axes.0 == axes.1;
        if !one_table && self.declared(0, axes.0)? != self.declared(1, axes.1)?
            || f.range().is_some() != g.range().is_some()
            || f.observe().is_some() != g.observe().is_some()
            || f.twist().is_some() != g.twist().is_some()
        {
            return Ok(false);
        }
        // The range is read outside the pair of the two axes.
        if let (Some(range), Some(range2)) = (f.range(), g.range()) {
            for (part, part2) in [(&range.0, &range2.0), (&range.1, &range2.1)] {
                let (part, part2) = (
                    self.sides[0].expr(part, &Env::new(), None),
                    self.sides[1].expr(part2, &Env::new(), None),
                );
                if !self.same(&part, &part2, bound)? {
                    return Ok(false);
                }
            }
        }
        let mut inner = bound.clone();
        inner.push(axes);
        let (lift, lift2) = (self.sides[0].lift(f)?, self.sides[1].lift(g)?);
        let ops = |term: &Fold| match term.base().and_then(Lambda::components) {
            Some(ops) => Ok(ops),
            None => refused("a fold whose base is no operation for each state"),
        };
        if f.twist().is_none() && f.observe().is_none() {
            // Each state is a reduction of its own, so one may meet another place of the other fold.
            let (ops, ops2) = (ops(f)?, ops(g)?);
            let (Some(op), Some(op2)) = (ops.get(c), ops2.get(d)) else {
                return refused("a state a fold does not have");
            };
            return Ok(op.name() == op2.name()
                && f.init().get(c) == g.init().get(d)
                && self.same(&lift[c], &lift2[d], &inner)?);
        }
        // An observer's parameters are given by the loop: the axis, then the states, each at its place.
        if let (Some(observe), Some(observe2)) = (f.observe(), g.observe()) {
            let read = |reader: &mut Reader, observe: &Lambda, axis: Name| {
                let mut env = Env::new();
                for (at, param) in observe.params().iter().enumerate() {
                    let node = match at {
                        0 => Node::Name(axis),
                        _ => Node::State(at - 1),
                    };
                    env.insert(*param, Rc::new(node));
                }
                Ok::<_, Error>(reader.body(observe, env)?.0)
            };
            let seen = read(&mut self.sides[0], observe, axes.0)?;
            let seen2 = read(&mut self.sides[1], observe2, axes.1)?;
            if !self.all(&seen, &seen2, &inner)? {
                return Ok(false);
            }
        }
        let one_fold = match (f.twist(), g.twist()) {
            (Some(twist), Some(twist2)) => {
                twist.recipe == twist2.recipe && twist.channels == twist2.channels
            }
            _ => {
                let names = |ops: Vec<_>| -> Vec<String> {
                    ops.iter()
                        .map(|op: &emmy_ir::elementwise::ElementwiseOp| op.name().to_string())
                        .collect()
                };
                names(ops(f)?) == names(ops(g)?)
            }
        };
        Ok(one_fold && c == d && f.init() == g.init() && self.all(&lift, &lift2, &inner)?)
    }
}

/// Whether two values are told apart by what they are, with nothing below them read.
fn heads_differ(u: &Node, v: &Node) -> bool {
    match (u, v) {
        (
            Node::Load {
                buffer,
                dtype,
                carried,
                width,
                component,
                ..
            },
            Node::Load {
                buffer: buffer2,
                dtype: dtype2,
                carried: carried2,
                width: width2,
                component: component2,
                ..
            },
        ) => {
            (buffer, dtype, carried, width, component)
                != (buffer2, dtype2, carried2, width2, component2)
        }
        (
            Node::Op { op, dtype, .. },
            Node::Op {
                op: op2,
                dtype: dtype2,
                ..
            },
        ) => dtype != dtype2 || op != op2 && !(is_sum(op) && is_sum(op2)),
        _ => std::mem::discriminant(u) != std::mem::discriminant(v),
    }
}

fn is_sum(op: &str) -> bool {
    matches!(op, "add" | "subtract" | "negative")
}

/// The summands of the sum `node` is, each with whether it is taken away: through a sum, a difference and a minus
/// at the stated type `dtype` or at none, and through a product by a literal one. `top` is the node asked about,
/// whose stated type is its own.
fn summands(
    node: &Rc<Node>,
    dtype: Option<DType>,
    minus: bool,
    top: bool,
    out: &mut Vec<(bool, Rc<Node>)>,
) {
    if let Node::Op {
        op,
        dtype: stated,
        operands,
        ..
    } = &**node
        && (top || stated.is_none() || *stated == dtype)
    {
        match (op.as_str(), operands.as_slice()) {
            ("add", parts) => {
                return parts
                    .iter()
                    .for_each(|part| summands(part, dtype, minus, false, out));
            }
            ("subtract", [left, right]) => {
                summands(left, dtype, minus, false, out);
                return summands(right, dtype, !minus, false, out);
            }
            ("negative", [part]) => return summands(part, dtype, !minus, false, out),
            ("multiply", [one, part]) | ("multiply", [part, one]) if matches!(&**one, Node::Leaf(text) if text == "1.0" || text == "1") =>
            {
                return summands(part, dtype, minus, false, out);
            }
            _ => {}
        }
    }
    out.push((minus, node.clone()));
}

/// The operands of the collection `node` is part of: its own where it is the same operation at the same stated type
/// or at none, else itself.
fn collected(node: &Rc<Node>, op: &str, dtype: Option<DType>) -> Vec<Rc<Node>> {
    match &**node {
        Node::Op {
            op: inner,
            dtype: stated,
            operands,
            ..
        } if inner == op && (stated.is_none() || *stated == dtype) => (operands.iter())
            .flat_map(|part| collected(part, op, dtype))
            .collect(),
        _ => vec![node.clone()],
    }
}

/// Whether `x` and `y` leave the same values, each at its place, with every name fixed. `axes` declares the axes
/// the folds of each bind, one table for two terms of one kernel; `start` pairs coordinates that are one in the
/// caller, the innermost last. `NotTold` where a term holds what the comparison does not read: the two are then not
/// known to be one.
pub fn same(x: &Fold, y: &Fold, axes: [&[Arc<Axis>]; 2], start: &[(Name, Name)]) -> Result<bool> {
    if x.exposes().len() != y.exposes().len() {
        return Ok(false);
    }
    let mut same = Same::of(axes);
    let bound: Bound = start.to_vec();
    for component in 0..x.exposes().len() {
        let (u, v) = (
            same.sides[0].value(x, component)?,
            same.sides[1].value(y, component)?,
        );
        if !same.same(&u, &v, &bound)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether two lambdas are one function of their parameters, each parameter of one the parameter of the other at
/// its place: what a recipe's pattern is compared by.
pub fn same_lambdas(x: &Lambda, y: &Lambda) -> Result<bool> {
    if x.params().len() != y.params().len() {
        return Ok(false);
    }
    let mut same = Same::of([&[], &[]]);
    let mut results = Vec::new();
    for (side, lambda) in [x, y].into_iter().enumerate() {
        let env = (lambda.params().iter().enumerate())
            .map(|(place, param)| (*param, Rc::new(Node::State(place))))
            .collect();
        results.push(same.sides[side].body(lambda, env)?.0);
    }
    same.all(&results[0], &results[1], &Vec::new())
}

/// A yes of a comparison, where a refusal is a no: two values not told to be one are kept apart.
pub fn told(found: Result<bool>) -> Result<bool> {
    match found {
        Err(Error::NotTold(_)) => Ok(false),
        other => other,
    }
}
