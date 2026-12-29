//! Two kernels compared by a walk: what decides where a fingerprint only proposes.
//!
//! A fingerprint can give two kernels one key. The walk reads each kernel as a graph, every stored cell with the
//! value it holds down to the cells it loads, and goes through the two graphs side by side, matching the names of
//! their buffers and of their sizes on the way. Where it says they are the same, they are one kernel under that
//! renaming. Where it does not, nothing is told: the two stay two kernels, and the pair is for a log.
//!
//! It is strict on differences and simple on sameness. It compares what a graph of values does not hold too: the
//! type each value and each load states, the type each buffer is declared at, and the range of every loop as
//! written. It knows one freedom beside the names: the two operands of an operation that commutes may stand either
//! way, and the stores of a kernel in any order. It knows no other law, so two spellings of one value that differ
//! by a law are not told, and neither are two kernels whose loops are written in two ways.
//!
//! A kernel that loads a buffer it stores, or stores one twice, is not told at all: what it computes depends on
//! where each load stands among the stores and on which statements share a loop, and the graph holds neither.
//!
//! The names of loops and of values are no part of a kernel: a loop is told by how deep it stands, and a value by
//! what it is.

use std::collections::HashMap;
use std::rc::Rc;

use super::Buffers;
use crate::body::Body;
use crate::dtype::DType;
use crate::expr::{Expr, Expression, SimplifyCtx};
use crate::statement::*;
use crate::{Error, Name, Result};

/// What the walk says of two kernels.
#[derive(Debug, PartialEq)]
pub enum Walked {
    /// One kernel: each buffer and each size of the first with the one of the second it stands for.
    Same {
        buffers: Vec<(Name, Name)>,
        sizes: Vec<(Name, Name)>,
    },
    /// Nothing is told, and why: the two stay two kernels.
    NotTold(String),
}

/// The comparisons one walk may make. Past it nothing is told.
const BUDGET: u64 = 2_000_000;

/// The matchings of names one walk may hold at once: a kernel with many like parts has many.
const MATCHINGS: usize = 64;

fn not_told<T>(why: impl Into<String>) -> Result<T> {
    Err(Error::NotTold(why.into()))
}

/// A text as written, with each loop by its depth and each size by a place of its own.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Text {
    text: String,
    sizes: Vec<Name>,
}

/// A value of a kernel.
#[derive(Debug)]
enum Node {
    /// A load of a cell: its buffer, the type it is loaded at, and its index, each coordinate a value of its own:
    /// a text where it reads no loaded value.
    Cell {
        buffer: Name,
        dtype: Option<DType>,
        index: Vec<Rc<Node>>,
    },
    /// What reads no loaded value: a number, a trip, a size.
    Leaf { dtype: Option<DType>, text: Text },
    /// An operation on values, at the type its statement states. `loose`: its two operands have no order.
    Apply {
        op: String,
        dtype: Option<DType>,
        loose: bool,
        operands: Vec<Rc<Node>>,
    },
    /// A fold of a term over loops, the outermost first, and the depth the first of them stands at. A text of the
    /// term names a loop by its depth, and a fold is read in loops it was not folded in, so without its depth a
    /// loop of the fold and a loop around its reader would be one name.
    Fold {
        op: String,
        dtype: Option<DType>,
        start: usize,
        loops: Vec<Text>,
        term: Rc<Node>,
    },
}

/// A store: its buffer, the loops around it from the outside in, the tests it stands under, its index, what else
/// its statement says, and the value stored.
struct Store {
    buffer: Name,
    loops: Vec<Text>,
    tests: Vec<Rc<Node>>,
    index: Vec<Rc<Node>>,
    mark: String,
    value: Rc<Node>,
}

/// A kernel as the walk reads it.
struct Graph {
    stores: Vec<Store>,
    shapes: HashMap<usize, u64>,
}

/// A fold that the loop it is met in does not start: the loops it runs over so far, the innermost last.
struct Partial {
    op: String,
    dtype: Option<DType>,
    /// The loops its update says it folds over, where it says any, and the loops it has run over so far.
    stated: Vec<Name>,
    over: Vec<Name>,
    loops: Vec<Text>,
    term: Rc<Node>,
}

struct Reader<'a> {
    /// The type each buffer is declared at: a load with no type stated reads at it, and a store rounds to it.
    types: &'a Buffers,
    /// The loops around the statement read, the outermost first.
    depth: Vec<Name>,
    loops: Vec<Text>,
    /// The tests around the statement read, the outermost first: of an `else`, the test negated.
    tests: Vec<Rc<Node>>,
    stores: Vec<Store>,
    loaded: Vec<Name>,
    /// Every name a statement of the kernel binds, at any depth: a value, a fold. Read where nothing has bound it
    /// yet, such a name is no size: it is a running value, or a value read ahead of its statement.
    bound: std::collections::HashSet<Name>,
}

type Env = HashMap<Name, Rc<Node>>;

impl Reader<'_> {
    /// `e` as written here: its loops by depth, its sizes by place, simplified so that one sum has one text.
    fn text(&self, e: &Expression, env: &Env) -> Result<Text> {
        let mut sizes: Vec<Name> = Vec::new();
        let (mut value, mut ahead) = (None, None);
        let renamed = e.rename(&mut |name| {
            if let Some(at) = self.depth.iter().rposition(|held| *held == name) {
                return Some(Name::new(&format!("loop__{at}")));
            }
            if env.contains_key(&name) {
                value = Some(name);
                return None;
            }
            if self.bound.contains(&name) {
                ahead = Some(name);
                return None;
            }
            let at = sizes
                .iter()
                .position(|held| *held == name)
                .unwrap_or_else(|| {
                    sizes.push(name);
                    sizes.len() - 1
                });
            Some(Name::new(&format!("size__{at}")))
        });
        if let Some(name) = value {
            return not_told(format!("a loaded value in the range of a loop: {name}"));
        }
        if let Some(name) = ahead {
            return not_told(format!("a value read ahead of its binding: {name}"));
        }
        let simplified = renamed.simplify(&SimplifyCtx::empty()).unwrap_or(renamed);
        Ok(Text {
            text: simplified.text(),
            sizes,
        })
    }

    /// The coordinates `of` an index, each a value.
    fn index(&self, of: &[Expression], env: &Env) -> Result<Vec<Rc<Node>>> {
        of.iter().map(|e| self.value(e, None, env)).collect()
    }

    /// The value `e` is, stated at `dtype`.
    fn value(&self, e: &Expression, dtype: Option<DType>, env: &Env) -> Result<Rc<Node>> {
        if !e.free_vars().iter().any(|name| env.contains_key(name)) {
            let text = self.text(e, env)?;
            return Ok(Rc::new(Node::Leaf { dtype, text }));
        }
        let apply = |op: String, loose: bool, operands: Vec<Rc<Node>>| {
            Rc::new(Node::Apply {
                op,
                dtype,
                loose,
                operands,
            })
        };
        let plain = |of: &[Expression]| -> Result<Vec<Rc<Node>>> {
            of.iter()
                .map(|operand| self.value(operand, None, env))
                .collect()
        };
        Ok(match &**e {
            Expr::Var(name) => match (env.get(name), dtype) {
                (Some(held), None) => held.clone(),
                // A name stated at a type is that value at that type.
                (Some(held), Some(_)) => apply("as".into(), false, vec![held.clone()]),
                (None, _) => return not_told(format!("a value read ahead of its binding: {name}")),
            },
            Expr::Apply(op, operands) => {
                let loose = operands.len() == 2 && op.commutative();
                apply(op.name().to_string(), loose, plain(operands)?)
            }
            Expr::Cast(target, inner) => apply(
                format!("cast {target:?}"),
                false,
                plain(std::slice::from_ref(inner))?,
            ),
            Expr::Ternary(test, yes, no) => apply(
                "?:".into(),
                false,
                plain(&[test.clone(), yes.clone(), no.clone()])?,
            ),
            other => {
                return not_told(format!(
                    "an expression the walk does not read: {:?}",
                    other.ty()
                ));
            }
        })
    }

    /// Reads the statements of `body`, binding their values in `env`, and gives the folds they update that the
    /// loop around them is to close.
    fn body(&mut self, body: &Body, env: &mut Env) -> Result<Vec<(Name, Partial)>> {
        let mut folds: Vec<(Name, Partial)> = Vec::new();
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Load(load) => {
                    let [name] = &load.names[..] else {
                        return not_told("a load of several values");
                    };
                    if !load.carried.as_str().is_empty() {
                        return not_told("a load that carries a value");
                    }
                    self.loaded.push(load.input);
                    let cell = Node::Cell {
                        buffer: load.input,
                        dtype: load.dtype.or(self.types.get(&load.input).copied()),
                        index: self.index(&load.index, env)?,
                    };
                    env.insert(*name, Rc::new(cell));
                }
                Statement::Assign(Assign { name, value, dtype })
                | Statement::Let(Let { name, value, dtype }) => {
                    let told = self.value(value, *dtype, env)?;
                    env.insert(*name, told);
                }
                Statement::Select(choice) => {
                    let mut operands = Vec::new();
                    for branch in choice.branches.iter() {
                        operands.push(self.value(&branch.select, None, env)?);
                        let Some(value) = env.get(&branch.value) else {
                            return not_told(format!(
                                "a value read ahead of its binding: {}",
                                branch.value
                            ));
                        };
                        operands.push(value.clone());
                    }
                    let told = Node::Apply {
                        op: "select".into(),
                        dtype: None,
                        loose: false,
                        operands,
                    };
                    env.insert(choice.name, Rc::new(told));
                }
                Statement::Accum(accum) => {
                    // A name bound already where it is folded is an older value of the name, a second fold of it.
                    let twice = folds.iter().any(|(name, _)| *name == accum.name)
                        || env.contains_key(&accum.name);
                    if accum.base.is_some() || twice {
                        return not_told("a fold with two updates");
                    }
                    let partial = Partial {
                        op: accum.op.name().to_string(),
                        dtype: accum.dtype,
                        stated: accum.axes.to_vec(),
                        over: Vec::new(),
                        loops: Vec::new(),
                        term: self.value(&accum.value, None, env)?,
                    };
                    folds.push((accum.name, partial));
                }
                Statement::Write(write) => {
                    let [value] = &write.values[..] else {
                        return not_told("a store of several values");
                    };
                    let Some(value) = env.get(value) else {
                        return not_told(format!("a value read ahead of its binding: {value}"));
                    };
                    // A store rounds to the type of its buffer, so a value stated at that type ahead of the store
                    // is the value itself.
                    let value = match (&**value, self.types.get(&write.output)) {
                        (
                            Node::Apply {
                                op,
                                dtype,
                                operands,
                                ..
                            },
                            Some(declared),
                        ) if op == "as" && *dtype == Some(*declared) => &operands[0],
                        _ => value,
                    };
                    self.stores.push(Store {
                        buffer: write.output,
                        loops: self.loops.clone(),
                        tests: self.tests.clone(),
                        index: self.index(&write.index, env)?,
                        mark: format!("{:?} {} {}", write.value_dtype, write.atomic, write.swizzle),
                        value: value.clone(),
                    });
                }
                Statement::Loop(l) => {
                    // A window is told by the loop it is a window of, by depth, and by whether it parts that loop.
                    let window = match &l.axis.window {
                        None => String::new(),
                        Some(window) => {
                            let of = match &window.parent {
                                None => "none".to_string(),
                                Some(parent) if parent.name == l.axis.name => {
                                    format!(
                                        "itself {}",
                                        self.text(&parent.extent.expression, env)?.text
                                    )
                                }
                                Some(parent) => {
                                    match self.depth.iter().rposition(|held| *held == parent.name) {
                                        Some(at) => format!("loop {at}"),
                                        None => {
                                            return not_told(
                                                "a window of a loop that is not around it",
                                            );
                                        }
                                    }
                                }
                            };
                            format!(" window of {of} parts {}", window.partition)
                        }
                    };
                    let range = match &l.range {
                        Some((first, last)) => format!(
                            "{}..{}",
                            self.text(first, env)?.text,
                            self.text(last, env)?.text
                        ),
                        None => String::new(),
                    };
                    let step = l
                        .step
                        .as_ref()
                        .map(|step| self.text(step, env))
                        .transpose()?;
                    let mut text = self.text(&l.axis.extent.expression, env)?;
                    for of in l
                        .range
                        .iter()
                        .flat_map(|(first, last)| [first, last])
                        .chain(&l.step)
                    {
                        // The sizes of the range and the step keep their places behind those of the extent.
                        text.sizes.extend(self.text(of, env)?.sizes);
                    }
                    // And those of the loop a window is of.
                    if let Some(parent) = l
                        .axis
                        .window
                        .as_ref()
                        .and_then(|window| window.parent.as_ref())
                    {
                        text.sizes
                            .extend(self.text(&parent.extent.expression, env)?.sizes);
                    }
                    text.text = format!(
                        "{} range {range} step {} unroll {} {}{window}",
                        text.text,
                        step.map_or(String::new(), |step| step.text),
                        l.unroll,
                        l.unrolled
                    );
                    self.depth.push(l.axis.name);
                    self.loops.push(text.clone());
                    let mut inside = env.clone();
                    // A name the loop folds is its running value inside the loop, which no node here stands for:
                    // an older value of that name is not what a statement of the loop reads.
                    for stmt in l.body.iter_stmts().iter() {
                        if let Statement::Accum(accum) = &**stmt {
                            inside.remove(&accum.name);
                        }
                    }
                    let updated = self.body(&l.body, &mut inside);
                    self.depth.pop();
                    self.loops.pop();
                    for (name, mut partial) in updated? {
                        // One name, two folds: a loop that hands its fold on beside another update of the name.
                        if folds.iter().any(|(held, _)| *held == name)
                            || (!l.seed && env.contains_key(&name))
                        {
                            return not_told("a fold with two updates");
                        }
                        partial.loops.insert(0, text.clone());
                        partial.over.push(l.axis.name);
                        match l.seed {
                            // A loop that does not start its fold hands it to the loop around.
                            false => folds.push((name, partial)),
                            // An update that says which loops it folds over is read only where those are the
                            // loops from its own up to the one that starts it.
                            true if !partial.stated.is_empty()
                                && partial
                                    .stated
                                    .iter()
                                    .collect::<std::collections::HashSet<_>>()
                                    != partial.over.iter().collect() =>
                            {
                                return not_told(
                                    "a fold over other loops than the ones that start it",
                                );
                            }
                            true => {
                                let fold = Node::Fold {
                                    start: self.depth.len(),
                                    op: partial.op,
                                    dtype: partial.dtype,
                                    loops: partial.loops,
                                    term: partial.term,
                                };
                                env.insert(name, Rc::new(fold));
                            }
                        }
                    }
                }
                Statement::Call(_) | Statement::Recur(_) => return not_told("a recurrence"),
                Statement::Cond(cond) => {
                    let test = self.value(&cond.cond, None, env)?;
                    let fails = Node::Apply {
                        op: "not".into(),
                        dtype: None,
                        loose: false,
                        operands: vec![test.clone()],
                    };
                    for (test, held) in [(test, &cond.body), (Rc::new(fails), &cond.else_body)] {
                        self.tests.push(test);
                        let updated = self.body(held, &mut env.clone());
                        self.tests.pop();
                        if !updated?.is_empty() {
                            return not_told("a fold under a test");
                        }
                    }
                }
                other => {
                    let text = crate::text::print::statement_text(stmt).unwrap_or_default();
                    let first = text.lines().next().unwrap_or_default().to_string();
                    return not_told(format!(
                        "a statement the walk does not read: {first} ({:?})",
                        other.ty()
                    ));
                }
            }
        }
        Ok(folds)
    }
}

/// The hash of a node that follows no name: what two nodes that are alike share. Nodes are told by their place in
/// memory, so one that is read twice is hashed once.
fn shape(node: &Rc<Node>, shapes: &mut HashMap<usize, u64>) -> u64 {
    use std::hash::{Hash, Hasher};
    let at = Rc::as_ptr(node) as usize;
    if let Some(found) = shapes.get(&at) {
        return *found;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let texts = |texts: &[Text]| {
        texts
            .iter()
            .map(|text| text.text.clone())
            .collect::<Vec<String>>()
    };
    match &**node {
        Node::Cell { dtype, index, .. } => {
            let inner: Vec<u64> = index.iter().map(|at| shape(at, shapes)).collect();
            ("cell", dtype, inner).hash(&mut hasher);
        }
        Node::Leaf { dtype, text } => ("leaf", dtype, &text.text).hash(&mut hasher),
        Node::Apply {
            op,
            dtype,
            loose,
            operands,
        } => {
            let mut inner: Vec<u64> = operands
                .iter()
                .map(|operand| shape(operand, shapes))
                .collect();
            if *loose {
                inner.sort_unstable();
            }
            ("apply", op, dtype, inner).hash(&mut hasher);
        }
        Node::Fold {
            op,
            dtype,
            start,
            loops,
            term,
        } => ("fold", op, dtype, start, texts(loops), shape(term, shapes)).hash(&mut hasher),
    }
    let found = hasher.finish();
    shapes.insert(at, found);
    found
}

fn graph(body: &Body, types: &Buffers) -> Result<Graph> {
    let written = crate::normalize::expand_calls(body)?;
    let bound = (written.iter_stmts().iter())
        .flat_map(|stmt| match &**stmt {
            Statement::Accum(accum) => vec![accum.name],
            other => other.defines(),
        })
        .collect();
    let mut reader = Reader {
        bound,
        types,
        depth: Vec::new(),
        loops: Vec::new(),
        tests: Vec::new(),
        stores: Vec::new(),
        loaded: Vec::new(),
    };
    let open = reader.body(&written, &mut Env::new())?;
    if !open.is_empty() {
        return not_told("a fold no loop starts");
    }
    if reader.stores.is_empty() {
        return not_told("a kernel that stores no cell");
    }
    let stored: Vec<Name> = reader.stores.iter().map(|store| store.buffer).collect();
    let twice = stored
        .iter()
        .enumerate()
        .any(|(at, buffer)| stored[..at].contains(buffer));
    // Where a load stands among the stores of its buffer, and which statements share a loop, is not in the graph.
    if twice || reader.loaded.iter().any(|buffer| stored.contains(buffer)) {
        return not_told("a kernel that loads a buffer it stores or stores one twice");
    }
    let mut shapes = HashMap::new();
    for store in &reader.stores {
        for node in store.tests.iter().chain(&store.index).chain([&store.value]) {
            shape(node, &mut shapes);
        }
    }
    Ok(Graph {
        stores: reader.stores,
        shapes,
    })
}

/// The names matched so far, and the pairs of nodes found alike under them.
#[derive(Clone, PartialEq, Default)]
struct Matched {
    buffers: Vec<(Name, Name)>,
    sizes: Vec<(Name, Name)>,
    nodes: Vec<(usize, usize)>,
}

/// One more pair of names in `held`, or nothing where one of the two is matched with another already.
fn meet(held: &mut Vec<(Name, Name)>, one: Name, other: Name) -> bool {
    if held.contains(&(one, other)) {
        return true;
    }
    if held.iter().any(|(a, b)| *a == one || *b == other) {
        return false;
    }
    held.push((one, other));
    true
}

struct Walk<'a> {
    one: &'a Graph,
    other: &'a Graph,
    types: (&'a Buffers, &'a Buffers),
    steps: u64,
}

impl Walk<'_> {
    fn step(&mut self) -> Result<()> {
        self.steps += 1;
        match self.steps > BUDGET {
            true => not_told("a walk past its budget of steps"),
            false => Ok(()),
        }
    }

    /// The matchings under which the texts `one` and `other` are one text.
    fn texts(&self, one: &[Text], other: &[Text], mut held: Matched) -> Option<Matched> {
        if one.len() != other.len() {
            return None;
        }
        for (a, b) in one.iter().zip(other) {
            if a.text != b.text || a.sizes.len() != b.sizes.len() {
                return None;
            }
            for (size, its) in a.sizes.iter().zip(&b.sizes) {
                if !meet(&mut held.sizes, *size, *its) {
                    return None;
                }
            }
        }
        Some(held)
    }

    /// Every matching that extends `held` under which the two nodes are alike.
    fn alike(&mut self, one: &Rc<Node>, other: &Rc<Node>, held: Matched) -> Result<Vec<Matched>> {
        self.step()?;
        let at = (Rc::as_ptr(one) as usize, Rc::as_ptr(other) as usize);
        if held.nodes.contains(&at) {
            return Ok(vec![held]);
        }
        if self.one.shapes.get(&at.0) != self.other.shapes.get(&at.1) {
            return Ok(Vec::new());
        }
        let found = match (&**one, &**other) {
            (
                Node::Cell {
                    buffer,
                    dtype,
                    index,
                },
                Node::Cell {
                    buffer: its,
                    dtype: stated,
                    index: at,
                },
            ) => {
                let mut held = held;
                let declared = self.types.0.get(buffer) == self.types.1.get(its);
                match dtype == stated
                    && declared
                    && index.len() == at.len()
                    && meet(&mut held.buffers, *buffer, *its)
                {
                    true => self.all(index, at, vec![held])?,
                    false => Vec::new(),
                }
            }
            (
                Node::Leaf { dtype, text },
                Node::Leaf {
                    dtype: stated,
                    text: its,
                },
            ) if dtype == stated => {
                let (text, its) = (std::slice::from_ref(text), std::slice::from_ref(its));
                self.texts(text, its, held).into_iter().collect()
            }
            (
                Node::Apply {
                    op,
                    dtype,
                    loose,
                    operands,
                },
                Node::Apply {
                    op: its,
                    dtype: stated,
                    operands: theirs,
                    ..
                },
            ) if op == its && dtype == stated && operands.len() == theirs.len() => {
                let mut found = self.all(operands, theirs, vec![held.clone()])?;
                if *loose {
                    let turned = [theirs[1].clone(), theirs[0].clone()];
                    found.extend(self.all(operands, &turned, vec![held])?);
                }
                found
            }
            (
                Node::Fold {
                    op,
                    dtype,
                    start,
                    loops,
                    term,
                },
                Node::Fold {
                    op: its,
                    dtype: stated,
                    start: at,
                    loops: theirs,
                    term: other,
                },
            ) if op == its && dtype == stated && start == at => {
                match self.texts(loops, theirs, held) {
                    Some(held) => self.alike(term, other, held)?,
                    None => Vec::new(),
                }
            }
            _ => Vec::new(),
        };
        let mut out: Vec<Matched> = Vec::new();
        for mut matched in found {
            matched.nodes.push(at);
            if !out.contains(&matched) {
                out.push(matched);
            }
        }
        if out.len() > MATCHINGS {
            return not_told("a walk with more matchings of its names than it holds");
        }
        Ok(out)
    }

    /// Every matching under which each node of `one` is alike the node of `other` at its place.
    fn all(
        &mut self,
        one: &[Rc<Node>],
        other: &[Rc<Node>],
        held: Vec<Matched>,
    ) -> Result<Vec<Matched>> {
        let mut held = held;
        for (a, b) in one.iter().zip(other) {
            let mut next = Vec::new();
            for matched in held {
                next.extend(self.alike(a, b, matched)?);
            }
            held = next;
            if held.is_empty() {
                break;
            }
        }
        Ok(held)
    }

    /// Every matching under which the store `one` is the store `other`.
    fn store(&mut self, one: &Store, other: &Store, held: Matched) -> Result<Vec<Matched>> {
        let mut held = held;
        let declared = self.types.0.get(&one.buffer) == self.types.1.get(&other.buffer);
        if one.mark != other.mark || !declared || !meet(&mut held.buffers, one.buffer, other.buffer)
        {
            return Ok(Vec::new());
        }
        let Some(held) = self.texts(&one.loops, &other.loops, held) else {
            return Ok(Vec::new());
        };
        if one.tests.len() != other.tests.len() || one.index.len() != other.index.len() {
            return Ok(Vec::new());
        }
        let ahead: Vec<Rc<Node>> = one.tests.iter().chain(&one.index).cloned().collect();
        let theirs: Vec<Rc<Node>> = other.tests.iter().chain(&other.index).cloned().collect();
        let held = self.all(&ahead, &theirs, vec![held])?;
        self.all(
            std::slice::from_ref(&one.value),
            std::slice::from_ref(&other.value),
            held,
        )
    }

    /// Where two values first differ, read place by place: what a refusal is logged with. Nothing where they
    /// differ in no place, only in which names are matched.
    fn difference(&self, one: &Rc<Node>, other: &Rc<Node>) -> Option<String> {
        let shape =
            |node: &Rc<Node>, of: &Graph| of.shapes.get(&(Rc::as_ptr(node) as usize)).copied();
        if shape(one, self.one) == shape(other, self.other) {
            return None;
        }
        let within = |ours: &[Rc<Node>], theirs: &[Rc<Node>]| {
            let found = ours
                .iter()
                .zip(theirs)
                .find_map(|(a, b)| self.difference(a, b));
            found.or_else(|| Some("another number of operands".to_string()))
        };
        match (&**one, &**other) {
            (
                Node::Cell { dtype, index, .. },
                Node::Cell {
                    dtype: stated,
                    index: at,
                    ..
                },
            ) => match dtype == stated {
                true => within(index, at).map(|inside| format!("the index of a load: {inside}")),
                false => Some("a load at another type".to_string()),
            },
            (
                Node::Leaf { dtype, text },
                Node::Leaf {
                    dtype: stated,
                    text: its,
                },
            ) => Some(match dtype == stated {
                true => format!("`{}` against `{}`", text.text, its.text),
                false => "a number or a place stated at another type".to_string(),
            }),
            (
                Node::Apply {
                    op,
                    dtype,
                    operands,
                    ..
                },
                Node::Apply {
                    op: its,
                    dtype: stated,
                    operands: theirs,
                    ..
                },
            ) => match (op == its, dtype == stated) {
                (false, _) => Some(format!("the operation {op} against {its}")),
                (true, false) => Some(format!("the operation {op} stated at another type")),
                (true, true) => within(operands, theirs),
            },
            (
                Node::Fold {
                    op,
                    dtype,
                    start,
                    loops,
                    term,
                },
                Node::Fold {
                    op: its,
                    dtype: stated,
                    start: at,
                    loops: theirs,
                    term: other,
                },
            ) => {
                let texts = |loops: &[Text]| {
                    loops
                        .iter()
                        .map(|text| text.text.clone())
                        .collect::<Vec<String>>()
                };
                if op != its || dtype != stated {
                    Some(format!(
                        "a fold by {op} against one by {its}, or at another type"
                    ))
                } else if start != at {
                    Some("a fold that stands at another depth".to_string())
                } else if texts(loops) != texts(theirs) {
                    Some("a fold over loops written another way".to_string())
                } else {
                    self.difference(term, other)
                }
            }
            (ours, theirs) => {
                let kind = |node: &Node| match node {
                    Node::Cell { .. } => "a load",
                    Node::Leaf { .. } => "a number or a place",
                    Node::Apply { .. } => "an operation",
                    Node::Fold { .. } => "a fold",
                };
                Some(format!("{} against {}", kind(ours), kind(theirs)))
            }
        }
    }

    /// Where the two kernels first differ, their stores taken in the order written.
    fn differs(&self) -> String {
        let texts = |loops: &[Text]| {
            loops
                .iter()
                .map(|text| text.text.clone())
                .collect::<Vec<String>>()
        };
        for (one, other) in self.one.stores.iter().zip(&self.other.stores) {
            if texts(&one.loops) != texts(&other.loops) {
                return "the loops around a store are written another way".to_string();
            }
            if one.tests.len() != other.tests.len() || one.mark != other.mark {
                return "a store under other tests, or of another kind".to_string();
            }
            let ahead = one.tests.iter().chain(&one.index).chain([&one.value]);
            let theirs = other.tests.iter().chain(&other.index).chain([&other.value]);
            if let Some(found) = ahead.zip(theirs).find_map(|(a, b)| self.difference(a, b)) {
                return found;
            }
        }
        "the names of buffers and sizes are matched in no one way, or the types buffers are declared at differ".to_string()
    }

    /// Every matching under which the stores from `at` on of the first kernel are stores of the second, each of
    /// `left` taken once, in any order.
    fn stores(&mut self, at: usize, left: &[usize], held: Matched) -> Result<Vec<Matched>> {
        let (first, second) = (self.one, self.other);
        let Some(store) = first.stores.get(at) else {
            return Ok(vec![held]);
        };
        let mut out = Vec::new();
        for (place, candidate) in left.iter().enumerate() {
            let rest: Vec<usize> = (left.iter().enumerate())
                .filter(|(other, _)| *other != place)
                .map(|(_, kept)| *kept)
                .collect();
            for matched in self.store(store, &second.stores[*candidate], held.clone())? {
                out.extend(self.stores(at + 1, &rest, matched)?);
                if out.len() > MATCHINGS {
                    return not_told("a walk with more matchings of its names than it holds");
                }
            }
            if !out.is_empty() {
                // One order of the stores that fits is enough: the names it matches are the renaming.
                break;
            }
        }
        Ok(out)
    }
}

/// A number that two kernels the walk calls the same share, and that follows no name: what a store of kernels is
/// searched by ahead of a walk. Kernels that share it need not be the same.
pub fn shape_of(body: &Body, types: &Buffers) -> Result<u64> {
    use std::hash::{Hash, Hasher};
    let read = graph(body, types)?;
    let texts = |texts: &[Text]| {
        texts
            .iter()
            .map(|text| text.text.clone())
            .collect::<Vec<String>>()
    };
    let mut stores: Vec<u64> = (read.stores.iter())
        .map(|store| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            let of = |node: &Rc<Node>| read.shapes[&(Rc::as_ptr(node) as usize)];
            let ahead: Vec<u64> = store.tests.iter().chain(&store.index).map(of).collect();
            (
                texts(&store.loops),
                store.tests.len(),
                ahead,
                &store.mark,
                of(&store.value),
            )
                .hash(&mut hasher);
            hasher.finish()
        })
        .collect();
    stores.sort_unstable();
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    stores.hash(&mut hasher);
    Ok(hasher.finish())
}

/// Whether the kernels `one` and `other`, each with the types its buffers are declared at, are one kernel under a
/// renaming of their buffers and sizes, as far as a walk of the two tells.
pub fn walk(one: (&Body, &Buffers), other: (&Body, &Buffers)) -> Walked {
    let told = (|| {
        let (first, second) = (graph(one.0, one.1)?, graph(other.0, other.1)?);
        if first.stores.len() != second.stores.len() {
            return not_told("another number of stores");
        }
        let mut walk = Walk {
            one: &first,
            other: &second,
            types: (one.1, other.1),
            steps: 0,
        };
        let all: Vec<usize> = (0..second.stores.len()).collect();
        let found = walk.stores(0, &all, Matched::default())?;
        match found.into_iter().next() {
            Some(matched) => Ok((matched.buffers, matched.sizes)),
            None => not_told(format!("the two differ: {}", walk.differs())),
        }
    })();
    match told {
        Ok((buffers, sizes)) => Walked::Same { buffers, sizes },
        Err(Error::NotTold(why)) => Walked::NotTold(why),
        Err(other) => Walked::NotTold(format!("a kernel the walk does not read: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::parse_body;

    fn walked(one: &str, other: &str) -> Walked {
        let none = Buffers::new();
        walk(
            (&parse_body(one).unwrap(), &none),
            (&parse_body(other).unwrap(), &none),
        )
    }

    /// The matching under which the walk calls the two the same. Every such pair has one shape: a store of kernels
    /// is searched by shape ahead of a walk, so a pair the walk would confirm under two shapes is never asked.
    fn same(one: &str, other: &str) -> Vec<(String, String)> {
        let none = Buffers::new();
        let shape = |text: &str| shape_of(&parse_body(text).unwrap(), &none).unwrap();
        match walked(one, other) {
            Walked::Same { buffers, .. } => {
                assert_eq!(
                    shape(one),
                    shape(other),
                    "the same, with two shapes:\n{one}\nand\n{other}"
                );
                let mut pairs: Vec<(String, String)> = buffers
                    .iter()
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect();
                pairs.sort();
                pairs
            }
            Walked::NotTold(why) => panic!("not told: {why}\n{one}\nand\n{other}"),
        }
    }

    fn not_told(one: &str, other: &str) -> String {
        match walked(one, other) {
            Walked::NotTold(why) => why,
            Walked::Same { .. } => panic!("the same:\n{one}\nand\n{other}"),
        }
    }

    const KERNEL: &str = "for i in 0..8:\n  f32 x = load X[i]\n  f32 y = load Y[i + 1]\n  s = x * y\n  t = s + 2.0\n  O[i] = t\n";

    /// One kernel is the same under other names of its buffers, its loops and its values, with the two operands
    /// of a sum or a product either way, and the renaming says which buffer is which.
    #[test]
    fn a_kernel_is_the_same_under_other_names() {
        let renamed = "for a in 0..8:\n  f32 q = load B[a + 1]\n  f32 p = load A[a]\n  m = q * p\n  n = 2.0 + m\n  R[a] = n\n";
        let pairs =
            [("O", "R"), ("X", "A"), ("Y", "B")].map(|(a, b)| (a.to_string(), b.to_string()));
        assert_eq!(same(KERNEL, renamed), pairs);
        assert_eq!(same(KERNEL, KERNEL).len(), 3);
    }

    /// Whatever differs is not told: an index, a number, an operation, a stated type, a range, a buffer loaded
    /// twice where two are.
    #[test]
    fn what_differs_is_not_told() {
        for (from, to) in [
            ("X[i]", "X[i + 2]"),
            ("2.0", "3.0"),
            ("x * y", "x - y"),
            ("f32 x", "f16 x"),
            ("0..8", "0..9"),
            ("load Y[i + 1]", "load X[i + 1]"),
            ("O[i] = t", "O[7 - i] = t"),
        ] {
            assert!(KERNEL.contains(from), "{from}");
            not_told(KERNEL, &KERNEL.replace(from, to));
        }
        // An operation that does not commute keeps its order.
        let ordered = KERNEL.replace("x * y", "x - y");
        not_told(&ordered, &ordered.replace("x - y", "y - x"));
    }

    /// A buffer is declared at a type, and two buffers that are matched have one type.
    #[test]
    fn matched_buffers_have_one_declared_type() {
        let body = parse_body(KERNEL).unwrap();
        let typed = |dtype: DType| Buffers::from([(Name::new("X"), dtype)]);
        let (half, single) = (typed(DType::F16), typed(DType::F32));
        assert!(matches!(
            walk((&body, &half), (&body, &half)),
            Walked::Same { .. }
        ));
        assert!(matches!(
            walk((&body, &half), (&body, &single)),
            Walked::NotTold(_)
        ));
    }

    /// The stores of a kernel have no order.
    #[test]
    fn stores_have_no_order() {
        let first = "for i in 0..8:\n  x = load X[i]\n  O[i] = x\n";
        let second = "for j in 0..4:\n  y = load Y[j]\n  z = exp(y)\n  P[j] = z\n";
        assert_eq!(
            same(&format!("{first}{second}"), &format!("{second}{first}")).len(),
            4
        );
    }

    /// A fold is its operation over its loops as written, and a choice is compared as it stands.
    #[test]
    fn a_fold_and_a_choice_are_compared_as_written() {
        let folded = "for i in 0..4:\n  for k in 0..80:\n    x = load X[i, k]\n    y = load W[k]\n    p = x * y\n    s <- add(s, p) over k\n  O[i] = s\n";
        let renamed = folded.replace("k", "m").replace("X", "A").replace("W", "B");
        assert_eq!(same(folded, &renamed).len(), 3);
        not_told(folded, &folded.replace("0..80", "0..81"));
        not_told(folded, &folded.replace("add(s, p)", "maximum(s, p)"));
        not_told(folded, &folded.replace("W[k]", "W[79 - k]"));
        let chosen =
            "for i in 0..8:\n  x = load X[i]\n  y = load Y[i]\n  v = x < 0.5 ? x : y\n  O[i] = v\n";
        same(chosen, chosen);
        not_told(chosen, &chosen.replace("? x : y", "? y : x"));
        not_told(chosen, &chosen.replace("0.5", "0.25"));
    }

    /// A load with no type stated reads at the type its buffer is declared at, and a store rounds to the type of
    /// its buffer: stating either changes nothing. Two stored kernels of the RTX 5090 golden differ so.
    #[test]
    fn a_type_the_buffers_imply_may_be_stated_or_not() {
        let plain = "for i in 0..8:\n  for k in 0..80:\n    x = load X[i, k]\n    y = load W[k]\n    f32 p = x * y\n    s <- add(s, p) over k\n  O[i] = s\n";
        let stated = plain
            .replace("x = load", "f16 x = load")
            .replace("y = load", "f16 y = load")
            .replace("  O[i] = s", "  f16 v = s\n  O[i] = v");
        let types: Buffers = ["X", "W", "O"]
            .map(|name| (Name::new(name), DType::F16))
            .into();
        let (one, other) = (parse_body(plain).unwrap(), parse_body(&stated).unwrap());
        assert!(matches!(
            walk((&one, &types), (&other, &types)),
            Walked::Same { .. }
        ));
        // With no type declared for the buffers nothing implies the stated ones.
        let none = Buffers::new();
        assert!(matches!(
            walk((&one, &none), (&other, &none)),
            Walked::NotTold(_)
        ));
        // A value stated at another type than the buffer's ahead of the store is another value.
        let wide = stated.replace("f16 v = s", "f32 v = s");
        let wide = parse_body(&wide).unwrap();
        assert!(matches!(
            walk((&one, &types), (&wide, &types)),
            Walked::NotTold(_)
        ));
    }

    /// Two kernels the walk calls the same have one shape, whatever their names and the order of their stores.
    #[test]
    fn kernels_that_are_the_same_have_one_shape() {
        let none = Buffers::new();
        let shape = |text: &str| shape_of(&parse_body(text).unwrap(), &none).unwrap();
        let renamed = "for a in 0..8:\n  f32 q = load B[a + 1]\n  f32 p = load A[a]\n  m = q * p\n  n = 2.0 + m\n  R[a] = n\n";
        assert_eq!(shape(KERNEL), shape(renamed));
        assert_ne!(shape(KERNEL), shape(&KERNEL.replace("2.0", "3.0")));
    }

    /// A size is matched like a buffer: one size of the first kernel is one size of the second everywhere.
    #[test]
    fn sizes_are_matched_like_buffers() {
        let sized = "for i in 0..N:\n  x = load X[i + M]\n  O[i] = x\n";
        let told = walked(sized, &sized.replace("N", "K").replace("M", "L"));
        let Walked::Same { sizes, .. } = told else {
            panic!("{told:?}");
        };
        assert_eq!(sizes.len(), 2);
        not_told(sized, &sized.replace("M", "N"));
    }

    /// A load at a loaded place, a store under a test and a loop over a window are compared as written.
    #[test]
    fn a_loaded_place_a_test_and_a_window_are_compared_as_written() {
        let gathered = "for i in 0..8:\n  i32 at = load I[i]\n  x = load X[at + 1]\n  O[i] = x\n";
        assert_eq!(
            same(gathered, &gathered.replace("I[", "J[").replace("X[", "T[")).len(),
            3
        );
        not_told(gathered, &gathered.replace("at + 1", "at + 2"));
        not_told(gathered, &gathered.replace("X[at + 1]", "I[at + 1]"));
        let under =
            "for i in 0..8:\n  x = load X[i]\n  y = load Y[i]\n  if x < 0.5:\n    O[i] = y\n";
        same(under, under);
        not_told(under, &under.replace("x < 0.5", "x < 0.25"));
        not_told(
            under,
            &under.replace("if x < 0.5:\n    O[i] = y", "O[i] = y"),
        );
        let window = "for q in 0..8 window(parent=q in 0..8, partition=true):\n  x = load X[q]\n  O[q] = x\n";
        same(window, &window.replace("q", "r"));
        not_told(
            window,
            &window.replace(" window(parent=q in 0..8, partition=true)", ""),
        );
        not_told(window, &window.replace("partition=true", "partition=false"));
    }

    /// Pairs of two kernels that the walk called the same, found by the proofs' session on this code. A fold's own
    /// loops were told by a depth that a reader inside another loop took for its own loop: the shape of a softmax.
    #[test]
    fn a_fold_read_inside_another_loop_keeps_its_own_loops() {
        // A sum ahead of `j` over `X[k]`, against a sum inside `j` over `X[j]`.
        not_told(
            "for i in 0..4:\n  for k in 0..8:\n    f32 x = load X[k]\n    s <- add(s, x) over k\n  for j in 0..8:\n    O[i, j] = s\n",
            "for i in 0..4:\n  for j in 0..8:\n    for k in 0..8:\n      f32 x = load X[j]\n      s <- add(s, x) over k\n    O[i, j] = s\n",
        );
        // A maximum over a row, taken off each element of the row, against a maximum over one element.
        let soft = |ahead: &str, row: &str| {
            format!(
                "for i in 0..4:\n{ahead}  for j in 0..8:\n{row}    f32 y = load X[i, j]\n    f32 d = y - m\n    \
                 f32 e = exp(d)\n    s <- add(s, e) over j\n  O[i] = s\n"
            )
        };
        not_told(
            &soft(
                "  for k in 0..8:\n    f32 x = load X[i, k]\n    m <- maximum(m, x) over k\n",
                "",
            ),
            &soft(
                "",
                "    for k in 0..8:\n      f32 x = load X[i, j]\n      m <- maximum(m, x) over k\n",
            ),
        );
        // A maximum ahead of a loop and tested in it, against one taken in the loop.
        let tested = |ahead: &str, inside: &str| {
            format!(
                "{ahead}for i in 0..8:\n{inside}  f32 y = load Y[i]\n  v = y < m ? y : m\n  O[i] = v\n"
            )
        };
        not_told(
            &tested(
                "for k in 0..8:\n  f32 x = load X[k]\n  m <- maximum(m, x) over k\n",
                "",
            ),
            &tested(
                "",
                "  for k in 0..8:\n    f32 x = load X[i]\n    m <- maximum(m, x) over k\n",
            ),
        );
        // A subroutine called ahead of a loop, against one over the loop's trip called inside it.
        let called = |cell: &str, ahead: &str, inside: &str| {
            format!(
                "sub f(r in 0..4) -> s:\n  for k in 0..4:\n    x = load A[{cell}]\n    s <- add(s, x) over k\n{ahead}\
                 for j in 0..4:\n{inside}  Y[j] = p\n"
            )
        };
        not_told(
            &called("k, k", "p = call f[A](0)\n", ""),
            &called("r, r", "", "  p = call f[A](j)\n"),
        );
        // The same fold at the same depth is still found.
        let kept = soft(
            "  for k in 0..8:\n    f32 x = load X[i, k]\n    m <- maximum(m, x) over k\n",
            "",
        );
        same(&kept, &kept.replace("X[", "Z["));
    }

    /// More such pairs. Where a load stands among the stores of its buffer, and which statements share a loop, is
    /// not in the graph, so a kernel that loads a buffer it stores, or stores one twice, is not told at all.
    #[test]
    fn a_kernel_whose_stores_have_an_order_is_not_told() {
        let named = "a kernel that loads a buffer it stores or stores one twice";
        // A cell updated in place: another buffer takes the old value, or the new one loaded again.
        let old = "x = load O[0]\ny = load X[0]\nf32 z = x + y\nO[0] = z\nP[0] = x\n";
        let new =
            "x = load O[0]\ny = load X[0]\nf32 z = x + y\nO[0] = z\nw = load O[0]\nP[0] = w\n";
        assert_eq!(not_told(old, new), named);
        // Two stores of one buffer in one loop, against one loop for each.
        let one = "for i in 0..8:\n  x = load X[i]\n  O[i] = x\n  y = load Y[i]\n  O[i + 1] = y\n";
        let two = "for i in 0..8:\n  x = load X[i]\n  O[i] = x\nfor i in 0..8:\n  y = load Y[i]\n  O[i + 1] = y\n";
        assert_eq!(not_told(one, two), named);
        // A test read once that guards two stores, against the test read again behind the first.
        let once =
            "x = load O[0]\ny = load Y[0]\nif x < 1.0:\n  O[0] = y\nif x < 1.0:\n  O[1] = y\n";
        let again = "x = load O[0]\ny = load Y[0]\nif x < 1.0:\n  O[0] = y\nz = load O[0]\nif z < 1.0:\n  O[1] = y\n";
        assert_eq!(not_told(once, again), named);
        // Such a kernel is not told from itself either: a lost match, until the place of each load is in the graph.
        assert_eq!(not_told(old, old), named);
    }

    /// Two more: a running sum under the name of an earlier sum, and a window whose loop has another size.
    #[test]
    fn a_name_folded_twice_and_the_sizes_of_a_window_are_read() {
        let first = "for k in 0..8:\n  f32 x = load X[k]\n  s <- add(s, x) over k\nP[0] = s\n";
        let running = format!(
            "{first}for k in 0..8:\n  f32 y = load Y[k]\n  O[k] = s\n  s <- add(s, y) over k\n"
        );
        let plain = format!("{first}for k in 0..8:\n  O[k] = s\n");
        assert!(not_told(&running, &plain).starts_with("a value read ahead of its binding"));
        let window = |size: &str| {
            format!(
                "for q in 0..N window(parent=q in 0..{size}, partition=true):\n  x = load X[q + M]\n  O[q] = x\n"
            )
        };
        not_told(&window("N"), &window("M"));
        same(&window("N"), &window("N"));
    }

    /// Pairs of two kernels that the walk called the same, found by a second search of the proofs' session, all in
    /// how a fold is read: a running value read in an expression was taken for a size, of two loops that hand on one
    /// fold the last one won, and a name folded by a loop inside and again by the loop around lost the inner fold.
    #[test]
    fn a_fold_read_while_it_runs_or_folded_twice_is_not_told() {
        let pairs = [
            // R1 a running sum in an expression: another summand
            (
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, y) over k\n",
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 z = y * y\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, z) over k\n",
            ),
            // R2 the running value behind the update: a sum or a maximum
            (
                "for k in 0..8:\n  f32 y = load Y[k]\n  s <- add(s, y) over k\n  f32 t = exp(s)\n  O[k] = t\n",
                "for k in 0..8:\n  f32 y = load Y[k]\n  s <- maximum(s, y) over k\n  f32 t = exp(s)\n  O[k] = t\n",
            ),
            // R3 the running value ahead of the update, or behind it
            (
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, y) over k\n",
                "for k in 0..8:\n  f32 y = load Y[k]\n  s <- add(s, y) over k\n  f32 t = exp(s)\n  O[k] = t\n",
            ),
            // R4 two running sums exchanged, with a value in the expression
            (
                "for k in 0..8:\n  f32 x = load X[k]\n  f32 y = load Y[k]\n  f32 t = x + s\n  O[k] = t\n  s <- add(s, x) over k\n",
                "for k in 0..8:\n  f32 x = load X[k]\n  f32 y = load Y[k]\n  f32 t = x + s\n  O[k] = t\n  s <- add(s, y) over k\n",
            ),
            // R5 a running sum against an older sum of its name
            (
                "for k in 0..8:\n  f32 x = load X[k]\n  s <- add(s, x) over k\nP[0] = s\nfor k in 0..8:\n  f32 y = load Y[k]\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, y) over k\n",
                "for k in 0..8:\n  f32 x = load X[k]\n  s <- add(s, x) over k\nP[0] = s\nfor k in 0..8:\n  f32 y = load Y[k]\n  f32 z = y * y\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, z) over k\n",
            ),
            // R6 the running value as an index or a test
            (
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 t = s < 1.0 ? y : 2.0\n  O[k] = t\n  s <- add(s, y) over k\n",
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 t = s < 1.0 ? y : 2.0\n  O[k] = t\n  s <- maximum(s, y) over k\n",
            ),
            // R7 a running value, or a named size
            (
                "for k in 0..8:\n  f32 y = load Y[k]\n  f32 t = exp(s)\n  O[k] = t\n  s <- add(s, y) over k\n",
                "for k in 0..8:\n  f32 t = exp(N)\n  O[k] = t\n",
            ),
            // R8 the running value of the outer loop behind an inner loop
            (
                "for i in 0..4:\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\n  f32 t = exp(s)\n  O[i] = t\n",
                "for i in 0..4:\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    f32 z = y * y\n    s <- add(s, z) over i, k\n  f32 t = exp(s)\n  O[i] = t\n",
            ),
            // U1 one sum over two loops one behind the other
            (
                "for i in 0..4:\n  for k in 0..8:\n    f32 x = load X[i, k]\n    s <- add(s, x) over i, k\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
                "for i in 0..4:\n  for k in 0..8:\n    f32 x = load X[i, k]\n    f32 z = x * x\n    s <- add(s, z) over i, k\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
            ),
            // U2 an update in the loop, and then in a loop inside
            (
                "for i in 0..4:\n  f32 x = load X[i]\n  s <- add(s, x) over i\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
                "for i in 0..4:\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
            ),
            // U3 a sum that starts again at each trip, or runs on
            (
                "for i in 0..4:\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over k\n  O[i] = s\n",
                "for i in 0..4:\n  for k in 0..8:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\n  O[i] = s\n",
            ),
            // V1 a name that the loop inside folds too, and then the loop around
            (
                "for i in 0..4:\n  for k in 0..3:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over k\n  f32 x = load X[i]\n  s <- maximum(s, x) over i\nO[0] = s\n",
                "for i in 0..4:\n  f32 x = load X[i]\n  s <- maximum(s, x) over i\nO[0] = s\n",
            ),
            // W1 two loops hand on one fold, and only the last counts
            (
                "for i in 0..4:\n  for k in 0..8 seed=false:\n    f32 x = load X[i, k]\n    s <- add(s, x) over i, k\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
                "for i in 0..4:\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
            ),
            // W2 the same with one fold in the loop itself
            (
                "for i in 0..4:\n  f32 x = load X[i]\n  s <- add(s, x) over i\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
                "for i in 0..4:\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\nO[0] = s\n",
            ),
            // W3 the running value of a fold that the loop around starts
            (
                "for i in 0..4:\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- add(s, y) over i, k\n  f32 t = exp(s)\n  O[i] = t\n",
                "for i in 0..4:\n  for k in 0..8 seed=false:\n    f32 y = load Y[i, k]\n    s <- maximum(s, y) over i, k\n  f32 t = exp(s)\n  O[i] = t\n",
            ),
        ];
        for (one, other) in pairs {
            not_told(one, other);
        }
    }

    /// What the walk does not read is not told, by name.
    #[test]
    fn what_the_walk_does_not_read_is_not_told_by_name() {
        let ranged = "i32 n = load N[0]\nfor i in 0..n:\n  x = load X[i]\n  O[i] = x\n";
        assert!(not_told(ranged, ranged).starts_with("a loaded value in the range of a loop"));
    }
}
