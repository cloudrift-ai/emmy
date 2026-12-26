//! Chains of one operation: a product, a maximum or a minimum of several operands is written one way.
//!
//! `(a * b) * c` and `a * (b * c)` are one computation up to the rounding of a product, as two associations of a sum
//! are up to the rounding of a sum, and a body is given with either. The form reads a chain as its operands, whoever
//! named a part of it and whoever else reads that part, and writes them in one order from the left: the operands a
//! loop further out can hold first, then by what each computes. The numbers a product was given are one number, ahead
//! of the product: `0.5 * x * (2.0 * w)` is `x * w`. A maximum of a value and itself is the value.
//!
//! A part of a chain stays a value where the chain cannot read through it: it computes at another type, or it reads a
//! reduction as far as its loop has run.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::running_states;
use super::drop_unread_values;
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{Expression, LitType};
use crate::numbering::{Chains, Value, role_key, roles, spelled_key, value_numbers};
use crate::statement::*;
use crate::types::{computed_at, type_under, value_types};
use crate::{Name, Result};

/// The operands of one chain: its values, the product of the numbers among them and how many of those it held.
struct Operands {
    values: Vec<Expression>,
    scale: f64,
    numbers: usize,
}

struct Read {
    defined: HashMap<Name, Arc<Statement>>,
    types: HashMap<Name, DType>,
    running: HashSet<Name>,
}

/// The type a chain of `op` computes at, where the form reads it as one: a product of `f32` values, since a narrower
/// product computes its squares at another type, and a maximum or a minimum of any one type.
fn chained(op: Operation, dtype: DType) -> bool {
    match op {
        Operation::Multiply => dtype == DType::F32,
        Operation::Maximum | Operation::Minimum => true,
        _ => false,
    }
}

/// The number `operand` multiplies by, where a product takes it into its own: a float or a whole number that is
/// finite and no zero.
fn number(operand: &Expression) -> Option<f64> {
    let lit = operand.as_literal()?;
    let value = lit.value.as_f64();
    (lit.dtype != LitType::Bool && value.is_finite() && value != 0.0).then_some(value)
}

/// Whether `value` is a node of a chain of `op`: the operation itself, or under a product a sign.
fn node(value: &Expression, op: Operation) -> bool {
    match value.operation() {
        Some((held, args)) if held == op => args.len() == 2,
        Some((Operation::Negative, _)) => op == Operation::Multiply,
        _ => false,
    }
}

impl Read {
    fn of(body: &Body) -> Read {
        let mut defined: HashMap<Name, Arc<Statement>> = HashMap::new();
        let mut twice: HashSet<Name> = HashSet::new();
        body.walk(&mut |here| {
            for name in here.stmt().defines() {
                if defined.insert(name, here.stmt().clone()).is_some() {
                    twice.insert(name);
                }
            }
        });
        defined.retain(|name, _| !twice.contains(name));
        Read {
            defined,
            types: value_types(body),
            running: running_states(body),
        }
    }

    /// What `name` is defined as, where a chain of `op` at `dtype` reads through it.
    fn through(&self, name: &Name, op: Operation, dtype: DType) -> Option<&Expression> {
        let Statement::Assign(a) = &**self.defined.get(name)? else {
            return None;
        };
        let runs = |read: &Name| self.running.contains(read);
        if runs(name) || a.value.free_vars().iter().any(runs) {
            return None;
        }
        let part = computed_at(a, &self.types) == Some(Some(dtype))
            && node(&a.value, op)
            && self.of_one_type(&a.value, dtype);
        part.then_some(&a.value)
    }

    /// Whether every operand of the node `value` that is no number computes at `dtype`: a number beside a value of
    /// another type converts it, and is no number of the chain.
    fn of_one_type(&self, value: &Expression, dtype: DType) -> bool {
        (value.children().iter())
            .filter(|operand| operand.as_literal().is_none())
            .all(|operand| type_under(operand, &self.types) == Some(dtype))
    }

    /// Whether `operand` goes on with a chain of `op`.
    fn goes_on(&self, operand: &Expression, op: Operation, dtype: DType) -> bool {
        (op == Operation::Multiply && number(operand).is_some())
            || node(operand, op)
            || (operand.as_var()).is_some_and(|name| self.through(name, op, dtype).is_some())
    }

    fn operands(&self, value: &Expression, op: Operation, dtype: DType, out: &mut Operands) {
        if op == Operation::Multiply
            && let Some(by) = number(value)
        {
            out.scale *= by;
            out.numbers += 1;
            return;
        }
        let held = match value.as_var() {
            Some(name) => self.through(name, op, dtype),
            None => node(value, op).then_some(value),
        };
        match held.and_then(|held| held.operation()) {
            Some((Operation::Negative, [signed])) if op == Operation::Multiply => {
                out.scale = -out.scale;
                out.numbers += 1;
                self.operands(signed, op, dtype, out);
            }
            Some((_, [left, right])) => {
                self.operands(left, op, dtype, out);
                self.operands(right, op, dtype, out);
            }
            _ => out.values.push(value.clone()),
        }
    }

    /// The operands of `value` in the order it holds them, where it is written from the left with no number in it:
    /// each node one operand beside the chain so far, the first node two operands.
    fn chain_from_the_left(
        &self,
        value: &Expression,
        op: Operation,
        dtype: DType,
    ) -> Option<Vec<Expression>> {
        let held = match value.as_var() {
            Some(name) => self.through(name, op, dtype)?,
            None => value,
        };
        let (found, [left, right]) = held.operation()? else {
            return None;
        };
        if found != op {
            return None;
        }
        let (on, last) = match (
            self.goes_on(left, op, dtype),
            self.goes_on(right, op, dtype),
        ) {
            (false, false) => return Some(vec![left.clone(), right.clone()]),
            (true, false) => (left, right),
            (false, true) => (right, left),
            (true, true) => return None,
        };
        let mut chain = self.chain_from_the_left(on, op, dtype)?;
        chain.push(last.clone());
        Some(chain)
    }
}

/// Whether `written` holds the operands `ordered` as a chain from the left does: the first two in either order.
fn in_order(written: &[Expression], ordered: &[Expression]) -> bool {
    written.len() == ordered.len()
        && written.len() >= 2
        && written[2..] == ordered[2..]
        && (written[..2] == ordered[..2] || (written[0] == ordered[1] && written[1] == ordered[0]))
}

/// `body` with every chain of a product, a maximum or a minimum written one way; `body` itself where each is.
pub(crate) fn chains_in_one_order(body: &Body) -> Result<Body> {
    let read = Read::of(body);
    // What each chain is, by the name it defines; a body with none of three operands, of a number or of a repeat is
    // left as it is, and numbered by nobody here.
    let mut chains: Vec<(Name, Operation, DType, Operands, bool)> = Vec::new();
    for stmt in read.defined.values() {
        let Statement::Assign(a) = &**stmt else {
            continue;
        };
        let Some((op, [left, right])) = a.value.operation() else {
            continue;
        };
        let ahead = number(left).is_some() != number(right).is_some();
        let Some(Some(dtype)) = computed_at(a, &read.types) else {
            continue;
        };
        if !chained(op, dtype)
            || read.running.contains(&a.name)
            || !read.of_one_type(&a.value, dtype)
        {
            continue;
        }
        if a.value
            .free_vars()
            .iter()
            .any(|name| read.running.contains(name))
        {
            continue;
        }
        let mut held = Operands {
            values: Vec::new(),
            scale: 1.0,
            numbers: 0,
        };
        read.operands(&a.value, op, dtype, &mut held);
        chains.push((a.name, op, dtype, held, ahead));
    }
    // Two operands, or one number ahead of them, stand in order as they are.
    let plain = |(_, op, _, held, ahead): &(Name, Operation, DType, Operands, bool)| {
        let repeats = *op != Operation::Multiply
            && (held.values.iter().enumerate())
                .any(|(at, value)| held.values[..at].contains(value));
        held.values.len() < 3 && (held.numbers == 0 || (held.numbers == 1 && *ahead)) && !repeats
    };
    if chains.iter().all(plain) {
        return Ok(body.clone());
    }
    // The order of two operands: the loops around each, then what each computes with no buffer named, then with the
    // buffers named. A buffer is told by its role in the kernel, and the role is read of the kernel with every chain
    // one operation over its operands: read of the nest a chain was given in, the order followed that nest, and one
    // product had two forms in turn.
    let flat = body.map_stmts(&mut |stmt| {
        let held = match &**stmt {
            Statement::Assign(a) => chains.iter().find(|(name, ..)| *name == a.name),
            _ => None,
        };
        let Some((_, op, _, held, _)) = held else {
            return Some(stmt.clone());
        };
        let Statement::Assign(a) = &**stmt else {
            return Some(stmt.clone());
        };
        let Some(value) = (held.values.iter().cloned())
            .reduce(|chain, operand| Expression::apply(*op, vec![chain, operand]))
        else {
            return Some(stmt.clone());
        };
        Some(Arc::new(Statement::Assign(Assign { value, ..a.clone() })))
    });
    let flat = drop_unread_values(&flat);
    let role = roles(&flat, None);
    let unnamed = value_numbers(&flat, &role_key(&role), Chains::Flat);
    let spelled = value_numbers(&flat, &spelled_key, Chains::Flat);
    let mut depth: HashMap<Name, usize> = HashMap::new();
    fn depths(body: &Body, at: usize, out: &mut HashMap<Name, usize>) {
        for stmt in body.stmts() {
            out.extend(stmt.defines().into_iter().map(|name| (name, at)));
            for child in stmt.nested() {
                depths(&child, at + 1, out);
            }
        }
    }
    depths(body, 0, &mut depth);
    type Place = (bool, usize, Option<Value>, Option<Value>, String);
    let place = |operand: &Expression| -> Place {
        let name = operand.as_var();
        (
            name.is_none(),
            name.and_then(|name| depth.get(name)).copied().unwrap_or(0),
            name.and_then(|name| unnamed.values.get(name)).cloned(),
            name.and_then(|name| spelled.values.get(name)).cloned(),
            operand.text(),
        )
    };
    let mut rewritten: HashMap<Name, Expression> = HashMap::new();
    for (name, op, dtype, held, _) in chains {
        let Some(Statement::Assign(a)) = read.defined.get(&name).map(|stmt| &**stmt) else {
            continue;
        };
        let mut ordered = held.values.clone();
        ordered.sort_by_cached_key(|operand| place(operand));
        if op != Operation::Multiply {
            ordered.dedup();
        }
        let Some(first) = ordered.first().cloned() else {
            continue;
        };
        let scaled = held.numbers > 0 && held.scale != 1.0;
        let written = match (held.numbers, a.value.operation()) {
            (0, _) => read.chain_from_the_left(&a.value, op, dtype),
            // The one number stands ahead of the whole product.
            (1, Some((_, [left, right]))) => {
                let product = match (number(left), number(right)) {
                    (Some(_), None) => Some(right),
                    (None, Some(_)) => Some(left),
                    _ => None,
                };
                product.and_then(|product| match ordered.len() {
                    1 => (*product == first && !read.goes_on(product, op, dtype))
                        .then(|| ordered.clone()),
                    _ => read.chain_from_the_left(product, op, dtype),
                })
            }
            _ => None,
        };
        let stands = match (&written, ordered.len()) {
            (Some(written), 1) => *written == ordered,
            (Some(written), _) => in_order(written, &ordered),
            (None, _) => false,
        };
        if stands {
            continue;
        }
        let chain = (ordered.into_iter().skip(1)).fold(first, |chain, operand| {
            Expression::apply(op, vec![chain, operand])
        });
        let value = match scaled {
            true => Expression::apply(
                Operation::Multiply,
                vec![Expression::float(held.scale), chain],
            ),
            false => chain,
        };
        if value != a.value {
            rewritten.insert(name, value);
        }
    }
    if rewritten.is_empty() {
        return Ok(body.clone());
    }
    Ok(body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Assign(a) => match rewritten.get(&a.name) {
                Some(value) => Arc::new(Statement::Assign(Assign {
                    value: value.clone(),
                    ..a.clone()
                })),
                None => stmt.clone(),
            },
            _ => stmt.clone(),
        })
    }))
}
