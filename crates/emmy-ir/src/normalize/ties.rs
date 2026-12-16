//! What ranks the operands of a commutative operation and the siblings a scope may place either way, ahead of what
//! each computes: the lift reads a product's loads ahead of its computed operands, and a scope's reductions ahead of
//! the values beside them.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::Name;
use crate::body::Body;
use crate::expr::Expression;
use crate::numbering::{Key, Numbering, params_key};
use crate::statement::Statement;

/// How many statements of its own scope each value is computed through: a leaf counts itself and, once each, the
/// leaves of this scope it reads through any chain; a name defined in a nested scope is a leaf's read, not a
/// statement of this one. The order's depth-first tie among computed operands.
pub(crate) fn cone_sizes(body: &Body, out: &mut HashMap<Name, usize>) {
    let mut sets: Vec<HashSet<usize>> = Vec::with_capacity(body.len());
    let mut defined: HashMap<Name, usize> = HashMap::new();
    for (index, stmt) in body.stmts().iter().enumerate() {
        let mut set: HashSet<usize> = HashSet::from([index]);
        if stmt.nested().is_empty() {
            for name in stmt.deps() {
                if let Some(&at) = defined.get(&name) {
                    set.extend(sets[at].iter().copied());
                }
            }
            for name in stmt.defines() {
                defined.insert(name, index);
                out.insert(name, set.len());
            }
        } else {
            for child in stmt.nested() {
                cone_sizes(&child, out);
            }
        }
        sets.push(set);
    }
}

/// The key a commutative operation's operands sort by: accumulators, then loads and the copies that widen them — the
/// lift reads a product's slab operands ahead of its computed ones, and a slab is a load or a cast of one — then
/// computed values, the deeper cone first ([`cone_sizes`]): an activation chain precedes the dequantized weight it
/// multiplies and attention's probabilities precede the copy of the values they weight. Then by value, and two
/// operands of one value by the names the order gave them.
pub(crate) fn operand_ranks(
    placed: &Body,
    result: &Body,
    numbering: &Numbering,
) -> HashMap<Name, Key> {
    let loaded: HashSet<Name> = result
        .iter_stmts()
        .iter()
        .filter(|stmt| matches!(&***stmt, Statement::Load(_)))
        .flat_map(|stmt| stmt.defines())
        .collect();
    let mut cone = HashMap::new();
    cone_sizes(result, &mut cone);
    // The order permuted the numbered body's statements without rebuilding them, so a placed statement is the
    // numbered one it shares its object with, while both bodies live.
    let numbered: HashMap<*const Statement, usize> = numbering
        .refs
        .iter()
        .enumerate()
        .map(|(ordinal, here)| (Arc::as_ptr(here.stmt()), ordinal))
        .collect();
    let mut operand: HashMap<Name, Key> = HashMap::new();
    for (before, after) in placed.iter_stmts().iter().zip(result.iter_stmts()) {
        if let Some(&ordinal) = numbered.get(&Arc::as_ptr(before))
            && let Some((number, params)) = &numbering.numbers[ordinal]
        {
            let rank = match &*after {
                Statement::Accum(_) | Statement::Init(_) => 0,
                Statement::Load(_) => 1,
                Statement::Assign(a) if widened_load(&a.value, &loaded) => 1,
                _ => 2,
            };
            for name in after.defines() {
                let depth = cone.get(&name).copied().unwrap_or(0) as i64;
                operand.insert(
                    name,
                    Key::tuple([
                        Key::Int(rank),
                        Key::Int(-depth),
                        Key::Num(number.clone()),
                        params_key(params),
                    ]),
                );
            }
        }
    }
    operand
}

/// The key of an operand no statement of the body defines: a free name, after every defined one.
pub fn unranked() -> Key {
    Key::tuple([Key::Int(3), Key::str("")])
}

/// Where a sibling sorts first: blocks that store nothing, then values, then every store, alone or in a block: what a
/// kernel stores stands after all it computes, as the lift splits a kernel into its term and its outputs.
pub(crate) fn sibling_category(stmt: &Statement) -> i64 {
    match (stmt.has_side_effects(), stmt.nested().is_empty()) {
        (true, _) => 2,
        (false, values) => i64::from(values),
    }
}

/// A copy of a load, or a load's name itself: a slab the lift reads ahead of the computed operands.
fn widened_load(value: &Expression, loaded: &HashSet<Name>) -> bool {
    match value.operation() {
        Some((op, args)) if op.info().copies => {
            matches!(args, [arg] if arg.as_var().is_some_and(|n| loaded.contains(n)))
        }
        Some(_) => false,
        None => value.as_var().is_some_and(|n| loaded.contains(n)),
    }
}
