//! One operation per definition: the granularity every definition of a pure fragment has, a sum one region of terms.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::with_bodies;
use crate::Name;
use crate::body::{Body, exposed_defines};
use crate::expr::{Expr, ExprClass, Expression};
use crate::normalize::canonical::{affine_node, affine_sum, affine_terms, unranked};
use crate::order::ordering_constraints;
use crate::statement::*;

/// Every definition one operation over names and literals: a nested operation node of an `Assign`'s value is a
/// definition of its own ahead of its reader, and an `Accum` sums a name or a literal. An affine region (a sum with its
/// differences, negations and literal scales — the affine form) is one node, as a sum is one operation, and an affine
/// definition read exactly once, inside an affine reader, joins the reader's region. `exposed` names are read from
/// outside the body and keep their statements. The step is a canonical form: it decides nothing, and a chain of named
/// temps and one tree are one body up to the single-reader guard — a value two statements read stays a definition,
/// whatever its readers are.
pub fn one_operation_per_definition(body: &Body, exposed: &HashSet<Name>) -> Body {
    let mut taken = names(body);
    let split = scope(body, &mut taken);
    let counts = read_counts(&split, exposed);
    merge_affine(&split, &counts)
}

/// Every name `body` holds: the ones it defines, binds and reads, at any depth.
fn names(body: &Body) -> HashSet<Name> {
    let mut out: HashSet<Name> = body.axis_names().clone();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        out.extend(stmt.defines());
        out.extend(stmt.deps());
        for expression in stmt.expressions() {
            out.extend(expression.free_vars());
        }
    });
    out
}

/// Every name read anywhere in `body`, counted: SSA reads and expression variables, less a statement's own definitions.
fn read_counts(body: &Body, exposed: &HashSet<Name>) -> HashMap<Name, usize> {
    let mut counts: HashMap<Name, usize> = exposed.iter().map(|name| (*name, 1)).collect();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        // Every occurrence counts: a value an expression reads twice is read twice. A name a statement reads through
        // no expression (a store's value, a reduction's own state) counts once.
        let own: HashSet<Name> = stmt.defines().into_iter().collect();
        let mut here: HashMap<Name, usize> = HashMap::new();
        fn occurrences(e: &Expression, out: &mut HashMap<Name, usize>) {
            match &**e {
                Expr::Var(name) => *out.entry(*name).or_default() += 1,
                _ => (**e).each_child(&mut |child| occurrences(child, out)),
            }
        }
        for expression in stmt.expressions() {
            occurrences(&expression, &mut here);
        }
        for name in stmt.deps() {
            here.entry(name).or_insert(1);
        }
        for (name, count) in here {
            if !own.contains(&name) {
                *counts.entry(name).or_default() += count;
            }
        }
        // A statement that stays whatever reads it and updates a name in place (a cross-thread combine merging its
        // states) reads that name's value; the definition filter above would drop the value it merges.
        if !is_droppable_pure(stmt) {
            for name in stmt.updates() {
                *counts.entry(name).or_default() += 1;
            }
        }
    });
    counts
}

/// Whether `stmt` does nothing but define what it defines, so it goes where nothing reads it.
fn is_droppable_pure(stmt: &Statement) -> bool {
    match stmt {
        Statement::Load(_) => stmt.is_pure(),
        // A call reads its subroutine's value and a `Recur` the recurrence's: neither does anything else.
        Statement::Accum(_)
        | Statement::Assign(_)
        | Statement::Call(_)
        | Statement::Init(_)
        | Statement::Let(_)
        | Statement::Recur(_)
        | Statement::Select(_) => true,
        _ => false,
    }
}

/// Every affine definition a statement reads once written through into that statement, a later `Assign` that reads it
/// at a place every node above which is affine. The definition stays where it says a type. Where a name the definition
/// reads is redefined ahead of the reader, the reader moves up to the definition with every statement between that it
/// depends on, and none of those may redefine it (a read of an accumulator between two updates observes the first):
/// what the reader reads says which value it sees, not where the text wrote it.
fn merge_affine(body: &Body, counts: &HashMap<Name, usize>) -> Body {
    let mut stmts: Vec<Arc<Statement>> = body
        .stmts()
        .iter()
        .map(|stmt| {
            let nested = stmt.nested();
            if nested.is_empty() {
                stmt.clone()
            } else {
                with_bodies(
                    stmt,
                    nested
                        .iter()
                        .map(|child| merge_affine(child, counts))
                        .collect(),
                )
            }
        })
        .collect();
    let mut index = 0;
    while index < stmts.len() {
        index += 1;
        let Statement::Assign(definition) = &*stmts[index - 1].clone() else {
            continue;
        };
        let name = definition.name;
        let once = counts.get(&name).copied() == Some(1);
        if !affine_node_of(&definition.value) || !once {
            continue;
        }
        let read = |stmts: &[Arc<Statement>]| {
            let reads = |stmt: &Arc<Statement>| crate::body::free_names(stmt).contains(&name);
            stmts.iter().any(reads)
        };
        let redefines = |stmt: &Arc<Statement>| {
            let defines = exposed_defines(stmt);
            defines.iter().any(|name| definition.value.reads(*name))
        };
        let was_read = read(&stmts[index..]);
        let mut behind = false;
        for at in index..stmts.len() {
            let through = written_through(&stmts[at], definition);
            behind |= redefines(&stmts[at]);
            if through == stmts[at] {
                continue;
            }
            let mut moved = vec![at];
            if behind {
                let incoming = ordering_constraints(&body.rebuilt(stmts.clone()), true);
                for j in (index..at).rev() {
                    if moved.iter().any(|m| incoming[*m].contains(&j)) {
                        moved.push(j);
                    }
                }
            }
            if moved.iter().any(|j| redefines(&stmts[*j])) {
                continue;
            }
            stmts[at] = through;
            if behind {
                let (up, down): (Vec<usize>, Vec<usize>) =
                    (index..=at).partition(|j| moved.contains(j));
                let span: Vec<_> = up.iter().chain(&down).map(|j| stmts[*j].clone()).collect();
                stmts.splice(index..=at, span);
            }
        }
        // A definition no statement read is not this step's to drop.
        if was_read && !read(&stmts[index..]) {
            index -= 1;
            stmts.remove(index);
        }
    }
    body.rebuilt(stmts)
}

/// `stmt` with `definition` written into the sum it is where that reads it.
fn written_through(stmt: &Arc<Statement>, definition: &Assign) -> Arc<Statement> {
    let Statement::Assign(target) = &**stmt else {
        return stmt.clone();
    };
    let joined = Some(target)
        .filter(|target| affine_path(&target.value, definition.name))
        .and_then(|target| joined(definition, target));
    joined.map_or(stmt.clone(), |joined| Arc::new(Statement::Assign(joined)))
}

/// `target`, a sum that reads `definition` at a place every node above which is affine, with the definition written
/// through: `None` where the definition says a type.
fn joined(definition: &Assign, target: &Assign) -> Option<Assign> {
    let held = HashMap::from([(definition.name, definition.value.clone())]);
    let joined = target.value.substitute(&held);
    definition.dtype.is_none().then(|| {
        // Like terms are one term here, so a chain of sums each read twice does not double at a link.
        let form = affine_terms(&joined, ExprClass::Value);
        Assign {
            value: affine_sum(form, &|_| unranked()),
            ..target.clone()
        }
    })
}

/// Whether every node of `value` above an occurrence of `name` is an affine node, the root included: the occurrence
/// sits inside the value's affine region.
fn affine_path(value: &Expression, name: Name) -> bool {
    if matches!(&**value, Expr::Var(n) if *n == name) {
        return true;
    }
    if !value.reads(name) {
        return false;
    }
    affine_node_of(value)
        && value
            .children()
            .iter()
            .filter(|child| child.reads(name))
            .all(|child| affine_path(child, name))
}

/// `body` with every node below the root of a value defined ahead of it, but those of the root's affine region.
fn scope(body: &Body, taken: &mut HashSet<Name>) -> Body {
    let mut out: Vec<Arc<Statement>> = Vec::new();
    for stmt in body.stmts() {
        let nested = stmt.nested();
        let stmt = if nested.is_empty() {
            stmt.clone()
        } else {
            with_bodies(
                stmt,
                nested.iter().map(|child| scope(child, taken)).collect(),
            )
        };
        match &*stmt {
            Statement::Assign(a) => {
                let region = affine_node_of(&a.value);
                let value = split(&a.value, &a.name, region, &mut out, taken);
                out.push(if value == a.value {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Assign(Assign { value, ..a.clone() }))
                });
            }
            Statement::Accum(acc) => {
                // An accumulation sums a name or a literal: its value's operation is a definition ahead of it.
                let value = part(&acc.value, &acc.name, false, &mut out, taken);
                out.push(if value == acc.value {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Accum(Accum {
                        value,
                        ..acc.clone()
                    }))
                });
            }
            _ => out.push(stmt.clone()),
        }
    }
    body.rebuilt(out)
}

/// `value` with every node below its root defined ahead of it, except the nodes of the root's own affine region when
/// the root opens one (`region`).
fn split(
    value: &Expression,
    base: &Name,
    region: bool,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    value.map_children(&mut |child| part(child, base, region, out, taken))
}

/// `node` with the nodes below it defined, itself defined too unless it is a name, a literal or a node of the
/// enclosing affine region.
fn part(
    node: &Expression,
    base: &Name,
    region: bool,
    out: &mut Vec<Arc<Statement>>,
    taken: &mut HashSet<Name>,
) -> Expression {
    let affine = affine_node_of(node);
    let rebuilt = split(node, base, affine, out, taken);
    if matches!(&*rebuilt, Expr::Var(_) | Expr::Literal(_)) || (region && affine) {
        return rebuilt;
    }
    let name = fresh(base, taken);
    out.push(Arc::new(Statement::Assign(Assign {
        name,
        value: rebuilt,
        dtype: None,
    })));
    Expression::var(&name)
}

fn affine_node_of(value: &Expression) -> bool {
    value
        .operation()
        .is_some_and(|(op, args)| affine_node(op, args, ExprClass::Value))
}

/// A name no statement holds yet, spelled after `base`: it joins `taken`.
fn fresh(base: &Name, taken: &mut HashSet<Name>) -> Name {
    let mut index = 0;
    loop {
        let name = Name::new(&format!("{base}__e{index}"));
        if taken.insert(name) {
            return name;
        }
        index += 1;
    }
}
