//! The demand step: a value is simplified under the conditions it is read under.
//!
//! A select reads its first branch's value only where that branch's predicate holds, and what the value is computed
//! from is read only there too. So a predicate that holds wherever a value is read is true inside the value: an
//! index a scatter's lowering guards by the branch it feeds (`p ? i : 0`, so a read no branch takes stays inside its
//! buffer) is `i`, and a select nested in a branch tests only what the branch does not already say.
//!
//! What holds where a value is read is a set of points, not a spelling: the tests over coordinates are one integer
//! polyhedron, and a comparison inside the value is true where the polyhedron implies it and false where it refutes
//! it, however either is spelled. A test that is no constraint on coordinates is known by the conjunct it is.
//!
//! A pure value takes the simpler spelling at once: where nothing reads it, what it holds is nobody's. A load reads
//! memory on every trip, so its index drops a guard only where the unguarded index is proved inside the buffer.
//! That is known of a carried state and of the buffer that seeds it, whose shape is the loops over the state's
//! cells; of another buffer a body knows no shape, and its guards stay.

use std::collections::HashMap;
use std::sync::Arc;

use super::subroutines::RETURN;
use super::{coordinates, inner_ctx, with_bodies};
use crate::body::Body;
use crate::expr::{
    Constraint, ExprClass, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx,
};
use crate::field::{Exprs, NumOr};
use crate::statement::*;
use crate::{Name, Result};

/// What holds wherever something is read: the integer polyhedron of the tests over coordinates, and the tests that
/// are no constraint on them, each a conjunct.
#[derive(Clone, Default, PartialEq)]
struct Facts {
    held: IntegerPolyhedron,
    rest: Vec<Expression>,
}

impl Facts {
    /// These facts and what `condition` says over the coordinates of `ctx`.
    fn with(&self, condition: &Expression, ctx: &SimplifyCtx) -> Facts {
        let (held, rest) = IntegerPolyhedron::of(condition, &coordinates(ctx));
        self.and(&Facts { held, rest })
    }

    /// These facts and `other`'s.
    fn and(&self, other: &Facts) -> Facts {
        let mut out = self.clone();
        for constraint in other.held.constraints() {
            out.held.constrain(constraint.clone());
        }
        for fact in &other.rest {
            if !out.rest.contains(fact) {
                out.rest.push(fact.clone());
            }
        }
        out
    }

    /// What both these facts and `other` say: what two readers of one value share.
    fn shared(&self, other: &Facts) -> Facts {
        Facts {
            held: self.held.join(&other.held),
            rest: self
                .rest
                .iter()
                .filter(|fact| other.rest.contains(fact))
                .cloned()
                .collect(),
        }
    }
}

/// Per buffer whose shape the body states, the extent of each index position, where it is static.
type Extents = HashMap<Name, Vec<Option<i64>>>;

/// `body` with every value simplified under the predicates it is read under.
pub fn simplify_under_demand(body: &Body) -> Result<Body> {
    let mut extents = Extents::new();
    cell_extents(body, &mut Vec::new(), &mut extents);
    scope(body, &Facts::default(), &SimplifyCtx::empty(), &extents)
}

/// The shape of every carried state of `body` and of the buffer that seeds it: the loops over the state's cells.
fn cell_extents(body: &Body, axes: &mut Vec<(Name, Option<i64>)>, out: &mut Extents) {
    for stmt in body.stmts() {
        match &**stmt {
            Statement::Loop(l) => {
                axes.push((l.axis.name, l.axis.extent.as_static()));
                cell_extents(&l.body, axes, out);
                axes.pop();
            }
            Statement::Write(write) if write.output == Name::from(RETURN) => {
                // A subroutine's storing kernel: the parameters' loops are the shape a read of it stays inside.
                let cells: Vec<Option<i64>> = write
                    .index
                    .iter()
                    .map(|cell| {
                        cell.as_var().and_then(|name| {
                            axes.iter()
                                .rev()
                                .find(|(axis, _)| axis == name)
                                .and_then(|(_, extent)| *extent)
                        })
                    })
                    .collect();
                out.insert(write.output, cells);
            }
            Statement::Carry(carry) => {
                let cells: Vec<Option<i64>> = carry
                    .index
                    .iter()
                    .skip(1)
                    .map(|cell| match cell.as_var() {
                        Some(name) => axes
                            .iter()
                            .rev()
                            .find(|(axis, _)| axis == name)
                            .and_then(|(_, extent)| *extent),
                        None => (cell.int_literal() == Some(0)).then_some(1),
                    })
                    .collect();
                if let NumOr::Value(seed) = &carry.seed {
                    out.insert(*seed, cells.clone());
                }
                // A state's first coordinate is the step, which is no cell.
                out.insert(carry.name, std::iter::once(None).chain(cells).collect());
            }
            _ => {
                for child in stmt.nested() {
                    cell_extents(&child, axes, out);
                }
            }
        }
    }
}

fn truth(holds: bool) -> Expression {
    Expression::literal(Num::Bool(holds), LitType::Bool)
}

/// `expression` where every test the facts decide is what they say, simplified until none stands: a comparison of
/// coordinates the polyhedron implies or refutes, and a test that is one of the other facts.
fn assume(
    expression: &Expression,
    facts: &Facts,
    ctx: &SimplifyCtx,
    class: ExprClass,
) -> Result<Expression> {
    fn held(expression: &Expression, facts: &Facts, ctx: &SimplifyCtx) -> Expression {
        if facts.rest.contains(expression) {
            return truth(true);
        }
        if let Some(constraint) = Constraint::of(expression, &coordinates(ctx)) {
            if facts.held.implies(&constraint) {
                return truth(true);
            }
            if facts.held.refutes(&constraint) {
                return truth(false);
            }
        }
        expression.map_children(&mut |child| held(child, facts, ctx))
    }
    let mut current = expression.clone();
    for _ in 0..4 {
        let seen = held(&current, facts, ctx);
        if seen == current {
            break;
        }
        current = seen.simplify_as(ctx, class)?;
    }
    Ok(current)
}

/// `facts` with each test that is no constraint read under the others, so one a guard hides (`(p ? i : 0) < 4`
/// beside `p`) is the constraint it is once the guard is gone (`i < 4`).
fn closed(facts: &Facts, ctx: &SimplifyCtx) -> Result<Facts> {
    let mut held = facts.clone();
    for _ in 0..4 {
        let mut next = Facts {
            held: held.held.clone(),
            rest: Vec::new(),
        };
        let mut changed = false;
        for (position, fact) in held.rest.iter().enumerate() {
            let mut others = held.clone();
            others.rest.remove(position);
            let seen = assume(fact, &others, ctx, ExprClass::Value)?;
            changed |= seen != *fact;
            if !seen.is_truthy() {
                next = next.with(&seen, ctx);
            }
        }
        held = next;
        if !changed {
            break;
        }
    }
    Ok(held)
}

/// Whether `l` folds and does nothing else: its statements are read where what it folds is read.
fn folds(l: &Loop) -> bool {
    fn pure(body: &Body) -> bool {
        body.stmts().iter().all(|stmt| match &**stmt {
            Statement::Load(_)
            | Statement::Recur(_)
            | Statement::Call(_)
            | Statement::Assign(_)
            | Statement::Let(_)
            | Statement::Select(_)
            | Statement::Accum(_) => true,
            Statement::Loop(inner) => pure(&inner.body),
            _ => false,
        })
    }
    pure(&l.body)
        && l.body
            .stmts()
            .iter()
            .any(|stmt| matches!(&**stmt, Statement::Accum(_)))
}

/// The names a statement gives the scope it stands in: what it defines, or what it folds.
fn gives(stmt: &Statement) -> Vec<Name> {
    match stmt {
        Statement::Loop(l) => l
            .body
            .stmts()
            .iter()
            .filter_map(|inner| match &**inner {
                Statement::Accum(accum) => Some(accum.name),
                _ => None,
            })
            .collect(),
        _ => stmt.defines(),
    }
}

/// Every name `stmt` reads, its nested statements' among them.
fn reads(stmt: &Statement, out: &mut Vec<Name>) {
    out.extend(stmt.deps());
    for child in stmt.nested() {
        for inner in child.stmts() {
            reads(inner, out);
        }
    }
}

fn scope(body: &Body, outer: &Facts, ctx: &SimplifyCtx, extents: &Extents) -> Result<Body> {
    // What each value of this scope is read under, beyond what the scope itself is: the facts every reader shares.
    let mut demand: HashMap<Name, Facts> = HashMap::new();
    let meet = |demand: &mut HashMap<Name, Facts>, name: Name, facts: &Facts| match demand
        .get_mut(&name)
    {
        Some(held) => *held = held.shared(facts),
        None => {
            demand.insert(name, facts.clone());
        }
    };
    let shared = |demand: &HashMap<Name, Facts>, stmt: &Statement| -> Option<Facts> {
        gives(stmt)
            .iter()
            .filter_map(|name| demand.get(name).cloned())
            .reduce(|held, other| held.shared(&other))
    };
    let nothing = Facts::default();
    for stmt in body.stmts().iter().rev() {
        let read = match &**stmt {
            Statement::Load(_)
            | Statement::Recur(_)
            | Statement::Call(_)
            | Statement::Assign(_)
            | Statement::Let(_)
            | Statement::Select(_) => shared(&demand, stmt),
            Statement::Loop(l) if folds(l) => shared(&demand, stmt),
            _ => Some(nothing.clone()),
        };
        // A value nothing reads is read under nothing known: what it reads keeps what its other readers say.
        let Some(read) = read else { continue };
        if let Statement::Select(select) = &**stmt {
            for (position, branch) in select.branches.iter().enumerate() {
                let under = if position == 0 {
                    read.with(&branch.select, ctx)
                } else {
                    read.clone()
                };
                meet(&mut demand, branch.value, &under);
                for name in branch.select.free_vars() {
                    meet(&mut demand, name, &read);
                }
            }
            continue;
        }
        let mut names = Vec::new();
        reads(stmt, &mut names);
        for name in names {
            meet(&mut demand, name, &read);
        }
    }

    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let folded = matches!(&**stmt, Statement::Loop(l) if folds(l));
        let pure = folded
            || matches!(
                &**stmt,
                Statement::Load(_)
                    | Statement::Recur(_)
                    | Statement::Call(_)
                    | Statement::Assign(_)
                    | Statement::Let(_)
                    | Statement::Select(_)
            );
        let own = if pure {
            shared(&demand, stmt).unwrap_or_default()
        } else {
            Facts::default()
        };
        let facts = outer.and(&own);
        let mut stmt = stmt.clone();
        if facts != Facts::default() && pure {
            stmt = under(&stmt, &closed(&facts, ctx)?, ctx, extents)?;
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let below = if folded { &facts } else { outer };
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| scope(child, below, &inner, extents))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

/// `stmt` with its own expressions read under `facts`: a pure value whatever they give; an index — a load's, or the
/// arguments of a read of a subroutine, which its storing kernel reads from memory — only where the new index is
/// proved inside the buffer, or inside the subroutine's parameters.
fn under(
    stmt: &Arc<Statement>,
    facts: &Facts,
    ctx: &SimplifyCtx,
    extents: &Extents,
) -> Result<Arc<Statement>> {
    let (held_index, cells): (&Exprs, Vec<Option<i64>>) = match &**stmt {
        Statement::Load(load) => match extents.get(&load.input) {
            Some(cells) => (&load.index, cells.clone()),
            None => return Ok(stmt.clone()),
        },
        Statement::Recur(recur) => match extents.get(&Name::from(RETURN)) {
            Some(cells) => (&recur.args, cells.clone()),
            None => return Ok(stmt.clone()),
        },
        Statement::Call(call) => (
            &call.args,
            call.target.axes.iter().map(|axis| axis.extent.as_static()).collect(),
        ),
        _ => {
            let seen = Statement::try_map_classed_expressions(stmt, &mut |class, expression| {
                assume(expression, facts, ctx, class)
            })?;
            return Ok(if seen.same(stmt) { stmt.clone() } else { seen });
        }
    };
    let mut index = held_index.to_vec();
    let mut changed = false;
    for (position, held) in held_index.iter().enumerate() {
        let seen = assume(held, facts, ctx, ExprClass::Index)?;
        let Some(extent) = cells.get(position).copied().flatten() else {
            continue;
        };
        if seen != *held
            && seen
                .range(ctx)
                .is_some_and(|reach| reach.lo >= 0 && reach.hi < i128::from(extent))
        {
            index[position] = seen;
            changed = true;
        }
    }
    Ok(if !changed {
        stmt.clone()
    } else {
        match &**stmt {
            Statement::Load(load) => Arc::new(Statement::Load(Load {
                index: index.into(),
                ..load.clone()
            })),
            Statement::Recur(recur) => Arc::new(Statement::Recur(Recur {
                args: index.into(),
                ..recur.clone()
            })),
            Statement::Call(call) => Arc::new(Statement::Call(Call {
                args: index.into(),
                ..call.clone()
            })),
            _ => unreachable!("only an index is read under its extents"),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::simplify_under_demand;
    use crate::normalize::testing::*;

    fn seen(source: &str) -> String {
        text(&simplify_under_demand(&body(source)).unwrap())
    }

    /// A step that writes one row of its state where the row's cells hold, as a scatter's lowering spells it: every
    /// index guarded by the branch it feeds.
    const SCATTER: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      near = load S[s - 1, s + 2, (i < s + 3 && s + 2 <= i ? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j : 0 : 0]
      doubled = near + near
      row = load S[s - 1, s + 2, i < s + 3 && s + 2 <= i ? j : 0]
      old = load S[s - 1, i, j]
      inner = select:
        doubled when (i < s + 3 && s + 2 <= i ? j : 0) < s + 2
        row when true
      v = select:
        inner when i < s + 3 && s + 2 <= i
        old when true
      S[s, i, j] <- v seed seeded
      out[i, j] = v
";

    #[test]
    fn a_guard_the_branch_already_says_leaves_a_state_read_and_a_nested_test() {
        let seen = seen(SCATTER);
        assert!(seen.contains("near = load S[s - 1, s + 2, j]"), "{seen}");
        assert!(seen.contains("row = load S[s - 1, s + 2, j]"), "{seen}");
        assert!(seen.contains("doubled when j < s + 2"), "{seen}");
    }

    #[test]
    fn a_guard_goes_wherever_the_branch_says_it_however_either_is_spelled() {
        // The branch says the row is `s + 2` as an equality; the guards on its reads say it as two bounds.
        for test in ["i - s == 2", "s + 2 == i", "s + 1 < i && i <= s + 2"] {
            let seen = seen(&SCATTER.replace(
                "inner when i < s + 3 && s + 2 <= i",
                &format!("inner when {test}"),
            ));
            assert!(
                seen.contains("near = load S[s - 1, s + 2, j]"),
                "{test}: {seen}"
            );
            assert!(
                seen.contains("row = load S[s - 1, s + 2, j]"),
                "{test}: {seen}"
            );
        }
    }

    #[test]
    fn a_test_the_branch_refutes_is_false_inside_it() {
        let seen = seen(
            "
for s in 0..5:
  for j in 0..8:
    a = load A[s, j]
    b = load B[s, j]
    t = s + 2 <= j ? a : b
    v = select:
      t when j < s + 2
      b when true
    out[s, j] = v
",
        );
        assert!(seen.contains("t = b"), "{seen}");
    }

    #[test]
    fn a_value_two_selects_read_keeps_what_both_say() {
        // One reader holds the column below `s`, the other below `s + 2`: both hold it below `s + 4`.
        let seen = seen(
            "
for s in 0..5:
  for j in 0..8:
    a = load A[s, j]
    b = load B[s, j]
    t = j < s + 4 ? a : b
    v = select:
      t when j < s
      b when true
    w = select:
      t when j < s + 2
      a when true
    out[s, j] = v
    other[s, j] = w
",
        );
        assert!(seen.contains("t = a"), "{seen}");
    }

    #[test]
    fn a_guard_stays_on_a_buffer_whose_shape_the_body_does_not_state() {
        let seen = seen(&SCATTER.replace("near = load S[s - 1, ", "near = load other[s, "));
        assert!(
            seen.contains("near = load other[s, s + 2, (i < s + 3"),
            "{seen}"
        );
    }

    #[test]
    fn a_guard_stays_where_the_unguarded_index_may_leave_the_state() {
        // The guard keeps a column of nine inside a state of eight.
        let seen = seen(&SCATTER.replace(
            "? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j : 0 : 0]",
            "? j : 0) < s + 2 ? i < s + 3 && s + 2 <= i ? j + 1 : 0 : 0]",
        ));
        assert!(seen.contains("? j + 1 : 0"), "{seen}");
    }

    #[test]
    fn a_value_read_under_nothing_is_left_alone() {
        let given = "
for i in 0..8:
  x = load X[i < 4 ? i : 0]
  out[i] = x
";
        assert_eq!(seen(given).trim(), given.trim());
    }
}
