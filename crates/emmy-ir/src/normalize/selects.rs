//! The select step: a select says each thing it tests once, in one statement.
//!
//! - A select that picks another select nothing else reads is one select: the inner branches each under the outer
//!   branch's test.
//! - A branch that reads, where it holds, the very cell the branch after it reads is that branch: where the test
//!   says the row is `s + 2`, a read of row `s + 2` is a read of row `i`.
//! - Two branches side by side that bind one value, the second under no test, are one.
//!
//! A scatter of a row into a matrix is lowered as a test on the row inside a test on the columns, each with its own
//! copy of what stays. After this step it is one select: the new cells under both tests, else the cell as it was.
//! What a test says is read off its integer polyhedron, however the test is spelled; the canonical spelling of the
//! joined test is the canonical order's (`canonical::condition_canonical`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{coordinates, inner_ctx, read_counts, with_bodies};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, IntegerPolyhedron, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

// --- one select ---------------------------------------------------------------------------------------------

fn is_true(expression: &Expression) -> bool {
    expression.is_truthy()
}

/// `body` with every select of a select written as one select, and every branch that binds what the next one binds
/// folded into it.
pub fn flatten_selects(body: &Body) -> Result<Body> {
    let reads = read_counts(body, &HashSet::new());
    scope(body, &reads, &SimplifyCtx::empty())
}

fn scope(body: &Body, reads: &HashMap<Name, usize>, ctx: &SimplifyCtx) -> Result<Body> {
    let mut selects: HashMap<Name, Select> = HashMap::new();
    let mut loads: HashMap<Name, Cell> = HashMap::new();
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested
                .iter()
                .map(|child| scope(child, reads, &inner))
                .collect();
            stmt = with_bodies(&stmt, bodies?);
        }
        match &*stmt {
            Statement::Load(load) if load.names.len() == 1 => {
                loads.insert(load.names[0], Cell::Load(load.clone()));
            }
            Statement::Recur(recur) => {
                loads.insert(recur.name, Cell::Recur(recur.args.to_vec()));
            }
            Statement::Select(select) => {
                let one = one_select(select, &selects, &loads, reads, ctx)?;
                if one != *select {
                    stmt = Arc::new(Statement::Select(one.clone()));
                }
                selects.insert(one.name, one);
            }
            _ => {}
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

fn one_select(
    select: &Select,
    selects: &HashMap<Name, Select>,
    loads: &HashMap<Name, Cell>,
    reads: &HashMap<Name, usize>,
    ctx: &SimplifyCtx,
) -> Result<Select> {
    // A branch that picks a select nothing else reads holds that select's branches, each under the branch's test.
    let mut branches: Vec<SelectBranch> = Vec::new();
    for branch in select.branches.iter() {
        let inner = selects.get(&branch.value).filter(|inner| {
            reads.get(&branch.value) == Some(&1)
                && inner
                    .branches
                    .last()
                    .is_some_and(|last| is_true(&last.select))
        });
        let Some(inner) = inner else {
            branches.push(branch.clone());
            continue;
        };
        for held in inner.branches.iter() {
            let select = if is_true(&held.select) {
                branch.select.clone()
            } else if is_true(&branch.select) {
                held.select.clone()
            } else {
                Expression::binary(
                    Operation::LogicalAnd,
                    branch.select.clone(),
                    held.select.clone(),
                )
            };
            branches.push(SelectBranch {
                value: held.value,
                select,
            });
        }
    }
    // A branch that reads, where it holds, the cell the branch after it reads binds that branch's value.
    for position in (0..branches.len().saturating_sub(1)).rev() {
        let (here, next) = (&branches[position], &branches[position + 1]);
        if here.value != next.value && same_cell(here, next, loads, ctx)? {
            branches[position].value = next.value;
        }
    }
    // Two branches side by side that bind one value, the second under no test, are the second.
    let mut position = 0;
    while position + 1 < branches.len() {
        if branches[position].value == branches[position + 1].value
            && is_true(&branches[position + 1].select)
        {
            branches.remove(position);
            position = position.saturating_sub(1);
        } else {
            position += 1;
        }
    }
    Ok(Select {
        name: select.name,
        branches: branches.into(),
    })
}

/// A read of one cell: a load of a buffer, or a recurrence's read of itself at its arguments.
enum Cell {
    Load(Load),
    Recur(Vec<Expression>),
}

/// Whether `here` and `next` read one cell of one buffer, or of the recurrence, wherever `here`'s test holds: their
/// indices are the same once every coordinate the test's polyhedron pins is spelled as what it equals. The
/// coordinates are the axes in scope, which `ctx` holds the ranges of.
fn same_cell(
    here: &SelectBranch,
    next: &SelectBranch,
    loads: &HashMap<Name, Cell>,
    ctx: &SimplifyCtx,
) -> Result<bool> {
    let (a, b) = match (loads.get(&here.value), loads.get(&next.value)) {
        (Some(Cell::Load(a)), Some(Cell::Load(b)))
            if a.input == b.input && a.dtype == b.dtype && a.carried == b.carried =>
        {
            (&a.index[..], &b.index[..])
        }
        (Some(Cell::Recur(a)), Some(Cell::Recur(b))) => (&a[..], &b[..]),
        _ => return Ok(false),
    };
    if a.len() != b.len() {
        return Ok(false);
    }
    let (held, _) = IntegerPolyhedron::of(&here.select, &coordinates(ctx));
    let pinned: HashMap<Name, Expression> = held
        .pinned()
        .into_iter()
        .map(|(name, value)| (name, value.expression()))
        .collect();
    if pinned.is_empty() {
        return Ok(false);
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if x.substitute(&pinned).simplify(ctx)? != y.substitute(&pinned).simplify(ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::flatten_selects;
    use crate::normalize::testing::*;

    const NESTED: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      new = load N[s, j]
      row = recur(s - 1, s + 2, j)
      old = recur(s - 1, i, j)
      inner = select:
        new when j < s + 2
        row when true
      v = select:
        inner when s + 2 == i
        old when true
      _return[s, i, j] = v
      out[i, j] = v
";

    #[test]
    fn a_select_of_a_select_is_one_select_and_a_branch_that_reads_the_next_ones_cell_is_gone() {
        let seen = text(&flatten_selects(&body(NESTED)).unwrap());
        // The select it took in is read by nothing now, and leaves with the values nothing reads.
        let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
        assert!(
            chosen
                .trim_start()
                .starts_with("new when s + 2 == i && j < s + 2\n        old when true"),
            "{seen}"
        );
    }

    #[test]
    fn a_branch_reads_the_next_ones_cell_however_its_test_is_spelled() {
        for test in ["i < s + 3 && s + 2 <= i", "i - s == 2", "i == s + 2"] {
            let seen = text(
                &flatten_selects(&body(
                    &NESTED.replace("inner when s + 2 == i", &format!("inner when {test}")),
                ))
                .unwrap(),
            );
            let chosen = seen.split("v = select:").nth(1).unwrap_or_default();
            assert!(chosen.contains("old when true"), "{seen}");
            assert!(!chosen.contains("row when"), "{test}: {seen}");
        }
    }

    #[test]
    fn a_select_another_statement_reads_stays_whole() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace("out[i, j] = v", "out[i, j] = inner"))).unwrap(),
        );
        assert!(seen.contains("inner when s + 2 == i"), "{seen}");
    }

    #[test]
    fn a_branch_that_reads_another_cell_stays() {
        let seen = text(
            &flatten_selects(&body(&NESTED.replace(
                "row = recur(s - 1, s + 2, j)",
                "row = recur(s - 1, s + 1, j)",
            )))
            .unwrap(),
        );
        assert!(seen.contains("row when s + 2 == i"), "{seen}");
    }
}
