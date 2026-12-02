//! The select steps: a select says each thing it tests once, in one statement.
//!
//! - Two bounds that meet are an equality: `i < s + 3 && s + 2 <= i` is `s + 2 == i`, wherever it stands.
//! - A select that picks another select nothing else reads is one select: the inner branches each under the outer
//!   branch's test.
//! - A branch that reads, where it holds, the very cell the branch after it reads is that branch: under
//!   `s + 2 == i` a read of row `s + 2` is a read of row `i`.
//! - Two branches side by side that bind one value, the second under no test, are one.
//!
//! A scatter of a row into a matrix is lowered as a test on the row inside a test on the columns, each with its own
//! copy of what stays. After these steps it is one select: the new cells under both tests, else the cell as it was.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{inner_ctx, read_counts, with_bodies};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Expression, SimplifyCtx, affine_form};
use crate::statement::*;
use crate::{Name, Result};

// --- two bounds that meet -----------------------------------------------------------------------------------

/// A comparison as `upper - lower >= slack`, with `upper - lower` read as its constant and its coefficients.
struct Bound {
    lower: Expression,
    upper: Expression,
    slack: i64,
    anchor: i64,
    coefficients: Vec<(Name, i64)>,
}

/// `expression` over the names it reads: its constant and its coefficients, where it is affine with integers.
pub(crate) fn affine(expression: &Expression) -> Option<(i64, Vec<(Name, i64)>)> {
    let (anchor, coefficients) = affine_form(expression, &|_| true)?;
    let anchor = anchor.simplify(&SimplifyCtx::empty()).ok()?.int_literal()?;
    Some((
        anchor,
        coefficients.into_iter().filter(|(_, c)| *c != 0).collect(),
    ))
}

/// `conjunct` as a bound on a difference of coordinates, or `None` where it is no comparison of affine sides.
fn bound(conjunct: &Expression) -> Option<Bound> {
    let (op, left, right) = conjunct.as_binary()?;
    let (lower, upper, slack) = match op {
        Operation::Less => (left, right, 1),
        Operation::LessEqual => (left, right, 0),
        Operation::Greater => (right, left, 1),
        Operation::GreaterEqual => (right, left, 0),
        _ => return None,
    };
    let (anchor, coefficients) = affine(&Expression::binary(
        Operation::Subtract,
        upper.clone(),
        lower.clone(),
    ))?;
    (!coefficients.is_empty()).then(|| Bound {
        lower: lower.clone(),
        upper: upper.clone(),
        slack,
        anchor,
        coefficients,
    })
}

/// The conjunction `expression` heads with every pair of bounds that meet written as the equality they are, or
/// `None` where no pair meets.
fn met(expression: &Expression) -> Option<Expression> {
    let conjuncts = expression.chain(Operation::LogicalAnd);
    if conjuncts.len() < 2 {
        return None;
    }
    let bounds: Vec<Option<Bound>> = conjuncts.iter().map(bound).collect();
    for first in 0..conjuncts.len() {
        for second in first + 1..conjuncts.len() {
            let (Some(a), Some(b)) = (&bounds[first], &bounds[second]) else {
                continue;
            };
            // `a` says its gap is at least its slack. `b`'s gap is the negative of `a`'s plus the two constants, so
            // it says `a`'s gap is at most their sum less `b`'s slack. Where the two agree the gap is one number.
            let opposite = a.coefficients.len() == b.coefficients.len()
                && a.coefficients
                    .iter()
                    .zip(&b.coefficients)
                    .all(|(x, y)| x.0 == y.0 && x.1 == -y.1);
            if !opposite || a.anchor + b.anchor - b.slack != a.slack {
                continue;
            }
            // The equality is spelled from a bound that already is one of its sides, `lower <= upper`, when there
            // is one: the form the program would have written.
            let from = if a.slack != 0 && b.slack == 0 { b } else { a };
            let lower = if from.slack == 0 {
                from.lower.clone()
            } else {
                Expression::binary(
                    Operation::Add,
                    from.lower.clone(),
                    Expression::int(from.slack),
                )
            };
            let mut rest: Vec<Expression> = vec![Expression::binary(
                Operation::Equal,
                lower,
                from.upper.clone(),
            )];
            rest.extend(
                conjuncts
                    .iter()
                    .enumerate()
                    .filter(|(position, _)| *position != first && *position != second)
                    .map(|(_, c)| c.clone()),
            );
            let joined = rest
                .into_iter()
                .reduce(|held, next| Expression::binary(Operation::LogicalAnd, held, next))?;
            return Some(met(&joined).unwrap_or(joined));
        }
    }
    None
}

/// `body` with every pair of bounds that meet written as an equality, in every expression.
pub fn meet_bounds(body: &Body) -> Result<Body> {
    body.try_map_stmts(&mut |stmt| {
        let seen = Statement::try_map_classed_expressions(stmt, &mut |_, expression| {
            Ok::<_, crate::Error>(expression.rebuild(&mut |node| match node.operation() {
                Some((Operation::LogicalAnd, _)) => met(&node).unwrap_or(node),
                _ => node,
            }))
        })?;
        Ok(Some(if seen.same(stmt) { stmt.clone() } else { seen }))
    })
}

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
    let mut loads: HashMap<Name, Load> = HashMap::new();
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
                loads.insert(load.names[0], load.clone());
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
    loads: &HashMap<Name, Load>,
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

/// Whether `here` and `next` read one cell of one buffer wherever `here`'s test holds: their indices are the same
/// once every coordinate the test pins is spelled as what it equals.
fn same_cell(
    here: &SelectBranch,
    next: &SelectBranch,
    loads: &HashMap<Name, Load>,
    ctx: &SimplifyCtx,
) -> Result<bool> {
    let (Some(a), Some(b)) = (loads.get(&here.value), loads.get(&next.value)) else {
        return Ok(false);
    };
    if a.input != b.input
        || a.index.len() != b.index.len()
        || a.dtype != b.dtype
        || a.carried != b.carried
    {
        return Ok(false);
    }
    let mut pinned: HashMap<Name, Expression> = HashMap::new();
    for conjunct in here.select.chain(Operation::LogicalAnd) {
        if let Some((Operation::Equal, left, right)) = conjunct.as_binary() {
            match (left.as_var(), right.as_var()) {
                (_, Some(name)) if !left.reads(*name) => pinned.insert(*name, left.clone()),
                (Some(name), _) if !right.reads(*name) => pinned.insert(*name, right.clone()),
                _ => None,
            };
        }
    }
    if pinned.is_empty() {
        return Ok(false);
    }
    for (x, y) in a.index.iter().zip(b.index.iter()) {
        if x.substitute(&pinned).simplify(ctx)? != y.substitute(&pinned).simplify(ctx)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::{flatten_selects, meet_bounds};
    use crate::normalize::testing::*;

    fn line(
        source: &str,
        marker: &str,
        step: fn(&crate::body::Body) -> crate::Result<crate::body::Body>,
    ) -> String {
        let seen = text(&step(&body(source)).unwrap());
        seen.lines()
            .find(|line| line.contains(marker))
            .unwrap_or_else(|| panic!("no line with {marker}:\n{seen}"))
            .trim()
            .to_string()
    }

    fn tested(predicate: &str) -> String {
        let source = format!(
            "for s in 0..5:\n  for i in 0..8:\n    x = load X[s, i]\n    y = load Y[s, i]\n    v = select:\n      x when {predicate}\n      y when true\n    out[s, i] = v"
        );
        line(&source, " when ", meet_bounds)
    }

    #[test]
    fn two_bounds_that_meet_are_an_equality() {
        assert_eq!(tested("i < s + 3 && s + 2 <= i"), "x when s + 2 == i");
        assert_eq!(tested("s + 2 <= i && i <= s + 2"), "x when s + 2 == i");
        assert_eq!(
            tested("i < s + 3 && s + 2 <= i && s < 3"),
            "x when s + 2 == i && s < 3"
        );
    }

    #[test]
    fn two_bounds_that_leave_room_stay_bounds() {
        assert_eq!(
            tested("i < s + 4 && s + 2 <= i"),
            "x when i < s + 4 && s + 2 <= i"
        );
        assert_eq!(
            tested("i < s + 3 && s + 2 <= s"),
            "x when i < s + 3 && s + 2 <= s"
        );
    }

    const NESTED: &str = "
for s in 0..5:
  for i in 0..8:
    for j in 0..8:
      new = load N[s, j]
      row = load S[s - 1, s + 2, j]
      old = load S[s - 1, i, j]
      inner = select:
        new when j < s + 2
        row when true
      v = select:
        inner when s + 2 == i
        old when true
      S[s, i, j] <- v seed seeded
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
                "row = load S[s - 1, s + 2, j]",
                "row = load S[s - 1, s + 1, j]",
            )))
            .unwrap(),
        );
        assert!(seen.contains("row when s + 2 == i"), "{seen}");
    }
}
