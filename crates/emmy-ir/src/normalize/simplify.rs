//! Expression simplification over a body, each expression under the ranges of the axes in scope.

use std::sync::Arc;

use super::{inner_ctx, launch_ctx, with_bodies};
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx};
use crate::statement::*;
use crate::{Name, Result};

// --- expression simplification ----------------------------------------------------------------------------

/// Simplify every expression inside a body, each under the value ranges of the loop axes around it.
pub fn simplify_body(body: &Body) -> Result<Body> {
    let ctx = SimplifyCtx::empty();
    let stmts: Result<Vec<Arc<Statement>>> = body
        .stmts()
        .iter()
        .map(|s| simplify_stmt(s, &ctx))
        .collect();
    Ok(body.rebuilt(stmts?))
}

/// The constant `name` that holds the literal `value` at `dtype`: a float where the type is one, and the whole part of a
/// float where an integer holds it. A whole number is the value it has at the type, so no reader folds what the type
/// does not hold.
pub(crate) fn literal_as(name: Name, value: &Expression, dtype: Option<DType>) -> Arc<Statement> {
    let literal = value.as_literal().expect("a constant is a literal");
    let number = literal.value.as_f64();
    let float = literal.dtype == LitType::Float;
    let dtype = dtype.or(float.then_some(DType::F32));
    let value = match dtype {
        Some(dtype) if dtype.is_float() && !float => Expression::float(number),
        Some(dtype) if dtype.is_integer() && float && dtype.holds(number.trunc()) => {
            Expression::int(dtype.wrapped(number as i64))
        }
        Some(dtype) if literal.dtype == LitType::Int => match literal.value.int() {
            Some(whole) => Expression::int(dtype.wrapped(whole)),
            None => value.clone(),
        },
        _ => value.clone(),
    };
    let whole = value
        .as_literal()
        .is_some_and(|held| held.dtype == LitType::Int);
    Arc::new(Statement::Let(Let {
        name,
        value,
        dtype: dtype.filter(|dtype| !(whole && *dtype == DType::I32)),
    }))
}

/// `stmt` with every expression simplified as its field's class (an index under the integer rules, a value under them
/// where the ranges prove its operands integer) under `ctx` and the launch the statement states, and every child body
/// under the ranges of the axes the statement binds for it.
pub(crate) fn simplify_stmt(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let launch = launch_ctx(ctx, stmt);
    let ctx = launch.as_ref().unwrap_or(ctx);
    let stmt =
        Statement::try_map_classed_expressions(stmt, &mut |class, e| e.simplify_as(ctx, class))?;
    match &*stmt {
        // A value that is a literal is a constant: a `Let`, typed as declared, else `f32` for a float literal and
        // untyped for an integer one (`x - x` over integers is the integer zero, not a float), its literal a float
        // where the type is.
        Statement::Assign(a) if a.value.as_literal().is_some() => {
            Ok(literal_as(a.name, &a.value, a.dtype))
        }
        Statement::Let(held)
            if let (Some(dtype), Some(value)) = (held.dtype, held.value.int_literal())
                && dtype.wrapped(value) != value =>
        {
            Ok(literal_as(held.name, &held.value, held.dtype))
        }
        Statement::Select(s) => {
            let mut kept = decided(s, ctx);
            if let [one, other] = &kept.branches[..]
                && other.select.is_truthy()
                && let Some(opposite) = one.select.opposite(ctx)
            {
                let select = opposite.simplify_as(ctx, ExprClass::Value)?;
                kept = sides_turned(s.name, [one, other], select);
            }
            let kept = Statement::Select(kept);
            Ok(if kept.same(&stmt) {
                stmt
            } else {
                Arc::new(kept)
            })
        }
        _ => {
            let nested = stmt.nested();
            if nested.is_empty() {
                return Ok(stmt);
            }
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> = nested.iter().map(|b| simplify_in(b, &inner)).collect();
            let stmt = with_bodies(&stmt, bodies?);
            // A range that simplifies to the whole axis says nothing: the loop states none, as its text reads.
            match &*stmt {
                Statement::Loop(l) if l.range.as_ref().is_some_and(|range| whole(range, l)) => {
                    Ok(Arc::new(Statement::Loop(Loop {
                        range: None,
                        ..l.clone()
                    })))
                }
                _ => Ok(stmt),
            }
        }
    }
}

/// Whether `range` is every trip of the axis of `l`: from nought to its extent.
fn whole(range: &(Expression, Expression), l: &Loop) -> bool {
    range.0.int_literal() == Some(0) && range.1 == l.axis.extent.expression
}

pub(crate) fn simplify_in(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let stmts: Result<Vec<Arc<Statement>>> =
        body.stmts().iter().map(|s| simplify_stmt(s, ctx)).collect();
    Ok(body.rebuilt(stmts?))
}

/// The choice of two of `name` with its sides in each other's place, where `opposite` holds where its test does not.
pub(crate) fn sides_turned(
    name: Name,
    [one, other]: [&SelectBranch; 2],
    opposite: Expression,
) -> Select {
    let branch = |value, select| SelectBranch { value, select };
    let first = branch(other.value, opposite);
    Select {
        name,
        branches: [first, branch(one.value, other.select.clone())].into(),
    }
}

/// `s` as its list of branches says it. A branch is read where every test ahead of it failed: one whose test never
/// holds there is gone, and one whose test always holds there ends the list, as the branch taken wherever no other
/// is. Neighbours that bind one value are one branch, taken where either test holds.
///
/// What the tests ahead leave is the integer polyhedron of their failures over the coordinates `ctx` ranges, as far
/// as each is one bound on them: a test of anything else says nothing here, and leaves every point.
pub(crate) fn decided(s: &Select, ctx: &SimplifyCtx) -> Select {
    let coordinate = |name: Name| ctx.ranges.contains_key(&name);
    let mut failed = IntegerPolyhedron::universe();
    // The ranges the tests ahead leave: a coordinate one of them held at an end of its range stops one short of it
    // where that test failed, and a test is read under them.
    let mut left = ctx.clone();
    let mut kept: Vec<SelectBranch> = Vec::new();
    let last = s.branches.len().saturating_sub(1);
    for (at, branch) in s.branches.iter().enumerate() {
        let test = branch.select.simplify_as(&left, ExprClass::Value);
        let test = test.unwrap_or_else(|_| branch.select.clone());
        let (bounds, rest) = IntegerPolyhedron::of(&test, &coordinate);
        let mut here = failed.clone();
        (bounds.constraints().iter()).for_each(|bound| here.constrain(bound.clone()));
        if at < last && (bounds.is_empty() || here.is_empty()) {
            continue;
        }
        let always = rest.is_empty() && bounds.constraints().iter().all(|b| failed.implies(b));
        let ends = at == last || always;
        let select = match ends && at < last {
            true => Expression::literal(Num::Bool(true), LitType::Bool),
            false => test.clone(),
        };
        match kept.last_mut() {
            Some(before) if before.value == branch.value => {
                before.select = match ends {
                    true => select,
                    false => {
                        Expression::binary(Operation::LogicalOr, before.select.clone(), select)
                    }
                };
            }
            _ => kept.push(SelectBranch {
                value: branch.value,
                select,
            }),
        }
        if ends {
            break;
        }
        let ([bound], []) = (bounds.constraints(), &rest[..]) else {
            continue;
        };
        if let [failure] = &bound.failures()[..] {
            failed.constrain(failure.clone());
        }
        if let [(name, value)] = &bounds.pinned()[..]
            && value.terms.is_empty()
            && let Some(range) = left.ranges.get_mut(name)
            && range.lo < range.hi
        {
            let held = i128::from(value.constant);
            if range.lo == held {
                range.lo += 1;
            } else if range.hi == held {
                range.hi -= 1;
            }
        }
    }
    Select {
        name: s.name,
        branches: kept.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::simplify_body;
    use crate::normalize::testing::*;

    /// The simplified line of `body` that holds `marker`.
    fn line(body: &str, marker: &str) -> String {
        let simplified = text(&simplify_body(&super::super::testing::body(body)).unwrap());
        simplified
            .lines()
            .find(|line| line.contains(marker))
            .unwrap_or_else(|| panic!("no line with {marker}:\n{simplified}"))
            .trim()
            .to_string()
    }

    #[test]
    fn a_tile_binds_its_axes_for_its_body() {
        let body = "
      Tile(axes=(m in 0..4, n in 0..8)):
        x = load X[(8 * m + n) / 8]
        O[m, n] = x
            ";
        assert_eq!(line(body, "load X"), "x = load X[m]");
    }
}
