//! Expression simplification over a body, each expression under the ranges of the axes in scope.

use std::sync::Arc;

use super::{inner_ctx, launch_ctx, with_bodies};
use crate::body::Body;
use crate::dtype::DType;
use crate::expr::{ExprClass, Expression, LitType, SimplifyCtx};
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
            let mut kept = decided(s);
            if let [one, other] = &kept.branches[..]
                && other.select.is_truthy()
                && let Some(opposite) = one.select.opposite()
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
            Ok(with_bodies(&stmt, bodies?))
        }
    }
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

/// `s` without the branches its simplified predicates decide.
pub(crate) fn decided(s: &Select) -> Select {
    let mut kept: Vec<SelectBranch> = Vec::new();
    let Some((last, rest)) = s.branches.split_last() else {
        return s.clone();
    };
    for branch in rest {
        match branch.select.literal_value() {
            None => kept.push(branch.clone()),
            Some(value) if value.truthy() => {
                kept.push(branch.clone());
                return Select {
                    name: s.name,
                    branches: kept.into(),
                };
            }
            Some(_) => {}
        }
    }
    kept.push(last.clone());
    Select {
        name: s.name,
        branches: kept.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::simplify_body;
    use crate::normalize::canonicalize_expressions;
    use crate::normalize::testing::*;

    /// The branches simplification leaves of one scatter read: the near value under `predicate`, the base buffer
    /// otherwise. Nothing but the select reads `cone` or `far`, so a branch that left released its value.
    fn branches(predicate: &str) -> Vec<String> {
        let simplified = simplify_body(&body(&format!(
            "
      for a in 0..4:
        near = load scattered[a]
        far = load base[a]
        cone = multiply(near, near)
        v = select:
          cone when {predicate}
          far when true
        out[a] = v
            "
        )))
        .unwrap();
        text(&simplified)
            .lines()
            .filter(|line| line.contains(" when "))
            .map(|line| line.trim().to_string())
            .collect()
    }

    #[test]
    fn a_choice_of_two_has_one_test_however_it_is_spelled() {
        let chosen = |test: &str, one: &str, other: &str| {
            let given = body(&format!(
                "for c in 0..2:
  for i in 0..8:
    for j in 0..8:
      x = load X[i, j]
      y = load Y[i, j]
      v = select:
        {one} when {test}
        {other} when true
      o[c, i, j] = v"
            ));
            let simplified = simplify_body(&given).unwrap();
            text(&canonicalize_expressions(&simplified, &[], true).unwrap())
        };
        // Of two values each is one the other is not.
        let first = chosen("0 == c", "x", "y");
        assert!(first.contains("x when c - 1 < 0"), "{first}");
        assert_eq!(chosen("1 == c", "y", "x"), first);
        assert_eq!(chosen("1 <= c", "y", "x"), first);
        // The one value at an end of a range is the bound, and the choice reads where the range ends.
        let last = chosen("7 == i", "y", "x");
        assert!(last.contains("x when i - 7 < 0"), "{last}");
        assert_eq!(chosen("i < 7", "x", "y"), last);
        // The last row and the first column are the one place two coordinates are seven apart.
        let corner = chosen("j + 7 <= i", "y", "x");
        assert!(corner.contains("x when i - j - 7 < 0"), "{corner}");
        assert_eq!(chosen("i < j + 7", "x", "y"), corner);
        assert_eq!(chosen("j + 7 == i", "y", "x"), corner);
        assert_ne!(chosen("i < j + 6", "x", "y"), corner);
        // Two values that are one, and not two that are not.
        let one = chosen("i + j == 4", "x", "y");
        assert!(one.contains("x when i + j - 4 == 0"), "{one}");
        assert_eq!(chosen("i + j != 4", "y", "x"), one);
    }

    #[test]
    fn a_branch_that_can_never_hold_leaves_and_releases_its_cone() {
        assert_eq!(branches("a < 0"), ["far when true"]);
    }

    #[test]
    fn a_branch_that_always_holds_becomes_the_else() {
        let values: Vec<String> = branches("a < 4")
            .iter()
            .map(|branch| {
                branch
                    .split(" when ")
                    .next()
                    .unwrap_or_default()
                    .to_string()
            })
            .collect();
        assert_eq!(values, ["cone"]);
    }

    #[test]
    fn an_undecided_branch_is_kept_whole() {
        assert_eq!(branches("a < 2"), ["cone when a < 2", "far when true"]);
    }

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
    fn integer_math_over_coordinates_simplifies_in_a_value_too() {
        let body = "
      for a in 0..4:
        for b in 0..8:
          x = load X[(8 * a + b) / 8]
          c = (8 * a + b) / 8
          O[a, b] = c
            ";
        assert_eq!(line(body, "load X"), "x = load X[a]");
        assert_eq!(line(body, "c ="), "c = a");
    }

    #[test]
    fn a_value_quotient_keeps_its_common_factor() {
        let body = "
      for i in 0..8:
        x = load X[i]
        y = load Y[i]
        c = divide(3 * x, 3 * y)
        O[i] = c
            ";
        assert_eq!(line(body, "c ="), "c = 3 * x / (3 * y)");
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
