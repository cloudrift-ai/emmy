//! Expression simplification over a body, each expression under the ranges of the axes in scope.

use std::collections::HashMap;
use std::sync::Arc;

use super::{inner_ctx, launch_ctx, with_bodies};
use crate::body::Body;
use crate::dtype::DType;
use crate::elementwise::Operation;
use crate::expr::{
    ExprClass, Expression, IntegerPolyhedron, LitType, Num, SimplifyCtx, presburger,
};
use crate::statement::*;
use crate::types::{folded, promoted, value_types};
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
    Ok(types_kept(body, body.rebuilt(stmts?)))
}

/// `after`, the simplified `before`, with each choice at the type it had.
///
/// A choice holds the type its branches give it together. One that lost a branch of a wider type would hold a
/// narrower type, and what reads it would be computed at that: so it is read through a value of the type it had.
/// The two bodies are read side by side, since simplifying gives one statement for each.
fn types_kept(before: &Body, after: Body) -> Body {
    type Types = HashMap<Name, DType>;
    fn held(choice: &Select, types: &Types) -> Option<DType> {
        let of: Option<Vec<DType>> = (choice.branches.iter())
            .map(|branch| types.get(&branch.value).copied())
            .collect();
        of.filter(|of| !of.is_empty())
            .map(|of| crate::dtype::promote(Some(Operation::Where), &of))
    }
    fn side_by_side(before: &Body, after: &Body, was: &Types, is: &Types) -> Body {
        if after.ptr_eq(before) || before.len() != after.len() {
            return after.clone();
        }
        let mut stmts = Vec::with_capacity(after.len());
        for (given, stmt) in before.stmts().iter().zip(after.stmts()) {
            match (&**given, &**stmt) {
                (Statement::Select(whole), Statement::Select(left))
                    if left.branches.len() < whole.branches.len()
                        && held(whole, was).is_some()
                        && held(left, is).is_some()
                        && held(whole, was) != held(left, is) =>
                {
                    let narrow = Name::from(format!("{}__n", left.name).as_str());
                    stmts.push(Arc::new(Statement::Select(Select {
                        name: narrow,
                        branches: left.branches.clone(),
                    })));
                    stmts.push(Arc::new(Statement::Assign(Assign {
                        name: left.name,
                        value: Expression::var(narrow.as_str()),
                        dtype: held(whole, was),
                    })));
                }
                _ => {
                    let (given, nested) = (given.nested(), stmt.nested());
                    stmts.push(match nested.is_empty() || given.len() != nested.len() {
                        true => stmt.clone(),
                        false => {
                            let inner = given.iter().zip(&nested);
                            let inner =
                                inner.map(|(given, inner)| side_by_side(given, inner, was, is));
                            with_bodies(stmt, inner.collect())
                        }
                    });
                }
            }
        }
        after.rebuilt(stmts)
    }
    fn lost(before: &Body, after: &Body) -> bool {
        let count = |body: &Body| -> usize {
            (body.iter_stmts().iter())
                .map(|stmt| match &**stmt {
                    Statement::Select(choice) => choice.branches.len(),
                    _ => 0,
                })
                .sum()
        };
        count(after) < count(before)
    }
    if after.ptr_eq(before) || !lost(before, &after) {
        return after;
    }
    side_by_side(before, &after, &value_types(before), &value_types(&after))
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

/// `made`, the simplified `given`, with the quotients of the value it computes as they were given: a whole one `//` and a
/// float one `/`. An index is whole either way, and the simplifier writes both `/` there. A value that lost its float
/// quotient says the type that gave it.
fn quotients_kept(given: &Arc<Statement>, made: Arc<Statement>) -> Arc<Statement> {
    fn quotients(e: &Expression, by: Operation, out: &mut Vec<[Expression; 2]>) {
        if let Some((op, of, over)) = e.as_binary()
            && op == by
        {
            out.push([of.clone(), over.clone()]);
        }
        e.children().iter().for_each(|e| quotients(e, by, out));
    }
    fn written(e: &Expression, whole: &dyn Fn(&[Expression; 2]) -> bool) -> Expression {
        let to = match e.as_binary() {
            Some((Operation::Divide, of, over)) if whole(&[of.clone(), over.clone()]) => {
                Operation::FloorDivide
            }
            Some((op, ..)) => op,
            None => return e.map_children(&mut |e| written(e, whole)),
        };
        let e = e.map_children(&mut |e| written(e, whole));
        let (_, of, over) = e.as_binary().expect("two operands");
        Expression::binary(to, of.clone(), over.clone())
    }
    // The type a value has where every name in it is a whole number.
    let float = |value: &Expression| {
        let whole = &mut |_: &Name| Ok::<_, crate::Error>(Some(DType::I32));
        promoted(value, whole).is_ok_and(|dtype| dtype == DType::F32)
    };
    let kept = |was: &Expression, is: &Expression| {
        let (mut floats, mut wholes) = (Vec::new(), Vec::new());
        quotients(was, Operation::Divide, &mut floats);
        quotients(was, Operation::FloorDivide, &mut wholes);
        let whole = |of: &[Expression; 2]| {
            floats.is_empty() || (wholes.contains(of) && !floats.contains(of))
        };
        let value = written(is, &whole);
        let lost = !floats.is_empty() && float(was) && !float(&value);
        (value, lost)
    };
    match (&**given, &*made) {
        (Statement::Assign(was), Statement::Assign(is)) => {
            let (value, lost) = kept(&was.value, &is.value);
            let dtype = is.dtype.or(lost.then_some(DType::F32));
            match value == is.value && dtype == is.dtype {
                true => made,
                false => Arc::new(Statement::Assign(Assign {
                    value,
                    dtype,
                    ..is.clone()
                })),
            }
        }
        (Statement::Accum(was), Statement::Accum(is)) => {
            let (value, lost) = kept(&was.value, &is.value);
            let selecting = is.op.info().is_some_and(|op| op.selecting);
            let dtype = is.dtype.or(lost.then_some(folded(selecting, DType::F32)));
            match value == is.value && dtype == is.dtype {
                true => made,
                false => Arc::new(Statement::Accum(Accum {
                    value,
                    dtype,
                    ..is.clone()
                })),
            }
        }
        _ => made,
    }
}

/// `stmt` with every expression simplified as its field's class (an index under the integer rules, a value under them
/// where the ranges prove its operands integer) under `ctx` and the launch the statement states, and every child body
/// under the ranges of the axes the statement binds for it.
pub(crate) fn simplify_stmt(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let launch = launch_ctx(ctx, stmt);
    let ctx = launch.as_ref().unwrap_or(ctx);
    let made =
        Statement::try_map_classed_expressions(stmt, &mut |class, e| e.simplify_as(ctx, class))?;
    let stmt = quotients_kept(stmt, made);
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
/// What holds of a test there is said by the decision of whole-number sums ([`presburger::decided_where`]): a part
/// of a test that is none, a comparison of loaded values, may hold or fail anywhere.
pub(crate) fn decided(s: &Select, ctx: &SimplifyCtx) -> Select {
    let coordinate = |name: Name| ctx.ranges.contains_key(&name);
    let mut ahead: Vec<Expression> = Vec::new();
    // The ranges the tests ahead leave: a coordinate one of them held at an end of its range stops one short of it
    // where that test failed, and a test is read under them.
    let mut left = ctx.clone();
    let mut kept: Vec<SelectBranch> = Vec::new();
    let last = s.branches.len().saturating_sub(1);
    for (at, branch) in s.branches.iter().enumerate() {
        let test = branch.select.simplify_as(&left, ExprClass::Value);
        let test = test.unwrap_or_else(|_| branch.select.clone());
        let told = presburger::decided_where(&test, &ahead, ctx);
        if at < last && told == Some(false) {
            continue;
        }
        let ends = at == last || told == Some(true);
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
        ahead.push(test.clone());
        let (bounds, rest) = IntegerPolyhedron::of(&test, &coordinate);
        let ([_], []) = (bounds.constraints(), &rest[..]) else {
            continue;
        };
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
    use super::*;
    use crate::text::{body_text, parse_body};

    /// A choice that loses its wider branch is read at the type it had, and another choice of the same name is
    /// left as it is.
    #[test]
    fn a_choice_keeps_the_type_its_branches_gave_it() {
        let lost = "u8 x = load U[0]\ni32 n = load N[0]\nc = select:\n  x when 0 < 1\n  n when true\nv = c * x\nP[0] = v";
        let kept = body_text(&simplify_body(&parse_body(lost).unwrap()).unwrap()).unwrap();
        assert!(
            kept.contains("c__n = select:\n  x when true\ni32 c = c__n"),
            "{kept}"
        );
        let two = "for i in 0..4:\n  u8 x = load U[i]\n  i32 n = load N[i]\n  c = select:\n    x when 0 < 1\n    n when true\n  v = c * x\n  P[i] = v\nfor j in 0..4:\n  f32 a = load A[j]\n  f32 b = load B[j]\n  c = select:\n    a when j < 2\n    b when true\n  Q[j] = c";
        let kept = body_text(&simplify_body(&parse_body(two).unwrap()).unwrap()).unwrap();
        assert_eq!(kept.matches("c__n").count(), 2, "{kept}");
        assert!(
            kept.contains("  c = select:\n    a when j < 2\n    b when true"),
            "{kept}"
        );
    }

    /// A computed value keeps its quotients, a whole one `//` and a float one `/`, and the type they give it.
    #[test]
    fn a_computed_value_keeps_the_operation_and_the_type_of_its_quotient() {
        let of = |head: &str, value: &str| {
            let text = format!("for i in 0..40:\n{head}  v = {value}\n  O[i] = v\n");
            let made = simplify_body(&parse_body(&text).unwrap()).unwrap();
            let made = parse_body(&body_text(&made).unwrap()).unwrap();
            let dtype = value_types(&made)[&Name::from("v")];
            (body_text(&made).unwrap(), dtype)
        };
        let kept = [
            ("i // 3", "i // 3", DType::I32),
            ("i / 3", "i / 3", DType::F32),
            ("(2 * i) // 6", "i // 3", DType::I32),
            ("(2 * i) / 6", "i / 3", DType::F32),
            ("(i // 3) // 2", "i // 6", DType::I32),
            ("(i + 1) // 3 + 1", "(i + 1) // 3 + 1", DType::I32),
            ("i // 8 % 2", "i // 8 % 2", DType::I32),
            ("trunc_divide(i, 3)", "i // 3", DType::I32),
            ("i // 3 + i / 4", "i // 3 + i / 4", DType::F32),
            ("i // 1", "i", DType::I32),
            ("(4 * i) // 2", "2 * i", DType::I32),
            ("(4 * i) / 2", "2 * i", DType::F32),
            ("i / 50", "0", DType::F32),
            ("i // 50", "0", DType::I32),
        ];
        for (given, wanted, dtype) in kept {
            let (text, found) = of("", given);
            assert_eq!(found, dtype, "{given}: {text}");
            let value = text
                .lines()
                .find_map(|line| line.split_once("v = "))
                .unwrap();
            assert_eq!(value.1.trim_end_matches(".0"), wanted, "{given}: {text}");
        }
        // Beside a loaded number, and in a fold.
        let (text, dtype) = of("  i32 n = load N[i]\n", "n * (i // 3)");
        assert!(text.contains("i // 3") && dtype == DType::I32, "{text}");
        let fold = "for i in 0..40:\n  s <- add(s, i // 3) over i\nO[0] = s\n";
        let made = simplify_body(&parse_body(fold).unwrap()).unwrap();
        assert_eq!(body_text(&made).unwrap().trim(), fold.trim());
        // A quotient in an index is whole whichever way it is written, and has one spelling.
        let index = "for i in 0..40:\n  x = load X[i // 3]\n  O[i] = x\n";
        let made = simplify_body(&parse_body(index).unwrap()).unwrap();
        assert!(body_text(&made).unwrap().contains("X[i / 3]"));
    }
}
