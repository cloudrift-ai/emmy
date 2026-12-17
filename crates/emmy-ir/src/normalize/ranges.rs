//! The range step: every range a loop states takes its canonical spelling.
//!
//! A reduce loop that folds only part of its axis states the part as its range (`for a4 in 0..a0 + 2 of 62`): the
//! split writes each block so, the roll each step of a loop that grows, and causal attention the keys a row folds.
//! [`canonical_ranges`] simplifies the bounds under the loops around them, drops a range that is the whole axis,
//! and shortens a static extent no trip reaches.
//!
//! The trips of a reduction are taken in no order, so it walks its range either way: [`canonical_directions`] walks it
//! upward.

use std::collections::HashMap;
use std::sync::Arc;

use super::siblings::every_reduction_apart;
use super::{canonicalize_expressions, inner_ctx, simplify_stmt, with_bodies};
use crate::axis::{Axis, Dim, Range};
use crate::body::Body;
use crate::elementwise::{AffineRole, Operation};
use crate::expr::{Expr, Expression, SimplifyCtx};
use crate::numbering::{Chains, Key, Numbering, roles, spelled_key, statement_tree, value_numbers};
use crate::statement::*;
use crate::{Name, Result};

/// `l` over the canonical spelling of `range` under `ctx`: no range when it is the whole axis, and the extent the
/// least bound the analysis proves of the end, where that is below what the extent states.
fn over(l: &Loop, range: Range, ctx: &SimplifyCtx) -> Result<Loop> {
    let range = Range {
        start: range.start.simplify(ctx)?,
        end: range.end.simplify(ctx)?,
    };
    let whole = range.start.int_literal() == Some(0) && range.end == l.axis.extent.expression;
    let mut axis = l.axis.clone();
    let reached = range.interval(ctx).hi + 1;
    if !whole
        && let Some(stated) = l.axis.extent.as_static()
        && reached >= 1
        && reached < i128::from(stated)
    {
        axis = Arc::new(Axis {
            name: l.axis.name,
            extent: Dim::static_(reached as i64),
            window: l.axis.window.clone(),
        });
    }
    Ok(Loop {
        axis,
        range: (!whole).then_some((range.start, range.end)),
        ..l.clone()
    })
}

/// `body` with every range in its canonical spelling. A loop that states no range is left as it is: its extent is
/// its spelling.
pub fn canonical_ranges(body: &Body) -> Result<Body> {
    scope(body, &SimplifyCtx::empty())
}

fn scope(body: &Body, ctx: &SimplifyCtx) -> Result<Body> {
    let mut out: Vec<Arc<Statement>> = Vec::with_capacity(body.len());
    for stmt in body.stmts() {
        let mut stmt = stmt.clone();
        if let Statement::Loop(l) = &*stmt
            && l.range.is_some()
        {
            let ranged = over(l, l.walk(), ctx)?;
            if ranged != *l {
                stmt = Arc::new(Statement::Loop(ranged));
            }
        }
        let nested = stmt.nested();
        if !nested.is_empty() {
            let inner = inner_ctx(ctx, &stmt);
            let bodies: Result<Vec<Body>> =
                nested.iter().map(|child| scope(child, &inner)).collect();
            stmt = super::with_bodies(&stmt, bodies?);
        }
        out.push(stmt);
    }
    Ok(body.rebuilt(out))
}

// --- which way a reduction walks --------------------------------------------------------------------------

/// `body` with every reduction over its range in the direction every read by its axis goes up in: `x[7 - k]` over
/// `0..8` is `x[k]`. Where some reads go up and some down whichever way it walks (a convolution as it is defined), it
/// is the one of the two bodies that stands first in the canonical order. How many reads go which way says nothing: a
/// read spelled twice is one read. Each reduction goes its own way, whichever others its loop folds: one that goes
/// another way than the rest stands in a loop of its own, until the loops are merged.
pub fn canonical_directions(given: &Body) -> Result<Body> {
    let mut mixed = Vec::new();
    let apart = every_reduction_apart(given)?;
    let body = upward(&apart, &SimplifyCtx::empty(), &mut Vec::new(), &mut mixed)?;
    let body = standing_first(body, &mixed)?;
    Ok(match body == apart {
        true => given.clone(),
        false => body,
    })
}

/// `body` with each reduction of `mixed`, an outer one ahead of those inside it, the way that stands first. One inside
/// that an expression reads by both axes ([`read_together`]) goes another way under each way of the outer: the two ways
/// are compared with it decided under each. Any other goes one way whichever the outer goes, and is decided first.
fn standing_first(mut body: Body, mixed: &[Mixed]) -> Result<Body> {
    let Some(((path, ctx), rest)) = mixed.split_first() else {
        return Ok(body);
    };
    let (mut inside, beside) = held(path, rest);
    let outer = at(&body, path);
    let mut together = Vec::new();
    while let Some(((inner, _), more)) = inside.split_first() {
        let (group, others) = inside.split_at(1 + held(inner, more).0.len());
        match read_together(&outer, &at(&body, inner)) {
            true => together.extend_from_slice(group),
            false => body = standing_first(body, group)?,
        }
        inside = others;
    }
    let turned = replaced(&body, path, &turned(&at(&body, path), ctx)?);
    let one = standing_first(body, &together)?;
    let other = standing_first(turned, &together)?;
    let first = match standing(&other, path, ctx)? < standing(&one, path, ctx)? {
        true => other,
        false => one,
    };
    standing_first(first, beside)
}

/// Of `mixed`, the reductions inside the one at `path`, which it starts with, and the others.
fn held<'a>(path: &Path, mixed: &'a [Mixed]) -> (&'a [Mixed], &'a [Mixed]) {
    let inside = mixed.iter().take_while(|(held, _)| held.starts_with(path));
    mixed.split_at(inside.count())
}

/// Whether an expression of `inner`, a loop inside the loop `outer`, reads the axis of `outer` beside one that `inner`
/// or a loop in it binds. The range of a loop is read beside the loop's own axis.
fn read_together(outer: &Arc<Statement>, inner: &Arc<Statement>) -> bool {
    let (outer, inner) = (outer.bound_axes(), Body::new(vec![inner.clone()]));
    let stmts = inner.iter_stmts();
    let bound: Vec<Name> = stmts
        .iter()
        .flat_map(|stmt| stmt.bound_axes())
        .map(|axis| axis.name)
        .collect();
    let reads = |e: &Expression, axes: &[Name]| axes.iter().any(|axis| e.reads(*axis));
    let outer: Vec<Name> = outer.iter().map(|axis| axis.name).collect();
    stmts.iter().any(|stmt| {
        let walks = !stmt.bound_axes().is_empty();
        let mut read = stmt.expressions().into_iter();
        read.any(|e| reads(&e, &outer) && (walks || reads(&e, &bound)))
    })
}

/// Where a statement stands: the place of each block around it and then its own.
type Path = Vec<usize>;

/// A reduction whose reads do not say which way it walks: where it stands, and what is known there.
type Mixed = (Path, SimplifyCtx);

/// `body` with each reduction all of whose reads go down turned. The ones with reads both ways, and the ones whose axis
/// only a test reads, join `mixed`.
fn upward(body: &Body, ctx: &SimplifyCtx, path: &mut Path, mixed: &mut Vec<Mixed>) -> Result<Body> {
    let mut place = 0;
    body.try_map_each(&mut |stmt| {
        path.push(place);
        place += 1;
        let mut stmt = stmt.clone();
        if let Statement::Loop(l) = &*stmt
            && l.is_reduce()
            && l.step.is_none()
        {
            match ways(&l.body, l.axis.name) {
                (false, true) => stmt = turned(&stmt, ctx)?,
                (true, false) => {}
                _ => mixed.push((path.clone(), ctx.clone())),
            }
        }
        let nested = stmt.nested();
        if let [child] = &nested[..] {
            let child = upward(child, &inner_ctx(ctx, &stmt), path, mixed)?;
            stmt = with_bodies(&stmt, vec![child]);
        }
        path.pop();
        Ok(stmt)
    })
}

/// Whether some read of `body` goes up with `axis`, and whether some read goes down.
fn ways(body: &Body, axis: Name) -> (bool, bool) {
    /// What a test asks says where a read is taken and not which way it goes.
    fn look(e: &Expression, axis: Name, up: bool, out: &mut (bool, bool)) {
        match &**e {
            Expr::Var(name) if *name == axis && up => out.0 = true,
            Expr::Var(name) if *name == axis => out.1 = true,
            Expr::Ternary(_, one, other) => {
                look(one, axis, up, out);
                look(other, axis, up, out);
            }
            _ => {
                let role = e.operation().and_then(|(op, _)| op.info().affine);
                for (place, child) in e.children().iter().enumerate() {
                    let turns = match role {
                        Some(AffineRole::Negation) => true,
                        Some(AffineRole::Difference) => place == 1,
                        Some(AffineRole::Scale) => {
                            let by = &e.children()[1 - place];
                            by.int_literal().is_some_and(|by| by < 0)
                        }
                        _ => false,
                    };
                    look(child, axis, up != turns, out);
                }
            }
        }
    }
    let mut out = (false, false);
    for stmt in body.iter_stmts() {
        let index = match &*stmt {
            Statement::Load(load) => &load.index,
            Statement::Call(call) => &call.args,
            Statement::Recur(recur) => &recur.args,
            _ => continue,
        };
        for e in index.iter() {
            look(e, axis, true, &mut out);
        }
    }
    out
}

/// `stmt`, a reduction, over its range the other way.
fn turned(stmt: &Arc<Statement>, ctx: &SimplifyCtx) -> Result<Arc<Statement>> {
    let Statement::Loop(l) = &**stmt else {
        return Ok(stmt.clone());
    };
    let (walk, axis) = (l.walk(), l.axis.name);
    // The last value of the range less the place in it.
    let ends = Expression::binary(
        Operation::Subtract,
        Expression::binary(Operation::Add, walk.start, walk.end),
        Expression::int(1),
    );
    let mirrored = Expression::binary(Operation::Subtract, ends, Expression::var(&axis));
    let sigma = HashMap::from([(axis, mirrored)]);
    let body = read_at(&l.body, &sigma);
    simplify_stmt(&with_bodies(stmt, vec![body]), ctx)
}

/// `body` with the coordinates of `sigma` the expressions it gives, each accumulation over the axes it folds.
fn read_at(body: &Body, sigma: &HashMap<Name, Expression>) -> Body {
    body.map_each(&mut |stmt| match &**stmt {
        Statement::Accum(accum) => Arc::new(Statement::Accum(Accum {
            value: accum.value.substitute(sigma),
            ..accum.clone()
        })),
        Statement::Loop(l) => {
            let shell = with_bodies(stmt, vec![Body::empty()]);
            with_bodies(
                &Statement::substitute(&shell, sigma),
                vec![read_at(&l.body, sigma)],
            )
        }
        _ => Statement::substitute(stmt, sigma),
    })
}

/// The statement at `path`.
fn at(body: &Body, path: &[usize]) -> Arc<Statement> {
    let stmt = body.stmts()[path[0]].clone();
    match &path[1..] {
        [] => stmt,
        inner => at(&stmt.nested()[0], inner),
    }
}

/// `body` with `by` the statement at `path`.
fn replaced(body: &Body, path: &[usize], by: &Arc<Statement>) -> Body {
    let mut stmts = body.stmts().to_vec();
    stmts[path[0]] = match &path[1..] {
        [] => by.clone(),
        inner => {
            let nested = stmts[path[0]].nested();
            with_bodies(&stmts[path[0]], vec![replaced(&nested[0], inner, by)])
        }
    };
    body.rebuilt(stmts)
}

/// Where the canonical order would stand the statement of `body` at `path`: by what it computes with each buffer its
/// role, and then with each buffer its name. The statement is read as the simplifier leaves its canonical spelling: a
/// choice of two that asks `0 == 1 - k` once its reduction is turned asks `1 == k`, and takes its sides by that.
fn standing(body: &Body, path: &[usize], ctx: &SimplifyCtx) -> Result<[Key; 2]> {
    let body = canonicalize_expressions(body, &[], true)?;
    let body = replaced(&body, path, &simplify_stmt(&at(&body, path), ctx)?);
    let role = roles(&body, None);
    let by_role = |name: &Name| match role.get(name) {
        Some(role) => Key::Int(*role as i64),
        None => Key::Str(*name),
    };
    let tree = |numbering: &Numbering| {
        let mut here = (body.clone(), body.at(path[0]));
        for place in &path[1..] {
            let inner = here.1.stmt().nested()[0].clone();
            let next = inner.at(*place);
            here = (inner, next);
        }
        Key::Num(statement_tree(numbering, &here.1, &mut HashMap::new()))
    };
    Ok([
        tree(&value_numbers(&body, &by_role, Chains::Flat)),
        tree(&value_numbers(&body, &spelled_key, Chains::Flat)),
    ])
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    fn normal(source: &str) -> String {
        text(&normalize_body(&body(source)).unwrap())
    }

    #[test]
    fn a_ranged_loop_reads_back_and_settles() {
        let given = "for a0 in 0..8:\n  for a1 in 0..a0 + 1 of 8:\n    in0 = load X[a0, a1]\n    acc0 <- add(acc0, in0) over a1\n  O[a0] = acc0";
        assert_eq!(normal(given), given);
    }

    #[test]
    fn a_range_that_is_the_whole_axis_is_no_range() {
        let given = "
      for i in 0..8:
        for k in 0..8 of 8:
          x = load X[i, k]
          s <- add(s, x) over k
        O[i] = s
            ";
        assert!(
            normal(given).contains("for a1 in 0..8:"),
            "{}",
            normal(given)
        );
    }

    #[test]
    fn a_static_end_narrows_the_extent_too() {
        let given = "
      for i in 0..8:
        for k in 2..6 of 8:
          x = load X[i, k]
          s <- add(s, x) over k
        O[i] = s
            ";
        assert!(
            normal(given).contains("for a1 in 2..6:"),
            "{}",
            normal(given)
        );
    }

    #[test]
    fn a_reduction_walks_the_way_its_reads_go_up() {
        let walked = |range: &str, read: &str, weight: &str| {
            normal(&format!(
                "for i in 0..8:\n  for k in {range}:\n    x = load X[{read}]\n    w = load W[{weight}]\n    p = x * w\n    s <- add(s, p) over k\n  O[i] = s"
            ))
        };
        let up = walked("0..4", "i + k", "k");
        assert!(up.contains("load X[a0 + a1]"), "{up}");
        assert_eq!(walked("0..4", "i + 3 - k", "3 - k"), up);
        // Part of an axis is walked from its other end.
        let part = walked("0..i + 1 of 8", "k", "k");
        assert_eq!(walked("0..i + 1 of 8", "i - k", "i - k"), part);
        // A convolution as it is defined reads both ways: one of its two spellings is the form of both.
        let both = walked("0..i + 1 of 8", "i - k", "k");
        assert_eq!(walked("0..i + 1 of 8", "k", "i - k"), both);
        // A test says nothing of the way.
        let tested = walked("0..4", "k < 3 ? k : 0", "k");
        assert!(tested.contains("[a0 < 3 ? a0 : 0]"), "{tested}");
    }

    #[test]
    fn a_choice_of_two_under_a_reduction_that_reads_both_ways_is_one_choice() {
        let walked = |first: &str, test: &str, second: &str, weight: &str| {
            normal(&format!(
                "for i in 0..6:\n  for k in 0..2:\n    x = load X[{first}]\n    n = -(x)\n    y = load Y[{second}]\n    c = select:\n      n when {test}\n      y when true\n    z = load Z[{weight}, i]\n    p = c * z\n    s <- maximum(s, p) over k\n  O[i] = s"
            ))
        };
        let one = walked("k", "1 <= k", "1 - k", "k");
        assert_eq!(walked("1 - k", "k < 1", "k", "1 - k"), one);
    }

    #[test]
    fn each_reduction_of_a_loop_walks_its_own_way() {
        let walked = |read: &str| {
            normal(&format!(
                "for i in 0..6:\n  for k in 0..4:\n    x = load X[{read}]\n    s <- add(s, x) over k\n    y = load Y[k / 2, k]\n    z = load Z[5 - k, 2 * i]\n    p = y * z\n    t <- add(t, p) over k\n  v = s - t\n  O[i] = v"
            ))
        };
        assert_eq!(walked("i + 3 - k"), walked("i + k"));
    }

    #[test]
    fn two_reductions_one_inside_the_other_take_their_ways_together() {
        // The inner axis is read by a test alone, which reads the outer one too: each way of one has a way of the other.
        let one = normal(
            "for i in 0..4:
  for k in 0..4:
    for l in 0..2:
      a = load X[k / 2, 5 - k]
      b = load Y[0]
      c = select:
        a when l < k + 1
        b when true
      d = load Z[5 - i, 2 * i + 2]
      e = c * d
      s <- add(s, e) over l
    t <- maximum(t, s) over k
  O[i] = t",
        );
        assert_eq!(normal(&one), one);
    }
}
