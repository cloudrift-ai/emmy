//! Making a value a subroutine: the value with everything only it reads, down to the loads and to the calls of other
//! subroutines, over the coordinates it reads. The inverse of expanding a call ([`super::calls`]): the call written
//! out again stands where the value stood, since each of its statements goes back to the outermost loop that binds
//! what it reads.
//!
//! What a value reads beside its other readers is copied, not moved: a load or a constant is read again where the
//! subroutine needs it, and a value two places read is a subroutine of its own before either of them is outlined.

use std::collections::HashSet;
use std::sync::Arc;

use super::{canonical_subroutine, with_bodies};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::{Axes, Exprs, SubroutineRef};
use crate::statement::{Accum, Call, Loop, Statement};
use crate::{Name, Result};

/// Where a search for a value's definition ended.
enum Search {
    Absent,
    /// It stands where no subroutine can take it from: under a condition.
    Guarded,
    /// The place, in the innermost scope, of the statement that defines it: for a reduction, the loop that folds it.
    At(usize),
}

/// The accumulation of `name` that `l` folds: it stands in the loop's body, or in a loop of that body which folds
/// it over this loop's axis too.
pub(super) fn folded(l: &Loop, name: Name) -> Option<&Accum> {
    l.body.stmts().iter().find_map(|stmt| match &**stmt {
        Statement::Accum(a) if a.name == name => Some(a),
        Statement::Loop(inner) => folded(inner, name).filter(|a| a.axes.contains(&l.axis.name)),
        _ => None,
    })
}

/// The statement of `scope`, or of a loop in it, that defines `name`; `loops` gains the loops around it, outermost
/// first, each with its place in the scope that holds it.
fn locate(scope: &Body, name: Name, loops: &mut Vec<(usize, Arc<Statement>)>) -> Search {
    for (index, stmt) in scope.stmts().iter().enumerate() {
        match &**stmt {
            Statement::Loop(l) => {
                if folded(l, name).is_some() {
                    return Search::At(index);
                }
                loops.push((index, stmt.clone()));
                match locate(&l.body, name, loops) {
                    Search::Absent => loops.pop(),
                    found => return found,
                };
            }
            _ if stmt.defines().contains(&name) => return Search::At(index),
            _ if stmt
                .nested()
                .iter()
                .any(|child| child.defined().contains(&name)) =>
            {
                return Search::Guarded;
            }
            _ => {}
        }
    }
    Search::Absent
}

/// `stmt`, a loop that folds `name`, without that accumulation; `None` where another statement of the loop reads
/// the accumulator while it runs, which no value read after the loop stands for.
fn without_accum(stmt: &Arc<Statement>, name: Name) -> Option<Arc<Statement>> {
    let mut running = false;
    let bodies = stmt
        .nested()
        .iter()
        .map(|child| {
            child.map_stmts(&mut |inner| match &**inner {
                Statement::Accum(a) if a.name == name => None,
                _ => {
                    running |= inner.nested().is_empty() && inner.deps().contains(&name);
                    Some(inner.clone())
                }
            })
        })
        .collect();
    (!running).then(|| with_bodies(stmt, bodies))
}

/// `body` with the value `name` a call of a subroutine, and that subroutine, canonical: the value with everything
/// it reads, down to the loads and to the calls of other subroutines, over the coordinates it reads. What only it
/// read leaves `body`, which keeps what `roots` and its stores still read. `around` are the coordinates bound around
/// `body`: the parameters of the subroutine it is the body of, none for a kernel's own.
///
/// `None` where the value is no subroutine: it stands under a condition, it is an accumulator another statement
/// reads while it runs, or it reads a recurrence a step back, which only the recurrence's own body does.
pub fn outline_value(
    body: &Body,
    name: Name,
    around: &[Arc<Axis>],
    roots: &[Name],
) -> Result<Option<(Body, Arc<Subroutine>)>> {
    let mut loops = Vec::new();
    let Search::At(at) = locate(body, name, &mut loops) else {
        return Ok(None);
    };
    let mut scopes = vec![body.clone()];
    for (_, stmt) in &loops {
        scopes.extend(stmt.nested());
    }
    // The value's cone, scope by scope from the innermost: what it reads of each scope ahead of the loop that leads
    // on to it.
    let mut needed = vec![name];
    let mut parts = Vec::with_capacity(scopes.len());
    for (depth, scope) in scopes.iter().enumerate().rev() {
        let end = loops.get(depth).map_or(at + 1, |(index, _)| *index);
        let part = scope.slice(0, end).cone(&needed)?;
        needed.extend(part.free().iter().copied());
        parts.push(part);
    }
    let cone = Body::new(
        parts
            .iter()
            .rev()
            .flat_map(|part| part.stmts().iter().cloned())
            .collect(),
    );
    if cone
        .iter_stmts()
        .iter()
        .any(|stmt| matches!(**stmt, Statement::Recur(_)))
    {
        return Ok(None);
    }
    let coordinates: Vec<Arc<Axis>> = around
        .iter()
        .cloned()
        .chain(loops.iter().filter_map(|(_, stmt)| match &**stmt {
            Statement::Loop(l) => Some(l.axis.clone()),
            _ => None,
        }))
        .collect();
    let free: HashSet<Name> = cone.free().iter().copied().collect();
    let bound: HashSet<Name> = coordinates.iter().map(|axis| axis.name).collect();
    // A name the body defines and the cone does not hold is a value in the making: an accumulator of a loop around.
    if free
        .iter()
        .any(|read| !bound.contains(read) && body.defined().contains(read))
    {
        return Ok(None);
    }
    let axes: Axes = coordinates
        .iter()
        .filter(|axis| free.contains(&axis.name))
        .cloned()
        .collect();
    let args: Exprs = axes
        .iter()
        .map(|axis| Expression::var(axis.name.as_ref()))
        .collect();
    let target = canonical_subroutine(&Subroutine::new(
        Name::from("value"),
        axes,
        cone,
        name,
        None,
    )?)?;
    let call = Arc::new(Statement::Call(Call {
        name,
        target: SubroutineRef(target.clone()),
        args,
    }));
    // The call stands where the value was defined: in place of its definition, or ahead of the loop that folded it.
    let innermost = &scopes[loops.len()];
    let defining = &innermost.stmts()[at];
    let mut stmts = innermost.stmts()[..at].to_vec();
    stmts.push(call);
    if matches!(**defining, Statement::Loop(_)) {
        let Some(rest) = without_accum(defining, name) else {
            return Ok(None);
        };
        stmts.push(rest);
    }
    stmts.extend(innermost.stmts()[at + 1..].iter().cloned());
    let mut rewritten = Body::new(stmts);
    for (depth, (index, stmt)) in loops.iter().enumerate().rev() {
        let mut stmts = scopes[depth].stmts().to_vec();
        stmts[*index] = with_bodies(stmt, vec![rewritten]);
        rewritten = Body::new(stmts);
    }
    Ok(Some((rewritten.pruned(roots)?, target)))
}

#[cfg(test)]
mod tests {
    use super::outline_value;
    use crate::Name;
    use crate::identity::canonicalize_identity;
    use crate::normalize::testing::*;
    use crate::normalize::written_out;
    use crate::statement::Statement;

    /// `given` with `name` outlined, as text, beside `given` written out; the outlined body written out again is
    /// the kernel it was. Two reductions that read buffers of one role stand in the order they were given in, so
    /// the two are held to one identity and not to one text.
    fn outlined(given: &str, name: &str) -> (String, String) {
        let normal = written_out(&body(given)).unwrap();
        let (kept, _) = outline_value(&normal, Name::from(name), &[], &[])
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not outlined in\n{}", text(&normal)));
        let key = |body| canonicalize_identity(body, false, None).unwrap().key;
        let back = written_out(&kept).unwrap();
        assert_eq!(key(&back), key(&normal), "{}", text(&kept));
        (text(&kept), text(&normal))
    }

    #[test]
    fn a_value_two_statements_read_is_a_subroutine_over_the_coordinates_it_reads() {
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    x = load X[i, j]
    y = exp(x)
    a = y + 1.0
    b = y * a
    out[i, j] = b",
            "v0",
        );
        assert!(normal.contains("v0 = exp(in0)"), "{normal}");
        assert!(kept.contains("(p0 in 0..4, p1 in 0..8) -> v0:"), "{kept}");
        assert!(kept.contains("v0 = call s_"), "{kept}");
        // What only the value read left with it.
        assert_eq!(kept.matches("load X[").count(), 1, "{kept}");
    }

    #[test]
    fn a_reduction_leaves_the_loop_it_shared_with_another() {
        // Two sums over one range are one loop in the normal form, and they read one load.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      x = load X[i, k]
      g = load G[j, k]
      u = load U[j, k]
      p = x * g
      s <- add(s, p) over k
      q = x * u
      t <- add(t, q) over k
    r = s * t
    out[i, j] = r",
            "acc0",
        );
        assert_eq!(normal.matches("for ").count(), 3, "{normal}");
        // The subroutine holds its own loop and its own read of the shared operand; the kernel keeps the other sum.
        assert_eq!(kept.matches("load X[").count(), 2, "{kept}");
        assert_eq!(kept.matches(" <- add(").count(), 2, "{kept}");
        assert!(kept.contains("acc0 = call s_"), "{kept}");
    }

    #[test]
    fn a_value_a_loop_repeats_is_a_subroutine_over_the_inner_coordinate() {
        // The column's sum reads the column alone, and stands under the loop over rows.
        let (kept, _) = outlined(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      w = load W[j, k]
      s <- add(s, w) over k
    x = load X[i, j]
    y = x * s
    out[i, j] = y",
            "acc0",
        );
        assert!(kept.contains("(p0 in 0..8) -> acc0:"), "{kept}");
        assert!(kept.contains("](a1)"), "{kept}");
    }

    #[test]
    fn what_a_value_reads_of_an_outer_scope_goes_with_it() {
        // The row's sum stands above the loop over columns, and only the outlined value reads it.
        let (kept, normal) = outlined(
            "for i in 0..4:
  for k in 0..16:
    w = load W[i, k]
    s <- add(s, w) over k
  for j in 0..8:
    x = load X[i, j]
    y = x * s
    z = exp(y)
    a = z + y
    out[i, j] = a",
            "v0",
        );
        assert!(normal.contains("v0 = acc0 * in1"), "{normal}");
        assert!(kept.starts_with("sub s_"), "{kept}");
        // The kernel keeps no loop over the reduce axis: the sum left with its one reader.
        let kernel = kept.split("\nfor ").last().unwrap();
        assert!(!kernel.contains(" <- add("), "{kept}");
    }

    #[test]
    fn a_value_under_a_condition_or_read_while_it_folds_is_no_subroutine() {
        let guarded = body(
            "for i in 0..4:
  x = load X[i]
  if x:
    y = exp(x)
    out[i] = y",
        );
        assert!(
            outline_value(&guarded, Name::from("y"), &[], &[])
                .unwrap()
                .is_none()
        );
        let absent = outline_value(&guarded, Name::from("nothing"), &[], &[]).unwrap();
        assert!(absent.is_none());
    }

    #[test]
    fn a_call_the_value_reads_stays_a_call_of_the_subroutine() {
        let given = body(
            "sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  w = load W[t, i]
  v = old * w
for t in 0..4:
  for i in 0..8:
    v = call walk[W, start](t, i)
    y = exp(v)
    a = y + 1.0
    b = y * a
    out[t, i] = b",
        );
        let normal = written_out(&given).unwrap();
        let value = normal
            .iter_stmts()
            .iter()
            .find_map(|stmt| match &**stmt {
                Statement::Assign(a) if a.value.text().starts_with("exp(") => Some(a.name),
                _ => None,
            })
            .unwrap();
        let (kept, target) = outline_value(&normal, value, &[], &[]).unwrap().unwrap();
        // The recurrence is called from the subroutine alone.
        assert!(
            target
                .body
                .iter_stmts()
                .iter()
                .any(|stmt| matches!(**stmt, Statement::Call(_)))
        );
        assert_eq!(text(&kept).matches("call s_").count(), 2, "{}", text(&kept));
    }
}
