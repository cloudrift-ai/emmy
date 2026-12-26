//! A test a select already implies is dropped from an index.
//!
//! A lowering guards an index by the test of the branch it feeds (`p ? i : 0`), so a read no branch takes stays inside
//! its buffer. Where every reader of the value read there stands under a branch that says `p`, the index is `i`: the
//! index of a load and the cell of a `recur`, and no other expression. The read then stands at `i` at every point and
//! not only where `p` holds, so it does only where `i` is proved inside ([`Reads::between`],
//! [`Reads::in_its_loop`]).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::subroutines::{RETURN, is_store};
use super::{inner_ctx, with_bodies};
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, ExprClass, Expression, LitType, Num, SimplifyCtx};
use crate::field::Exprs;
use crate::statement::*;
use crate::{Name, Result};

/// A test, and whether it holds or fails.
type Told = (Expression, bool);

/// What the readers of a body's values say, met from the last statement to the first: a value's readers ahead of it.
#[derive(Default)]
struct Reads {
    /// What each value met so far is read under: the tests that say one thing at all its readers.
    under: HashMap<Name, Vec<Told>>,
    /// The values a statement ahead of their own reads: a fold read while it runs.
    running: HashSet<Name>,
    /// The parameters of the subroutine the body stores, in order.
    parameters: Vec<Name>,
    /// Whether that subroutine may be a recurrence, whose step reads it: a value of a step reads another one.
    recurs: bool,
}

/// `body` with each test of an index that every reader of the value read there implies dropped from it.
pub(crate) fn implied_guards_dropped(body: &Body) -> Result<Body> {
    let stmts = body.iter_stmts();
    let guarded = |stmt: &Arc<Statement>| match &**stmt {
        Statement::Load(Load { index, .. }) | Statement::Recur(Recur { args: index, .. }) => {
            (index.iter()).any(|at| at.subterms().iter().any(|e| e.choice().is_some()))
        }
        _ => false,
    };
    if !stmts.iter().any(guarded) {
        return Ok(body.clone());
    }
    let (mut reads, mut later) = (Reads::default(), HashSet::new());
    for stmt in stmts.iter().rev() {
        (reads.running).extend(stmt.deps().into_iter().filter(|name| later.contains(name)));
        later.extend(stmt.defines());
        if let Statement::Write(write) = &**stmt
            && is_store(&write.output)
        {
            let cells = write.index.iter().filter_map(Expression::as_var);
            reads.parameters = cells.copied().collect();
            reads.recurs = write.output == Name::from(RETURN);
        }
    }
    reads.scope(body, &SimplifyCtx::empty(), true)
}

/// `index` with each choice whose test `held` decides the side it takes, `under` the ranges where that is so.
fn read_under(index: &Expression, held: &[Told], under: &SimplifyCtx) -> Result<Expression> {
    fn known(test: &Expression, held: &[Told]) -> Expression {
        match held.iter().find(|(told, _)| told == test) {
            Some((_, holds)) => Expression::literal(Num::Bool(*holds), LitType::Bool),
            None => test.map_children(&mut |part| known(part, held)),
        }
    }
    if let Some((test, [one, other])) = index.choice() {
        let test = known(test, held).simplify_as(under, ExprClass::Value)?;
        if test.as_literal().is_some() {
            return read_under(if test.is_truthy() { one } else { other }, held, under);
        }
    }
    let parts: Result<Vec<Expression>> = (index.children().iter())
        .map(|part| read_under(part, held, under))
        .collect();
    index.with_children(parts?)
}

/// `index` with each entry read where the tests are as `held` says, as far as `inside` proves the entry it then is:
/// asked of its place, of the entry as it is given and of the entry as it is read.
fn plain(
    index: &Exprs,
    held: &[Told],
    ctx: &SimplifyCtx,
    inside: &dyn Fn(usize, &Expression, &Expression) -> bool,
) -> Result<Exprs> {
    let under = (held.iter()).fold(ctx.clone(), |under, (test, holds)| {
        under.assuming(test, *holds).unwrap_or(under)
    });
    let mut out = index.to_vec();
    for (at, given) in index.iter().enumerate() {
        let plain = read_under(given, held, &under)?;
        if plain != *given && inside(at, given, &plain.simplify(ctx)?) {
            out[at] = plain.simplify(ctx)?;
        }
    }
    Ok(out.into())
}

impl Reads {
    /// One more reader of `name`, where the tests are as `held` says.
    fn meet(&mut self, name: Name, held: &[Told]) {
        let met = self.under.entry(name).or_insert_with(|| held.to_vec());
        met.retain(|test| held.contains(test));
    }

    /// `body` under the ranges `ctx`; `every` says it runs at every point of them.
    fn scope(&mut self, body: &Body, ctx: &SimplifyCtx, every: bool) -> Result<Body> {
        let mut out = Vec::with_capacity(body.len());
        for stmt in body.stmts().iter().rev() {
            // The tests of the coordinates around the value. An axis a fold folds is another one to its readers.
            let folded: &[Name] = match &**stmt {
                Statement::Accum(accum) => &accum.axes,
                _ => &[],
            };
            let around = |name: &Name| ctx.ranges.contains_key(name) && !folded.contains(name);
            let mut held = (stmt.defines().first())
                .filter(|name| !self.running.contains(name))
                .and_then(|name| self.under.get(name).cloned())
                .unwrap_or_default();
            held.retain(|(test, _)| test.free_vars().iter().all(around));
            match &**stmt {
                Statement::Select(select) => {
                    let mut left = held.clone();
                    for branch in select.branches.iter() {
                        let own = branch.select.chain(Operation::LogicalAnd).into_iter();
                        let own: Vec<Told> = own.map(|test| (test, true)).collect();
                        self.meet(branch.value, &[&left[..], &own].concat());
                        left.push((branch.select.clone(), false));
                        (branch.select.free_vars().into_iter())
                            .for_each(|name| self.meet(name, &held));
                    }
                }
                Statement::Assign(_) | Statement::Let(_) | Statement::Accum(_) => {
                    (stmt.deps().into_iter()).for_each(|name| self.meet(name, &held));
                }
                // A read of memory runs whoever reads its value, and so does what a loop or a store reads.
                _ => (stmt.deps().into_iter()).for_each(|name| self.meet(name, &[])),
            }
            out.push(match &**stmt {
                Statement::Load(load) if load.names.len() == 1 => {
                    let index = plain(&load.index, &held, ctx, &|_, held, plain| {
                        every && self.between(held, plain, ctx)
                    })?;
                    let load = load.clone();
                    Arc::new(Statement::Load(Load { index, ..load }))
                }
                Statement::Recur(recur) => {
                    let args = plain(&recur.args, &held, ctx, &|at, _, plain| {
                        self.in_its_loop(&recur.args, at, plain, ctx)
                    })?;
                    let name = recur.name;
                    Arc::new(Statement::Recur(Recur { name, args }))
                }
                _ => {
                    // A loop over a part of its axis, and the body of a condition, run at some points alone.
                    let whole = matches!(&**stmt, Statement::Loop(l) if l.range.is_none());
                    let inner = inner_ctx(ctx, stmt);
                    let mut bodies = stmt.nested();
                    for child in bodies.iter_mut().rev() {
                        *child = self.scope(child, &inner, every && whole)?;
                    }
                    with_bodies(stmt, bodies)
                }
            });
        }
        out.reverse();
        Ok(body.rebuilt(out))
    }

    /// Whether `plain` is inside the buffer a load that runs at every point of `ctx` reads at `held`. Nothing says the
    /// buffer's shape but its loads, which read inside it: what lies between two places `held` takes is inside too, and
    /// `held` takes both ends of its exact range. No caller is known to read a subroutine at every cell, so an index
    /// that reads a parameter is not known to take them.
    fn between(&self, held: &Expression, plain: &Expression, ctx: &SimplifyCtx) -> bool {
        let called = (held.free_vars().iter()).any(|name| self.parameters.contains(name));
        let (taken, reach) = (held.exact_range(ctx), plain.range(ctx));
        !called
            && (taken.zip(reach))
                .is_some_and(|(taken, reach)| taken.lo <= reach.lo && reach.hi <= taken.hi)
    }

    /// Whether `plain`, the entry `at` of the arguments `args` of a `recur`, is inside the loop of its parameter. The
    /// step it is read at is stated with no test: a test there may be what holds it below the step that reads it.
    fn in_its_loop(&self, args: &Exprs, at: usize, plain: &Expression, ctx: &SimplifyCtx) -> bool {
        // The body's own subroutine is the recurrence read where the read stands a number of steps back of it.
        let back = |step: &Name| {
            let gap = Affine::difference(&args[0], &Expression::var(step), &|_| true);
            gap.is_some_and(|gap| gap.terms.is_empty() && gap.constant < 0)
        };
        let own = self.recurs
            && self.parameters.len() == args.len()
            && self.parameters.first().is_some_and(back);
        let parameter = self.parameters.get(at).filter(|_| own);
        let cells = parameter.filter(|name| ctx.takes_its_range(name));
        (cells
            .and_then(|name| ctx.ranges.get(name))
            .zip(plain.range(ctx)))
        .is_some_and(|(cells, reach)| cells.lo <= reach.lo && reach.hi <= cells.hi)
    }
}

#[cfg(test)]
mod tests {
    use super::implied_guards_dropped;
    use crate::normalize::testing::*;

    /// The line of `kernel` that holds `marker`, once the step has read it.
    fn read(kernel: &str, marker: &str) -> String {
        let read = text(&implied_guards_dropped(&body(kernel)).unwrap());
        let line = read.lines().find(|line| line.contains(marker));
        line.unwrap_or_else(|| panic!("{read}")).trim().to_string()
    }

    /// A kernel whose load `y` of `a` at `entry` is read by `v` under `test`, with `more` after it.
    fn guarded(entry: &str, test: &str, more: &str) -> String {
        format!(
            "for b in 0..3:
  for i in 0..4:
    x = load c[b, i]
    y = load a[{entry}, 2]
    v = select:
      y when {test}
      x when true
    out[b, i] = v{more}"
        )
    }

    /// A recurrence whose step reads itself at `args`, the value a branch taken under `t + 1 == i` reads.
    fn stepped(args: &str) -> String {
        format!(
            "for t in 0..3:
  for b in 0..2:
    for i in 0..4:
      n = recur({args})
      m = exp(n)
      k = recur(t - 1, b, i)
      v = select:
        m when t + 1 == i
        k when true
      _return[t, b, i] = v"
        )
    }

    #[test]
    fn a_test_every_reader_implies_is_dropped() {
        for (entry, test) in [
            ("i == 2 ? b : 0", "i == 2"),
            ("i == 2 ? b : 0", "i == 2 && b < 2"),
            ("i < 3 ? b : 0", "i < 2"),
            ("i == 2 ? 0 : b", "i < 2"),
        ] {
            let kernel = guarded(entry, test, "");
            assert_eq!(read(&kernel, "load a"), "y = load a[b, 2]", "{kernel}");
        }
        // The last branch is taken where the test ahead of it fails.
        let last = guarded("b", "i == 3", "").replace("c[b, i]", "c[i < 3 ? b : 0, i]");
        assert_eq!(read(&last, "load c"), "x = load c[b, i]");
        let step = stepped("t - 1, t + 1 == i ? b : 0, 0");
        assert_eq!(read(&step, "n = "), "n = recur(t - 1, b, 0)");
    }

    /// A value a fold reads is read where the fold is.
    #[test]
    fn a_test_the_readers_of_a_fold_imply_is_dropped_inside_it() {
        let kernel = |more: &str, test: &str| {
            format!(
                "for b in 0..3:
  for i in 0..4:
    for k in 0..4:
      y = load a[{test} ? b : 0, k]{more}
      s <- add(s, y) over k
    x = load c[b, i]
    v = select:
      s when i == 2
      x when true
    out[b, i] = v"
            )
        };
        let kept = "y = load a[i == 2 ? b : 0, k]";
        assert_eq!(read(&kernel("", "i == 2"), "load a"), "y = load a[b, k]");
        let running = "\n      r = s * y\n      run[b, i, k] = r";
        assert_eq!(read(&kernel(running, "i == 2"), "load a"), kept);
        // The axis a fold folds is another one to its readers, whatever it is called.
        let other = "for i in 0..4:
  for b in 0..3:
    y = load a[i, b == 2 ? b : 0]
    s <- add(s, y) over b
  for b in 0..3:
    x = load c[i, b]
    v = select:
      s when b == 2
      x when true
    out[i, b] = v";
        assert_eq!(read(other, "load a"), "y = load a[i, b == 2 ? b : 0]");
    }

    #[test]
    fn a_test_a_reader_does_not_imply_stays() {
        let entry = "i == 2 ? b : 0";
        let kept = "y = load a[i == 2 ? b : 0, 2]";
        for kernel in [
            guarded(entry, "i < 3", ""),
            guarded(entry, "b == 2", ""),
            // A reader outside the branch.
            guarded(entry, "i == 2", "\n    other[b, i] = y"),
            // A reader that is the place of another read.
            guarded(entry, "i == 2", "\n    z = load d[y]\n    other[b, i] = z"),
        ] {
            assert_eq!(read(&kernel, "load a"), kept, "{kernel}");
        }
    }

    #[test]
    fn a_test_that_holds_a_load_inside_its_buffer_stays() {
        let kept = |kernel: &str, line: &str| assert_eq!(read(kernel, "load a"), line, "{kernel}");
        // `i + 1` is 4 at the last `i`, and no guarded place is past 2.
        let past = guarded("i < 2 ? i + 1 : 0", "i < 2", "");
        kept(&past, "y = load a[i < 2 ? i + 1 : 0, 2]");
        // A load in a part of a loop, or under a condition, is not known to read every place its index takes.
        let guard = "y = load a[i == 2 ? b : 0, 2]";
        let whole = guarded("i == 2 ? b : 0", "i == 2", "");
        kept(&whole.replace("i in 0..4", "i in 0..b of 4"), guard);
        let under = "for b in 0..3:
  for i in 0..4:
    if b < 1:
      y = load a[i == 2 ? b : 0, 2]
      v = select:
        y when i == 2
        b when true
      out[b, i] = v";
        kept(under, guard);
        // No caller is known to read a subroutine at every cell.
        kept(&whole.replace("out[", "_return["), guard);
        // A symbolic loop has no last place.
        kept(&whole.replace("b in 0..3", "b in 0..n"), guard);
    }

    #[test]
    fn a_test_that_holds_a_read_of_a_recurrence_inside_stays() {
        for args in [
            // `i` runs past the two cells of `b`. A step under a test may not be back of the one that reads it.
            "t - 1, t + 1 == i ? i : 0, 0",
            "t + 1 == i ? t - 1 : t - 2, b, 0",
            "t + 1 == i ? i : t - 1, b, 0",
        ] {
            let step = stepped(args);
            assert_eq!(read(&step, "n = "), format!("n = recur({args})"));
        }
        // A value of a step reads another recurrence, whose cells its own parameters do not say.
        let value = stepped("t - 1, t + 1 == i ? b : 0, 0").replace("_return", "_value");
        assert_eq!(
            read(&value, "n = "),
            "n = recur(t - 1, t + 1 == i ? b : 0, 0)"
        );
    }
}
