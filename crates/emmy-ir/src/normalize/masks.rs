//! Where a kernel reads what it computes itself, wherever it uses what it reads.
//!
//! A step under a mask reads its operands at `mask ? i : 0`: the choice keeps the index inside the buffer where the
//! mask fails, and what is read there is used by nothing. The written body keeps that choice. A reader that asks which
//! cells a read is of (which a block can own, which a sum folds over) asks it of the reads that are used, so it reads
//! the kernel with each index as its use has it: `i`.
//!
//! A choice under a test is read the same way: a side no use of it takes is gone, and what it alone reads is unread. A
//! test of it loses the choices every use of it decides.
//!
//! The tests a value is used under are those of the choices between it and a store. An index loses a choice where every
//! use of the value read says which side it takes, by the decision of whole-number sums ([`presburger`]), and where the
//! index is a cell of the buffer at every trip of the loops around, since the read still runs where nothing uses it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::simplify::types_kept;
use super::{inner_ctx, with_bodies};
use crate::Name;
use crate::body::{Body, free_names, unique};
use crate::elementwise::Operation;
use crate::expr::{Expr, Expression, LitType, Num, SimplifyCtx, presburger};
use crate::field::Exprs;
use crate::statement::*;

/// The loops around a statement, each by the number it is met at: two loops of one name are two coordinates.
type Around = HashMap<Name, usize>;

/// A test, and the coordinates it reads.
type Test = (Expression, Vec<(Name, usize)>);

/// The tests one use of a value stands under: those that hold there and those that fail.
#[derive(Clone, Default, PartialEq)]
struct Use {
    hold: Vec<Test>,
    fail: Vec<Test>,
}

/// More uses of one value than this are read as one under no test.
const USES: usize = 64;

/// `body` with each load of a buffer it stores at the index it has wherever the value read is used, and each choice
/// without the sides no use of it takes, its tests as they read there.
pub fn read_where_used(body: &Body) -> Body {
    let mut extents = Extents::new();
    stored(body, &HashMap::new(), &mut extents);
    // Nests stand side by side with names of their own: each is read alone, and what another reads of it is used
    // under no test.
    let read: Vec<Vec<Name>> = body.stmts().iter().map(|stmt| free_names(stmt)).collect();
    let nests = body.stmts().iter().enumerate().map(|(at, stmt)| {
        let others = read.iter().enumerate().filter(|(other, _)| *other != at);
        let others = others.flat_map(|(_, names)| names.iter().copied());
        nest(&body.rebuilt(vec![stmt.clone()]), others, &extents)
    });
    types_kept(
        body,
        body.rebuilt(nests.flat_map(|nest| nest.stmts().to_vec()).collect()),
    )
}

/// [`read_where_used`] of one nest, whose values `others` are read behind it.
fn nest(body: &Body, others: impl Iterator<Item = Name>, extents: &Extents) -> Body {
    let mut found = Found::default();
    found.read(body, &Around::new(), &[], &mut 0);
    let mut uses: HashMap<Name, Vec<Use>> =
        others.map(|name| (name, vec![Use::default()])).collect();
    // A name is read ahead of its definition where a loop carries it, so the uses are read until none is new.
    while found.reads.iter().fold(false, |new, read| {
        let given: Vec<Use> = match read.gives.is_empty() {
            true => vec![Use::default()],
            false => {
                let given = read.gives.iter().filter_map(|name| uses.get(name));
                given.flatten().cloned().collect()
            }
        };
        let held = uses.entry(read.name).or_default();
        given.into_iter().fold(new, |new, mut each| {
            let apart = |test: &Test| !test.1.iter().any(|(_, met)| read.over.contains(met));
            each.hold.retain(apart);
            each.fail.retain(apart);
            each.hold.extend(read.under.hold.iter().cloned());
            each.fail.extend(read.under.fail.iter().cloned());
            if held.contains(&each) || held.contains(&Use::default()) {
                return new;
            }
            if held.len() == USES || each == Use::default() {
                *held = vec![Use::default()];
            } else {
                held.push(each);
            }
            true
        })
    }) {}
    let reader = Reader {
        defined: found.defined,
        uses,
        extents,
    };
    reader.body(body, &Around::new(), &SimplifyCtx::empty(), &mut 0)
}

/// The extents of the buffers a kernel stores: of the loop each place of a store's index is, where it is one.
type Extents = HashMap<Name, Vec<Option<Expression>>>;

fn stored(body: &Body, around: &HashMap<Name, Expression>, extents: &mut Extents) {
    for stmt in body.stmts() {
        if let Statement::Write(write) = &**stmt {
            let index = write.index.iter();
            let read = index.map(|at| around.get(at.as_var()?).cloned());
            extents.insert(write.output, read.collect());
        }
        let mut inner = around.clone();
        let bound = stmt.bound_axes();
        inner.extend((bound.iter()).map(|axis| (axis.name, axis.extent.expression.clone())));
        for child in stmt.nested() {
            stored(&child, &inner, extents);
        }
    }
}

/// One read of a value: by a statement that gives `gives`, or by a store or a loop, which give nothing. A fold gives at
/// each trip of the loops `over` what it read at every trip ahead of it, so a test on one of them says nothing of the
/// read.
struct Read {
    name: Name,
    gives: Vec<Name>,
    under: Use,
    over: Vec<usize>,
}

/// The reads of a nest and the names it defines.
#[derive(Default)]
struct Found {
    reads: Vec<Read>,
    defined: HashSet<Name>,
}

impl Found {
    /// `folding` are the loops around that a fold here goes on through: out to the first that seeds what it folds.
    fn read(&mut self, body: &Body, around: &Around, folding: &[usize], met: &mut usize) {
        for stmt in body.stmts() {
            self.defined.extend(stmt.defines());
            let mut read = |names: Vec<Name>, under: Use| {
                self.reads.extend(names.into_iter().map(|name| Read {
                    name,
                    gives: stmt.defines(),
                    under: under.clone(),
                    over: match &**stmt {
                        Statement::Accum(_) => folding.to_vec(),
                        _ => Vec::new(),
                    },
                }))
            };
            if let Statement::Select(select) = &**stmt {
                let mut under = Use::default();
                for branch in select.branches.iter() {
                    read(branch.select.free_vars(), Use::default());
                    let tests = conjuncts(&branch.select);
                    let tests = tests.iter().map(|test| of(test, around));
                    let held = under.hold.len();
                    under.hold.extend(tests);
                    read(vec![branch.value], under.clone());
                    under.hold.truncate(held);
                    under.fail.push(of(&branch.select, around));
                }
            } else {
                let mut names = stmt.deps();
                names.extend(stmt.expressions().iter().flat_map(Expression::free_vars));
                if let Statement::Write(write) = &**stmt {
                    names.extend(write.values.iter().copied());
                }
                read(unique(names), Use::default());
            }
            let inner = inside(stmt, around, met);
            let mut folding = match &**stmt {
                Statement::Loop(l) if l.seed => Vec::new(),
                _ => folding.to_vec(),
            };
            for axis in stmt.bound_axes() {
                folding.push(inner[&axis.name]);
            }
            for child in stmt.nested() {
                self.read(&child, &inner, &folding, met);
            }
        }
    }
}

/// `around` inside `stmt`.
fn inside(stmt: &Statement, around: &Around, met: &mut usize) -> Around {
    let mut inner = around.clone();
    for axis in stmt.bound_axes() {
        *met += 1;
        inner.insert(axis.name, *met);
    }
    inner
}

fn of(test: &Expression, around: &Around) -> Test {
    let read = test.free_vars().into_iter();
    let read = read.filter_map(|name| Some((name, *around.get(&name)?)));
    (test.clone(), read.collect())
}

/// The tests `test` joins with `&&`.
fn conjuncts(test: &Expression) -> Vec<Expression> {
    match test.operation() {
        Some((Operation::LogicalAnd, [one, other])) => [conjuncts(one), conjuncts(other)].concat(),
        _ => vec![test.clone()],
    }
}

struct Reader<'a> {
    defined: HashSet<Name>,
    uses: HashMap<Name, Vec<Use>>,
    extents: &'a Extents,
}

impl Reader<'_> {
    fn body(&self, body: &Body, around: &Around, ctx: &SimplifyCtx, met: &mut usize) -> Body {
        let stmts = body.stmts().iter().map(|stmt| {
            let nested = stmt.nested();
            if !nested.is_empty() {
                let (around, ctx) = (inside(stmt, around, met), inner_ctx(ctx, stmt));
                let bodies = nested
                    .iter()
                    .map(|child| self.body(child, &around, &ctx, met));
                return with_bodies(stmt, bodies.collect());
            }
            match &**stmt {
                Statement::Load(load) if load.names.len() == 1 => {
                    let Some(extents) = self.extents.get(&load.input) else {
                        return stmt.clone();
                    };
                    match self.index(load.names[0], &load.index, extents, around, ctx) {
                        Some(index) => Arc::new(Statement::Load(Load {
                            index,
                            ..load.clone()
                        })),
                        None => stmt.clone(),
                    }
                }
                Statement::Select(choice) => match self.choice(choice, around, ctx) {
                    Some(choice) => Arc::new(Statement::Select(choice)),
                    None => stmt.clone(),
                },
                _ => stmt.clone(),
            }
        });
        body.rebuilt(stmts.collect())
    }

    /// `index`, what `name` is read at, as every use of it has it. `None` where that is `index`.
    fn index(
        &self,
        name: Name,
        index: &[Expression],
        extents: &[Option<Expression>],
        around: &Around,
        ctx: &SimplifyCtx,
    ) -> Option<Exprs> {
        let uses = self.live(name, around, ctx)?;
        let read: Vec<Expression> = (index.iter().enumerate())
            .map(|(at, entry)| {
                let Some(first) = agreed(&uses, entry, ctx) else {
                    return entry.clone();
                };
                let within = || {
                    let extent = extents.get(at).and_then(Option::as_ref)?;
                    let below =
                        Expression::binary(Operation::Less, first.clone(), Expression::int(0));
                    let past =
                        Expression::binary(Operation::LessEqual, extent.clone(), first.clone());
                    let out = Expression::binary(Operation::LogicalOr, below, past);
                    presburger::somewhere(&out, &[], ctx).map(|out| !out)
                };
                match first != *entry && within() == Some(true) {
                    true => first,
                    false => entry.clone(),
                }
            })
            .collect();
        (read != index).then(|| read.into())
    }

    /// `choice` without the sides no use of it takes, each test as every use of it has it. `None` where that is `choice`.
    fn choice(&self, choice: &Select, around: &Around, ctx: &SimplifyCtx) -> Option<Select> {
        let uses = self.live(choice.name, around, ctx)?;
        let mut kept: Vec<SelectBranch> = Vec::new();
        let mut ahead: Vec<Expression> = Vec::new();
        for branch in choice.branches.iter() {
            if (uses.iter()).any(|each| each.meets(&branch.select, &ahead, ctx) != Some(false)) {
                let select = agreed(&uses, &branch.select, ctx);
                kept.push(SelectBranch {
                    select: select.unwrap_or_else(|| branch.select.clone()),
                    ..branch.clone()
                });
            }
            ahead.push(branch.select.clone());
        }
        if kept[..] == choice.branches[..] {
            return None;
        }
        // Wherever the value is used and no side ahead is taken, the last is.
        kept.last_mut()?.select = whole();
        Some(Select {
            name: choice.name,
            branches: kept.into(),
        })
    }

    /// The uses of `name`, read where `around` are the loops, that some trip makes. `None` where there is none.
    fn live(&self, name: Name, around: &Around, ctx: &SimplifyCtx) -> Option<Vec<Use>> {
        let told = self.uses.get(&name)?.iter().map(|each| Use {
            hold: self.told(&each.hold, around),
            fail: self.told(&each.fail, around),
        });
        let live = told.filter(|each| each.meets(&whole(), &[], ctx) != Some(false));
        Some(live.collect()).filter(|live: &Vec<Use>| !live.is_empty())
    }

    /// The tests of `tests` that say the same where `around` are the loops: each reads coordinates of theirs, and no
    /// value the kernel computes.
    fn told(&self, tests: &[Test], around: &Around) -> Vec<Test> {
        let own = |(test, read): &&Test| {
            read.iter().all(|(name, met)| around.get(name) == Some(met))
                && !(test.free_vars().iter()).any(|name| self.defined.contains(name))
        };
        tests.iter().filter(own).cloned().collect()
    }
}

/// `e` as every one of `uses` has it, `None` where two have it apart.
fn agreed(uses: &[Use], e: &Expression, ctx: &SimplifyCtx) -> Option<Expression> {
    let mut taken = uses.iter().map(|each| each.taken(e, ctx));
    let first = taken.next()?;
    taken.all(|each| each == first).then_some(first)
}

fn whole() -> Expression {
    Expression::literal(Num::Bool(true), LitType::Bool)
}

impl Use {
    /// Whether some trip makes this use where `test` holds and each of `failed` fails; `None` where that is not told.
    fn meets(&self, test: &Expression, failed: &[Expression], ctx: &SimplifyCtx) -> Option<bool> {
        let hold = (self.hold.iter()).fold(test.clone(), |all, (test, _)| {
            Expression::binary(Operation::LogicalAnd, all, test.clone())
        });
        let own = self.fail.iter().map(|(test, _)| test);
        let failed: Vec<Expression> = own.chain(failed).cloned().collect();
        presburger::somewhere(&hold, &failed, ctx)
    }

    /// `e` with each choice in it whose test this use decides the side it takes.
    fn taken(&self, e: &Expression, ctx: &SimplifyCtx) -> Expression {
        if let Expr::Ternary(test, one, other) = &**e {
            if self.meets(test, &[], ctx) == Some(false) {
                return self.taken(other, ctx);
            }
            if self.meets(&whole(), std::slice::from_ref(test), ctx) == Some(false) {
                return self.taken(one, ctx);
            }
        }
        e.map_children(&mut |child| self.taken(child, ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::{body, text};

    fn read(given: &str) -> String {
        text(&read_where_used(&body(given)))
    }

    /// A step of a state over two batches: row `s + 1` left of its diagonal is new.
    const STEP: &str = "for s in 0..7:
  for b in 0..2:
    for i in 0..8:
      for j in 0..8:
        for k in 0..8:
          x = load S[s - 1, i == s + 1 && j < s + 1 ? b : 0, k, j]
          t <- add(t, x) over k
        old = load S[s - 1, b, i, j]
        v = select:
          t when i == s + 1 && j < s + 1
          old when true
        S[s, b, i, j] = v
";

    #[test]
    fn a_read_only_its_mask_uses_is_at_the_side_the_mask_takes() {
        let seen = read(STEP);
        assert!(seen.contains("load S[s - 1, b, k, j]"), "{seen}");
    }

    #[test]
    fn a_read_used_past_its_mask_keeps_its_choice() {
        let given = STEP.replace("        old =", "        O[s, b, i, j] = t\n        old =");
        let seen = read(&given);
        assert!(!seen.contains("load S[s - 1, b, k, j]"), "{seen}");
    }

    #[test]
    fn a_read_that_would_leave_the_buffer_keeps_its_choice() {
        let given = STEP.replace("? b : 0", "? b - i + s + 1 : 0");
        let seen = read(&given);
        assert!(seen.contains(" ? "), "{seen}");
    }

    #[test]
    fn a_test_over_another_loop_of_the_same_name_says_nothing() {
        // The sum is taken under one loop `i` and used under another.
        let seen = read(
            "for s in 0..7:
  for i in 0..8:
    x = load S[s - 1, i == s + 1 ? i : 0]
    t <- add(t, x) over i
  for i in 0..8:
    old = load S[s - 1, i]
    v = select:
      t when i == s + 1
      old when true
    S[s, i] = v
",
        );
        assert!(seen.contains(" ? "), "{seen}");
    }

    #[test]
    fn a_running_sum_used_at_one_trip_reads_every_trip_ahead_of_it() {
        let seen = read(
            "for s in 0..7:
  for i in 0..8:
    x = load S[s - 1, i == s + 1 ? i : 0]
    t <- add(t, x) over i
    old = load S[s - 1, i]
    v = select:
      t when i == s + 1
      old when true
    S[s, i] = v
",
        );
        assert!(seen.contains(" ? "), "{seen}");
    }

    #[test]
    fn a_name_of_another_nest_is_another_value() {
        let other = "for i in 0..8:\n  t = load A[i]\n  O[i] = t\n";
        let seen = read(&format!("{STEP}{other}"));
        assert!(seen.contains("load S[s - 1, b, k, j]"), "{seen}");
    }

    #[test]
    fn a_side_no_use_takes_is_gone() {
        let seen = read(
            "for i in 0..8:
  a = load A[i]
  b = load B[i]
  inner = select:
    a when i < 4
    b when true
  v = select:
    inner when i == 2
    b when true
  O[i] = v
",
        );
        assert!(
            seen.contains("inner = select:\n    a when true\n"),
            "{seen}"
        );
    }

    #[test]
    fn a_choice_inside_the_test_of_another_is_read_too() {
        let seen = read(
            "for s in 0..5:
  for b in 0..2:
    for i in 0..8:
      for j in 0..8:
        x = load S[s - 1, b, s + 2, (s + 2 == i ? j : 0) < s + 2 ? s + 2 == i ? j : 0 : 0]
        own = load S[s - 1, b, s + 2, s + 2 == i ? j : 0]
        row = select:
          x when (s + 2 == i ? j : 0) < s + 2
          own when true
        old = load S[s - 1, b, i, j]
        v = select:
          row when s + 2 == i
          old when true
        S[s, b, i, j] = v
",
        );
        assert!(!seen.contains(" ? "), "{seen}");
        assert!(seen.contains("x when j < s + 2"), "{seen}");
    }
}
