//! What a step does with the state it carries, read off the storing kernel of the state.
//!
//! A step stores every cell of its state. Of most it stores what was there a step back, so what it does is said by
//! the cells it changes: a test on the step and the cell, and the value it stores there. How many branches the
//! choice between the two has, and how each spells the cell it reads, says nothing: a branch keeps its cells where it
//! loads the state one step back and, wherever the branch is taken, at the cell stored. That is asked of the decision
//! of whole-number tests ([`presburger`]).
//!
//! From the cells a step changes follows which loads of the state still find its seed: those of a cell no step up to
//! the one they read changed.
//!
//! A question the decision does not answer is an error that names it ([`Error::NotTold`]), and never a no.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{extend_simplify_ctx, inner_ctx};
use crate::axis::Axis;
use crate::body::Body;
use crate::elementwise::Operation;
use crate::expr::{Affine, Expression, LitType, Num, SimplifyCtx, presburger};
use crate::statement::*;
use crate::{Error, Name, Result};

/// The cells a step stores `value` at: where `test` holds and every test of `failed` fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Changed {
    pub test: Expression,
    pub failed: Vec<Expression>,
    pub value: Name,
}

/// A store or a load of the state: the value stored or the name loaded, at its index, under the ranges around it.
struct Access {
    name: Name,
    index: Vec<Expression>,
    ctx: SimplifyCtx,
}

/// The statements of a kernel that its state is read off.
#[derive(Default)]
struct Found {
    stores: Vec<Access>,
    loads: Vec<Access>,
    selects: HashMap<Name, Arc<Statement>>,
    copies: HashMap<Name, Name>,
    axes: HashMap<Name, Arc<Axis>>,
    defined: HashSet<Name>,
}

impl Found {
    fn read(&mut self, body: &Body, state: Name, ctx: &SimplifyCtx) {
        for stmt in body.stmts() {
            self.defined.extend(stmt.defines());
            match &**stmt {
                Statement::Write(write) if write.output == state => self.stores.push(Access {
                    name: write.values[0],
                    index: write.index.to_vec(),
                    ctx: ctx.clone(),
                }),
                Statement::Load(load) if load.input == state => self.loads.push(Access {
                    name: load.names[0],
                    index: load.index.to_vec(),
                    ctx: ctx.clone(),
                }),
                Statement::Select(select) => {
                    self.selects.insert(select.name, stmt.clone());
                }
                Statement::Assign(assign) => {
                    let of = assign.value.as_var();
                    self.copies.extend(of.map(|of| (assign.name, *of)));
                }
                _ => {}
            }
            let bound = stmt.bound_axes();
            self.axes
                .extend(bound.iter().map(|axis| (axis.name, axis.clone())));
            let inner = inner_ctx(ctx, stmt);
            for child in stmt.nested() {
                self.read(&child, state, &inner);
            }
        }
    }

    /// The value `name` is, through the names it was copied to.
    fn copied(&self, mut name: Name) -> Name {
        while let Some(of) = self.copies.get(&name) {
            name = *of;
        }
        name
    }

    /// The store of a step, and the step. A store at a slot that is a number is the seed's, ahead of the first step.
    fn step(&self, state: Name) -> Result<(&Access, &Arc<Axis>)> {
        let steps: Vec<_> = (self.stores.iter())
            .filter(|store| {
                let slot = store.index.first().and_then(Expression::int_literal);
                slot.is_none()
            })
            .collect();
        let [store] = steps[..] else {
            return Err(untold(
                state,
                format!("{} stores of it name a step", steps.len()),
            ));
        };
        let slot = (store.index.first()).and_then(|at| Affine::of(at, &|_| true));
        let axis = slot.and_then(|slot| match &slot.terms.iter().collect::<Vec<_>>()[..] {
            [(name, 1)] => self.axes.get(name),
            _ => None,
        });
        Ok((
            store,
            axis.ok_or_else(|| untold(state, "its store names no loop as the step".into()))?,
        ))
    }
}

fn untold(state: Name, what: String) -> Error {
    Error::NotTold(format!("what a step does with {state}: {what}"))
}

/// The cells a step of `state` changes; every other cell it keeps as it was. `body` is a kernel that stores the state
/// in a buffer of that name, at the slot of the step and the cell, and loads it a slot back: launched once a step
/// (`stored_in_place`) or running its steps itself, with the seed in the first slot (`seeded`).
pub fn state_step(body: &Body, state: Name) -> Result<Vec<Changed>> {
    let mut found = Found::default();
    found.read(body, state, &SimplifyCtx::empty());
    changed_cells(&found, state)
}

fn changed_cells(found: &Found, state: Name) -> Result<Vec<Changed>> {
    let (store, _) = found.step(state)?;
    let whole = Expression::literal(Num::Bool(true), LitType::Bool);
    let branches = match found
        .selects
        .get(&found.copied(store.name))
        .map(|found| &**found)
    {
        Some(Statement::Select(select)) => (select.branches.iter())
            .map(|branch| (branch.select.clone(), branch.value))
            .collect(),
        _ => vec![(whole.clone(), store.name)],
    };
    let mut changed = Vec::new();
    let mut failed = Vec::new();
    for (test, value) in branches {
        let load = found
            .loads
            .iter()
            .find(|load| load.name == found.copied(value));
        let kept = match load {
            Some(load) => keeps(store, load, &test, &failed).ok_or_else(|| {
                untold(
                    state,
                    format!(
                        "whether it keeps the cells where {} is not decided",
                        test.text()
                    ),
                )
            })?,
            None => false,
        };
        if !kept {
            changed.push(Changed {
                test: test.clone(),
                failed: failed.clone(),
                value,
            });
        }
        failed.push(test);
    }
    Ok(changed)
}

/// The loads of `state` in `body` ([`state_step`]) that find its seed, by name.
pub fn seeded_loads(body: &Body, state: Name) -> Result<Vec<Name>> {
    let mut found = Found::default();
    found.read(body, state, &SimplifyCtx::empty());
    let (store, axis) = found.step(state)?;
    let changed = changed_cells(&found, state)?;
    let mut seeded = Vec::new();
    for load in &found.loads {
        let reached = changed_before(store, load, axis, &changed, &found).ok_or_else(|| {
            let at: Vec<String> = load.index.iter().map(Expression::text).collect();
            untold(
                state,
                format!(
                    "whether an earlier step changed the cell loaded at [{}] is not decided",
                    at.join(", ")
                ),
            )
        })?;
        if !reached {
            seeded.push(load.name);
        }
    }
    Ok(seeded)
}

/// Whether `load` finds, wherever `test` holds and each of `failed` fails, the cell `store` stores as it was a slot
/// back. `None` where that is not decided.
fn keeps(store: &Access, load: &Access, test: &Expression, failed: &[Expression]) -> Option<bool> {
    let back = Expression::binary(
        Operation::Subtract,
        store.index[0].clone(),
        Expression::int(1),
    );
    let before = std::iter::once(&back).chain(&store.index[1..]);
    if load.index.len() != store.index.len() {
        return Some(false);
    }
    let mut told = Some(true);
    for (cell, at) in before.zip(&load.index) {
        // An index is an integer whatever it reads.
        let gap = Affine::difference(at, cell, &|_| true);
        if gap.is_some_and(|gap| gap.constant == 0 && gap.terms.is_empty()) {
            continue;
        }
        let apart = Expression::binary(Operation::NotEqual, at.clone(), cell.clone());
        let apart = Expression::binary(Operation::LogicalAnd, test.clone(), apart);
        match presburger::somewhere(&apart, failed, &store.ctx) {
            Some(true) => return Some(false),
            Some(false) => {}
            None => told = None,
        }
    }
    told
}

/// Whether some step up to the one `load` reads may have changed the cell it reads. `None` where that is not decided.
fn changed_before(
    store: &Access,
    load: &Access,
    step: &Axis,
    changed: &[Changed],
    found: &Found,
) -> Option<bool> {
    let earlier = Name::from(format!("{}__earlier", step.name).as_str());
    let ctx = extend_simplify_ctx(&load.ctx, &Axis::new(&earlier, step.extent.clone(), None));
    let ran = Expression::binary(
        Operation::LessEqual,
        store.index[0].substitute(&HashMap::from([(step.name, Expression::var(&earlier))])),
        load.index[0].clone(),
    );
    let mut at: HashMap<Name, Expression> = (store.index.iter().zip(&load.index).skip(1))
        .filter_map(|(cell, at)| Some((*cell.as_var()?, at.clone())))
        .collect();
    at.insert(step.name, Expression::var(&earlier));
    let mut told = Some(false);
    for each in changed {
        // A test that reads more than the step and the cell may say another thing at another step.
        let own = |name: &Name| {
            at.contains_key(name)
                || !(found.defined.contains(name) || found.axes.contains_key(name))
        };
        let read = each.test.free_vars().iter().all(own);
        let there = match read {
            true => Expression::binary(
                Operation::LogicalAnd,
                each.test.substitute(&at),
                ran.clone(),
            ),
            false => ran.clone(),
        };
        match presburger::somewhere(&there, &[], &ctx) {
            Some(false) => {}
            Some(true) if read => return Some(true),
            _ => told = None,
        }
    }
    told
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::testing::body;

    /// A forward substitution over eight rows whose step stores `branches`, each `value when test` a line.
    fn step(branches: &str) -> Body {
        let lines: String = (branches.lines())
            .map(|line| format!("        {}\n", line.trim()))
            .collect();
        body(&format!(
            "for s in 0..7:
  for i in 0..8:
    for j in 0..8:
      f32 g = load G[s]
      for k in 0..s + 1 of 7:
        f32 c = load S[s - 1, s + 1, k]
        f32 x = load S[s - 1, k, j]
        p = c * x
        t <- add(t, p) over k
      f32 own = load S[s - 1, s + 1, j]
      new = t + own
      f32 old = load S[s - 1, i, j]
      v = select:
{lines}      stored = v
      S[s, i, j] = stored
"
        ))
    }

    fn changed(kernel: &Body) -> Vec<(String, usize, String)> {
        (state_step(kernel, Name::from("S")).unwrap().iter())
            .map(|each| (each.test.text(), each.failed.len(), each.value.to_string()))
            .collect()
    }

    fn seeded(kernel: &Body) -> Vec<Name> {
        seeded_loads(kernel, Name::from("S")).unwrap()
    }

    #[test]
    fn a_branch_that_reads_the_stored_cell_where_it_is_taken_keeps_it() {
        let two = changed(&step("new when i == s + 1 && j < s + 1\nold when true"));
        let three = step("new when i == s + 1 && j < s + 1\nown when i == s + 1\nold when true");
        assert_eq!(changed(&three), two);
        assert!(matches!(&two[..], [(_, 0, value)] if value == "new"));
    }

    #[test]
    fn a_branch_that_reads_another_cell_changes_the_one_it_stores() {
        let found = changed(&step(
            "new when i == s + 1 && j < s + 1\nown when i == s\nold when true",
        ));
        assert!(matches!(&found[..], [_, (_, 1, value)] if value == "own"));
    }

    #[test]
    fn a_kept_branch_ahead_leaves_the_rest_changed_where_it_fails() {
        let found = changed(&step("old when i != s + 1\nnew when true"));
        assert_eq!(found, [("true".to_string(), 1, "new".to_string())]);
    }

    #[test]
    fn a_load_of_a_row_no_step_reached_finds_the_seed() {
        // `c` and `own` read the row the step is about to define; `x` the rows above it, `old` any row.
        let found = step("new when i == s + 1\nold when true");
        assert_eq!(seeded(&found), [Name::from("c"), Name::from("own")]);
        // A step that changes its row's successor too reaches the row the next one reads.
        let found = step("new when i == s + 1\nnew when i == s + 2\nold when true");
        assert!(seeded(&found).is_empty());
        // A step that stores every cell leaves none of the seed.
        assert!(seeded(&step("new when true")).is_empty());
    }

    #[test]
    fn a_test_on_a_loaded_value_is_not_told() {
        // At another step the loaded value is another one, so where the earlier steps wrote is not known. Which cells
        // this step changes is.
        let gated = step("new when g < 1.0\nold when true");
        assert_eq!(changed(&gated).len(), 1);
        let error = seeded_loads(&gated, Name::from("S")).unwrap_err();
        assert!(matches!(&error, Error::NotTold(why) if why.contains("what a step does with S")));
    }

    #[test]
    fn a_kernel_that_runs_its_steps_holds_the_seed_in_the_first_slot() {
        // The slot of step `s` is `s + 1`, and the step loads slot `s`.
        let kernel = body(
            "for a in 0..8:
  f32 x = load X[a]
  S[0, a] = x
for s in 0..7:
  for i in 0..8:
    f32 above = load S[s, s]
    f32 own = load S[s, s + 1]
    new = above + own
    f32 old = load S[s, i]
    v = select:
      new when i == s + 1
      old when true
    S[s + 1, i] = v
for b in 0..8:
  f32 last = load S[7, b]
  O[b] = last
",
        );
        let (_, failed, value) = &changed(&kernel)[0];
        assert_eq!((failed, value.as_str()), (&0, "new"));
        assert_eq!(seeded(&kernel), [Name::from("own")]);
    }
}
