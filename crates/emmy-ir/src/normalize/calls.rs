//! Expanding a call: the body of the subroutine where the call stood, at the call's arguments.
//!
//! The step writes nothing but that. An expanded body's statements stand where the call stood, under names of their
//! own, and the steps of the normal form do the rest: placement moves each to the shallowest scope that binds what it
//! reads and keeps one of every equal value, so two calls that differ in a parameter a statement does not read share
//! it, and the merge of sibling reduce loops makes the loops of two calls over one axis one loop.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::{assign, canonical_subroutine, prepare_body};
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::SubroutineRef;
use crate::statement::{Call, Statement, StatementType};
use crate::{Error, Name, Result};

/// How many times a recurrence's body is expanded and formed again before the step gives up: forming a recurrence
/// reads its seed by a call where no earlier step defined the cell, which is one more call to expand.
const ROUNDS: usize = 8;

/// `body` with every call of a subroutine expanded: the subroutine's body at the call's arguments. A call of a
/// recurrence stays, since a value that reads itself has no body to expand into, and names the recurrence with the
/// calls of its own body expanded. The calls are placed first, so equal calls are one call and a subroutine is
/// expanded once per demand.
pub fn expand_calls(body: &Body) -> Result<Body> {
    if body.of_types(&[StatementType::Call]).is_empty() {
        return Ok(body.clone());
    }
    Expansion::default().body(&prepare_body(body)?)
}

/// One expansion: the subroutines met, by object, each with the calls of its own body expanded.
#[derive(Default)]
struct Expansion {
    done: HashMap<usize, Arc<Subroutine>>,
}

impl Expansion {
    /// `body` with its calls expanded, the names of each expanded body ones `body` does not hold.
    fn body(&mut self, body: &Body) -> Result<Body> {
        if body.of_types(&[StatementType::Call]).is_empty() {
            return Ok(body.clone());
        }
        let mut taken = names(body);
        body.try_map(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(vec![stmt.clone()]));
            };
            let target = self.subroutine(&call.target.0)?;
            if target.is_recurrence() {
                return Ok(Some(vec![if Arc::ptr_eq(&target, &call.target.0) {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Call(Call {
                        target: SubroutineRef(target),
                        ..call.clone()
                    }))
                }]));
            }
            Ok(Some(expanded(call, &target, &mut taken)))
        })
    }

    /// `sub` with the calls of its body expanded; a recurrence is formed again, and expanded again while forming
    /// it leaves a call.
    fn subroutine(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = Arc::as_ptr(sub) as usize;
        if let Some(known) = self.done.get(&key) {
            return Ok(known.clone());
        }
        let mut out = sub.clone();
        for round in 0.. {
            let body = self.body(&out.body)?;
            if body.ptr_eq(&out.body) {
                break;
            }
            if round == ROUNDS {
                return Err(Error::Value(format!(
                    "the recurrence {} still holds a call after {ROUNDS} expansions",
                    out.name
                )));
            }
            out = Subroutine::new(
                out.name,
                out.axes.clone(),
                body,
                out.result,
                out.seed.clone(),
            )?;
            if !out.is_recurrence() {
                break;
            }
            out = canonical_subroutine(&out)?;
        }
        self.done.insert(key, out.clone());
        Ok(out)
    }
}

/// The statements `call` expands into: the body of `target`, which holds no call but a recurrence's, under names
/// `taken` does not hold, its parameters the call's arguments, and the call's name bound to its result.
fn expanded(call: &Call, target: &Subroutine, taken: &mut HashSet<Name>) -> Vec<Arc<Statement>> {
    let rename: HashMap<Name, Name> = target
        .body
        .defined()
        .iter()
        .chain(target.body.axis_names())
        .map(|name| (*name, fresh(name, taken)))
        .collect();
    let at: HashMap<Name, Expression> = target
        .params()
        .into_iter()
        .zip(call.args.iter().cloned())
        .collect();
    let mut out: Vec<Arc<Statement>> = target
        .body
        .stmts()
        .iter()
        .map(|stmt| Statement::substitute(&Statement::rename(stmt, &rename), &at))
        .collect();
    let result = rename.get(&target.result).unwrap_or(&target.result);
    out.push(assign(&call.name, Expression::var(result), None));
    out
}

/// Every name `body` holds: the ones it defines, binds and reads, at any depth.
fn names(body: &Body) -> HashSet<Name> {
    let mut out: HashSet<Name> = body.axis_names().clone();
    body.walk(&mut |here| {
        let stmt = here.stmt();
        out.extend(stmt.defines());
        out.extend(stmt.deps());
        for expression in stmt.expressions() {
            out.extend(expression.free_vars());
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::expand_calls;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;
    use crate::statement::StatementType;

    const PROJECT: &str = "sub project(row in 0..3, col in 0..8) -> sum:
  for k in 0..16:
    xv = load x[row, k]
    wv = load weight[col, k]
    product = multiply(xv, wv)
    sum <- add(sum, product) over k
";

    /// Two calls in a loop nest whose row is spelled `k`, as the subroutine spells its reduce axis.
    fn two_calls(definitions: &str, left: &str, right: &str, offset: usize) -> String {
        format!(
            "{definitions}for k in 0..3:
  for c in 0..8:
    left = call {left}[x, weight](k, c)
    right = call {right}[x, weight](k, (c + {offset}) % 8)
    value = add(left, right)
    out[k, c] = value"
        )
    }

    fn expanded(given: &str) -> String {
        let out = normalize_body(&expand_calls(&body(given)).unwrap()).unwrap();
        assert!(out.of_types(&[StatementType::Call]).is_empty());
        text(&out)
    }

    #[test]
    fn two_calls_at_other_columns_share_what_the_column_does_not_reach() {
        let shifted = expanded(&two_calls(PROJECT, "project", "project", 4));
        // The row of `x` is read once for both columns, in one loop over the reduce axis the calls share.
        assert_eq!(shifted.matches("load x[").count(), 1, "{shifted}");
        assert_eq!(shifted.matches(" <- add(").count(), 2, "{shifted}");
        assert_eq!(shifted.matches("for ").count(), 3, "{shifted}");
        // The caller's `k` is its row, and the subroutine's `k` a loop of its own.
        assert!(shifted.contains("load x[a0, a2]"), "{shifted}");
        // Equal calls are one demand.
        let same = expanded(&two_calls(PROJECT, "project", "project", 0));
        assert_eq!(same.matches(" <- add(").count(), 1, "{same}");
    }

    #[test]
    fn two_subroutines_of_one_content_expand_as_one() {
        let twin = PROJECT.replace("sub project", "sub another");
        let both = format!("{PROJECT}{twin}");
        assert_eq!(
            expanded(&two_calls(&both, "project", "another", 0)),
            expanded(&two_calls(PROJECT, "project", "project", 0))
        );
    }

    #[test]
    fn a_call_inside_a_subroutine_is_expanded_with_it() {
        let wrapper = format!(
            "{PROJECT}sub wrapper(row in 0..3, col in 0..8) -> result:
  result = call project[x, weight](row, col)
"
        );
        assert_eq!(
            expanded(&two_calls(&wrapper, "wrapper", "wrapper", 4)),
            expanded(&two_calls(PROJECT, "project", "project", 4))
        );
    }

    #[test]
    fn an_argument_is_no_name_of_the_expanded_body() {
        // The argument `xv` is the caller's, and the subroutine binds an `xv` of its own.
        let out = expanded(&format!(
            "{PROJECT}for xv in 0..3:\n  result = call project[x, weight](xv, 0)\n  out[xv] = result"
        ));
        assert!(out.contains("load x[a0, a1]"), "{out}");
        assert!(out.contains("load weight[0, a1]"), "{out}");
    }

    #[test]
    fn a_body_that_stores_nothing_expands_too() {
        let out = expand_calls(&body(&format!(
            "{PROJECT}left = call project[x, weight](1, 2)\nvalue = exp(left)"
        )))
        .unwrap();
        assert!(out.of_types(&[StatementType::Call]).is_empty());
        assert_eq!(out.accums().len(), 1);
    }

    #[test]
    fn independent_reductions_of_two_subroutines_are_one_loop() {
        // The two reductions read no buffer in common: they walk one range and neither reads the other.
        let other = PROJECT
            .replace("sub project", "sub other")
            .replace("load x[", "load y[")
            .replace("load weight[", "load v[");
        let out = expanded(&format!(
            "{PROJECT}{other}for r in 0..3:
  for c in 0..8:
    left = call project[x, weight](r, c)
    right = call other[y, v](r, c)
    value = add(left, right)
    out[r, c] = value"
        ));
        assert_eq!(out.matches("for ").count(), 3, "{out}");
        assert_eq!(out.matches(" <- add(").count(), 2, "{out}");
    }

    #[test]
    fn a_call_of_a_recurrence_stays_and_the_calls_of_its_body_are_expanded() {
        let out = normalize_body(
            &expand_calls(&body(
                "sub scale(i in 0..8) -> s:
  for k in 0..4:
    w = load W[i, k]
    s <- add(s, w) over k
sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  by = call scale[W](i)
  v = old * by
for t in 0..4:
  for i in 0..8:
    v = call walk[W, start](t, i)
    out[t, i] = v",
            ))
            .unwrap(),
        )
        .unwrap();
        let calls = out.of_types(&[StatementType::Call]);
        assert_eq!(calls.len(), 1);
        let crate::statement::Statement::Call(call) = &**calls[0].stmt() else {
            unreachable!()
        };
        assert!(call.target.is_recurrence());
        assert!(call.target.body.of_types(&[StatementType::Call]).is_empty());
        assert_eq!(call.target.body.accums().len(), 1);
    }
}
