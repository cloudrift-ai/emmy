//! Expanding a call: the body of the subroutine in place of the call, at the call's arguments.
//!
//! Each statement of an expanded body stands at the outermost loop of the ones around the call that binds every
//! coordinate it reads, under names of its own. So what a call computes from fewer coordinates than it is called at
//! stands where a second call that differs in the others meets it, and the steps of the normal form share the two:
//! placement keeps one of every equal value, and the merge of sibling reduce loops makes loops over one range one
//! loop. The expansion itself shares nothing.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::definitions::fresh;
use super::{assign, canonical_subroutine, prepare_body, with_bodies};
use crate::body::{Body, Subroutine, free_names, ordered_sibling_defs};
use crate::expr::Expression;
use crate::field::SubroutineRef;
use crate::statement::{Call, Statement, StatementType};
use crate::{Error, Name, Result};

/// How many times a recurrence's body is expanded and formed again before the step gives up: forming a recurrence
/// reads its seed by a call where no earlier step defined the cell, which is one more call to expand.
const ROUNDS: usize = 8;

/// How many statements a body written out may hold for each statement of the kernel and of the subroutines it
/// reaches. A subroutine read at several cells is written out once per cell, and a chain of such subroutines once per
/// path through it: the count doubles a link. Such a chain is a recurrence the roll did not find, and no budget
/// writes it out, so the first statement past the bound is an error. Whole layers take over a hundred copies of a
/// statement, the tracer unrolling per-head work into copies that each derive the shared input again: hence 256.
const WRITTEN_OUT_RATIO: usize = 256;

/// `body` with every call of a subroutine expanded: the subroutine's body at the call's arguments. A call of a
/// recurrence stays, since a value that reads itself has no body to expand into, and names the recurrence with the
/// calls of its own body expanded. The calls are placed first, so equal calls are one call and a subroutine is
/// expanded once per demand. A body that holds no call to expand is returned as it is.
pub fn expand_calls(body: &Body) -> Result<Body> {
    expand_but(body, &HashSet::new())
}

/// [`expand_calls`] with the subroutines of `stay`, by object, left calls like a recurrence: each is named with the
/// calls of its own body expanded, in its canonical form.
pub(crate) fn expand_but(body: &Body, stay: &HashSet<usize>) -> Result<Body> {
    let mut expansion = Expansion {
        stay: stay.clone(),
        done: HashMap::new(),
        written: 0,
        bound: 0,
    };
    if !expansion.expands(body, &mut HashSet::new()) {
        return Ok(body.clone());
    }
    expansion.bound = WRITTEN_OUT_RATIO * source_statements(body, &mut HashSet::new());
    expansion.body(&prepare_body(body)?)
}

/// How many statements `body` and the subroutines it reaches hold, each subroutine once.
fn source_statements(body: &Body, seen: &mut HashSet<usize>) -> usize {
    let mut count = 0;
    for stmt in body.iter_stmts() {
        count += 1;
        if let Statement::Call(call) = &*stmt {
            let mut reach = Some(&call.target.0);
            while let Some(sub) = reach.filter(|sub| seen.insert(object(sub))) {
                count += source_statements(&sub.body, seen);
                reach = sub.seed.as_ref();
            }
        }
    }
    count
}

/// The key of a subroutine among the ones that stay: its object.
pub(crate) fn object(sub: &Arc<Subroutine>) -> usize {
    Arc::as_ptr(sub) as usize
}

/// One expansion: the subroutines that stay calls, and the subroutines met, by object, each with the calls of its
/// own body expanded.
struct Expansion {
    /// The subroutines that stay calls, by object: the ones given and each of them as this expansion rebuilt it.
    stay: HashSet<usize>,
    done: HashMap<usize, Arc<Subroutine>>,
    /// The statements written out so far, and the most the expansion may write ([`WRITTEN_OUT_RATIO`]).
    written: usize,
    bound: usize,
}

/// One scope around a call: the names it binds and the ones defined in it ahead of the call, and whether a
/// statement may leave it for the scope around. A loop's body lets a statement out; a condition's does not, since
/// what it guards runs only where it holds.
struct Scope {
    names: HashSet<Name>,
    open: bool,
}

/// The statements a scope keeps, and the ones that leave it, each with the depth of the scope it stands in.
type Placed = (Vec<Arc<Statement>>, Vec<(usize, Arc<Statement>)>);

impl Expansion {
    /// Whether a call of `sub` stays a call: it is a recurrence, or one of the subroutines that stay.
    fn stays(&self, sub: &Arc<Subroutine>) -> bool {
        sub.is_recurrence() || self.stay.contains(&object(sub))
    }

    /// Whether `body` holds a call to expand: a call of a subroutine that does not stay, in `body` or in the body of
    /// a subroutine it calls that does. `seen` holds the subroutines already looked into, by object.
    fn expands(&self, body: &Body, seen: &mut HashSet<usize>) -> bool {
        body.of_types(&[StatementType::Call])
            .iter()
            .any(|here| match &**here.stmt() {
                Statement::Call(call) => {
                    !self.stays(&call.target.0)
                        || (seen.insert(object(&call.target.0))
                            && (self.expands(&call.target.body, seen)
                                || call
                                    .target
                                    .seed
                                    .as_ref()
                                    .is_some_and(|seed| self.expands(&seed.body, seen))))
                }
                _ => false,
            })
    }

    /// `body` with its calls expanded, the names of each expanded body ones `body` does not hold.
    fn body(&mut self, body: &Body) -> Result<Body> {
        if !self.expands(body, &mut HashSet::new()) {
            return Ok(body.clone());
        }
        let mut scopes = vec![Scope {
            names: HashSet::new(),
            open: false,
        }];
        let written: HashSet<Name> = body.buffers().1.iter().copied().collect();
        let (stmts, _) = self.scope(body, &mut scopes, &written, &mut names(body))?;
        Ok(body.rebuilt(stmts))
    }

    /// One scope of a body, the innermost of `scopes`, with its calls expanded. `written` are the buffers the body
    /// stores.
    fn scope(
        &mut self,
        body: &Body,
        scopes: &mut Vec<Scope>,
        written: &HashSet<Name>,
        taken: &mut HashSet<Name>,
    ) -> Result<Placed> {
        let depth = scopes.len() - 1;
        let mut kept: Vec<Arc<Statement>> = Vec::new();
        let mut leaving: Vec<(usize, Arc<Statement>)> = Vec::new();
        // A statement stands in the scope it was placed in, ahead of the block it left.
        let mut place =
            |stmt: Arc<Statement>, to: usize, kept: &mut Vec<Arc<Statement>>| match to == depth {
                true => kept.push(stmt),
                false => leaving.push((to, stmt)),
            };
        for stmt in body.stmts() {
            let nested = stmt.nested();
            if !nested.is_empty() {
                let mut bodies = Vec::with_capacity(nested.len());
                for child in &nested {
                    scopes.push(Scope {
                        names: stmt.binds_axes().into_iter().collect(),
                        open: matches!(**stmt, Statement::Loop(_)),
                    });
                    let (inner, left) = self.scope(child, scopes, written, taken)?;
                    scopes.pop();
                    for (to, moved) in left {
                        place(moved, to, &mut kept);
                    }
                    bodies.push(child.rebuilt(inner));
                }
                let rebuilt = with_bodies(stmt, bodies);
                scopes[depth].names.extend(ordered_sibling_defs(&rebuilt));
                kept.push(rebuilt);
                continue;
            }
            let Statement::Call(call) = &**stmt else {
                scopes[depth].names.extend(stmt.defines());
                kept.push(stmt.clone());
                continue;
            };
            let target = self.subroutine(&call.target.0)?;
            scopes[depth].names.insert(call.name);
            if self.stays(&call.target.0) {
                kept.push(if Arc::ptr_eq(&target, &call.target.0) {
                    stmt.clone()
                } else {
                    Arc::new(Statement::Call(Call {
                        target: SubroutineRef(target),
                        ..call.clone()
                    }))
                });
                continue;
            }
            self.written += target.body.statement_count();
            if self.written > self.bound {
                return Err(Error::Value(format!(
                    "the body written out takes over {WRITTEN_OUT_RATIO} statements for each statement of the kernel \
                     and its subroutines, at a call of {}: a chain of subroutines each read at several cells, a \
                     recurrence the roll did not find",
                    call.target.name
                )));
            }
            let (expanded, result) = expanded(call, &target, taken);
            for moved in expanded {
                let to = bound_at(&moved, scopes, written);
                scopes[to].names.extend(ordered_sibling_defs(&moved));
                place(moved, to, &mut kept);
            }
            kept.push(assign(&call.name, Expression::var(&result), None));
        }
        Ok((kept, leaving))
    }

    /// `sub` with the calls of its body expanded. One that stays a call is formed again; forming a recurrence can
    /// leave a call of its seed, so a recurrence is expanded again while it does.
    fn subroutine(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = object(sub);
        if let Some(known) = self.done.get(&key) {
            return Ok(known.clone());
        }
        let stays = self.stays(sub);
        // A seed is no call: it is what its recurrence starts from, and holds the calls that stay like any body.
        let seed = sub
            .seed
            .as_ref()
            .map(|seed| self.subroutine(seed))
            .transpose()?;
        let reseeded = seed
            .iter()
            .zip(&sub.seed)
            .any(|(new, old)| !Arc::ptr_eq(new, old));
        let mut out = sub.clone();
        for round in 0.. {
            let body = self.body(&out.body)?;
            if body.ptr_eq(&out.body) && !(round == 0 && reseeded) {
                break;
            }
            if round == ROUNDS {
                return Err(Error::Value(format!(
                    "the recurrence {} still holds a call after {ROUNDS} expansions",
                    out.name
                )));
            }
            let seed = if round == 0 {
                seed.clone()
            } else {
                out.seed.clone()
            };
            out = Subroutine::new(out.name, out.axes.clone(), body, out.result, seed)?;
            if !stays {
                break;
            }
            out = canonical_subroutine(&out)?;
            if !out.is_recurrence() {
                break;
            }
        }
        if stays {
            self.stay.insert(object(&out));
        }
        self.done.insert(key, out.clone());
        Ok(out)
    }
}

/// The depth of the outermost of `scopes` that `stmt` can stand in: the innermost that binds or defines a name it
/// reads, and no further out than a scope nothing leaves. A statement that reads a buffer of `written` stays where
/// the call stood: what it reads depends on the stores around it.
fn bound_at(stmt: &Arc<Statement>, scopes: &[Scope], written: &HashSet<Name>) -> usize {
    let innermost = scopes.len() - 1;
    let loads = Body::new(vec![stmt.clone()]);
    if loads.buffers().0.iter().any(|name| written.contains(name)) {
        return innermost;
    }
    let read = free_names(stmt);
    (0..=innermost)
        .rev()
        .find(|depth| {
            !scopes[*depth].open || read.iter().any(|name| scopes[*depth].names.contains(name))
        })
        .unwrap_or(0)
}

/// The statements `call` expands into and the name of their result: the body of `target`, which holds no call but a
/// recurrence's, under names `taken` does not hold, its parameters the call's arguments.
fn expanded(
    call: &Call,
    target: &Subroutine,
    taken: &mut HashSet<Name>,
) -> (Vec<Arc<Statement>>, Name) {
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
    let stmts = target
        .body
        .stmts()
        .iter()
        .map(|stmt| Statement::substitute(&Statement::rename(stmt, &rename), &at))
        .collect();
    let result = rename.get(&target.result).unwrap_or(&target.result);
    (stmts, *result)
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
    use crate::normalize::testing::*;
    use crate::normalize::written_out;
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
        let out = written_out(&body(given)).unwrap();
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
    fn parameters_spelled_as_the_callers_coordinates_take_their_arguments_at_once() {
        // The subroutine's `k` and `c` are the caller's `c` and `k`: one substitution, not one after the other.
        let crossed = PROJECT.replace("row", "c").replace("col", "k2");
        let out = expanded(&format!(
            "{crossed}for k2 in 0..3:\n  for c in 0..8:\n    v = call project[x, weight](k2, c)\n    out[k2, c] = v"
        ));
        assert!(out.contains("load x[a0, a2]"), "{out}");
        assert!(out.contains("load weight[a1, a2]"), "{out}");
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
    fn a_statement_stands_at_the_loop_that_binds_what_it_reads() {
        // The sum of a row reads the row alone. Expanded where the call stood, inside the loop over columns, it
        // would join the product's loop over the same range and run once a column.
        let out = expanded(
            "sub row_sum(i in 0..4) -> s:
  for k in 0..8:
    x = load X[i, k]
    s <- add(s, x) over k
sub product(i in 0..4, j in 0..4) -> d:
  for k in 0..8:
    x = load X[i, k]
    y = load Y[j, k]
    p = x * y
    d <- add(d, p) over k
sub scaled(i in 0..4, j in 0..4) -> r:
  a = call row_sum[X](i)
  d = call product[X, Y](i, j)
  r = a * d
for i in 0..4:
  for j in 0..4:
    r = call scaled[X, Y](i, j)
    out[i, j] = r",
        );
        let sums: Vec<&str> = out
            .lines()
            .filter(|line| line.contains(" <- add("))
            .collect();
        let depth = |line: &str| line.len() - line.trim_start().len();
        let mut depths: Vec<usize> = sums.iter().map(|line| depth(line)).collect();
        depths.sort();
        assert_eq!(depths, [4, 6], "{out}");
    }

    #[test]
    fn a_statement_that_reads_a_buffer_the_body_stores_stays_where_the_call_stood() {
        // The first cell of the state is stored by the first trip of the loops. It reads no coordinate, and read
        // ahead of the loops it would be read before it is stored.
        let out = expand_calls(&body(
            "sub first(c in 0..4) -> x:
  x = load state[0, c]
for t in 0..3:
  for c in 0..4:
    x = call first[state](0)
    y = load step[t, c]
    v = x + y
    state[t, c] = v",
        ))
        .unwrap();
        let listed = text(&out);
        let load = listed
            .lines()
            .find(|line| line.contains("load state[0"))
            .unwrap();
        assert_eq!(load.len() - load.trim_start().len(), 4, "{listed}");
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
    fn a_chain_of_subroutines_each_read_at_two_cells_is_not_written_out() {
        // Each link reads the one before at two cells, so written out the chain doubles a link: an error, where a
        // chain read at one cell is as many statements as it has links.
        let chain = |second: &str| {
            let mut text = String::from("sub s0(i in 0..64) -> v:\n  v = load x[i]\n");
            for link in 1..16 {
                text += &format!(
                    "sub s{link}(i in 0..64) -> v:\n  a = call s{before}[x](i)\n  b = {second}\n  v = a + b\n",
                    before = link - 1,
                    second = second.replace("{before}", &(link - 1).to_string())
                );
            }
            body(&format!(
                "{text}for i in 0..64:\n  v = call s15[x](i)\n  out[i] = v"
            ))
        };
        let refused = expand_calls(&chain("call s{before}[x]((i + 1) % 64)")).unwrap_err();
        assert!(
            format!("{refused}").contains("a recurrence the roll did not find"),
            "{refused}"
        );
        assert!(expand_calls(&chain("load x[i]")).is_ok());
    }

    #[test]
    fn a_body_with_no_call_to_expand_is_returned_as_it_is() {
        // The only call is of a recurrence whose body holds none: nothing is placed, simplified or rebuilt.
        let given = body(
            "sub zero(i in 0..8) -> z:
  z = load start[i]
sub walk(t in 0..4, i in 0..8) -> v seed zero[start]:
  old = recur(t - 1, i)
  w = load W[t, i]
  v = old * w
for t in 0..4:
  for i in 0..8:
    unused = load W[t, i]
    v = call walk[W, start](t, i)
    out[t, i] = v",
        );
        assert!(expand_calls(&given).unwrap().ptr_eq(&given));
    }

    #[test]
    fn a_call_of_a_recurrence_stays_and_the_calls_of_its_body_are_expanded() {
        let out = written_out(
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
