//! Expanding a call: the body of the subroutine in place of the call, at the call's arguments.
//!
//! Each statement of an expanded body stands at the outermost loop of the ones around the call that binds every
//! coordinate it reads, under names of its own. So what a call computes from fewer coordinates than it is called at
//! stands where a second call that differs in the others meets it, and the steps of the normal form share the two:
//! placement keeps one of every equal value, and the merge of sibling reduce loops makes loops over one range one
//! loop. The expansion shares one thing: a subroutine is expanded once per demand, so a second call of it at the same
//! arguments reads the value of the first. A layer reads one producer along many paths, and expanded once per path
//! it is written out more times than any budget holds.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::place::takes_a_trip;
use super::seeds::read_before_first;
use super::{
    assign, canonical_subroutine, extend_simplify_ctx, inner_ctx, until_final, with_bodies,
};
use crate::axis::Axis;
use crate::body::{Body, Seed, Subroutine, free_names, ordered_sibling_defs};
use crate::expr::{Expression, SimplifyCtx};
use crate::field::{Exprs, SubroutineRef};
use crate::order::topological_sort;
use crate::statement::{Call, Statement, StatementType};
use crate::{Error, Name, Result};

/// How many statements one nest of a body written out may hold for each statement of the kernel and of the subroutines
/// it reaches. Nests side by side share nothing until they are merged, so each is counted alone. A subroutine read at
/// several cells is written out once per cell, and a chain of such subroutines once per cell each link reaches: the
/// count doubles a link. Such a chain is a recurrence the roll did not find, and no budget writes it out, so the first
/// statement past the bound is an error. Whole layers take over a hundred copies of a statement, the tracer unrolling
/// per-head work into copies that each derive the shared input again: hence 256.
const WRITTEN_OUT_RATIO: usize = 256;

/// `body` with every call of a subroutine expanded: the subroutine's body at the call's arguments. A call of a
/// recurrence stays, since a value that reads itself has no body to expand into, and names the recurrence with the
/// calls of its own body expanded. A value of a step (`Subroutine::open`) reads the recurrence as its caller does:
/// expanded in the step, its reads of the recurrence are the step's own; expanded where its call names the
/// recurrence, they are calls of it. The statements are taken in dependency order, and nothing else is done to them
/// first: a region as fusion joins it is hundreds of subroutines deep, and placing its calls would number each by
/// everything under it. A body that holds no call to expand is returned as it is.
pub fn expand_calls(body: &Body) -> Result<Body> {
    expand(body, false)
}

/// `body` with every value of a step expanded where it is read, and every other call left: a kernel whose
/// recurrences read themselves and one another by `Recur` and by calls alone. A subroutine that stays has the
/// values of a step its own body calls expanded too.
pub fn expand_step_values(body: &Body) -> Result<Body> {
    expand(body, true)
}

fn expand(body: &Body, steps: bool) -> Result<Body> {
    let mut expansion = Expansion {
        steps,
        done: HashMap::new(),
        demands: HashMap::new(),
        opened: 0,
        made: 0,
        written: 0,
        bound: 0,
    };
    if !expands(body, steps, &mut HashSet::new()) {
        return Ok(body.clone());
    }
    for stmt in body.iter_stmts() {
        if let Statement::Call(call) = &*stmt
            && call.recur.is_none()
            && call.target.is_open()
        {
            return Err(Error::Value(format!(
                "the call of {} reads a recurrence and names none: outside a step nothing says which",
                call.target.name
            )));
        }
    }
    expansion.bound = WRITTEN_OUT_RATIO * source_statements(body, &mut HashSet::new());
    expansion.body(&topological_sort(body)?, &[])
}

/// How many statements `body` and the subroutines it reaches hold, each subroutine once.
fn source_statements(body: &Body, seen: &mut HashSet<usize>) -> usize {
    let mut count = 0;
    for stmt in body.iter_stmts() {
        count += 1;
        if let Statement::Call(call) = &*stmt {
            for named in call.subroutines() {
                let mut reach = Some(named);
                while let Some(sub) = reach.filter(|sub| seen.insert(object(sub))) {
                    count += source_statements(&sub.body, seen);
                    reach = sub.seed.as_ref().and_then(Seed::value);
                }
            }
        }
    }
    count
}

/// Whether the call of `target` stays a call: a recurrence's does, and with `steps` every call but a value of a
/// step's.
fn kept(target: &Subroutine, steps: bool) -> bool {
    target.is_recurrence() || (steps && !target.is_open())
}

/// Whether `body` holds a call to expand: a call that does not stay ([`kept`]), in `body`, or in the body or the
/// seed of a subroutine whose call stays. `seen` holds the subroutines already looked into, by object.
fn expands(body: &Body, steps: bool, seen: &mut HashSet<usize>) -> bool {
    body.of_types(&[StatementType::Call])
        .iter()
        .any(|here| match &**here.stmt() {
            Statement::Call(call) => {
                !kept(&call.target, steps)
                    || read_before_first(call).is_some()
                    || (seen.insert(object(&call.target.0))
                        && (expands(&call.target.body, steps, seen)
                            || (call.target.seed.as_ref().and_then(Seed::value))
                                .is_some_and(|seed| expands(&seed.body, steps, seen))))
            }
            _ => false,
        })
}

/// What tells one subroutine from another in a table of them: its object.
pub(crate) fn object(sub: &Arc<Subroutine>) -> usize {
    Arc::as_ptr(sub) as usize
}

/// One expansion: the recurrences and seeds met, by object, each with the calls of its own body expanded.
struct Expansion {
    /// Whether the values of a step alone are expanded ([`expand_step_values`]).
    steps: bool,
    done: HashMap<usize, Arc<Subroutine>>,
    /// The value of each call expanded so far, by subroutine, the recurrence the call names and arguments, and the
    /// scope the value stands in.
    demands: HashMap<(usize, Option<usize>, Exprs), (Name, usize)>,
    /// How many scopes were opened: the number of the next one.
    opened: usize,
    /// How many names the expanded bodies were given.
    made: usize,
    /// The statements written out so far in the nest at hand, and the most one may take ([`WRITTEN_OUT_RATIO`]).
    written: usize,
    bound: usize,
}

/// One scope around a call: its number, the names it binds and the ones defined in it ahead of the call, and whether
/// a statement may leave it for the scope around. A loop's body lets a statement out; a condition's does not, since
/// what it guards runs only where it holds. A loop that may take no trip lets out no read of memory, which may read
/// where no value is when it takes none.
struct Scope {
    number: usize,
    names: HashSet<Name>,
    open: bool,
    trips: bool,
    /// The ranges of the coordinates bound around what stands in it.
    ctx: SimplifyCtx,
}

/// The statements a scope keeps, and the ones that leave it, each with the depth of the scope it stands in.
type Placed = (Vec<Arc<Statement>>, Vec<(usize, Arc<Statement>)>);

impl Expansion {
    /// `body`, which stands under the coordinates `around`, with its calls expanded, the names of each expanded
    /// body ones `body` does not hold.
    fn body(&mut self, body: &Body, around: &[Arc<Axis>]) -> Result<Body> {
        if !expands(body, self.steps, &mut HashSet::new()) {
            return Ok(body.clone());
        }
        let ctx = around.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
            extend_simplify_ctx(&ctx, axis)
        });
        let mut scopes = vec![self.scope_of(HashSet::new(), false, false, ctx)];
        let written: HashSet<Name> = body.buffers().1.iter().copied().collect();
        let outer = self.written;
        let (stmts, _) = self.scope(body, &mut scopes, &written, &mut names(body))?;
        self.written = outer;
        Ok(body.rebuilt(stmts))
    }

    /// A scope that binds `names`, under a number no other scope of this expansion has.
    fn scope_of(
        &mut self,
        names: HashSet<Name>,
        open: bool,
        trips: bool,
        ctx: SimplifyCtx,
    ) -> Scope {
        self.opened += 1;
        Scope {
            number: self.opened,
            names,
            open,
            trips,
            ctx,
        }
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
        let mut placed: Placed = (Vec::new(), Vec::new());
        for stmt in body.stmts() {
            self.statement(stmt, true, scopes, written, taken, &mut placed)?;
        }
        Ok(placed)
    }

    /// One statement of the innermost of `scopes` with its calls expanded, into `placed`: where it stands, or, a
    /// statement of an expanded body (`stays` off), at the outermost scope it can stand in. A statement that leaves
    /// stands ahead of the block it left.
    fn statement(
        &mut self,
        stmt: &Arc<Statement>,
        stays: bool,
        scopes: &mut Vec<Scope>,
        written: &HashSet<Name>,
        taken: &mut HashSet<Name>,
        placed: &mut Placed,
    ) -> Result<()> {
        let depth = scopes.len() - 1;
        if depth == 0 && stays {
            self.written = 0;
        }
        let mut place = |stmt: Arc<Statement>, to: usize| match to == depth {
            true => placed.0.push(stmt),
            false => placed.1.push((to, stmt)),
        };
        let nested = stmt.nested();
        let out = if !nested.is_empty() {
            let mut bodies = Vec::with_capacity(nested.len());
            for child in &nested {
                let bound = stmt.binds_axes().into_iter().collect();
                let ctx = inner_ctx(&scopes[depth].ctx, stmt);
                let open = matches!(**stmt, Statement::Loop(_));
                let trips =
                    matches!(&**stmt, Statement::Loop(l) if takes_a_trip(l, &scopes[depth].ctx));
                scopes.push(self.scope_of(bound, open, trips, ctx));
                let (inner, left) = self.scope(child, scopes, written, taken)?;
                scopes.pop();
                for (to, moved) in left {
                    place(moved, to);
                }
                bodies.push(child.rebuilt(inner));
            }
            with_bodies(stmt, bodies)
        } else if let Statement::Call(call) = &**stmt {
            // A read of the seed is the statement it is: a call of the value, or the number.
            if let Some(seed) = read_before_first(call) {
                return self.statement(&seed, stays, scopes, written, taken, placed);
            }
            if kept(&call.target, self.steps) {
                let target = self.subroutine(&call.target.0)?;
                match Arc::ptr_eq(&target, &call.target.0) {
                    true => stmt.clone(),
                    false => Arc::new(Statement::Call(Call {
                        target: SubroutineRef(target),
                        ..call.clone()
                    })),
                }
            } else {
                let result = self.demand(call, scopes, written, taken, placed)?;
                assign(&call.name, Expression::var(&result), None)
            }
        } else {
            stmt.clone()
        };
        let to = match stays {
            true => depth,
            false => bound_at(&out, scopes, written),
        };
        scopes[to].names.extend(ordered_sibling_defs(&out));
        match to == depth {
            true => placed.0.push(out),
            false => placed.1.push((to, out)),
        }
        Ok(())
    }

    /// The name of the value `call` asks for: the body of its subroutine at the call's arguments, written into
    /// `placed` with its own calls expanded, or the value an earlier call of the subroutine at those arguments left
    /// in a scope around this one. A subroutine that reads a buffer the body stores is expanded at every call: what
    /// it reads depends on the stores around it.
    fn demand(
        &mut self,
        call: &Call,
        scopes: &mut Vec<Scope>,
        written: &HashSet<Name>,
        taken: &mut HashSet<Name>,
        placed: &mut Placed,
    ) -> Result<Name> {
        // The arguments in normal form under the loops around the call. An argument is written into the arguments
        // of the calls the body makes, level after level: left as it is written, an index through a few reshapes
        // doubles at each. In normal form, equal cells are also spelled alike, and are one demand.
        let ctx = &scopes[scopes.len() - 1].ctx;
        let args: Exprs = call
            .args
            .iter()
            .map(|arg| arg.simplify(ctx))
            .collect::<Result<_>>()?;
        let call = &Call {
            args,
            ..call.clone()
        };
        let key = (
            object(&call.target.0),
            call.recur.as_ref().map(|held| object(&held.0)),
            call.args.clone(),
        );
        if let Some((result, scope)) = self.demands.get(&key)
            && scopes.iter().any(|around| around.number == *scope)
        {
            return Ok(*result);
        }
        self.written += call.target.body.statement_count();
        if self.written > self.bound {
            return Err(Error::Value(format!(
                "the body written out takes over {WRITTEN_OUT_RATIO} statements for each statement of the kernel \
                 and its subroutines, at a call of {}: a chain of subroutines each read at several cells, a \
                 recurrence the roll did not find",
                call.target.name
            )));
        }
        let (expanded, result) = opened(call, taken, &mut self.made);
        for moved in &expanded {
            self.statement(moved, false, scopes, written, taken, placed)?;
        }
        let stored = call
            .target
            .buffers
            .iter()
            .any(|name| written.contains(name));
        if let Some(scope) = scopes
            .iter()
            .rev()
            .find(|scope| scope.names.contains(&result))
            && !stored
        {
            self.demands.insert(key, (result, scope.number));
        }
        Ok(result)
    }

    /// `sub`, a subroutine whose call stays or a seed, with the calls of its body expanded; a recurrence is formed
    /// again, its seed expanded like any body, and expanded again while forming it leaves a call: it reads its seed by
    /// one where no earlier step defined the cell.
    fn subroutine(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = object(sub);
        if let Some(known) = self.done.get(&key) {
            return Ok(known.clone());
        }
        // A seed is no call: it is what its recurrence starts from, and is written out like any body.
        let given = sub.seed.as_ref().and_then(Seed::value);
        let seed = given.map(|seed| self.subroutine(seed)).transpose()?;
        let mut reseeded = seed.filter(|new| given.is_some_and(|old| !Arc::ptr_eq(new, old)));
        let out = until_final(sub.clone(), "the expansion of a recurrence", |out| {
            let body = self.body(&out.body, &out.axes)?;
            let seed = reseeded.take();
            if body.ptr_eq(&out.body) && seed.is_none() {
                return Ok(None);
            }
            let seed = seed.map(Seed::Value).or_else(|| out.seed.clone());
            let formed = out.with_parts(out.axes.clone(), body, seed)?;
            match formed.is_recurrence() {
                true => canonical_subroutine(&formed).map(Some),
                false => Ok(Some(formed)),
            }
        })?;
        self.done.insert(key, out.clone());
        Ok(out)
    }
}

/// The depth of the outermost of `scopes` that `stmt` can stand in: the innermost that binds or defines a name it
/// reads, and no further out than a scope nothing leaves, or, for a read of memory, a loop that may take no trip. A
/// statement that reads a buffer of `written` stays where the call stood: what it reads depends on the stores around
/// it.
fn bound_at(stmt: &Arc<Statement>, scopes: &[Scope], written: &HashSet<Name>) -> usize {
    let innermost = scopes.len() - 1;
    let loads = Body::new(vec![stmt.clone()]);
    if loads.buffers().0.iter().any(|name| written.contains(name)) {
        return innermost;
    }
    let memory = !loads.buffers().0.is_empty();
    let read = free_names(stmt);
    (0..=innermost)
        .rev()
        .find(|depth| {
            let scope = &scopes[*depth];
            !scope.open
                || (memory && !scope.trips)
                || read.iter().any(|name| scope.names.contains(name))
        })
        .unwrap_or(0)
}

/// The statements `call` expands into and the name of their result: the body of its target, calls and all, under
/// names `taken` does not hold, its parameters the call's arguments. Where the call names the recurrence its target
/// reads, each read of it is a call of that recurrence, and each value of a step the target calls is called naming
/// it. `made` counts the names made so far: each new one is spelled with the next number, so a subroutine expanded a
/// thousand times makes its names without a search.
pub(super) fn opened(
    call: &Call,
    taken: &mut HashSet<Name>,
    made: &mut usize,
) -> (Vec<Arc<Statement>>, Name) {
    let target = &call.target;
    let mut fresh = |name: &Name| loop {
        *made += 1;
        let spelled = Name::new(&format!("{name}__e{made}"));
        if taken.insert(spelled) {
            break spelled;
        }
    };
    let rename: HashMap<Name, Name> = target
        .body
        .defined()
        .iter()
        .chain(target.body.axis_names())
        .map(|name| (*name, fresh(name)))
        .collect();
    let at: HashMap<Name, Expression> = target
        .params()
        .into_iter()
        .zip(call.args.iter().cloned())
        .collect();
    let body = match &call.recur {
        Some(recurrence) => read_through(&target.body, recurrence),
        None => target.body.clone(),
    };
    let stmts = body
        .stmts()
        .iter()
        .map(|stmt| Statement::substitute(&Statement::rename(stmt, &rename), &at))
        .collect();
    let result = rename.get(&target.result).unwrap_or(&target.result);
    (stmts, *result)
}

/// `body`, the body of a value of a step, read from outside the step of `recurrence`: each read of the recurrence a
/// call of it, and each value of a step it calls called naming the recurrence.
fn read_through(body: &Body, recurrence: &SubroutineRef) -> Body {
    body.map_stmts(&mut |stmt| {
        Some(match &**stmt {
            Statement::Recur(recur) => Arc::new(Statement::Call(Call {
                name: recur.name,
                target: recurrence.clone(),
                args: recur.args.clone(),
                recur: None,
            })),
            Statement::Call(call) if call.recur.is_none() && call.target.is_open() => {
                Arc::new(Statement::Call(Call {
                    recur: Some(recurrence.clone()),
                    ..call.clone()
                }))
            }
            _ => stmt.clone(),
        })
    })
}

/// Every name `body` holds: the ones it defines, binds and reads, at any depth.
pub(super) fn names(body: &Body) -> HashSet<Name> {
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
        // Each link reads the one before at `3 * i` and `3 * i + 2`, so every path reaches a cell of its own (its
        // digits in base 3 are 0 and 2), and written out the chain doubles a link: an error. Each link stands over
        // three times the cells of the next, so no read wraps. A chain whose paths meet at the same cells is one copy
        // of a link for each cell it is read at, since a subroutine is expanded once per demand.
        let chain = |links: u32, first: &str, second: &str, extent: &dyn Fn(u32) -> i64| {
            let mut text = format!("sub s0(i in 0..{}) -> v:\n  v = load x[i]\n", extent(0));
            for link in 1..links {
                text += &format!(
                    "sub s{link}(i in 0..{cells}) -> v:\n  a = call s{before}[x]({first})\n  b = call s{before}[x]({second})\n  \
                     v = a + b\n",
                    cells = extent(link),
                    before = link - 1,
                );
            }
            body(&format!(
                "{text}for i in 0..{cells}:\n  v = call s{last}[x](i)\n  out[i] = v",
                cells = extent(links - 1),
                last = links - 1,
            ))
        };
        let apart = |links: u32| move |link: u32| 2 * 3_i64.pow(links - 1 - link);
        // Six links written out read 2^5 cells of `x` for each output cell.
        let short = text(&expand_calls(&chain(6, "3 * i", "3 * i + 2", &apart(6))).unwrap());
        assert_eq!(short.matches("load x[").count(), 32, "{short}");
        let refused = expand_calls(&chain(16, "3 * i", "3 * i + 2", &apart(16))).unwrap_err();
        assert!(
            format!("{refused}").contains("a recurrence the roll did not find"),
            "{refused}"
        );
        let met = expand_calls(&chain(16, "i", "(i + 1) % 64", &|_| 64)).unwrap();
        // Link `k` is read at `16 - k` cells: 120 sums between the fifteen links.
        let met = text(&met);
        assert_eq!(met.matches(" + b__").count(), 120, "{met}");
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
