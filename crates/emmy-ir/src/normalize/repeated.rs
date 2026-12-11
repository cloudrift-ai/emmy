//! The rule for what is a subroutine: a value is one only where it names repeated work.
//!
//! The rule reads a kernel written out, where every operation stands at the outermost loop that binds what it reads
//! and equal values are one value. Repeated work there is a value read more than once, and a value a loop repeats
//! that placement cannot move out of that loop: it reads a coordinate bound further in, and that loop's not at all
//! or only as a quotient or a remainder that takes fewer values than the loop has trips (a key head read at half
//! the query head). Every use counts: two readers at one cell are two, and a store is one. A copy passes its readers on to what it copies. A
//! load, a constant and a copy compute nothing and are never a subroutine. A recurrence and its seed stay as they
//! are, and the rule reads the body of each as a place of its own, its parameters the coordinates around it.
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::affine_terms;
use super::calls::object;
use super::canonical_subroutine;
use super::outline::{folded, outline_values, without_accum};
use super::{extend_simplify_ctx, inner_ctx};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::elementwise::Operation;
use crate::expr::{ExprClass, Expression, SimplifyCtx};
use crate::field::SubroutineRef;
use crate::numbering::{Chains, Number, spelled_key, value_numbers};
use crate::statement::{Call, Loop, Statement};
use crate::{Name, Result};

/// `body`, a kernel written out, with every value that is repeated work a call of a subroutine; `body` itself where
/// it holds none.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    Places::default().place(body, &[], &[])
}

/// Whether `stmt` computes a value: it folds, selects or applies an operation.
fn computes(stmt: &Statement) -> bool {
    match stmt {
        Statement::Accum(_) | Statement::Select(_) => true,
        Statement::Assign(assign) => {
            assign.value.as_var().is_none() && assign.value.as_literal().is_none()
        }
        _ => false,
    }
}

/// Who reads the values of one body, and which coordinates each value moves with.
struct Readers {
    /// Per value, each statement that reads it: the value a copy defines, which passes its own readers on, or the
    /// statement's place in the pre-order walk.
    by: HashMap<Name, Vec<Reader>>,
    /// The statements of the body, pre-order.
    stmts: Vec<Arc<Statement>>,
    /// Per value, the coordinates it reads, of the loops of the body and of the frame around it.
    reads: HashMap<Name, HashSet<Name>>,
    /// Per value, the coordinates it moves with at every step ([`moved_by`]).
    moves: HashMap<Name, HashSet<Name>>,
    /// The ranges of every coordinate.
    ctx: SimplifyCtx,
    /// Every coordinate, the frame's and the body's own loops', and the extent of each that has a static one.
    bound: HashSet<Name>,
    extents: HashMap<Name, i64>,
}

#[derive(Clone, Copy)]
enum Reader {
    Copy(Name),
    Statement(usize),
}

impl Readers {
    /// The readers of `body`, which stands under the coordinates `frame` binds around it.
    fn of(body: &Body, frame: &[Arc<Axis>]) -> Readers {
        let defined: HashSet<Name> = body.defined().iter().copied().collect();
        let stmts = body.iter_stmts();
        let mut by: HashMap<Name, Vec<Reader>> = HashMap::new();
        for (ordinal, stmt) in stmts.iter().enumerate() {
            let own = match &**stmt {
                Statement::Accum(accum) => Some(accum.name),
                _ => None,
            };
            let reader = match &**stmt {
                Statement::Assign(assign) if assign.value.as_var().is_some() => {
                    Reader::Copy(assign.name)
                }
                _ => Reader::Statement(ordinal),
            };
            let read: HashSet<Name> = stmt
                .deps()
                .into_iter()
                .filter(|name| defined.contains(name) && Some(*name) != own)
                .collect();
            for name in read {
                by.entry(name).or_default().push(reader);
            }
        }
        let bound: HashSet<Name> = frame
            .iter()
            .map(|axis| axis.name)
            .chain(body.axis_names().iter().copied())
            .collect();
        let extents: HashMap<Name, i64> = frame
            .iter()
            .cloned()
            .chain(stmts.iter().flat_map(|stmt| stmt.bound_axes()))
            .filter_map(|axis| Some((axis.name, axis.extent.as_static()?)))
            .collect();
        let ctx = stmts.iter().fold(
            frame.iter().fold(SimplifyCtx::empty(), |ctx, axis| {
                extend_simplify_ctx(&ctx, axis)
            }),
            |ctx, stmt| inner_ctx(&ctx, stmt),
        );
        // What each value moves with: what its own expressions do, and what the values it reads do. A statement
        // stands after what it reads, so one pass in order sees every operand first.
        let reads = under(body, frame).axis_dependencies();
        let mut moves: HashMap<Name, HashSet<Name>> = HashMap::new();
        for stmt in stmts.iter().filter(|stmt| stmt.nested().is_empty()) {
            let mut moved: HashSet<Name> = HashSet::new();
            for expression in stmt.own_expressions() {
                moved_by(&expression, &ctx, &bound, &extents, &mut moved);
            }
            for name in stmt.deps() {
                moved.extend(moves.get(&name).into_iter().flatten().copied());
            }
            for name in stmt.defines() {
                // A reduction does not move with the axis it folds, which the coordinates it reads leave out.
                let read = reads.get(&name);
                let kept = moved
                    .iter()
                    .filter(|axis| read.is_some_and(|read| read.contains(axis)))
                    .copied();
                moves.entry(name).or_default().extend(kept);
            }
        }
        Readers {
            by,
            stmts,
            reads,
            moves,
            ctx,
            bound,
            extents,
        }
    }

    /// The statements that read `name`, through the copies of it; `outside` holds the values read from outside
    /// the body, each with how many readers it has there, which count as statements of no place.
    fn of_value(&self, name: Name, outside: &[(Name, usize)], out: &mut Vec<Option<usize>>) {
        for (_, count) in outside.iter().filter(|(root, _)| *root == name) {
            out.extend(std::iter::repeat_n(None, *count));
        }
        for reader in self.by.get(&name).into_iter().flatten() {
            match reader {
                Reader::Copy(copy) => self.of_value(*copy, outside, out),
                Reader::Statement(ordinal) => out.push(Some(*ordinal)),
            }
        }
    }

    /// The coordinates the value `name` reads.
    fn read(&self, name: Name) -> HashSet<Name> {
        self.reads.get(&name).cloned().unwrap_or_default()
    }

    /// The coordinates the value `name` moves with at every step.
    fn moved(&self, name: Name) -> HashSet<Name> {
        self.moves.get(&name).cloned().unwrap_or_default()
    }

    /// The coordinates the one reader of a value moves with, where it has one in the body and that is no store:
    /// what its operands move with and what its own expressions do. `None` for a value read from outside, by a store
    /// or by several statements, which moves with every coordinate around it.
    fn reader_moves(&self, readers: &[Option<usize>]) -> Option<HashSet<Name>> {
        let [Some(ordinal)] = readers else {
            return None;
        };
        let stmt = &self.stmts[*ordinal];
        if matches!(**stmt, Statement::Write(_)) {
            return None;
        }
        let mut out: HashSet<Name> = HashSet::new();
        for name in stmt.deps() {
            out.extend(self.moved(name));
        }
        for expression in stmt.expressions() {
            moved_by(&expression, &self.ctx, &self.bound, &self.extents, &mut out);
        }
        Some(out)
    }
}

/// The coordinates `expression` moves with at every step, into `out`: every coordinate of `extents` and of
/// `symbolic` it reads, but the one a term reads only as a quotient or a remainder that takes fewer values than the
/// coordinate has. A comparison, a clamp and a term over two coordinates move with what they read.
fn moved_by(
    expression: &Expression,
    ctx: &SimplifyCtx,
    bound: &HashSet<Name>,
    extents: &HashMap<Name, i64>,
    out: &mut HashSet<Name>,
) {
    for (_, term) in affine_terms(expression, ExprClass::Index).terms {
        let read: HashSet<Name> = term
            .free_vars()
            .into_iter()
            .filter(|name| bound.contains(name))
            .collect();
        let coarse = term.as_binary().is_some_and(|(op, _, by)| {
            (op.is_division() || op == Operation::Remainder)
                && by.int_literal().is_some()
                && read.len() == 1
                && read.iter().all(|coordinate| {
                    extents.get(coordinate).is_some_and(|extent| {
                        term.range(ctx)
                            .is_some_and(|range| range.hi - range.lo + 1 < *extent as i128)
                    })
                })
        });
        if !coarse {
            out.extend(read);
        }
    }
}

/// Whether the loops `repeating` a value are the value's own repeated work: its reader moves with one of them. A
/// reader that moves with none is repeated with it, and the repeated work is the reader's, which is the value to
/// name.
fn names_the_repetition(repeating: &[Name], reader: Option<&HashSet<Name>>) -> bool {
    !repeating.is_empty()
        && reader.is_none_or(|moves| repeating.iter().any(|name| moves.contains(name)))
}

/// The loops of `around` that repeat a value which reads the coordinates `read` and moves with `moved` of them: the
/// ones down to the innermost coordinate it reads that it does not move with. Placement holds a value at the
/// innermost loop it reads, so it runs once for every trip of these, and takes a value it took before.
fn repeating(around: &[Name], read: &HashSet<Name>, moved: &HashSet<Name>) -> Vec<Name> {
    let Some(innermost) = around.iter().rposition(|name| read.contains(name)) else {
        return Vec::new();
    };
    around[..=innermost]
        .iter()
        .filter(|name| !moved.contains(name))
        .copied()
        .collect()
}

// --- which values are made subroutines ------------------------------------------------------------------

/// `body` under loops over `around`, outermost first: the kernel a place's statements run in.
pub(super) fn under(body: &Body, around: &[Arc<Axis>]) -> Body {
    around.iter().rev().fold(body.clone(), |inner, axis| {
        Body::new(vec![Arc::new(Statement::Loop(Loop {
            axis: axis.clone(),
            body: inner,
            unroll: false,
            seed: true,
            unrolled: false,
            range: None,
            step: None,
        }))])
    })
}

/// The values of `body` that are repeated work, each group one computation at other coordinates, in the order of
/// their first value, which is after the values it reads. `around` are the coordinates bound around `body` and
/// `roots` the values read from outside it.
///
/// Values are one computation where they number alike over the same buffers, their coordinates left out
/// ([`value_numbers`]). Such a group is repeated work where its values are read twice or more between them, or where
/// a loop repeats one of them. It is not where another group carries it: each value has one reader, and the readers
/// are the values of one computation themselves, or a reader is repeated with the value it reads. The repeated work
/// is then the readers', which are the values to name.
fn heads(body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Vec<Vec<Name>> {
    let readers = Readers::of(body, around);
    let outside: Vec<(Name, usize)> = roots.iter().map(|root| (*root, 1)).collect();
    // Every value that computes, with the coordinates around it.
    let mut values: Vec<(Name, Vec<Name>)> = Vec::new();
    let mut stack: Vec<Name> = around.iter().map(|axis| axis.name).collect();
    let mut consider = |name: Name, stmt: &Statement, stack: &[Name]| {
        if computes(stmt) && !roots.contains(&name) {
            values.push((name, stack.to_vec()));
        }
    };
    fn walk(
        scope: &Body,
        stack: &mut Vec<Name>,
        consider: &mut dyn FnMut(Name, &Statement, &[Name]),
    ) {
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Loop(l) => {
                    stack.push(l.axis.name);
                    walk(&l.body, stack, consider);
                    stack.pop();
                    // A reduction is read after the loop that folds it, under the loops around that one. A loop that
                    // does not seed its accumulators folds onto what they held before: no value to name.
                    // Nor is an accumulator another statement reads while it runs.
                    for name in l.body.defined_states().iter().filter(|_| l.seed) {
                        if let Some(accum) = folded(l, *name)
                            && without_accum(stmt, *name).is_some()
                        {
                            consider(*name, &Statement::Accum(accum.clone()), stack);
                        }
                    }
                }
                Statement::Accum(_) => {}
                _ if stmt.nested().is_empty() => {
                    for name in stmt.defines() {
                        consider(name, stmt, stack);
                    }
                }
                // A value under a condition is no subroutine.
                _ => {}
            }
        }
    }
    walk(body, &mut stack, &mut consider);

    let framed = under(body, around);
    let numbering = value_numbers(&framed, &spelled_key, Chains::Flat);
    let mut number_of: HashMap<Name, Number> = HashMap::new();
    framed.walk(&mut |here| {
        let number = numbering
            .ordinal_of(here)
            .and_then(|ordinal| numbering.instance(ordinal));
        if let Some((number, _)) = number {
            number_of.extend(
                here.stmt()
                    .defines()
                    .into_iter()
                    .map(|name| (name, *number)),
            );
        }
    });
    // The groups, by the place of their first value.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<Number, usize> = HashMap::new();
    for (index, (name, _)) in values.iter().enumerate() {
        match number_of
            .get(name)
            .map(|number| *group_of.entry(*number).or_insert(groups.len()))
        {
            Some(group) if group < groups.len() => groups[group].push(index),
            _ => groups.push(vec![index]),
        }
    }
    let mut found = Vec::new();
    for group in groups {
        let mut uses = 0;
        let mut repeated = false;
        // The one computation that reads every value of the group once, while there is one.
        let mut carrier: Option<Option<Number>> = None;
        let mut carrying: HashSet<usize> = HashSet::new();
        for index in &group {
            let (name, stack) = &values[*index];
            let mut read_from = Vec::new();
            readers.of_value(*name, &outside, &mut read_from);
            uses += read_from.len();
            repeated |= !read_from.is_empty()
                && names_the_repetition(
                    &repeating(stack, &readers.read(*name), &readers.moved(*name)),
                    readers.reader_moves(&read_from).as_ref(),
                );
            let reader = match read_from[..] {
                [Some(ordinal)] if carrying.insert(ordinal) => readers.stmts[ordinal]
                    .defines()
                    .first()
                    .and_then(|defined| number_of.get(defined))
                    .copied(),
                _ => None,
            };
            carrier = match carrier {
                None => Some(reader),
                Some(held) if held == reader => Some(held),
                Some(_) => Some(None),
            };
        }
        let carried = matches!(carrier, Some(Some(_)));
        if repeated || (uses >= 2 && !carried) {
            found.push(group.iter().map(|index| values[*index].0).collect());
        }
    }
    found
}

/// The coordinates around the statement of `body` that defines `name`, the ones of `frame` first; `None` where
/// `body` holds no such statement.
fn standing(body: &Body, frame: &[Arc<Axis>], name: Name) -> Option<Vec<Name>> {
    fn find(scope: &Body, name: Name, stack: &mut Vec<Name>) -> bool {
        for stmt in scope.stmts() {
            let nested = stmt.nested();
            if nested.is_empty() {
                if stmt.defines().contains(&name) {
                    return true;
                }
                continue;
            }
            let bound = stmt.binds_axes();
            stack.extend(bound.iter().copied());
            if nested.iter().any(|child| find(child, name, stack)) {
                return true;
            }
            stack.truncate(stack.len() - bound.len());
        }
        false
    }
    let mut stack: Vec<Name> = frame.iter().map(|axis| axis.name).collect();
    find(body, name, &mut stack).then_some(stack)
}

/// The values behind the subroutines of `made` that name no repeated work after all: the subroutine is called by one
/// statement of the kernel, which one statement reads and no loop repeats. Values are made subroutines before their
/// readers are, so a value two readers read is one whether or not the two readers then prove one computation, read
/// at two cells of one subroutine. `body` is the place with the subroutines made, under `around`, read from outside
/// at `roots`.
fn lone(
    body: &Body,
    around: &[Arc<Axis>],
    roots: &[Name],
    made: &[(Arc<Subroutine>, Vec<Name>)],
) -> Vec<Name> {
    // Every place a call can stand in: the body, and the body of each subroutine made. Two values made apart can be
    // one subroutine, which is one place.
    let mut targets: Vec<&Arc<Subroutine>> = Vec::new();
    for (target, _) in made {
        if !targets.iter().any(|held| Arc::ptr_eq(held, target)) {
            targets.push(target);
        }
    }
    let places: Vec<(&Body, &[Arc<Axis>], Vec<Name>)> =
        std::iter::once((body, around, roots.to_vec()))
            .chain(
                targets
                    .iter()
                    .map(|target| (&target.body, &target.axes[..], vec![target.result])),
            )
            .collect();
    let mut found = Vec::new();
    for (target, names) in made {
        let calls: Vec<(usize, Name)> = places
            .iter()
            .enumerate()
            .flat_map(|(place, (stmts, _, _))| {
                stmts
                    .iter_stmts()
                    .into_iter()
                    .filter_map(move |stmt| match &*stmt {
                        Statement::Call(call) if Arc::ptr_eq(&call.target.0, target) => {
                            Some((place, call.name))
                        }
                        _ => None,
                    })
            })
            .collect();
        let [(place, name)] = calls[..] else {
            continue;
        };
        let (stmts, frame, outside) = &places[place];
        let Some(stack) = standing(stmts, frame, name) else {
            continue;
        };
        let readers = Readers::of(stmts, frame);
        let outside: Vec<(Name, usize)> = outside.iter().map(|root| (*root, 1)).collect();
        let mut read_from = Vec::new();
        readers.of_value(name, &outside, &mut read_from);
        let repeated = names_the_repetition(
            &repeating(&stack, &readers.read(name), &readers.moved(name)),
            readers.reader_moves(&read_from).as_ref(),
        );
        if read_from.len() < 2 && !repeated {
            found.extend(names.iter().copied());
        }
    }
    found
}

/// The places of one kernel with the values that are repeated work made subroutines: the subroutines rebuilt, by
/// the object each was.
#[derive(Default)]
struct Places {
    done: HashMap<usize, Arc<Subroutine>>,
}

impl Places {
    /// One place: the subroutines it calls rebuilt first, then its own values.
    fn place(&mut self, body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Result<Body> {
        let out = body.try_map_stmts(&mut |stmt| {
            let Statement::Call(call) = &**stmt else {
                return Ok(Some(stmt.clone()));
            };
            let target = self.subroutine(&call.target.0)?;
            Ok(Some(if Arc::ptr_eq(&target, &call.target.0) {
                stmt.clone()
            } else {
                Arc::new(Statement::Call(Call {
                    target: SubroutineRef(target),
                    ..call.clone()
                }))
            }))
        })?;
        let groups = heads(&out, around, roots);
        // A subroutine one call alone ends up reading names no repeated work: its values are written where they are
        // read, and the others are made again without it.
        let mut written: HashSet<Name> = HashSet::new();
        loop {
            let mut kept = out.clone();
            let mut made = Vec::new();
            let staying = groups
                .iter()
                .filter(|group| !group.iter().any(|name| written.contains(name)));
            for group in staying {
                if let Some((with, targets)) = outline_values(&kept, group, around, roots)? {
                    kept = with;
                    made.extend(targets);
                }
            }
            let lone = lone(&kept, around, roots, &made);
            if lone.is_empty() {
                return Ok(kept);
            }
            written.extend(lone);
        }
    }

    fn subroutine(&mut self, sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
        let key = object(sub);
        if let Some(known) = self.done.get(&key) {
            return Ok(known.clone());
        }
        let body = self.place(&sub.body, &sub.axes, &[sub.result])?;
        let seed = sub
            .seed
            .as_ref()
            .map(|seed| self.subroutine(seed))
            .transpose()?;
        let same = body.ptr_eq(&sub.body)
            && seed
                .iter()
                .zip(&sub.seed)
                .all(|(new, old)| Arc::ptr_eq(new, old));
        let out = if same {
            sub.clone()
        } else {
            canonical_subroutine(&Subroutine::new(
                sub.name,
                sub.axes.clone(),
                body,
                sub.result,
                seed,
            )?)?
        };
        self.done.insert(key, out.clone());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    /// The normal form of `given`, as text; written out and normalized again it is itself.
    fn formed(given: &str) -> String {
        let normal = normalize_body(&body(given)).unwrap();
        let again = normalize_body(&crate::normalize::written_out(&normal).unwrap()).unwrap();
        assert!(
            again == normal,
            "{}\nagain:\n{}",
            text(&normal),
            text(&again)
        );
        text(&normal)
    }

    #[test]
    fn the_two_halves_of_a_row_are_one_subroutine_over_the_row() {
        // A projection read at its first eight columns and at the eight behind them, in one loop. The two operands
        // of the product are indexed alike, so the content does not say which parameter is which: the sites agree
        // by the buffers each parameter indexes.
        let seen = formed(
            "for i in 0..4:
  for j in 0..8:
    for k in 0..64:
      x = load X[i, k]
      low = load W[j, k]
      high = load W[j + 8, k]
      p = x * low
      a <- add(a, p) over k
      q = x * high
      b <- add(b, q) over k
    g = sigmoid(b)
    v = a * g
    out[i, j] = v",
        );
        assert_eq!(
            seen.matches("\nsub ").count() + usize::from(seen.starts_with("sub ")),
            1,
            "{seen}"
        );
        assert!(
            seen.contains("p0 in 0..16") && seen.contains("p1 in 0..4"),
            "{seen}"
        );
        assert!(
            seen.contains("](a1 + 8, a0)") && seen.contains("](a1, a0)"),
            "{seen}"
        );
    }

    #[test]
    fn a_value_read_at_a_quotient_of_a_coordinate_is_repeated_work_over_the_quotients() {
        // The sum of a group of sixteen is read by every one of its sixteen columns, and once more at the group
        // itself: one subroutine over the four groups. The square it folds has one reader once the two sums are
        // one subroutine, and is written into it.
        let seen = formed(
            "for i in 0..8:
  for c in 0..3:
    for g in 0..4:
      for e in 0..16:
        x = load X[i, 16 * g + e]
        s = x * x
        t <- add(t, s) over e
      w = load W2[g, c]
      u = t * w
      left <- add(left, u) over g
    for k in 0..64:
      for e in 0..16:
        y = load X[i, 16 * (k / 16) + e]
        r = y * y
        z <- add(z, r) over e
      own = load X[i, k]
      scaled = z * own
      m = load W1[k, c]
      n = m * scaled
      right <- add(right, n) over k
    v = left + right
    out[i, c] = v",
        );
        // Over the eight rows and the four groups, whichever of the two its roles put first: read at the group, and
        // at the quotient of the column.
        assert!(
            seen.contains("(p0 in 0..8, p1 in 0..4) -> acc0:")
                || seen.contains("(p0 in 0..4, p1 in 0..8) -> acc0:"),
            "{seen}"
        );
        assert!(seen.contains(", a2)") || seen.contains("](a2, "), "{seen}");
        assert_eq!(seen.matches(" / 16").count(), 1, "{seen}");
        // The square is folded where the sum stands: the sum, and the operand it scales, are the two subroutines.
        assert_eq!(seen.matches(") -> ").count(), 2, "{seen}");
    }

    #[test]
    fn a_row_read_as_two_quotients_is_a_value_over_the_finer_one() {
        // The operand reads its row as `m / 4` and as `m / 8`: a value over the three quotients by four, which
        // give the quotient by eight.
        let seen = formed(
            "for m in 0..10:
  for j in 0..3:
    for k in 0..7:
      x = load X[m / 4, k]
      y = load Y[m / 8, k]
      p = x * y
      w = load W[k, j]
      q = p * w
      acc <- add(acc, q) over k
    out[m, j] = acc",
        );
        assert!(seen.contains("p0 in 0..3"), "{seen}");
        assert!(
            seen.contains("load Y[p0 / 2, ") || seen.contains("load Y[p1 / 2, "),
            "{seen}"
        );
        assert!(seen.contains("a0 / 4"), "{seen}");
    }
}
