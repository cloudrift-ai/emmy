//! The rule for what is a subroutine: a value is one only where it names repeated work.
//!
//! The rule reads a kernel written out, where every operation stands at the outermost loop that binds what it reads
//! and equal values are one value. Repeated work there is a value read more than once, and a value a loop repeats
//! that placement cannot move out of that loop (it reads a coordinate bound further in, and not that loop's). Every
//! use counts: two readers at one cell are two, and a store is one. A copy passes its readers on to what it copies. A
//! load, a constant and a copy compute nothing and are never a subroutine. A recurrence and its seed stay as they
//! are, and the rule reads the body of each as a place of its own, its parameters the coordinates around it.
//!
//! Each such value is made a subroutine ([`super::outline`]), the values it reads first, so a subroutine calls the
//! ones its value reads.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls::object;
use super::outline::{folded, outline_values, without_accum};
use super::{canonical_calls, canonical_subroutine};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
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
    /// Every coordinate: the frame's and the body's own loops'.
    bound: HashSet<Name>,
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
        let bound = frame
            .iter()
            .map(|axis| axis.name)
            .chain(body.axis_names().iter().copied())
            .collect();
        Readers {
            by,
            stmts,
            reads: under(body, frame).axis_dependencies(),
            bound,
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

    /// The coordinates the one reader of a value moves with, where it has one in the body and that is no store:
    /// what its operands read and what its own expressions name. `None` for a value read from outside, by a store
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
            out.extend(self.read(name));
        }
        for expression in stmt.expressions() {
            out.extend(
                expression
                    .free_vars()
                    .into_iter()
                    .filter(|name| self.bound.contains(name)),
            );
        }
        Some(out)
    }
}

/// Whether the loops `repeating` a value are the value's own repeated work: its reader moves with one of them. A
/// reader that moves with none is repeated with it, and the repeated work is the reader's, which is the value to
/// name.
fn names_the_repetition(repeating: &[Name], reader: Option<&HashSet<Name>>) -> bool {
    !repeating.is_empty()
        && reader.is_none_or(|moves| repeating.iter().any(|name| moves.contains(name)))
}

/// The loops of `around` that repeat a value which reads the coordinates `read`: the ones outside the innermost
/// coordinate it reads that it does not read. Placement holds a value at the innermost loop it reads, so it runs
/// once for every trip of these.
fn repeating(around: &[Name], read: &HashSet<Name>) -> Vec<Name> {
    let Some(innermost) = around.iter().rposition(|name| read.contains(name)) else {
        return Vec::new();
    };
    around[..innermost]
        .iter()
        .filter(|name| !read.contains(name))
        .copied()
        .collect()
}

// --- which values are made subroutines ------------------------------------------------------------------

/// `body` under loops over `around`, outermost first: the kernel a place's statements run in.
fn under(body: &Body, around: &[Arc<Axis>]) -> Body {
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
                    &repeating(stack, &readers.read(*name)),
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

/// The places of one kernel with the values that are repeated work made subroutines: the subroutines rebuilt, by
/// the object each was.
#[derive(Default)]
struct Places {
    done: HashMap<usize, Arc<Subroutine>>,
}

impl Places {
    /// One place: the subroutines it calls rebuilt first, then its own values.
    fn place(&mut self, body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Result<Body> {
        let mut out = body.try_map_stmts(&mut |stmt| {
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
        for group in heads(&out, around, roots) {
            // Named as it is made: the next value's subroutine calls it, and is told from others by its content.
            if let Some((kept, _)) = outline_values(&out, &group, around, roots)? {
                out = canonical_calls(&kept)?;
            }
        }
        Ok(out)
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
