//! The rule for what stays a subroutine: one stays only where it names repeated work.
//!
//! Repeated work is a recurrence with its seed, a value read more than once, and a value a loop repeats that
//! placement cannot move out of that loop (it reads a coordinate bound further in, and not that loop's). Every use
//! counts: two readers at one cell are two, and a store is one. A copy passes its readers on to what it copies. A
//! subroutine that computes nothing (a load, a constant, a copy, another subroutine's value) never stays.
//!
//! The rule reads the whole kernel, callers ahead of what they call. A subroutine that stays is a place of its own:
//! its parameters are the coordinates around its body. One that goes is read where each of its calls stood, so what
//! it calls is counted there. A value no subroutine holds is made one where the same rule names it
//! ([`super::outline`]), whether fusion made it one or not.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::calls::{expand_but, object};
use super::canonical_subroutine;
use super::outline::{folded, outline_value};
use crate::axis::Axis;
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::SubroutineRef;
use crate::statement::{Call, Loop, Statement};
use crate::{Name, Result};

/// `body`, in the normal form of its operations, one step nearer the form the rule gives it: the calls that name no
/// repeated work written out, or else the values that are repeated work made subroutines. `body` itself where
/// neither changes it.
pub(crate) fn repeated_work(body: &Body) -> Result<Body> {
    let written = expand_but(body, &staying(body))?;
    if !written.ptr_eq(body) {
        return Ok(written);
    }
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

// --- which calls stay -----------------------------------------------------------------------------------

/// One call of a subroutine, where the kernel reads it once the subroutines that go are written out: the place (the
/// subroutine that stays whose body holds it, none for the kernel's own), the coordinates around it there, outermost
/// first, its arguments over them, how many statements read its value, and the coordinates its one reader moves
/// with, where it has one.
struct Site {
    around: Vec<Name>,
    args: Vec<Expression>,
    uses: usize,
    reader: Option<HashSet<Name>>,
}

impl Site {
    /// Whether a loop around the call repeats it. An argument that reads a value, as a gather's index does, moves
    /// with whatever that value reads: the call is taken to read every coordinate.
    fn repeated(&self) -> bool {
        let read: HashSet<Name> = self.args.iter().flat_map(|arg| arg.free_vars()).collect();
        read.iter().all(|name| self.around.contains(name))
            && names_the_repetition(&repeating(&self.around, &read), self.reader.as_ref())
    }
}

/// The calls of the kernel, by the subroutine called.
#[derive(Default)]
struct Sites {
    by: HashMap<usize, Vec<Site>>,
}

/// One body read for its calls: where it stands and how its own names are spelled there.
struct Read<'a> {
    /// The parameters of the body, where it is a subroutine's.
    frame: &'a [Arc<Axis>],
    /// What each parameter is where the body is read: nothing for a place of its own, the arguments of the call
    /// for a subroutine written out.
    passed: &'a HashMap<Name, Expression>,
    /// How many statements read the body's result outside it.
    outside: &'a [(Name, usize)],
    /// What spells the body's own loops apart from every other body written out in the place.
    tag: &'a str,
}

impl Sites {
    /// Record the calls of `body`, read as `how` says under the coordinates `around`.
    fn read(&mut self, body: &Body, around: &mut Vec<Name>, how: &Read) {
        let readers = Readers::of(body, how.frame);
        self.scope(body, around, how.passed, &readers, how);
    }

    fn scope(
        &mut self,
        body: &Body,
        around: &mut Vec<Name>,
        passed: &HashMap<Name, Expression>,
        readers: &Readers,
        how: &Read,
    ) {
        for stmt in body.stmts() {
            match &**stmt {
                Statement::Loop(l) if !how.tag.is_empty() => {
                    let spelled = Name::new(&format!("{}{}", l.axis.name, how.tag));
                    let mut inner = passed.clone();
                    inner.insert(l.axis.name, Expression::var(&spelled));
                    around.push(spelled);
                    self.scope(&l.body, around, &inner, readers, how);
                    around.pop();
                }
                Statement::Loop(l) => {
                    around.push(l.axis.name);
                    self.scope(&l.body, around, passed, readers, how);
                    around.pop();
                }
                Statement::Call(call) => {
                    let mut read_from = Vec::new();
                    readers.of_value(call.name, how.outside, &mut read_from);
                    // The reader's coordinates as the place spells them.
                    let reader = readers.reader_moves(&read_from).map(|moves| {
                        moves
                            .into_iter()
                            .flat_map(|name| match passed.get(&name) {
                                Some(given) => given.free_vars(),
                                None => vec![name],
                            })
                            .collect()
                    });
                    self.by
                        .entry(object(&call.target.0))
                        .or_default()
                        .push(Site {
                            around: around.clone(),
                            args: call.args.iter().map(|arg| arg.substitute(passed)).collect(),
                            uses: read_from.len(),
                            reader,
                        });
                }
                _ => {
                    for child in stmt.nested() {
                        self.scope(&child, around, passed, readers, how);
                    }
                }
            }
        }
    }
}

/// Every subroutine `body` reaches, through calls and seeds, callers ahead of what they call.
fn reached(body: &Body) -> Vec<Arc<Subroutine>> {
    fn visit(body: &Body, seen: &mut HashSet<usize>, out: &mut Vec<Arc<Subroutine>>) {
        for stmt in body.iter_stmts() {
            if let Statement::Call(call) = &*stmt {
                target(&call.target.0, seen, out);
            }
        }
    }
    fn target(sub: &Arc<Subroutine>, seen: &mut HashSet<usize>, out: &mut Vec<Arc<Subroutine>>) {
        if seen.insert(object(sub)) {
            visit(&sub.body, seen, out);
            if let Some(seed) = &sub.seed {
                target(seed, seen, out);
            }
            out.push(sub.clone());
        }
    }
    let mut out = Vec::new();
    visit(body, &mut HashSet::new(), &mut out);
    out.reverse();
    out
}

/// The subroutines of `body` that stay, by object.
fn staying(body: &Body) -> HashSet<usize> {
    let order = reached(body);
    let mut stay: HashSet<usize> = order
        .iter()
        .filter(|sub| sub.is_recurrence())
        .flat_map(|sub| {
            [object(sub)]
                .into_iter()
                .chain(sub.seed.as_ref().map(object))
        })
        .collect();
    let own = HashMap::new();
    let mut sites = Sites::default();
    let kernel = Read {
        frame: &[],
        passed: &own,
        outside: &[],
        tag: "",
    };
    sites.read(body, &mut Vec::new(), &kernel);
    for (index, sub) in order.iter().enumerate() {
        let key = object(sub);
        let found = sites.by.remove(&key).unwrap_or_default();
        let works = sub.body.iter_stmts().iter().any(|stmt| computes(stmt));
        let read: usize = found.iter().map(|site| site.uses).sum();
        if works && (read >= 2 || found.iter().any(Site::repeated)) {
            stay.insert(key);
        }
        if std::env::var("EMMY_DEBUG_RULE").is_ok() {
            eprintln!(
                "STAY {} works={works} uses={read} sites={:?} stays={}",
                sub.name,
                found
                    .iter()
                    .map(|site| (
                        site.around
                            .iter()
                            .map(|n| n.to_string())
                            .collect::<Vec<_>>()
                            .join(","),
                        site.args
                            .iter()
                            .map(|a| a.text())
                            .collect::<Vec<_>>()
                            .join(","),
                        site.uses,
                        site.reader.as_ref().map(|r| {
                            let mut v: Vec<String> = r.iter().map(|n| n.to_string()).collect();
                            v.sort();
                            v.join(",")
                        }),
                        site.repeated()
                    ))
                    .collect::<Vec<_>>(),
                stay.contains(&key)
            );
        }
        if stay.contains(&key) {
            // A place of its own: its value is computed at each of its cells, and read from there once.
            let place = Read {
                frame: &sub.axes,
                passed: &own,
                outside: &[(sub.result, 1)],
                tag: "",
            };
            sites.read(&sub.body, &mut sub.params(), &place);
            continue;
        }
        // Written out where it is read: what it calls is read there, at the coordinates it passes on.
        for (number, site) in found.iter().enumerate() {
            let passed: HashMap<Name, Expression> = sub
                .params()
                .into_iter()
                .zip(site.args.iter().cloned())
                .collect();
            let written = Read {
                frame: &sub.axes,
                passed: &passed,
                outside: &[(sub.result, site.uses)],
                tag: &format!("__{index}_{number}"),
            };
            sites.read(&sub.body, &mut site.around.clone(), &written);
        }
    }
    stay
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

/// The values of `body` that are repeated work and no subroutine yet, each after the values it reads. `around` are
/// the coordinates bound around `body` and `roots` the values read from outside it.
///
/// A value a loop repeats is one only where its reader is not repeated with it: the reader reads that loop's
/// coordinate, or is a store. Otherwise the repeated work is the reader's, which is the value to name.
fn heads(body: &Body, around: &[Arc<Axis>], roots: &[Name]) -> Vec<Name> {
    let readers = Readers::of(body, around);
    let outside: Vec<(Name, usize)> = roots.iter().map(|root| (*root, 1)).collect();
    let mut found = Vec::new();
    let mut stack: Vec<Name> = around.iter().map(|axis| axis.name).collect();
    let mut consider = |name: Name, stmt: &Statement, stack: &[Name]| {
        if !computes(stmt) || roots.contains(&name) {
            return;
        }
        let mut read_from = Vec::new();
        readers.of_value(name, &outside, &mut read_from);
        let loops = repeating(stack, &readers.read(name));
        if read_from.len() >= 2
            || (!read_from.is_empty()
                && names_the_repetition(&loops, readers.reader_moves(&read_from).as_ref()))
        {
            found.push(name);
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
                    // A reduction is read after the loop that folds it, under the loops around that one.
                    for name in l.body.defined_states() {
                        if let Some(accum) = folded(l, *name) {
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
        for head in heads(&out, around, roots) {
            if let Some((kept, target)) = outline_value(&out, head, around, roots)? {
                if std::env::var("EMMY_DEBUG_RULE").is_ok() {
                    eprintln!(
                        "HEAD {head} in place of {} stmts around {:?} -> {}\n{}",
                        out.statement_count(),
                        around
                            .iter()
                            .map(|a| a.name.to_string())
                            .collect::<Vec<_>>(),
                        target.name,
                        crate::text::definition_text(&target)
                            .unwrap_or_default()
                            .join("\n")
                    );
                }
                out = kept;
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
