//! The subroutines of a normal form. A body's normal form holds its calls, and each subroutine it calls is canonical
//! itself: named by its content, its parameters `p0..`, its body in normal form, and one object per content and
//! buffer binding, so two calls of one subroutine agree by object wherever they were built.
//!
//! A subroutine's content is the kernel that stores it: its body under loops over its parameters, with one store of
//! its result at those parameters. That kernel's normal form is the subroutine's, with the parameter loops taken
//! off. Its name is the digest of that form's text with the buffers as placeholders, so one definition bound to
//! other buffers keeps its name, and the form a subroutine takes depends on the subroutine alone: two spellings the
//! normal form leaves apart are two subroutines.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use sha2::Digest;

use super::normalize_body;
use super::seeds::read_recurrence_seeds;
use crate::body::{Body, Subroutine};
use crate::expr::Expression;
use crate::field::{Exprs, Names, SubroutineRef};
use crate::identity::canonicalize_identity;
use crate::statement::{Call, Loop, Statement, Write};
use crate::text::definition_text;
use crate::{Error, Name, Result};

/// The buffer the storing kernel writes; no body reads it.
pub(crate) const RETURN: &str = "_return";

/// How many digits of its content's digest a subroutine's name holds, as a kernel's name does.
const NAME_DIGITS: usize = 12;

type Table = Mutex<HashMap<(String, Names), Weak<Subroutine>>>;

/// The canonical subroutines alive in this process, by content and buffer binding.
fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `body` with every call, at any depth, naming the canonical form of its subroutine.
pub(crate) fn canonical_calls(body: &Body) -> Result<Body> {
    let mut seen: HashMap<usize, Arc<Subroutine>> = HashMap::new();
    body.try_map_stmts(&mut |stmt| {
        let Statement::Call(call) = &**stmt else {
            return Ok(Some(stmt.clone()));
        };
        let key = Arc::as_ptr(&call.target.0) as usize;
        let target = match seen.get(&key) {
            Some(target) => target.clone(),
            None => {
                let target = canonical_subroutine(&call.target.0)?;
                seen.insert(key, target.clone());
                target
            }
        };
        Ok(Some(if Arc::ptr_eq(&target, &call.target.0) {
            stmt.clone()
        } else {
            Arc::new(Statement::Call(Call {
                target: SubroutineRef(target),
                ..call.clone()
            }))
        }))
    })
}

/// The canonical form of `sub`: itself when it is one.
pub fn canonical_subroutine(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    if sub.canonical {
        return Ok(sub.clone());
    }
    if !sub.is_recurrence() {
        return interned(formed(sub)?);
    }
    // A recurrence stays in a stored kernel, so the form it takes must not move with the names of the buffers it
    // reads: it is formed over stand-ins, one per buffer in the order the identity of its storing kernel ranks them,
    // and bound back.
    let identity = canonicalize_identity(&storing(sub)?, false, None)?;
    let mut ranked: Vec<Name> = identity
        .arguments
        .iter()
        .copied()
        .filter(|name| sub.buffers.contains(name))
        .collect();
    for name in sub.buffers.iter() {
        if !ranked.contains(name) {
            ranked.push(*name);
        }
    }
    let stand_ins: HashMap<Name, Name> = ranked
        .iter()
        .enumerate()
        .map(|(position, name)| (*name, Name::from(format!("_r{position}").as_str())))
        .collect();
    let back: HashMap<Name, Name> = stand_ins
        .iter()
        .map(|(name, stand_in)| (*stand_in, *name))
        .collect();
    let spelled = sub.with_buffers(sub.buffers.iter().map(|name| stand_ins[name]).collect());
    bound(&*formed(&spelled)?, &back)
}

/// The canonical `sub` with its buffers renamed by `names`: canonical too, its seed with it, and every subroutine
/// its body calls the canonical one of its new binding.
fn bound(sub: &Subroutine, names: &HashMap<Name, Name>) -> Result<Arc<Subroutine>> {
    let renamed = sub.with_buffers(sub.buffers.iter().map(|name| names[name]).collect());
    let body = canonical_calls(&renamed.body)?;
    let seed = sub
        .seed
        .as_ref()
        .map(|seed| bound(seed, names))
        .transpose()?;
    interned(Arc::new(Subroutine {
        name: renamed.name,
        axes: renamed.axes.clone(),
        body,
        result: renamed.result,
        seed,
        buffers: renamed.buffers.clone(),
        canonical: true,
    }))
}

/// The kernel that stores `sub`: its body under loops over its parameters, with one store of its result at them, in
/// normal form.
fn storing(sub: &Subroutine) -> Result<Body> {
    let at: Exprs = sub
        .axes
        .iter()
        .map(|axis| Expression::var(axis.name.as_ref()))
        .collect();
    let mut nest: Vec<Arc<Statement>> = sub.body.stmts().to_vec();
    nest.push(Arc::new(Statement::Write(Write {
        output: Name::from(RETURN),
        index: at,
        values: Arc::from([sub.result]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    })));
    let mut stored = Body::new(nest);
    for axis in sub.axes.iter().rev() {
        stored = Body::new(vec![Arc::new(Statement::Loop(Loop {
            axis: axis.clone(),
            body: stored,
            unroll: false,
            seed: true,
            unrolled: false,
            range: None,
            step: None,
        }))]);
    }
    let mut stored = normalize_body(&stored)?;
    if let Some(seed) = &sub.seed {
        // A read of a recurrence at a cell no earlier step defined is a read of its seed.
        let read = read_recurrence_seeds(&stored, seed)?;
        if !read.ptr_eq(&stored) {
            stored = normalize_body(&read)?;
        }
    }
    Ok(stored)
}

/// The canonical form of `sub`, its buffers as it spells them.
fn formed(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    let stored = storing(sub)?;
    // The parameter loops are the ones around the store; what lies beside them is the subroutine's body.
    let mut flat: Vec<Arc<Statement>> = Vec::new();
    let mut around: Vec<Arc<crate::axis::Axis>> = Vec::new();
    let store = unnest(&stored, &mut flat, &mut around)?
        .ok_or_else(|| Error::Value("a subroutine's storing kernel lost its store".into()))?;
    let mut rename: HashMap<Name, Name> = HashMap::new();
    let mut axes = Vec::with_capacity(sub.axes.len());
    for (position, (entry, given)) in store.index.iter().zip(sub.axes.iter()).enumerate() {
        let name = Name::from(format!("p{position}").as_str());
        // A parameter of one value has no loop left: it keeps its extent and nothing reads it.
        let axis = match entry.as_var() {
            Some(bound) => {
                rename.insert(*bound, name);
                around
                    .iter()
                    .find(|axis| axis.name == *bound)
                    .ok_or_else(|| {
                        Error::Value("a subroutine is stored at a name no loop binds".into())
                    })?
                    .clone()
            }
            None => given.clone(),
        };
        axes.push(axis.renamed(&mut |_| Some(name)));
    }
    let body = Body::new(
        flat.iter()
            .map(|stmt| Statement::rename(stmt, &rename))
            .collect(),
    );
    let axes: crate::field::Axes = axes.into();
    let seed = sub.seed.as_ref().map(canonical_subroutine).transpose()?;
    let unnamed = Subroutine::new(
        Name::from("s"),
        axes.clone(),
        body.clone(),
        store.values[0],
        seed.clone(),
    )?;
    let placeholders: Names = (0..unnamed.buffers.len())
        .map(|position| Name::from(format!("_b{position}").as_str()))
        .collect();
    let text = definition_text(&unnamed.with_buffers(placeholders))?.join("\n");
    // A size hint guides tuning and is no part of a kernel's identity, so it is no part of a seam's name: one
    // kernel offers the same seams whatever size its program was hinted at. The table still tells two hints apart.
    let key = digest(&without_hints(&text));
    let name = Name::from(format!("s_{}", &key[..NAME_DIGITS]).as_str());
    Subroutine::canonical(name, axes, body, store.values[0], seed)
}

/// The one object of `canonical`'s content and buffer binding.
fn interned(canonical: Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    let placeholders: Names = (0..canonical.buffers.len())
        .map(|position| Name::from(format!("_b{position}").as_str()))
        .collect();
    let text = definition_text(&canonical.with_buffers(placeholders))?.join("\n");
    let mut table = table().lock().unwrap();
    let slot = (digest(&text), canonical.buffers.clone());
    if let Some(known) = table.get(&slot).and_then(Weak::upgrade) {
        return Ok(known);
    }
    if table.len() >= 4096 && table.len().is_power_of_two() {
        table.retain(|_, held| held.strong_count() > 0);
    }
    table.insert(slot, Arc::downgrade(&canonical));
    Ok(canonical)
}

fn digest(text: &str) -> String {
    sha2::Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// `text` with every size hint (`~N` after an extent, the one place the text spells `~`) taken off.
fn without_hints(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '~' {
            while chars.peek().is_some_and(char::is_ascii_digit) {
                chars.next();
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// The statements of the storing kernel with the loops around its store taken off, the loops in `around` and the
/// store returned.
fn unnest(
    body: &Body,
    flat: &mut Vec<Arc<Statement>>,
    around: &mut Vec<Arc<crate::axis::Axis>>,
) -> Result<Option<Write>> {
    let mut store = None;
    for stmt in body.stmts() {
        match &**stmt {
            Statement::Write(write) if write.output == Name::from(RETURN) => {
                store = Some(write.clone());
            }
            Statement::Loop(l) if stores(&l.body) => {
                around.push(l.axis.clone());
                store = unnest(&l.body, flat, around)?;
            }
            _ => flat.push(stmt.clone()),
        }
    }
    Ok(store)
}

fn stores(body: &Body) -> bool {
    body.iter_stmts().iter().any(
        |stmt| matches!(&**stmt, Statement::Write(write) if write.output == Name::from(RETURN)),
    )
}
