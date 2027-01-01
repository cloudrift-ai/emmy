//! The subroutines a kernel calls. A canonical subroutine is one object per content, buffer binding and expected sizes
//! of its symbolic loops (equality leaves a size out, and a table that hands an axis back must name it), so two calls of
//! one subroutine agree by object wherever they were built, and bound to other buffers it is the canonical one of that
//! binding (`Subroutine::with_buffers`).
//!
//! A subroutine is named by the hash of its text as it stands (`canonical_subroutine`). No form is taken of it
//! first, so two spellings of one computation are two subroutines, as two spellings of a kernel are two bodies.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::axis::Axis;
use crate::body::{Body, Seed, Subroutine, unique};
use crate::expr::Expression;
use crate::field::Names;
use crate::statement::{Loop, Statement, Write};
use crate::{Error, Name, Result};

/// The buffer the storing kernel writes; no body reads it.
pub(crate) const RETURN: &str = "_return";

type Table = Mutex<HashMap<(String, Names, Vec<i64>), Weak<Subroutine>>>;

/// The canonical subroutines alive in this process, by content and buffer binding.
fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The definition of `sub` with every name in it, its own and its buffers' among them, by the order it is first met in:
/// what two spellings of one definition share, and what a canonical subroutine is named by.
pub(crate) fn content_of(sub: &Subroutine) -> Result<String> {
    let mut names = HashSet::new();
    let mut buffers = HashSet::new();
    crate::identity::named(&sub.body, &mut names, &mut buffers);
    names.insert(sub.name);
    names.extend(sub.params());
    names.extend(sub.buffers.iter().copied());
    names.extend(buffers);
    let text = crate::text::print::definition_text(sub)?.join("\n");
    Ok(crate::identity::renamed(&text, &names, &[]).0)
}

/// The canonical form of `sub`: itself when it is one, else the subroutine as it stands under the name of its
/// content, with each subroutine it reaches the same. The content is its text with every name replaced by the order
/// it is first met in, so the name follows no name, a buffer's least of all. How many digits of the hash the name
/// holds is how many a kernel's name holds.
pub fn canonical_subroutine(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    if sub.canonical.is_some() {
        return Ok(sub.clone());
    }
    sub.map_reached(&mut |sub| {
        if sub.canonical.is_some() {
            return Ok::<_, Error>(sub);
        }
        let content = content_of(&sub)?;
        let hash = blake3::hash(content.as_bytes()).to_hex();
        let (body, result) = names_in_order(&sub);
        let named = Subroutine {
            name: Name::new(&format!("s_{}", &hash.as_str()[..12])),
            axes: sub.axes.clone(),
            body,
            result,
            seed: sub.seed.clone(),
            buffers: sub.buffers.clone(),
            open: sub.open,
            canonical: Some(content.into()),
            number: sub.number.clone(),
        };
        Ok(interned(Arc::new(named)))
    })
}

/// The body and the result of `sub` with what it defines named by the order it is first met in. A process holds one
/// object for one content, so under the names of the first body it met, a kernel that calls it would follow what the
/// process lowered before.
fn names_in_order(sub: &Subroutine) -> (Body, Name) {
    let params: HashSet<Name> = sub.params().into_iter().collect();
    let stmts = sub.body.stmts();
    let bound: HashSet<Name> = (sub.body.defined().iter().copied())
        .chain(sub.body.axis_names().iter().copied())
        .filter(|name| !params.contains(name))
        .collect();
    let (locals, read): (Vec<Name>, Vec<Name>) = unique(stmts.iter().flat_map(|stmt| stmt.names()))
        .into_iter()
        .partition(|name| bound.contains(name));
    let mut taken = params;
    taken.extend(read.iter().chain(sub.buffers.iter()));
    let names = (0..).map(|at| Name::new(&format!("v{at}")));
    let names = names.filter(|name| !taken.contains(name));
    let mapping: HashMap<Name, Name> = locals.iter().copied().zip(names).collect();
    let named = stmts.iter().map(|stmt| Statement::rename(stmt, &mapping));
    let result = mapping.get(&sub.result).copied().unwrap_or(sub.result);
    (Body::new(named.collect::<Vec<_>>()), result)
}

/// The content of every canonical subroutine `body` calls, at any depth, by name: what `body`'s text leaves out of
/// them, and [`with_contents`] puts back.
pub fn canonical_contents(body: &Body) -> Result<Vec<(Name, Arc<str>)>> {
    let mut out = Vec::new();
    body.map_reached(&mut |sub| {
        out.extend(
            sub.canonical
                .iter()
                .map(|content| (sub.name, content.clone())),
        );
        Ok::<_, Error>(sub)
    })?;
    Ok(out)
}

/// `body`, read back from the text of a body whose canonical subroutines had `contents`, with each of them the
/// canonical object again. A text holds a subroutine's every statement and not that it is the canonical form, so a
/// body read back from its text alone calls other objects than the body it was: two calls of one subroutine no
/// longer agree by object with a call formed beside them.
pub fn with_contents(body: &Body, contents: &[(Name, Arc<str>)]) -> Result<Body> {
    let contents: HashMap<Name, Arc<str>> = contents.iter().cloned().collect();
    body.map_reached(&mut |sub| {
        let content = contents.get(&sub.name).filter(|_| sub.canonical.is_none());
        Ok(content.map_or_else(|| sub.clone(), |held| with_content(&sub, held.clone())))
    })
}

/// `sub`, built again from the parts of a canonical subroutine of `content`, as the canonical object of it.
pub fn with_content(sub: &Subroutine, content: Arc<str>) -> Arc<Subroutine> {
    let (body, result) = names_in_order(sub);
    interned(Arc::new(Subroutine {
        name: sub.name,
        axes: sub.axes.clone(),
        body,
        result,
        seed: sub.seed.clone(),
        buffers: sub.buffers.clone(),
        open: sub.open,
        canonical: Some(content),
        number: sub.number.clone(),
    }))
}

/// `sub`'s body under loops over its parameters, with one store of its result to `output` at them, as it stands.
pub(crate) fn nest(sub: &Subroutine, output: &str) -> Body {
    storing_nest(sub.body.stmts().to_vec(), &sub.axes, sub.result, output)
}

/// `stmts` under loops over `cells`, with one store of their value `result` to `output` at those.
pub(crate) fn storing_nest(
    mut stmts: Vec<Arc<Statement>>,
    cells: &[Arc<Axis>],
    result: Name,
    output: &str,
) -> Body {
    stmts.push(Arc::new(Statement::Write(Write {
        output: Name::from(output),
        index: (cells.iter())
            .map(|axis| Expression::var(&axis.name))
            .collect(),
        values: Arc::from([result]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    })));
    (cells.iter().rev()).fold(Body::new(stmts), |inner, axis| {
        Body::new(vec![Loop::over(axis.clone(), inner)])
    })
}

/// The size every symbolic loop `sub` holds or reads is expected at, its parameters first. No content names it, and
/// one kernel is compiled at two sizes in one process.
fn sizes(sub: &Subroutine, read: &mut HashSet<*const Subroutine>, out: &mut Vec<i64>) {
    if !read.insert(std::ptr::from_ref(sub)) {
        return;
    }
    out.extend(sub.axes.iter().filter_map(|axis| axis.extent.hint));
    for stmt in sub.body.iter_stmts() {
        match &*stmt {
            Statement::Loop(nest) => out.extend(nest.axis.extent.hint),
            Statement::Call(call) => sizes(&call.target, read, out),
            _ => {}
        }
    }
    if let Some(seed) = sub.seed.as_ref().and_then(Seed::value) {
        sizes(seed, read, out);
    }
}

/// The one object of `canonical`'s content and buffer binding, at the sizes it is expected at.
pub(crate) fn interned(canonical: Arc<Subroutine>) -> Arc<Subroutine> {
    let content = canonical.canonical.as_deref().unwrap_or_default();
    let mut expected = Vec::new();
    sizes(&canonical, &mut HashSet::new(), &mut expected);
    let slot = (content.to_string(), canonical.buffers.clone(), expected);
    let mut table = table().lock().unwrap();
    if let Some(known) = table.get(&slot).and_then(Weak::upgrade) {
        return known;
    }
    if table.len() >= 4096 && table.len().is_power_of_two() {
        table.retain(|_, held| held.strong_count() > 0);
    }
    table.insert(slot, Arc::downgrade(&canonical));
    canonical
}
