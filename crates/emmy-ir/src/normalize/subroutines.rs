//! The subroutines of a normal form. A body's normal form holds its calls, and each subroutine it calls is canonical
//! itself: named by its content, its parameters `p0..`, its body in normal form, and one object per content and
//! buffer binding, so two calls of one subroutine agree by object wherever they were built. A canonical subroutine
//! bound to other buffers is the canonical one of that binding (`Subroutine::with_buffers`).
//!
//! A subroutine's content is the kernel that stores it: its body under loops over its parameters, with one store of its
//! result at those parameters. That kernel's normal form is the subroutine's, with the parameter loops taken off. Its
//! name is the digest of that form's text with the buffers as placeholders and no load saying its type, so one
//! definition bound to other buffers keeps its name, and the form a subroutine takes depends on the subroutine alone:
//! two spellings the normal form leaves apart are two subroutines. A normal form orders what commutes by name, so the
//! form is taken over stand-ins for the buffers, in the order the identity of the storing kernel ranks them: neither
//! the form nor the name moves with what the buffers are called.
//!
//! A state a subroutine reads and does not own is a buffer to all of this, as it is to the rule: the form is taken
//! with a stand-in loaded where the state is read, and the subroutine is that form bound back
//! (`Subroutine::bound`). So one definition bound to two states, or to a state and a buffer, keeps its name too.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use sha2::Digest;

use super::operations;
use super::seeds::read_recurrence_seeds;
use crate::axis::Axis;
use crate::body::{Body, Seed, Source, Subroutine};
use crate::field::Names;
use crate::identity::canonicalize_identity;
use crate::statement::{Loop, Statement, StatementType, Write};
use crate::text::definition_text;
use crate::types::literal_binding;
use crate::{Error, Name, Result};

/// The buffer the storing kernel writes; no body reads it.
pub(crate) const RETURN: &str = "_return";

pub(crate) fn is_store(name: &Name) -> bool {
    *name == Name::from(RETURN)
}

/// How many digits of its number a subroutine's name holds, as a kernel's name does.
const NAME_DIGITS: usize = 12;

/// What a canonical subroutine is bound to at one of its sources: a state by the object its recurrence is, which
/// the subroutine keeps alive for as long as its own entry is.
#[derive(PartialEq, Eq, Hash)]
enum Bound {
    Buffer(Name),
    State(usize),
    Own,
}

type Table = Mutex<HashMap<(String, Vec<Bound>), Weak<Subroutine>>>;

/// The canonical subroutines alive in this process, by content and by what each is bound to.
fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `body` with every call, at any depth, naming the canonical form of its subroutine.
pub(crate) fn canonical_calls(body: &Body) -> Result<Body> {
    body.map_reached(&mut |sub| canonical(&sub))
}

/// The canonical form of `sub`: itself when it is one.
pub fn canonical_subroutine(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    match sub.canonical.is_some() {
        true => Ok(sub.clone()),
        false => sub.map_reached(&mut |sub| canonical(&sub)),
    }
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
    interned(Arc::new(Subroutine {
        name: sub.name,
        axes: sub.axes.clone(),
        body: sub.body.clone(),
        result: sub.result,
        seed: sub.seed.clone(),
        buffers: sub.buffers.clone(),
        open: sub.open,
        canonical: Some(content),
        number: sub.number.clone(),
        sources: std::sync::OnceLock::new(),
    }))
}

/// The canonical form of `sub`, every subroutine it reads canonical already.
fn canonical(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    if sub.canonical.is_some() {
        return Ok(sub.clone());
    }
    // A state is a buffer to the form: it is taken with a stand-in loaded wherever `sub` reads one, and bound back.
    let sources = sub.sources();
    let stand_in = |position: usize| Name::from(format!("_s{position}").as_str());
    let stood = sources
        .iter()
        .enumerate()
        .map(|(position, source)| match source {
            Source::Buffer(_) => source.clone(),
            _ => Source::Buffer(stand_in(position)),
        });
    let formed = over_buffers(&sub.rebound(&stood.collect::<Vec<_>>(), true)?)?;
    let states: HashMap<Name, &Source> = (sources.iter().enumerate())
        .filter(|(_, source)| source.buffer().is_none())
        .map(|(position, source)| (stand_in(position), source))
        .collect();
    let back = formed.sources().iter().map(|source| match source {
        Source::Buffer(name) => states.get(name).map_or(source, |state| *state).clone(),
        _ => source.clone(),
    });
    formed.rebound(&back.collect::<Vec<_>>(), true)
}

/// The canonical form of `sub`, which reads buffers alone and its own state.
fn over_buffers(sub: &Arc<Subroutine>) -> Result<Arc<Subroutine>> {
    // Formed over stand-ins, one per buffer in the order the identity of its storing kernel ranks them, and bound
    // back: one kernel offers the same seams whatever its buffers are called, and a recurrence, which stays in a
    // stored kernel, keeps one form.
    let stored = storing(sub)?;
    let identity = canonicalize_identity(&stored, false, None)?;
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
    // The second pass starts from the form the first gave. Where that form is final, only the order of what commutes is
    // taken anew over the stand-ins; where it is not, the pass takes it further.
    let canonical = self::formed(&spelled, &operations(&stored.rename_buffers(&stand_ins))?)?;
    Ok(canonical.with_buffers(canonical.buffers.iter().map(|name| back[name]).collect()))
}

/// `sub`'s body under loops over its parameters, with one store of its result to `output` at them, as it stands.
pub(crate) fn nest(sub: &Subroutine, output: &str) -> Body {
    let mut nest: Vec<Arc<Statement>> = sub.body.stmts().to_vec();
    nest.push(Arc::new(Statement::Write(Write {
        output: Name::from(output),
        index: sub.its_cell(),
        values: Arc::from([sub.result]),
        value_dtype: None,
        atomic: false,
        swizzle: Name::from("NONE"),
    })));
    let mut stored = Body::new(nest);
    for axis in sub.axes.iter().rev() {
        stored = Body::new(vec![Loop::over(axis.clone(), stored)]);
    }
    stored
}

/// The kernel that stores `sub`: its body under loops over its parameters, with one store of its result at them, in
/// normal form.
fn storing(sub: &Subroutine) -> Result<Body> {
    let mut stored = operations(&nest(sub, RETURN))?;
    if let Some(seed) = &sub.seed {
        // A read of a recurrence at a cell no earlier step defined is a read of its seed.
        let read = read_recurrence_seeds(&stored, &in_place(seed.clone()))?;
        if !read.ptr_eq(&stored) {
            stored = operations(&read)?;
        }
    }
    Ok(stored)
}

/// The canonical form of `sub`, its buffers as it spells them, and `stored` the kernel that stores it.
fn formed(sub: &Arc<Subroutine>, stored: &Body) -> Result<Arc<Subroutine>> {
    // The parameter loops are the ones around the store; what lies beside them is the subroutine's body.
    let (mut flat, around, store) = unnest(stored, &is_store)?;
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
    // One scope binds every parameter, so the body is the normal form of that one scope. The nest held a value in
    // the loop of the last parameter it reads, and which values stood together there followed the parameters'
    // order: two reductions over one range were one loop under one order and two under another.
    flat.push(Arc::new(Statement::Write(store.clone())));
    let scope = operations(&Body::new(
        flat.iter()
            .map(|stmt| Statement::rename(stmt, &rename))
            .collect(),
    ))?;
    let (store, body) = match scope.stmts().split_last() {
        Some((last, rest)) => match &**last {
            Statement::Write(write) if is_store(&write.output) => {
                (write.clone(), Body::new(rest.to_vec()))
            }
            _ => return Err(Error::Value("a subroutine's body lost its store".into())),
        },
        None => return Err(Error::Value("a subroutine's body lost its store".into())),
    };
    let axes: crate::field::Axes = axes.into();
    let seed = sub
        .seed
        .as_ref()
        .map(|seed| seed.map(canonical_subroutine).map(in_place))
        .transpose()?;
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
    let spelled = unnamed.with_buffers(placeholders);
    let text = definition_text(&spelled)?.join("\n");
    // A size hint guides tuning, and the type a load says is its buffer's fact: the number reads neither, so one kernel
    // offers the same seams whatever size its program was hinted at, and whether or not its loads say their types. The
    // table still tells them apart.
    let name = Name::from(format!("s_{}", &unnamed.number().hex()[..NAME_DIGITS]).as_str());
    // The text names the seed and the subroutines the body calls, and a name leaves those two out: the content
    // holds theirs, so one object is one definition all the way down.
    let mut exact = text;
    for here in body.of_types(&[StatementType::Call]) {
        if let Statement::Call(call) = &**here.stmt() {
            for sub in call.subroutines() {
                exact.push('\n');
                exact.push_str(sub.canonical.as_deref().unwrap_or_default());
            }
        }
    }
    if let Some(content) = seed
        .as_ref()
        .and_then(Seed::value)
        .and_then(|seed| seed.canonical.as_deref())
    {
        exact.push('\n');
        exact.push_str(content);
    }
    let content = Arc::from(digest(&exact).as_str());
    Subroutine::canonical(name, axes, body, store.values[0], seed, content).map(interned)
}

/// `seed` written in place where it is one number and nothing else: a value that binds its result to a literal that
/// reads through as itself (`types::literal_binding`).
fn in_place(seed: Seed) -> Seed {
    let number = seed.value().and_then(|value| match value.body.stmts() {
        [only] => literal_binding(only).filter(|(name, _)| **name == value.result),
        _ => None,
    });
    match number.and_then(|(_, number)| number.as_literal().cloned()) {
        Some(number) => Seed::Number(number),
        None => seed,
    }
}

/// The one object of `canonical`'s content and of what it is bound to.
pub(crate) fn interned(canonical: Arc<Subroutine>) -> Arc<Subroutine> {
    let content = canonical.canonical.as_deref().unwrap_or_default();
    let bound = canonical.sources().iter().map(|source| match source {
        Source::Buffer(name) => Bound::Buffer(*name),
        Source::State(held) => Bound::State(Arc::as_ptr(&held.0) as usize),
        Source::Own => Bound::Own,
    });
    let slot = (content.to_string(), bound.collect::<Vec<_>>());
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

fn digest(text: &str) -> String {
    sha2::Sha256::digest(text.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The statements of a kernel that stores one value, the axes of the loops around its store, and the store.
pub(crate) type Unnested = (Vec<Arc<Statement>>, Vec<Arc<Axis>>, Write);

/// The kernel `body`, which stores one value, with the loops around its store taken off: its other statements, those
/// loops and the store. `is_store` tells the store by the buffer it writes.
pub(crate) fn unnest(body: &Body, is_store: &dyn Fn(&Name) -> bool) -> Result<Unnested> {
    let is_own = |stmt: &Arc<Statement>| matches!(&**stmt, Statement::Write(write) if is_store(&write.output));
    let (mut flat, mut around, mut scope) = (Vec::new(), Vec::new(), body.clone());
    loop {
        let mut within = None;
        for stmt in scope.stmts() {
            match &**stmt {
                Statement::Loop(l) if l.body.iter_stmts().iter().any(is_own) => {
                    around.push(l.axis.clone());
                    within = Some(l.body.clone());
                }
                _ if !is_own(stmt) => flat.push(stmt.clone()),
                _ => {}
            }
        }
        let store = scope.stmts().iter().find(|stmt| is_own(stmt)).cloned();
        match (store.as_deref(), within) {
            (Some(Statement::Write(write)), _) => return Ok((flat, around, write.clone())),
            (_, Some(body)) => scope = body,
            _ => {
                return Err(Error::Value(
                    "a kernel that stores one value lost its store".into(),
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalize::normalize_body;
    use crate::normalize::testing::*;

    fn called(body: &Body) -> Arc<Subroutine> {
        let calls = body.of_types(&[StatementType::Call]);
        match &**calls[0].stmt() {
            Statement::Call(call) => call.target.0.clone(),
            _ => unreachable!(),
        }
    }

    /// A subroutine's body is the normal form of the one scope that binds its parameters. Two reductions over one
    /// range are one loop there, whichever parameter each reads and whatever order the parameters stand in: under
    /// loops over the parameters one of them would stand in the outer loop and the other in the inner one.
    #[test]
    fn a_subroutines_body_is_one_scope_whatever_order_its_parameters_stand_in() {
        let loops = |text: &str| {
            let sub = canonical_subroutine(&called(&body(text))).unwrap();
            sub.body
                .iter_stmts()
                .iter()
                .filter(|stmt| matches!(&***stmt, Statement::Loop(_)))
                .count()
        };
        let one = "sub f(p0 in 0..4, p1 in 0..8) -> v0:
  for a2 in 0..16:
    in0 = load X[p0, a2]
    acc0 <- add(acc0, in0) over a2
  for a3 in 0..16:
    in1 = load Y[p1, a3]
    acc1 <- add(acc1, in1) over a3
  v0 = acc0 * acc1
for i in 0..4:
  for j in 0..8:
    v = call f[X, Y](i, j)
    out[i, j] = v";
        let other = "sub f(p0 in 0..8, p1 in 0..4) -> v0:
  for a2 in 0..16:
    in0 = load X[p1, a2]
    acc0 <- add(acc0, in0) over a2
  for a3 in 0..16:
    in1 = load Y[p0, a3]
    acc1 <- add(acc1, in1) over a3
  v0 = acc0 * acc1
for i in 0..4:
  for j in 0..8:
    v = call f[X, Y](j, i)
    out[i, j] = v";
        assert_eq!((loops(one), loops(other)), (1, 1));
    }

    /// A subroutine that reads the state of a recurrence, whose type is `f32`, and says the type of a value that
    /// follows from it. Its form is taken with a buffer of that type standing for the state, so it drops the type
    /// its operands give, as it does where a load says its buffer's: the subroutine is the one that never said it.
    #[test]
    fn a_state_is_a_buffer_of_its_type_to_the_form_of_a_subroutine_that_reads_it() {
        let reading = |said: &str| {
            let text = format!(
                "sub G(i in 0..4, c in 0..8) -> s seed 0.0:
  f32 x = load g[4 * c + i]
  back = recur(i - 1, c)
  s = x + back
sub decay(c in 0..8, j in 0..4) -> e:
  gi = call G[g](3, c)
  gj = call G[g](j, c)
  d = gi - gj
  {said}e = exp(d)
for c in 0..8:
  for j in 0..4:
    v = call decay[g](c, j)
    out[c, j] = v"
            );
            canonical_subroutine(&called(&body(&text))).unwrap()
        };
        let (said, unsaid) = (reading("f32 "), reading(""));
        assert!(Arc::ptr_eq(&said, &unsaid), "{}", text(&said.body));
        // It is bound to the recurrence, and bound to a buffer it is the same subroutine over that buffer.
        let [Source::State(held)] = said.sources() else {
            panic!("{:?}", said.sources())
        };
        assert!(held.is_recurrence());
        let loaded =
            canonical_subroutine(&said.bound(&[Source::Buffer(Name::from("X"))]).unwrap()).unwrap();
        assert_eq!(loaded.name, said.name);
        let back = canonical_subroutine(&loaded.bound(said.sources()).unwrap()).unwrap();
        assert!(Arc::ptr_eq(&back, &said));
    }

    #[test]
    fn a_body_read_back_from_its_text_with_its_contents_calls_the_objects_it_called() {
        // A scaled operand a column loop repeats: the normal form keeps it a subroutine. Its text read back calls
        // another object, which is no canonical form; with the contents beside the text it is the object again.
        let normal = normalize_body(&body(
            "for i in 0..4:
  r = load R[i]
  for j in 0..8:
    for k in 0..16:
      w = load W[j, k]
      x = load X[i, k]
      e = exp(x)
      n = e * r
      p = n * w
      s <- add(s, p) over k
    out[i, j] = s",
        ))
        .unwrap();
        let kept = called(&normal);
        assert!(kept.canonical.is_some(), "{}", text(&normal));
        let read = body(&text(&normal));
        assert!(called(&read).canonical.is_none());
        let back = with_contents(&read, &canonical_contents(&normal).unwrap()).unwrap();
        assert!(Arc::ptr_eq(&called(&back), &kept));
    }
}
