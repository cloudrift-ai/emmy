//! `Body`: a shared, immutable sequence of statements with the def-use readings, walks and orders every analysis
//! phrases itself over, each computed once on first use and kept with the body. And `Subroutine`, the shared value
//! fusion builds a region with and a cut stores.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use crate::dtype::DType;
use crate::expr::{Expression, IndexForm, Lit, Num};
use crate::field::{Axes, AxisRef, Exprs, Names, Visitor};
use crate::hash::WordSet;
use crate::numbering::{Key, Number, expression_key, subroutine_number};
use crate::order::updates_ahead;
use crate::statement::{Roles, Statement, StatementType};
use crate::{Error, Name, Result, infallible, locked};

/// What `Body::map` applies: a statement to the statements that replace it, or `None` to drop it.
pub type MapFn<'a> = dyn FnMut(&Arc<Statement>) -> Option<Vec<Arc<Statement>>> + 'a;
pub type TryMapEachFn<'a, E> =
    dyn FnMut(&Arc<Statement>) -> std::result::Result<Arc<Statement>, E> + 'a;
pub type TryMapStmtFn<'a, E> =
    dyn FnMut(&Arc<Statement>) -> std::result::Result<Option<Arc<Statement>>, E> + 'a;
pub type TryMapFn<'a, E> =
    dyn FnMut(&Arc<Statement>) -> std::result::Result<Option<Vec<Arc<Statement>>>, E> + 'a;

/// What [`Body::map_reached`] applies: a subroutine, reading what became of the ones it reads, to what it becomes.
pub type ReachedFn<'a, E> =
    dyn FnMut(Arc<Subroutine>) -> std::result::Result<Arc<Subroutine>, E> + 'a;

/// One statement inside a body: the body that holds it directly and its position there. It holds the statement and
/// only a weak reference to the body, so a body may keep references to its own statements without keeping itself
/// alive.
#[derive(Clone)]
pub struct StmtRef {
    stmt: Arc<Statement>,
    body: std::sync::Weak<BodyData>,
    holder: usize,
    pub index: usize,
}

impl StmtRef {
    pub fn stmt(&self) -> &Arc<Statement> {
        &self.stmt
    }

    /// The body that holds the statement, while it lives.
    pub fn body(&self) -> Option<Body> {
        self.body.upgrade().map(Body)
    }
}

impl std::ops::Deref for StmtRef {
    type Target = Statement;

    fn deref(&self) -> &Statement {
        self.stmt()
    }
}

impl std::fmt::Debug for StmtRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StmtRef({:#x}, {})", self.holder, self.index)
    }
}

impl PartialEq for StmtRef {
    fn eq(&self, other: &Self) -> bool {
        self.holder == other.holder && self.index == other.index
    }
}

impl Eq for StmtRef {}

impl Hash for StmtRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.holder.hash(state);
        self.index.hash(state);
    }
}

pub struct BodyData {
    stmts: Vec<Arc<Statement>>,
    hash: OnceLock<u64>,
    side_effects: bool,
    defined_states: OnceLock<Vec<Name>>,
    local_defs: OnceLock<HashSet<Name>>,
    free_ssa: OnceLock<HashSet<Name>>,
    definitions: OnceLock<HashMap<Name, StmtRef>>,
    axis_names: OnceLock<HashSet<Name>>,
    ssa_uses: OnceLock<HashSet<Name>>,
    defined: OnceLock<Vec<Name>>,
    free: OnceLock<Vec<Name>>,
    buffers: OnceLock<(Vec<Name>, Vec<Name>)>,
    by_type: Mutex<HashMap<Vec<StatementType>, Vec<StmtRef>>>,
    exact: OnceLock<u64>,
    sorted: OnceLock<()>,
}

/// A body as a memo key: equal to another when the statements are equal and so is everything body equality leaves
/// out, the exact material: every axis's hint and window (provenance to the body, identity material to what the
/// memos keep), every expression with its literals by bits, and every number a field holds by bits (a signed zero
/// keys apart from zero, every NaN alike, as the digest keys them). The hash is computed once and kept with the body,
/// so no key is a printed text.
#[derive(Clone, Debug)]
pub struct MemoKey(pub Body);

impl PartialEq for MemoKey {
    fn eq(&self, other: &MemoKey) -> bool {
        self.0.ptr_eq(&other.0)
            || (self.0.exact_hash() == other.0.exact_hash()
                && self.0 == other.0
                && self.0.exact_material() == other.0.exact_material())
    }
}

impl Eq for MemoKey {}

impl Hash for MemoKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.exact_hash().hash(state);
    }
}

/// What body equality leaves out, in walk order.
#[derive(Default, PartialEq, Eq, Hash)]
struct Material {
    axes: Vec<ExactAxis>,
    expressions: Vec<Key>,
    numbers: Vec<Key>,
}

/// An axis compared and hashed exactly, hint and window included.
struct ExactAxis(AxisRef);

impl PartialEq for ExactAxis {
    fn eq(&self, other: &ExactAxis) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.exact_eq(&other.0)
    }
}

impl Eq for ExactAxis {}

impl Hash for ExactAxis {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.exact_hash(state);
    }
}

impl Visitor for Material {
    fn expression(&mut self, _roles: Roles, expression: &Expression) {
        self.expressions
            .push(expression_key(expression, &mut |_| None));
    }
    fn axis(&mut self, _roles: Roles, axis: &AxisRef) {
        self.axes.push(ExactAxis(axis.clone()));
    }
    fn number(&mut self, value: Num) {
        self.numbers.push(Key::Literal(value));
    }
    fn body(&mut self, _roles: Roles, body: &Body) {
        for stmt in body.stmts() {
            stmt.visit(self);
        }
    }
    fn carried(&mut self, _roles: Roles, stmt: &Arc<Statement>) {
        stmt.visit(self);
    }
}

/// The statements a statement carries in a field of its own (a combine's merge).
struct Carried(Vec<Arc<Statement>>);

impl Visitor for Carried {
    fn carried(&mut self, roles: Roles, stmt: &Arc<Statement>) {
        if roles.contains_any(crate::statement::STMTS) {
            self.0.push(stmt.clone());
        }
    }
}

/// An immutable sequence of statements. Two bodies with equal statements are equal and hash alike; a slice or a
/// concatenation is a body.
#[derive(Clone)]
pub struct Body(pub Arc<BodyData>);

impl std::fmt::Debug for Body {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.stmts().iter()).finish()
    }
}

impl PartialEq for Body {
    fn eq(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.0, &other.0) {
            return true;
        }
        let both = || self.stmts().iter().zip(other.stmts());
        self.len() == other.len()
            && (both().all(|(a, b)| Arc::ptr_eq(a, b))
                || self.content_hash() == other.content_hash()
                    && both().all(|(a, b)| Arc::ptr_eq(a, b) || a == b))
    }
}

impl Eq for Body {}

impl Hash for Body {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.content_hash().hash(state);
    }
}

impl Default for Body {
    fn default() -> Body {
        Body::empty()
    }
}

impl Body {
    pub fn new(stmts: Vec<Arc<Statement>>) -> Body {
        let side_effects = stmts.iter().any(|stmt| stmt.has_side_effects());
        Body(Arc::new(BodyData {
            stmts,
            hash: OnceLock::new(),
            side_effects,
            defined_states: OnceLock::new(),
            local_defs: OnceLock::new(),
            free_ssa: OnceLock::new(),
            definitions: OnceLock::new(),
            axis_names: OnceLock::new(),
            ssa_uses: OnceLock::new(),
            defined: OnceLock::new(),
            free: OnceLock::new(),
            buffers: OnceLock::new(),
            by_type: Mutex::new(HashMap::new()),
            exact: OnceLock::new(),
            sorted: OnceLock::new(),
        }))
    }

    /// The element type the loads of each buffer say, in this body and in every subroutine it reaches: `None` for a
    /// buffer a load of which says none. It is where a kernel's typed identity reads the type of a buffer the kernel
    /// loads. An error where two loads of one buffer say two types: the type is the buffer's one fact.
    pub fn load_types(&self) -> Result<HashMap<Name, Option<DType>>> {
        fn read(
            body: &Body,
            seen: &mut HashSet<usize>,
            out: &mut HashMap<Name, Option<DType>>,
        ) -> Result<()> {
            for stmt in body.iter_stmts() {
                match &*stmt {
                    Statement::Load(load) => match out.get(&load.input) {
                        Some(Some(held)) if load.dtype.is_some_and(|said| said != *held) => {
                            return Err(Error::Value(format!(
                                "the loads of {:?} say {} and {}",
                                load.input.as_ref(),
                                held.text(),
                                load.dtype.map_or("", |said| said.text()),
                            )));
                        }
                        Some(None) => {}
                        _ => {
                            out.insert(load.input, load.dtype);
                        }
                    },
                    Statement::Call(call) => {
                        let target = &call.target.0;
                        if seen.insert(Arc::as_ptr(target) as usize) {
                            read(&target.body, seen, out)?;
                            if let Some(seed) = target.seed.as_ref().and_then(Seed::value) {
                                read(&seed.body, seen, out)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        let mut out = HashMap::new();
        read(self, &mut HashSet::new(), &mut out)?;
        Ok(out)
    }

    /// What the memo key compares beyond equality, collected from the whole subtree.
    fn exact_material(&self) -> Material {
        let mut material = Material::default();
        for stmt in self.stmts() {
            stmt.visit(&mut material);
        }
        material
    }

    /// The hash of the exact form: the content hash with the exact material, computed once.
    pub fn exact_hash(&self) -> u64 {
        *self.0.exact.get_or_init(|| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.content_hash().hash(&mut hasher);
            self.exact_material().hash(&mut hasher);
            hasher.finish()
        })
    }

    /// Whether every scope of this body is known to be in dependency order, so the stable dependency sort
    /// (`order::topological_sort`) leaves it as it is.
    pub(crate) fn is_sorted(&self) -> bool {
        self.0.sorted.get().is_some()
    }

    /// Record that every scope of this body is in dependency order: the dependency sort's own result, or an order
    /// that keeps every dependency and adds effects on top.
    pub(crate) fn mark_sorted(&self) {
        let _ = self.0.sorted.set(());
    }

    pub fn empty() -> Body {
        static EMPTY: OnceLock<Body> = OnceLock::new();
        EMPTY.get_or_init(|| Body::new(Vec::new())).clone()
    }

    pub fn ptr_eq(&self, other: &Body) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn stmts(&self) -> &[Arc<Statement>] {
        &self.0.stmts
    }

    pub fn len(&self) -> usize {
        self.0.stmts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.stmts.is_empty()
    }

    /// The hash of the statements, taken the first time it is asked for: most bodies are built to be read once.
    pub fn content_hash(&self) -> u64 {
        *self.0.hash.get_or_init(|| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.len().hash(&mut hasher);
            for stmt in self.stmts() {
                stmt.hash(&mut hasher);
            }
            hasher.finish()
        })
    }

    pub fn at(&self, index: usize) -> StmtRef {
        StmtRef {
            stmt: self.stmts()[index].clone(),
            body: Arc::downgrade(&self.0),
            holder: Arc::as_ptr(&self.0) as usize,
            index,
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> Body {
        Body::new(self.0.stmts[start..end].to_vec())
    }

    pub fn concat(&self, other: &[Arc<Statement>]) -> Body {
        let mut stmts = self.0.stmts.clone();
        stmts.extend(other.iter().cloned());
        Body::new(stmts)
    }

    /// True iff a statement of this body, at any depth, writes a buffer.
    pub fn has_side_effects(&self) -> bool {
        self.0.side_effects
    }

    /// The statement positions of this body, then of every nested body, pre-order.
    pub fn walk(&self, f: &mut dyn FnMut(&StmtRef)) {
        for index in 0..self.len() {
            let here = self.at(index);
            f(&here);
            for child in here.stmt().nested() {
                child.walk(f);
            }
        }
    }

    pub fn iter_refs(&self) -> Vec<StmtRef> {
        let mut out = Vec::new();
        self.walk(&mut |here| out.push(here.clone()));
        out
    }

    /// Every statement at any depth, pre-order.
    pub fn iter_stmts(&self) -> Vec<Arc<Statement>> {
        let mut out = Vec::new();
        self.walk(&mut |here| out.push(here.stmt().clone()));
        out
    }

    /// `f` applied to each statement; this body itself when every statement comes back as it was.
    pub fn map_each(&self, f: &mut dyn FnMut(&Arc<Statement>) -> Arc<Statement>) -> Body {
        infallible(self.try_map_each(&mut |stmt| Ok::<_, std::convert::Infallible>(f(stmt))))
    }

    /// This body with each free name of `at` the expression it maps to, at any depth, all at once: a name may take the
    /// name another had.
    pub fn substitute(&self, at: &HashMap<Name, Expression>) -> Body {
        self.map_each(&mut |stmt| Statement::substitute(stmt, at))
    }

    /// `f` on each statement of this body, none descended into; an error ends the walk.
    pub fn try_map_each<E>(&self, f: &mut TryMapEachFn<'_, E>) -> std::result::Result<Body, E> {
        let stmts: std::result::Result<Vec<Arc<Statement>>, E> =
            self.stmts().iter().map(f).collect();
        Ok(self.rebuilt(stmts?))
    }

    /// This body when `stmts` are its own statements, else a body of `stmts`: a step that changed nothing keeps the
    /// body and the readings it holds.
    pub fn rebuilt(&self, stmts: Vec<Arc<Statement>>) -> Body {
        if stmts.len() == self.len()
            && stmts
                .iter()
                .zip(self.stmts())
                .all(|(new, old)| Arc::ptr_eq(new, old))
        {
            self.clone()
        } else {
            Body::new(stmts)
        }
    }

    /// The recursive 1:N transformer: each block's bodies are mapped first, then `f` on the children-rewritten
    /// statement, which it keeps, drops (`None`) or replaces by several. An error ends the walk.
    pub fn try_map<E>(&self, f: &mut TryMapFn<'_, E>) -> std::result::Result<Body, E> {
        let mut out = Vec::new();
        for stmt in self.stmts() {
            let nested = stmt.nested();
            let descended = if nested.is_empty() {
                stmt.clone()
            } else {
                let bodies: std::result::Result<Vec<Body>, E> =
                    nested.iter().map(|body| body.try_map(f)).collect();
                Statement::rebuild_bodies(stmt, bodies?)
            };
            if let Some(replacement) = f(&descended)? {
                out.extend(replacement);
            }
        }
        Ok(self.rebuilt(out))
    }

    /// `try_map` with a function that cannot fail.
    pub fn map(&self, f: &mut MapFn<'_>) -> Body {
        infallible(self.try_map(&mut |stmt| Ok::<_, std::convert::Infallible>(f(stmt))))
    }

    /// `try_map` whose function keeps, drops or replaces one statement by one.
    pub fn try_map_stmts<E>(&self, f: &mut TryMapStmtFn<'_, E>) -> std::result::Result<Body, E> {
        let mut out = Vec::new();
        for stmt in self.stmts() {
            let nested = stmt.nested();
            let descended = if nested.is_empty() {
                stmt.clone()
            } else {
                let bodies: std::result::Result<Vec<Body>, E> =
                    nested.iter().map(|body| body.try_map_stmts(f)).collect();
                Statement::rebuild_bodies(stmt, bodies?)
            };
            if let Some(kept) = f(&descended)? {
                out.push(kept);
            }
        }
        Ok(self.rebuilt(out))
    }

    /// `try_map_stmts` with a function that cannot fail.
    pub fn map_stmts(&self, f: &mut dyn FnMut(&Arc<Statement>) -> Option<Arc<Statement>>) -> Body {
        infallible(self.try_map_stmts(&mut |stmt| Ok::<_, std::convert::Infallible>(f(stmt))))
    }

    /// This body with every subroutine it reaches what `over` makes of it: the ones its calls name, and through the
    /// body and the seed of each the ones those read. `over` takes each once, after the ones it reads and reading
    /// what became of them; a body or a subroutine nothing changed in is the object it was.
    pub fn map_reached<E: From<Error>>(
        &self,
        over: &mut ReachedFn<'_, E>,
    ) -> std::result::Result<Body, E> {
        self.mapped(over, &mut HashMap::new())
    }

    /// [`Body::map_reached`] in a walk that has made `made` already, each by the object it was.
    fn mapped<E: From<Error>>(
        &self,
        over: &mut ReachedFn<'_, E>,
        made: &mut HashMap<usize, Arc<Subroutine>>,
    ) -> std::result::Result<Body, E> {
        self.try_map_stmts(&mut |stmt| match &**stmt {
            Statement::Call(call) => call
                .try_map_subroutines(stmt, &mut |target| target.mapped(over, made))
                .map(Some),
            _ => Ok(Some(stmt.clone())),
        })
    }

    // --- def-use readings -----------------------------------------------------------------------

    /// Every accumulator this body defines, at any depth, each once, in structural order: the
    /// names a sibling must not reuse. A statement over the body binds fewer of them after it closes
    /// ([`Body::escaping_states`]); the readings that place, number and rename apart a scope read these.
    pub fn defined_states(&self) -> &[Name] {
        self.0.defined_states.get_or_init(|| {
            let mut out = Vec::new();
            self.walk(&mut |here| {
                let names = match &**here.stmt() {
                    Statement::Accum(a) => vec![a.name],
                    stmt => stmt.updates(),
                };
                for name in names {
                    if !out.contains(&name) {
                        out.push(name);
                    }
                }
            });
            out
        })
    }

    /// The names this body updates in place and binds nowhere: storage of the scope around it, which the body reads.
    fn updated_storage(&self) -> HashSet<Name> {
        let mut updated = HashSet::new();
        let mut bound = HashSet::new();
        self.walk(&mut |here| {
            let updates = here.stmt().updates();
            bound.extend(
                here.stmt()
                    .defines()
                    .into_iter()
                    .filter(|name| !updates.contains(name)),
            );
            updated.extend(updates);
        });
        updated.retain(|name| !bound.contains(name));
        updated
    }

    /// The accumulators a statement over this body still binds after it closes: this scope's own, and those of a
    /// nested loop that does not seed its own or of either branch of a conditional. A loop that seeds its
    /// accumulators declares them beside itself, inside this body, so they end with it.
    pub fn escaping_states(&self) -> HashSet<Name> {
        let mut out: HashSet<Name> = self
            .stmts()
            .iter()
            .filter_map(|s| match &**s {
                Statement::Accum(a) => Some(a.name),
                _ => None,
            })
            .collect();
        for stmt in self.stmts() {
            match &**stmt {
                Statement::Loop(l) if !l.seed => out.extend(l.body.escaping_states()),
                Statement::Cond(c) => {
                    out.extend(c.body.escaping_states());
                    out.extend(c.else_body.escaping_states());
                }
                _ => {}
            }
        }
        out
    }

    /// Bindings at this scope, including states exported by nested statements.
    pub fn local_defs(&self) -> &HashSet<Name> {
        self.0.local_defs.get_or_init(|| {
            self.stmts()
                .iter()
                .flat_map(|stmt| ordered_sibling_defs(stmt))
                .collect()
        })
    }

    /// SSA reads from the enclosing scope, excluding this scope's definitions and exported states.
    pub fn free_ssa(&self) -> &HashSet<Name> {
        self.0.free_ssa.get_or_init(|| {
            let mut reads: HashSet<Name> = HashSet::new();
            for stmt in self.stmts() {
                reads.extend(free_ssa(stmt));
            }
            let storage = self.updated_storage();
            for local in self.local_defs() {
                if !storage.contains(local) {
                    reads.remove(local);
                }
            }
            reads
        })
    }

    /// Every SSA name produced anywhere inside this body to its defining statement (the last definer).
    pub fn definitions(&self) -> &HashMap<Name, StmtRef> {
        self.0.definitions.get_or_init(|| {
            let mut out = HashMap::new();
            self.walk(&mut |here| {
                for name in here.stmt().defines() {
                    out.insert(name, here.clone());
                }
            });
            out
        })
    }

    /// Every axis name bound anywhere inside this body.
    pub fn axis_names(&self) -> &HashSet<Name> {
        self.0.axis_names.get_or_init(|| {
            let mut out = HashSet::new();
            self.walk(&mut |here| out.extend(here.stmt().binds_axes()));
            out
        })
    }

    /// Every name a statement of this subtree reads through `deps`.
    pub fn ssa_uses(&self) -> &HashSet<Name> {
        self.0.ssa_uses.get_or_init(|| {
            let mut out = HashSet::new();
            self.walk(&mut |here| out.extend(here.stmt().deps()));
            out
        })
    }

    /// Every name a statement of this body defines, at any depth, each once, pre-order.
    pub fn defined(&self) -> &[Name] {
        self.0
            .defined
            .get_or_init(|| unique(self.stmts().iter().flat_map(|stmt| exposed_defines(stmt))))
    }

    /// Every name this body reads from the scope around it — SSA reads and index coordinates — less what it defines
    /// or binds, each once, in first-read order. A name the body defines anywhere is not free, wherever it is read.
    pub fn free(&self) -> &[Name] {
        self.0.free.get_or_init(|| {
            let defined: WordSet<Name> = self.defined().iter().copied().collect();
            unique(
                self.stmts()
                    .iter()
                    .flat_map(|stmt| free_names(stmt))
                    .filter(|name| !defined.contains(name)),
            )
        })
    }

    /// Each read of a name with no definition ahead of it in the scopes around the read, the statement first: what a
    /// kernel that runs in the order it is written would read before it holds a value. The state a loop folds is held
    /// through the whole of its body. A name this body reads from outside itself is among them.
    pub fn unbound_reads(&self) -> Vec<(Arc<Statement>, Name)> {
        fn walk(body: &Body, held: &mut WordSet<Name>, found: &mut Vec<(Arc<Statement>, Name)>) {
            let mut own: Vec<Name> = Vec::new();
            let mut bind = |names: Vec<Name>, held: &mut WordSet<Name>| {
                own.extend(names.into_iter().filter(|name| held.insert(*name)));
            };
            for stmt in body.stmts() {
                let nested = stmt.nested();
                let mut reads: Vec<Name> = stmt.deps();
                reads.extend((stmt.own_expressions().iter()).flat_map(|e| e.free_vars()));
                let states = match &**stmt {
                    Statement::Accum(_) => stmt.defines(),
                    Statement::Loop(_) => bound_behind(stmt),
                    _ => Vec::new(),
                };
                for name in unique(reads) {
                    if !held.contains(&name) && !states.contains(&name) {
                        found.push((stmt.clone(), name));
                    }
                }
                let inside: Vec<Name> = (stmt.binds_axes().into_iter().chain(states))
                    .filter(|name| held.insert(*name))
                    .collect();
                for child in &nested {
                    walk(child, held, found);
                }
                for name in inside {
                    held.remove(&name);
                }
                bind(bound_behind(stmt), held);
            }
            for name in own {
                held.remove(&name);
            }
        }
        let mut found = Vec::new();
        walk(self, &mut WordSet::default(), &mut found);
        found
    }

    /// The names this body reads from outside itself, each once: one it defines behind a read of it is among them.
    pub fn outside_reads(&self) -> Vec<Name> {
        unique(self.unbound_reads().into_iter().map(|(_, name)| name))
    }

    /// The external buffers this body reads and writes, at any depth, each once in first-use order, less the buffers
    /// a statement of it declares kernel-local.
    pub fn buffers(&self) -> &(Vec<Name>, Vec<Name>) {
        self.0.buffers.get_or_init(|| {
            let stmts = self.iter_stmts();
            let local: HashSet<Name> = stmts.iter().flat_map(|stmt| stmt.local_decls()).collect();
            let reads = unique(
                stmts
                    .iter()
                    .flat_map(|stmt| stmt.external_reads())
                    .filter(|name| !local.contains(name)),
            );
            let writes = unique(
                stmts
                    .iter()
                    .flat_map(|stmt| stmt.external_writes())
                    .filter(|name| !local.contains(name)),
            );
            (reads, writes)
        })
    }

    /// This body cut to what `roots` need: the statements a root reads through, in order, a block kept with what its
    /// own bodies keep, and a statement that writes a buffer always kept. Repeated until nothing more is needed, since
    /// a carried state may be read ahead of its update.
    pub fn pruned(&self, roots: &[Name]) -> Result<Body> {
        self.cut(&mut roots.iter().copied().collect(), &mut Vec::new(), true)
            .map(|(kept, _)| kept)
    }

    /// What the values `roots` name are computed from: [`Body::pruned`] with no statement kept for the buffer it
    /// writes.
    pub fn cone(&self, roots: &[Name]) -> Result<Body> {
        self.cut(&mut roots.iter().copied().collect(), &mut Vec::new(), false)
            .map(|(kept, _)| kept)
    }

    /// [`Body::pruned`] to what `needed` holds, which gains what the kept statements read; `stores` says a statement
    /// that writes a buffer is kept. The names of the statements it drops, at any depth, join `dropped`. One pass from
    /// the last statement is the whole cut unless a statement it dropped defines a name a statement ahead of it
    /// turned out to read: then the pass is taken again. Beside the cut body stand the names it reads with no
    /// definition ahead of the read. A block may define a name again behind such a read, as a lowered term does where
    /// each reader stands, and the definition around the block is then still read.
    fn cut(
        &self,
        needed: &mut WordSet<Name>,
        dropped: &mut Vec<Name>,
        stores: bool,
    ) -> Result<(Body, WordSet<Name>)> {
        let mark = dropped.len();
        loop {
            let mut kept: Vec<Arc<Statement>> = Vec::new();
            let mut open: WordSet<Name> = WordSet::default();
            for stmt in self.stmts().iter().rev() {
                let nested = stmt.nested();
                let stmt = if nested.is_empty() {
                    let wanted = stmt.defines().iter().any(|name| needed.contains(name))
                        || (stores && !stmt.external_writes().is_empty());
                    if !wanted {
                        dropped.extend(stmt.defines());
                        continue;
                    }
                    for name in stmt.defines() {
                        open.remove(&name);
                    }
                    let own = matches!(&**stmt, Statement::Accum(_)).then(|| stmt.defines());
                    let reads = free_names(stmt).into_iter();
                    open.extend(reads.filter(|n| !own.iter().flatten().any(|state| state == n)));
                    stmt.clone()
                } else {
                    // A block that defines nothing needed, and stores nothing where stores are kept, is cut whole.
                    let wanted = |child: &Body| {
                        child.defined().iter().any(|name| needed.contains(name))
                            || (stores && child.has_side_effects())
                    };
                    if !nested.iter().any(wanted) {
                        for child in &nested {
                            dropped.extend(child.defined());
                        }
                        continue;
                    }
                    let inner = nested
                        .iter()
                        .map(|child| child.cut(&mut needed.clone(), dropped, stores))
                        .collect::<Result<Vec<_>>>()?;
                    let (inner, reads): (Vec<Body>, Vec<WordSet<Name>>) = inner.into_iter().unzip();
                    if inner.iter().all(Body::is_empty) {
                        continue;
                    }
                    for name in bound_behind(stmt) {
                        open.remove(&name);
                    }
                    for name in reads.into_iter().flatten() {
                        needed.insert(name);
                        open.insert(name);
                    }
                    if inner.iter().zip(&nested).all(|(new, old)| new.ptr_eq(old)) {
                        stmt.clone()
                    } else {
                        Statement::with_bodies(stmt, inner)?
                    }
                };
                needed.extend(free_names(&stmt));
                // A block that goes on with a state needs every other update of it.
                if !stmt.nested().is_empty() {
                    needed.extend(updates_ahead(&stmt));
                }
                kept.push(stmt);
            }
            if !dropped[mark..].iter().any(|name| needed.contains(name)) {
                kept.reverse();
                return Ok((self.rebuilt(kept), open));
            }
            dropped.truncate(mark);
        }
    }

    /// Each SSA definition to the axes its value depends on.
    pub fn axis_dependencies(&self) -> HashMap<Name, HashSet<Name>> {
        let axis_names = self.axis_names();
        let mut dependencies: HashMap<Name, HashSet<Name>> = HashMap::new();
        fn walk(
            body: &Body,
            axis_names: &HashSet<Name>,
            dependencies: &mut HashMap<Name, HashSet<Name>>,
        ) {
            for stmt in body.stmts() {
                for child in stmt.nested() {
                    walk(&child, axis_names, dependencies);
                }
                if let Statement::Loop(l) = &**stmt {
                    for child in l.body.stmts() {
                        if let Statement::Accum(a) = &**child {
                            let mut axes = read_dependencies(&a.value, dependencies);
                            // A loop that steps folds one lane's share of the axis: a partial, the axis's until the
                            // lanes combine. Any other fold is over its axis, and depends on where it walks instead:
                            // the coordinates its range reads.
                            if l.step.is_none() {
                                axes.remove(&l.axis.name);
                                for bound in l.range.iter().flat_map(|(start, end)| [start, end]) {
                                    axes.extend(
                                        bound
                                            .free_vars()
                                            .into_iter()
                                            .filter(|name| axis_names.contains(name)),
                                    );
                                }
                            }
                            dependencies.insert(a.name, axes);
                        }
                    }
                    continue;
                }
                // A combine merges each state with the same state of another thread, by the statements it carries:
                // a state depends afterwards on what its own merge reads, not on every state of the combine.
                let mut merge = Carried(Vec::new());
                stmt.visit(&mut merge);
                if !merge.0.is_empty() && !stmt.updates().is_empty() {
                    walk(&Body::new(merge.0), axis_names, dependencies);
                    continue;
                }
                let mut reads: HashSet<Name> = stmt.deps().into_iter().collect();
                for expression in stmt.expressions() {
                    reads.extend(expression.free_vars());
                }
                let mut axes: HashSet<Name> = reads
                    .iter()
                    .filter(|name| axis_names.contains(*name))
                    .cloned()
                    .collect();
                for name in &reads {
                    if let Some(found) = dependencies.get(name) {
                        axes.extend(found.iter().cloned());
                    }
                }
                for name in stmt.defines() {
                    dependencies.insert(name, axes.clone());
                }
            }
        }
        walk(self, axis_names, &mut dependencies);
        dependencies
    }

    /// The statements of the given statement types, pre-order, cached per set of types.
    pub fn of_types(&self, types: &[StatementType]) -> Vec<StmtRef> {
        let key = types.to_vec();
        if let Some(found) = locked(&self.0.by_type).get(&key) {
            return found.clone();
        }
        let mut out = Vec::new();
        self.walk(&mut |here| {
            if types.contains(&here.stmt().ty()) {
                out.push(here.clone());
            }
        });
        locked(&self.0.by_type).insert(key, out.clone());
        out
    }

    pub fn loads(&self) -> Vec<StmtRef> {
        self.of_types(&[StatementType::Load])
    }

    pub fn writes(&self) -> Vec<StmtRef> {
        self.of_types(&[StatementType::Write])
    }

    pub fn accums(&self) -> Vec<StmtRef> {
        self.of_types(&[StatementType::Accum])
    }

    /// The indexes of this body, and of every subroutine it reaches, that are outside the form of an index
    /// ([`IndexForm`]): a load's that is no sum, no one choice between two and no clamp, and a store's that is no sum.
    /// Each is told by its statement, its buffer and its text.
    pub fn indexes_outside_the_form(&self) -> Vec<String> {
        fn read(body: &Body, out: &mut Vec<String>) {
            for stmt in body.iter_stmts() {
                let (store, buffer, index) = match &*stmt {
                    Statement::Load(load) => (false, load.input, &load.index),
                    Statement::Write(write) => (true, write.output, &write.index),
                    _ => continue,
                };
                for held in index.iter() {
                    let inside = match (IndexForm::of(held), store) {
                        (Some(IndexForm::Sum(_)), _) => true,
                        (form, store) => form.is_some() && !store,
                    };
                    if !inside {
                        let what = if store { "store" } else { "load" };
                        out.push(format!("{what} {buffer}[{}]", held.text()));
                    }
                }
            }
        }
        let mut out = Vec::new();
        read(self, &mut out);
        let reached = self.map_reached(&mut |target| {
            read(&target.body, &mut out);
            Ok::<_, Error>(target)
        });
        debug_assert!(reached.is_ok());
        out
    }

    /// Whether these statements call a subroutine that reads a buffer they store.
    pub fn calls_on_own_stores(&self) -> bool {
        let stored = &self.buffers().1;
        self.of_types(&[StatementType::Call])
            .iter()
            .any(|call| (call.stmt().external_reads().iter()).any(|name| stored.contains(name)))
    }

    /// Whether these statements read their own store back along `axis`: they store a buffer at a position by an
    /// expression of the axis and load that buffer there by another expression of it (a state stored at the step
    /// and loaded a step back). A loop over that axis runs its rounds in order, since a round reads what another
    /// stored. A subroutine called with a buffer these statements store reads cells its call does not say, and any round
    /// may have stored them.
    pub fn reads_back(&self, axis: &Name) -> bool {
        self.calls_on_own_stores()
            || self.writes().iter().any(|write| {
            let Statement::Write(w) = &**write.stmt() else {
                return false;
            };
            w.index.iter().enumerate().any(|(position, cell)| {
                cell.reads(*axis)
                    && self.loads().iter().any(|load| {
                        matches!(&**load.stmt(), Statement::Load(l) if l.input == w.output
                            && l.index.get(position).is_some_and(|at| at != cell && at.reads(*axis)))
                    })
            })
        })
    }

    pub fn loops(&self) -> Vec<StmtRef> {
        self.of_types(&[StatementType::Loop])
    }

    // --- cones and orders -------------------------------------------------------------------------

    /// The backward dependence cone of `roots` over this body's immediate statements: the members, in body order,
    /// and the names resolving to no member here.
    pub fn backward_cone(&self, roots: &[Name]) -> (Vec<StmtRef>, Vec<Name>) {
        let mut by_name: HashMap<Name, usize> = HashMap::new();
        for (index, stmt) in self.stmts().iter().enumerate() {
            for name in exposed_defines(stmt) {
                by_name.insert(name, index);
            }
        }
        let mut members: HashSet<usize> = HashSet::new();
        let mut external: Vec<Name> = Vec::new();
        let mut pending: Vec<Name> = roots.to_vec();
        let mut seen: HashSet<Name> = HashSet::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name) {
                continue;
            }
            let Some(&index) = by_name.get(&name) else {
                external.push(name);
                continue;
            };
            if !members.insert(index) {
                continue;
            }
            pending.extend(free_names(&self.stmts()[index]));
        }
        external.sort();
        (
            (0..self.len())
                .filter(|index| members.contains(index))
                .map(|index| self.at(index))
                .collect(),
            external,
        )
    }

    /// Kahn's order over indexed predecessor sets, as source indices; source order breaks ties, a priority may rank
    /// first. Constraints that hold a cycle are an error: normalization sorts Loop IR, whose carried state orders
    /// nothing within its step, so a scope whose bindings and reads wait on each other (a read ahead of two bindings
    /// of its name that also reads what the second defines) has no reading, and taking the source order would hide it.
    pub fn topological_permutation<P: Ord>(
        &self,
        incoming: &[HashSet<usize>],
        priority: Option<&dyn Fn(usize) -> P>,
    ) -> Result<Vec<usize>> {
        let n = self.len();
        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut degree: Vec<usize> = incoming.iter().map(|sources| sources.len()).collect();
        for (target, sources) in incoming.iter().enumerate() {
            for &source in sources {
                successors[source].push(target);
            }
        }
        let key = |index: usize| -> (Option<P>, usize) { (priority.map(|p| p(index)), index) };
        let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<(Option<P>, usize)>> = (0..n)
            .filter(|&i| degree[i] == 0)
            .map(|i| std::cmp::Reverse(key(i)))
            .collect();
        let mut ordered = Vec::with_capacity(n);
        while let Some(std::cmp::Reverse((_, selected))) = ready.pop() {
            ordered.push(selected);
            for &target in &successors[selected] {
                degree[target] -= 1;
                if degree[target] == 0 {
                    ready.push(std::cmp::Reverse(key(target)));
                }
            }
        }
        if ordered.len() == n {
            return Ok(ordered);
        }
        let placed: HashSet<usize> = ordered.iter().copied().collect();
        let waiting: Vec<String> = (0..n)
            .filter(|index| !placed.contains(index))
            .map(|index| crate::text::statement_text(&self.stmts()[index]).unwrap_or_default())
            .collect();
        Err(Error::Value(format!(
            "a scope's bindings and reads order no way: these wait on each other:\n{}",
            waiting.join("\n")
        )))
    }

    /// This body in an order `incoming` allows, source order breaking ties.
    pub fn topological_order(&self, incoming: &[HashSet<usize>]) -> Result<Body> {
        let order = self.topological_permutation::<()>(incoming, None)?;
        Ok(self.rebuilt(
            order
                .into_iter()
                .map(|index| self.stmts()[index].clone())
                .collect(),
        ))
    }
}

pub fn loop_parts(stmt: &Statement) -> Option<(bool, &Body)> {
    match stmt {
        Statement::Loop(l) => Some((l.is_reduce(), &l.body)),
        _ => None,
    }
}

/// Names each listed once, in first appearance.
pub fn unique(names: impl IntoIterator<Item = Name>) -> Vec<Name> {
    let mut seen: WordSet<Name> = WordSet::default();
    names
        .into_iter()
        .filter(|name| seen.insert(*name))
        .collect()
}

/// Names visible to siblings in structural body order: a leaf's own definitions, a block's exported states.
pub fn ordered_sibling_defs(stmt: &Statement) -> Vec<Name> {
    let children = stmt.nested();
    if children.is_empty() {
        return stmt.defines();
    }
    unique(
        children
            .iter()
            .flat_map(|child| child.defined_states().iter().cloned()),
    )
}

/// SSA names `stmt` reads from the scope around it. A loop it binds is its own: two nests side by side may give one name
/// to a loop and to a value.
pub fn free_ssa(stmt: &Statement) -> HashSet<Name> {
    let children = stmt.nested();
    let mut reads: HashSet<Name> = stmt.deps().into_iter().collect();
    if children.is_empty() || stmt.deps_deep() {
        return reads;
    }
    let bound = stmt.binds_axes();
    for child in children {
        let inside = child.free_ssa().iter();
        reads.extend(inside.filter(|name| !bound.contains(name)).cloned());
    }
    reads
}

/// The names bound behind `stmt` in its scope: its own, and the states its child bodies fold.
fn bound_behind(stmt: &Statement) -> Vec<Name> {
    let mut out = stmt.defines();
    for inner in stmt.nested().iter().flat_map(|child| child.stmts()) {
        match &**inner {
            Statement::Accum(_) => out.extend(inner.defines()),
            Statement::Cond(_) => out.extend(bound_behind(inner)),
            _ => {}
        }
    }
    unique(out)
}

/// SSA names `stmt` makes visible at its own scope level: its own and every nested definition.
pub fn exposed_defines(stmt: &Statement) -> Vec<Name> {
    let mut out = stmt.defines();
    for body in stmt.nested() {
        out.extend(body.defined().iter().copied());
    }
    unique(out)
}

/// Every name the whole subtree of `stmt` reads from its enclosing scope: SSA reads and index coordinates, less
/// what the subtree defines or binds. Its own reads, then each nested body's free names less the axes `stmt` binds
/// for it; a statement whose `deps` already answer for its subtree reads only those.
pub fn free_names(stmt: &Statement) -> Vec<Name> {
    let mut reads: Vec<Name> = stmt.deps();
    // A program the statement carries (a combine) reads under its own binders, which `deps` already scopes.
    for expression in stmt.own_expressions() {
        reads.extend(expression.free_vars());
    }
    if !stmt.deps_deep() {
        let nested = stmt.nested();
        if !nested.is_empty() {
            let binds: WordSet<Name> = stmt.binds_axes().into_iter().collect();
            for body in &nested {
                reads.extend(
                    body.free()
                        .iter()
                        .copied()
                        .filter(|name| !binds.contains(name)),
                );
            }
        }
    }
    let defined: WordSet<Name> = exposed_defines(stmt).into_iter().collect();
    unique(reads.into_iter().filter(|name| !defined.contains(name)))
}

/// What a recurrence holds before its first step: a value over its cell, or one number at every cell, which a read
/// before the first step binds in place.
#[derive(Clone, Debug)]
pub enum Seed {
    Value(Arc<Subroutine>),
    Number(Lit),
}

impl Seed {
    /// The subroutine it is, where it is a value.
    pub fn value(&self) -> Option<&Arc<Subroutine>> {
        match self {
            Seed::Value(value) => Some(value),
            Seed::Number(_) => None,
        }
    }

    /// It with its value what `over` makes of it; a number stays.
    pub fn map<E>(
        &self,
        over: impl FnOnce(&Arc<Subroutine>) -> std::result::Result<Arc<Subroutine>, E>,
    ) -> std::result::Result<Seed, E> {
        Ok(match self {
            Seed::Value(value) => Seed::Value(over(value)?),
            Seed::Number(_) => self.clone(),
        })
    }

    /// Its read at `cell`, bound to `name`: a call of the value, or the number.
    pub fn read(&self, name: Name, cell: Exprs) -> Arc<Statement> {
        match self {
            Seed::Value(value) => crate::statement::Call::of(name, value, cell),
            Seed::Number(number) => Arc::new(Statement::Let(crate::statement::Let {
                name,
                value: Expression::literal(number.value, number.dtype),
                dtype: None,
            })),
        }
    }
}

/// Two seeds are one value by object, or one number.
impl PartialEq for Seed {
    fn eq(&self, other: &Seed) -> bool {
        match (self, other) {
            (Seed::Value(one), Seed::Value(other)) => Arc::ptr_eq(one, other),
            (Seed::Number(one), Seed::Number(other)) => one == other,
            _ => false,
        }
    }
}

/// One shared, read-only value with explicit coordinate parameters: a reduction, or a value a cut can store.
/// Compared by object, and a normal form's subroutines are one object per content, buffer binding and expected sizes
/// ([`canonical_subroutine`](crate::normalize::canonical_subroutine)).
pub struct Subroutine {
    pub name: Name,
    pub axes: Axes,
    pub body: Body,
    pub result: Name,
    /// The value before the first step, where this is a recurrence: a subroutine over the parameters after the
    /// step, the cell, or a number. The body reads the recurrence one step back through `Recur`.
    pub seed: Option<Seed>,
    /// The buffers the body and the seed read, each once, in first appearance.
    pub buffers: Names,
    /// How many arguments this subroutine reads a recurrence at, where it has no seed and reads one: a value of a
    /// step. Its body holds a `Recur`, or calls a value of a step with no recurrence named. The recurrence is the
    /// one its call names (`Call::recur`), or the one whose step holds the call.
    pub open: Option<usize>,
    /// What tells its content where this is the canonical form of it, what a normal form calls.
    pub canonical: Option<Arc<str>>,
    /// What the subroutine is, whatever its buffers are called ([`Subroutine::number`]).
    pub(crate) number: OnceLock<Number>,
}

impl std::fmt::Debug for Subroutine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Subroutine({:?})", self.name)
    }
}

impl Subroutine {
    pub fn new(
        name: Name,
        axes: Axes,
        body: Body,
        result: Name,
        seed: Option<Seed>,
    ) -> Result<Arc<Subroutine>> {
        if body.stmts().iter().any(|stmt| stmt.has_side_effects()) {
            return Err(Error::Value("a fusion subroutine must be read-only".into()));
        }
        if !body.definitions().contains_key(&result) {
            return Err(Error::Value(
                "a fusion subroutine must define its result".into(),
            ));
        }
        let stmts = body.iter_stmts();
        // What the body reads of the recurrence it is a step of: its own `Recur`s, and those of the values of a
        // step it calls with no recurrence named.
        let mut read: Option<usize> = None;
        for stmt in &stmts {
            let at = match &**stmt {
                Statement::Recur(recur) => recur.args.len(),
                Statement::Call(call) if call.recur.is_none() => match call.target.open {
                    Some(at) => at,
                    None => continue,
                },
                _ => continue,
            };
            if read.is_some_and(|held| held != at)
                || seed.as_ref().is_some_and(|_| at != axes.len())
            {
                return Err(Error::Value(format!(
                    "a recurrence of {} parameters is read at {at}",
                    read.unwrap_or(axes.len()),
                )));
            }
            read = Some(at);
        }
        if axes.is_empty() && seed.is_some() {
            return Err(Error::Value(
                "a recurrence's first parameter is its step".into(),
            ));
        }
        if let Some(seed) = seed.as_ref().and_then(Seed::value) {
            let cell: Vec<_> = axes.iter().skip(1).map(|axis| &axis.extent).collect();
            let seeded: Vec<_> = seed.axes.iter().map(|axis| &axis.extent).collect();
            if cell != seeded {
                return Err(Error::Value(
                    "a recurrence's seed is a subroutine over its cell: the parameters after the step".into(),
                ));
            }
            if seed.is_open() {
                return Err(Error::Value(
                    "a recurrence's seed reads no recurrence: it is the value before the first step".into(),
                ));
            }
        }
        let buffers: Names = unique(
            stmts.iter().flat_map(|stmt| stmt.external_reads()).chain(
                seed.iter()
                    .flat_map(Seed::value)
                    .flat_map(|seed| seed.buffers.iter().copied()),
            ),
        )
        .into();
        let open = read.filter(|_| seed.is_none());
        Ok(Arc::new(Subroutine {
            name,
            axes,
            body,
            result,
            seed,
            buffers,
            open,
            canonical: None,
            number: OnceLock::new(),
        }))
    }

    /// This subroutine over `axes` with `body` and `seed` its own: itself where they are what it holds.
    pub fn with_parts(
        self: &Arc<Self>,
        axes: Axes,
        body: Body,
        seed: Option<Seed>,
    ) -> Result<Arc<Subroutine>> {
        let same = body.ptr_eq(&self.body) && seed == self.seed && Arc::ptr_eq(&axes, &self.axes);
        if same {
            return Ok(self.clone());
        }
        Subroutine::new(self.name, axes, body, self.result, seed)
    }

    /// [`Body::map_reached`] of this subroutine: of every one it reaches, and of itself after them.
    pub fn map_reached<E: From<Error>>(
        self: &Arc<Self>,
        over: &mut ReachedFn<'_, E>,
    ) -> std::result::Result<Arc<Subroutine>, E> {
        self.mapped(over, &mut HashMap::new())
    }

    fn mapped<E: From<Error>>(
        self: &Arc<Self>,
        over: &mut ReachedFn<'_, E>,
        made: &mut HashMap<usize, Arc<Subroutine>>,
    ) -> std::result::Result<Arc<Subroutine>, E> {
        let key = Arc::as_ptr(self) as usize;
        if let Some(found) = made.get(&key) {
            return Ok(found.clone());
        }
        let seed = self.seed.as_ref();
        let seed = seed
            .map(|seed| seed.map(|seed| seed.mapped(over, made)))
            .transpose()?;
        let body = self.body.mapped(over, made)?;
        let found = over(self.with_parts(self.axes.clone(), body, seed)?)?;
        made.insert(key, found.clone());
        Ok(found)
    }

    /// Whether this is a recurrence: a subroutine with a seed, which its body reads one step back.
    pub fn is_recurrence(&self) -> bool {
        self.seed.is_some()
    }

    /// Whether this is a value of a step: a subroutine with no seed that reads a recurrence a step back.
    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// What this computes, as a number two subroutines share where they compute one thing: no name and no buffer's
    /// spelling takes part, and a load's type, its buffer's fact, does not either.
    pub fn number(&self) -> Number {
        let number = || subroutine_number(self);
        self.number.get_or_init(number).clone()
    }

    pub fn params(&self) -> Vec<Name> {
        self.axes.iter().map(|axis| axis.name).collect()
    }

    /// Rebind the captured buffers once for all calls sharing this definition. A canonical form reads no buffer's
    /// spelling, so bound to other buffers, each to its own, it is the canonical subroutine of that binding.
    pub fn with_buffers(&self, buffers: Names) -> Arc<Subroutine> {
        let mapping: HashMap<Name, Name> = self
            .buffers
            .iter()
            .cloned()
            .zip(buffers.iter().cloned())
            .collect();
        let body = self.body.rename_buffers(&mapping);
        let seed = self.seed.as_ref().map(|seed| match seed {
            Seed::Value(seed) => Seed::Value(
                seed.with_buffers(seed.buffers.iter().map(|name| mapping[name]).collect()),
            ),
            number => number.clone(),
        });
        let distinct = buffers.iter().collect::<HashSet<_>>().len() == buffers.len();
        let renamed = Arc::new(Subroutine {
            name: self.name,
            axes: self.axes.clone(),
            body,
            result: self.result,
            seed,
            buffers,
            open: self.open,
            canonical: self.canonical.clone().filter(|_| distinct),
            // Two buffers bound to one are another computation, and nothing else of a binding is.
            number: match distinct {
                true => self.number.clone(),
                false => OnceLock::new(),
            },
        });
        if renamed.canonical.is_some() {
            crate::normalize::subroutines::interned(renamed)
        } else {
            renamed
        }
    }
}

/// The axes the names a value expression reads depend on, united.
fn read_dependencies(
    value: &Expression,
    dependencies: &HashMap<Name, HashSet<Name>>,
) -> HashSet<Name> {
    value
        .free_vars()
        .iter()
        .filter_map(|name| dependencies.get(name))
        .flatten()
        .copied()
        .collect()
}

/// The statements and loops of each scope of `body` in the order of the kernel's `stores`, a store of a buffer ahead of
/// what loads it. What holds a store stands by the first one it holds, and a loop runs once for each run of its stores
/// that none beside it parts ([`by_runs`]). What loads a buffer the kernel stores itself, or reads what does, stands
/// right ahead of the first store that reads it, so behind the ones it loads, and behind every store where none does.
/// Everything else stays ahead. What a block reads is what no definition ahead of the read binds in it
/// ([`Body::outside_reads`]). A store is told by its buffer and where it stores: a kernel may store one buffer from two
/// of its loops, a state's seed ahead of its steps. A read is a read wherever it stands: `outside` names the values
/// `body` reads that something outside it computes (a fold's edge), with the buffers each loads, so what reads such a
/// value loads them too.
pub fn in_store_order(
    body: &Body,
    stores: &[&Statement],
    outside: &HashMap<Name, Vec<Name>>,
) -> Body {
    let store_at = |stmt: &Statement| {
        match stmt {
        Statement::Write(write) => stores.iter().position(|store| {
            matches!(store, Statement::Write(own) if own.output == write.output && own.index == write.index)
        }),
        _ => None,
    }
    };
    let stored = |buffer: &Name| {
        stores
            .iter()
            .any(|store| matches!(store, Statement::Write(own) if own.output == *buffer))
    };
    let mut late: HashSet<Name> = outside
        .iter()
        .filter(|(_, buffers)| buffers.iter().any(stored))
        .map(|(name, _)| *name)
        .collect();
    type Item<'a> = (Option<usize>, bool, Vec<Name>, &'a Arc<Statement>);
    let mut items: Vec<Item> = Vec::new();
    let parted = by_runs(body, &store_at);
    for stmt in parted.as_deref().unwrap_or(body.stmts()) {
        let held = Body::new(vec![stmt.clone()]);
        let first = positions(stmt, &store_at).first().copied();
        let reads = held.outside_reads();
        let loads = held.buffers().0.iter().any(stored) || reads.iter().any(|n| late.contains(n));
        if loads {
            late.extend(exposed_defines(stmt));
        }
        items.push((first, loads, reads, stmt));
    }
    let mut first_read: HashMap<Name, usize> = HashMap::new();
    let mut ranked: Vec<(usize, Arc<Statement>)> = Vec::with_capacity(items.len());
    for (first, loads, reads, stmt) in items.into_iter().rev() {
        let reader = || {
            exposed_defines(stmt)
                .iter()
                .filter_map(|name| first_read.get(name).copied())
                .min()
                .unwrap_or(stores.len())
        };
        let at = first.or_else(|| loads.then(reader));
        if let Some(at) = at {
            for name in reads {
                let read = first_read.entry(name).or_insert(at);
                *read = at.min(*read);
            }
        }
        let stmt = match &**stmt {
            Statement::Loop(l) if first.is_some() && !l.is_reduce() => {
                let mut held = l.clone();
                held.body = in_store_order(&l.body, stores, outside);
                Arc::new(Statement::Loop(held))
            }
            _ => stmt.clone(),
        };
        ranked.push((at.unwrap_or(0), stmt));
    }
    ranked.reverse();
    ranked.sort_by_key(|(at, _)| *at);
    Body::new(ranked.into_iter().map(|(_, stmt)| stmt).collect())
}

/// Where each store `stmt` holds stands among the kernel's, as `store_at` says, in order.
fn positions(stmt: &Arc<Statement>, store_at: &dyn Fn(&Statement) -> Option<usize>) -> Vec<usize> {
    let held = Body::new(vec![stmt.clone()]);
    let held = held.iter_stmts();
    let mut found: Vec<usize> = held.iter().filter_map(|inner| store_at(inner)).collect();
    found.sort();
    found
}

/// The statements of `body` with a loop that holds stores on both sides of one beside it taken once for each run of
/// them: a state's seed and what reads its last step share a loop over its cells, and the steps stand between the
/// two. `None` where no loop does.
fn by_runs(
    body: &Body,
    store_at: &dyn Fn(&Statement) -> Option<usize>,
) -> Option<Vec<Arc<Statement>>> {
    let all: Vec<Vec<usize>> = body
        .stmts()
        .iter()
        .map(|stmt| positions(stmt, store_at))
        .collect();
    let mut parted = false;
    let mut out = Vec::new();
    for (at, stmt) in body.stmts().iter().enumerate() {
        let between = |low: usize, high: usize| {
            let mut others = all.iter().enumerate().filter(|(other, _)| *other != at);
            others.any(|(_, held)| held.iter().any(|store| low < *store && *store < high))
        };
        let runs: Vec<&[usize]> = all[at]
            .chunk_by(|low, high| !between(*low, *high))
            .collect();
        if runs.len() < 2 || !matches!(&**stmt, Statement::Loop(l) if !l.is_reduce()) {
            out.push(stmt.clone());
            continue;
        }
        parted = true;
        for run in runs {
            let of_run =
                Body::new(vec![stmt.clone()]).map_stmts(&mut |inner| match store_at(inner)
                    .is_some_and(|store| !run.contains(&store))
                {
                    true => None,
                    false => Some(inner.clone()),
                });
            out.extend(
                of_run
                    .pruned(&[])
                    .expect("no statement kept reads one dropped")
                    .stmts()
                    .iter()
                    .cloned(),
            );
        }
    }
    parted.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elementwise::Operation;
    use crate::normalize::testing::{accum_names, body, indented, inner, strs};
    use crate::statement::Assign;
    use crate::text::parse_body;

    #[test]
    fn the_type_of_a_loaded_buffer_is_read_off_its_loads() {
        use crate::dtype::DType;
        let read = |text: &str| crate::text::parse_body(text).unwrap().load_types();
        let said = read("for i in 0..8:\n  f16 a = load X[i]\n  b = load Y[i]\n  f16 c = load X[i + 1]\n  d = a * b\n  e = d * c\n  out[i] = e").unwrap();
        assert_eq!(said[&crate::Name::from("X")], Some(DType::F16));
        assert_eq!(
            said[&crate::Name::from("Y")],
            None,
            "a load of it says no type"
        );
        assert!(
            !said.contains_key(&crate::Name::from("out")),
            "a buffer the body only stores"
        );
        let two = read(
            "for i in 0..8:\n  f16 a = load X[i]\n  f32 c = load X[i + 1]\n  d = a * c\n  out[i] = d",
        );
        assert!(two.is_err(), "two loads of one buffer say two types");
    }
    /// A loop may read a name of the scope around it ahead of its own definition of that name, as a lowered term does
    /// where each reader stands. The one around it is read then, and stands behind the fold it is computed from.
    #[test]
    fn the_order_of_stores_keeps_what_a_loop_reads_ahead_of_its_own_behind_its_fold() {
        let given = parse_body(
            "for i in 0..4:
  a = load X[i]
  S[i] = a
for k in 0..4:
  b = load S[k]
  acc <- add(acc, b) over k
v = acc / 2.0
for j in 0..8:
  for c in 0..3:
    y = load Y[c]
    w = y * v
    m <- maximum(m, w) over c
  v = acc / 2.0
  o = m * v
  O[j] = o",
        )
        .unwrap();
        assert!(given.unbound_reads().is_empty());
        let writes: Vec<Arc<Statement>> = given
            .iter_stmts()
            .into_iter()
            .filter(|stmt| matches!(&**stmt, Statement::Write(_)))
            .collect();
        let stores: Vec<&Statement> = writes.iter().map(|stmt| &**stmt).collect();
        let ordered = in_store_order(&given, &stores, &HashMap::new());
        assert_eq!(ordered.unbound_reads(), []);
    }

    /// A value that no store reads stands behind the fold it is computed from too.
    #[test]
    fn the_order_of_stores_keeps_a_value_nothing_reads_behind_its_fold() {
        let given = body(
            "
      for i in 0..4:
        a = load X[i]
        S[i] = a
      for k in 0..4:
        b = load S[k]
        t <- add(t, b) over k
      u = t / 2.0
      O[0] = t
    ",
        );
        let writes = given.writes();
        let stores: Vec<&Statement> = writes.iter().map(|stmt| &**stmt).collect();
        let ordered = in_store_order(&given, &stores, &HashMap::new());
        assert_eq!(ordered.unbound_reads(), []);
    }

    /// A lowered term defines a value where each reader stands, so a loop may define behind a read the name the scope
    /// around it holds. The read is of the one around it.
    #[test]
    fn a_name_read_ahead_of_its_second_definition_keeps_the_first() {
        let kernel = body(
            "
      for m in 0..6:
        n = load N[m]
        r = exp(n)
        for a in 0..8:
          y = load Y[m, a]
          z = r * y
          r = exp(n)
          w = r * z
          d <- add(d, w) over a
        C[m] = d
    ",
        );
        assert_eq!(kernel.unbound_reads(), []);
        assert_eq!(kernel.pruned(&[]).unwrap(), kernel);
    }

    #[test]
    fn a_read_is_unbound_where_no_scope_around_it_defines_the_name_ahead() {
        let reads = |text: &str| -> Vec<String> {
            let found = body(text).unbound_reads();
            found.iter().map(|(_, name)| name.to_string()).collect()
        };
        assert_eq!(
            reads("for i in 0..4:\n  y = exp(x)\n  x = load X[i]\n  O[i] = y"),
            ["x"]
        );
        let beside =
            "for i in 0..4:\n  x = load X[i]\n  O[i] = x\nfor i in 0..4:\n  y = exp(x)\n  P[i] = y";
        assert_eq!(reads(beside), ["x"]);
        let folded = "for i in 0..4:\n  x = load X[i]\n  s <- add(s, x)\ny = exp(s)\nO[0] = y";
        assert_eq!(reads(folded), [""; 0]);
    }

    /// The seed of a state and what reads its last step share a loop over its cells; the steps stand between the two.
    #[test]
    fn a_loop_whose_stores_another_one_parts_runs_once_for_each_run_of_them() {
        let kernel = body(
            "
      for c in 0..8:
        a0 = load x[c]
        s[0, c] = a0
        a1 = load s[4, c]
        o[c] = a1
      for t in 0..4:
        for d in 0..8:
          b0 = load s[t, d]
          b1 = negative(b0)
          s[t + 1, d] = b1
    ",
        );
        let (seed, last) = (&kernel.writes()[0], &kernel.writes()[1]);
        let step = &kernel.writes()[2];
        let (ordered, want) = (
            in_store_order(&kernel, &[seed, step, last], &HashMap::new()),
            "
      for c in 0..8:
        a0 = load x[c]
        s[0, c] = a0
      for t in 0..4:
        for d in 0..8:
          b0 = load s[t, d]
          b1 = negative(b0)
          s[t + 1, d] = b1
      for c in 0..8:
        a1 = load s[4, c]
        o[c] = a1
    ",
        );
        assert_eq!(ordered, body(want));
        assert_eq!(
            in_store_order(&ordered, &[seed, step, last], &HashMap::new()),
            ordered
        );
        assert_eq!(
            in_store_order(&kernel, &[seed, last, step], &HashMap::new()),
            kernel
        );
    }

    /// A value read from outside the body that loads a stored buffer, a fold's edge, is a read of that buffer: what
    /// reads it stands behind the buffer's store.
    #[test]
    fn a_statement_that_reads_an_outside_load_of_a_stored_buffer_stands_behind_its_store() {
        let kernel = body(
            "
      a0 = load x[0]
      v1 = acc + 1.0
      s[0] = a0
      o[0] = v1
    ",
        );
        let (seed, out) = (&kernel.writes()[0], &kernel.writes()[1]);
        assert_eq!(
            in_store_order(&kernel, &[seed, out], &HashMap::new()),
            kernel
        );
        let outside = HashMap::from([(Name::from("acc"), vec![Name::from("s")])]);
        let want = body(
            "
      a0 = load x[0]
      s[0] = a0
      v1 = acc + 1.0
      o[0] = v1
    ",
        );
        assert_eq!(in_store_order(&kernel, &[seed, out], &outside), want);
    }

    fn names(list: &[&str]) -> HashSet<Name> {
        list.iter().map(|name| Name::from(*name)).collect()
    }

    fn roots(list: &[&str]) -> Vec<Name> {
        list.iter().map(|name| Name::from(*name)).collect()
    }

    /// A demoted-matmul cell: `p = cone(x) * w` with a plain B load.
    fn cell() -> Body {
        body(
            "
      a0 = load x[m, k]
      a1 = negative(a0)
      b = load w[k, n]
      p = multiply(a1, b)
      acc <- add(acc, p)
            ",
        )
    }

    #[test]
    fn a_topological_order_keeps_an_order_the_constraints_allow() {
        let given = body(
            "
      right = exp(x)
      left = abs(x)
            ",
        );
        assert_eq!(
            given
                .topological_order(&[HashSet::new(), HashSet::new()])
                .unwrap(),
            given
        );
    }

    #[test]
    fn a_scope_keeps_the_reads_above_a_name_it_shadows() {
        let given = body(
            "
      use = abs(outer)
      for i in 0..4:
        outer = exp(source)
            ",
        );
        assert_eq!(*inner(&given.stmts()[1]).free_ssa(), names(&["source"]));
        assert_eq!(*given.free_ssa(), names(&["outer", "source"]));
    }

    #[test]
    fn statement_type_queries_share_children_and_keep_a_mixed_order() {
        let given = body(
            "
      for i in 0..4:
        state[0] = value
        sum <- add(sum, value)
      state[0] = value
            ",
        );
        let child = inner(&given.stmts()[0]);
        let (write, accum) = (child.at(0), child.at(1));
        assert_eq!(child.writes(), std::slice::from_ref(&write));
        assert_eq!(child.accums(), std::slice::from_ref(&accum));
        assert_eq!(
            given.of_types(&[StatementType::Accum, StatementType::Write]),
            [write, accum, given.at(1)]
        );
        assert_eq!(child.of_types(&[StatementType::Write]), child.writes());
        assert_eq!(strs(given.defined_states()), ["sum"]);
    }

    #[test]
    fn coalesce_keeps_the_loop_of_a_reduction_that_reads_a_finalized_one() {
        for dependent in [false, true] {
            for strided in [false, true] {
                let header = format!("for k in 0..8{}:", if strided { " step 1" } else { "" });
                let mut second = vec!["v = load x[k]".to_string()];
                if dependent {
                    second.push("shifted = subtract(v, maximum)".to_string());
                }
                second.push(format!(
                    "sum <- add(sum, {})",
                    if dependent { "shifted" } else { "v" }
                ));
                let coalesced = body(&format!(
                    "{header}\n  v = load x[k]\n  maximum <- maximum(maximum, v)\n{header}\n{}",
                    indented(&second.join("\n"))
                ))
                .coalesce();
                let expected = if dependent { 2 } else { 1 };
                assert_eq!(
                    coalesced.len(),
                    expected,
                    "dependent={dependent} strided={strided}"
                );
                assert_eq!(coalesced.loads().len(), expected);
                assert_eq!(strs(coalesced.defined_states()), ["maximum", "sum"]);
            }
        }
    }

    #[test]
    fn coalesce_declares_a_shared_fold_once_when_one_lowering_fuses_it() {
        // One cone edge lowers the shared fold `a` alone; another fuses `a` and its sibling `b` into one pass over
        // the same axis. In either order the scope declares `a` once and still folds `b` (the GDN in_proj
        // projections, read through two edges of one computed-A cone).
        for fused_first in [false, true] {
            for strided in [false, true] {
                let head = if strided {
                    "for k in 0..8 step 1:"
                } else {
                    "for k in 0..8:"
                };
                let alone = format!(
                    "{head}\n  x = load xs[k]\n  wa = load was[k]\n  pa = multiply(x, wa)\n  a <- add(a, pa)"
                );
                let fused = format!(
                    "{alone}\n  wb = load wbs[k]\n  pb = multiply(x, wb)\n  b <- add(b, pb)"
                );
                let (first, second) = if fused_first {
                    (&fused, &alone)
                } else {
                    (&alone, &fused)
                };
                // A statement between the two lowerings, as in the cone: the loops stay apart.
                let coalesced = body(&format!("{first}\nbetween = exp(a)\n{second}")).coalesce();
                let loops: Vec<&Body> = coalesced
                    .stmts()
                    .iter()
                    .filter_map(|stmt| loop_parts(stmt).map(|(_, body)| body))
                    .collect();
                let mut accumulators: Vec<String> =
                    loops.iter().flat_map(|body| accum_names(body)).collect();
                accumulators.sort();
                assert_eq!(
                    accumulators,
                    ["a", "b"],
                    "fused_first={fused_first} strided={strided}"
                );
                // The pass that keeps `b` alone drops `a`'s own reads and keeps the one `b` shares.
                let folding_b: Vec<&&Body> = loops
                    .iter()
                    .filter(|body| body.definitions().contains_key(&Name::new("b")))
                    .collect();
                let [last] = folding_b[..] else {
                    panic!("one loop folds b: {}", folding_b.len())
                };
                assert_eq!(
                    last.definitions().contains_key(&Name::new("wa")),
                    fused_first
                );
                assert!(last.definitions().contains_key(&Name::new("x")));
            }
        }
    }

    #[test]
    fn axis_dependencies_stay_compact_through_a_long_ssa_chain() {
        // Axis dependence grows with definitions times axes, not transitive SSA edges.
        let chain_length = 4096;
        let mut lines = vec!["for a in 0..4:".to_string(), "  v0 = load x[a]".to_string()];
        lines.extend((1..=chain_length).map(|i| format!("  v{i} = negative(v{})", i - 1)));
        let dependencies = body(&lines.join("\n")).axis_dependencies();
        assert_eq!(dependencies.len(), chain_length + 1);
        assert_eq!(
            dependencies.values().map(HashSet::len).sum::<usize>(),
            chain_length + 1
        );
        assert!(dependencies.values().all(|axes| *axes == names(&["a"])));
    }

    #[test]
    fn axis_dependencies_remove_only_the_closed_reduce_axis() {
        let dependencies = body(
            "
      for a in 0..8:
        for k in 0..32:
          value = load x[a, k]
          acc <- add(acc, value)
            ",
        )
        .axis_dependencies();
        assert_eq!(dependencies[&Name::new("value")], names(&["a", "k"]));
        assert_eq!(dependencies[&Name::new("acc")], names(&["a"]));
    }

    /// A combine updates every state in place, and each state's merge reads its own state and the pivot's: the
    /// weight sum does not come to depend on the value axis the weighted sum reads.
    #[test]
    fn a_combined_state_depends_on_what_its_own_merge_reads() {
        let dependencies = body(
            "
      Tile(axes=(m in 0..4, n in 0..8, _lane in 0..32)):
        for k in 0..32:
          p = load P[m, k]
          v = load V[k, n]
          pv = multiply(p, v)
          den <- add(den, p) over k
          num <- add(num, pv) over k
        WarpShuffle(state=(den, num), state_b=(den__o, num__o), length=32):
          combine_states:
            den = den + den__o
            num = num + num__o
        out = divide(num, den)
        O[m, n] = out
            ",
        )
        .axis_dependencies();
        assert_eq!(dependencies[&Name::new("den")], names(&["m"]));
        assert_eq!(dependencies[&Name::new("num")], names(&["m", "n"]));
    }

    #[test]
    fn axis_dependencies_keep_a_strided_partial_axis() {
        let dependencies = body(
            "
      for k in start..32 step step:
        value = load x[k]
        partial <- add(partial, value)
            ",
        )
        .axis_dependencies();
        assert_eq!(dependencies[&Name::new("partial")], names(&["k"]));
    }

    #[test]
    fn a_backward_cone_lists_its_members_in_body_order() {
        let (members, _) = cell().backward_cone(&roots(&["a1"]));
        let defined: Vec<Name> = members.iter().map(|member| member.defines()[0]).collect();
        assert_eq!(strs(&defined), ["a0", "a1"]);
    }

    #[test]
    fn a_backward_cone_reads_its_axes_from_outside_and_resolves_its_chain_inside() {
        // The cone reads its index axes from the enclosing scope; the resolved SSA chain (a0) is internal, the
        // untouched B side absent entirely.
        let (_, external) = cell().backward_cone(&roots(&["a1"]));
        assert_eq!(strs(&external), ["k", "m"]);
    }

    #[test]
    fn a_backward_cone_root_defined_elsewhere_is_external() {
        // A root from another scope level yields no members and surfaces as an external read: the chaining signal,
        // not an error.
        let (members, external) = cell().backward_cone(&roots(&["stat"]));
        assert!(members.is_empty());
        assert_eq!(strs(&external), ["stat"]);
    }

    #[test]
    fn a_reduce_loop_joins_a_backward_cone_whole() {
        // A reduce loop resolves through its exposed accumulator and joins as one member; its own loop axis is
        // internal, the row axis it reads is not.
        let given = body(
            "
      for r in 0..32:
        s0 = load x[m, r]
        stat <- maximum(stat, s0)
      e = exp(stat)
            ",
        );
        let (members, external) = given.backward_cone(&roots(&["e"]));
        assert_eq!(members, [given.at(0), given.at(1)]);
        assert!(!strs(&external).contains(&"r"));
        assert!(strs(&external).contains(&"m"));
    }

    #[test]
    fn an_axis_a_backward_cone_reads_only_in_a_select_predicate_is_external() {
        // An axis reaching the cone only through a select predicate counts as read: materializing without it would
        // drop a real dependence (the rotate-half rotary shape).
        let given = body(
            "
      a0 = load x[k]
      a1 = load x[m]
      v = select:
        a0 when n < m
        a1 when m
            ",
        );
        let (_, external) = given.backward_cone(&roots(&["v"]));
        assert!(strs(&external).contains(&"n"));
    }

    #[test]
    fn the_exact_key_tells_apart_what_body_equality_does_not() {
        let plain = parse_body("for i in 0..n:\n  x = load X[i]\n  O[i] = x").unwrap();
        let hinted = parse_body("for i in 0..n~128:\n  x = load X[i]\n  O[i] = x").unwrap();
        let windowed =
            parse_body("for i in 0..n window(parent=j in 0..m):\n  x = load X[i]\n  O[i] = x")
                .unwrap();
        let again = parse_body("for i in 0..n:\n  x = load X[i]\n  O[i] = x").unwrap();
        assert_eq!(plain, hinted, "a hint is no part of body equality");
        assert_eq!(plain, windowed, "a window is no part of body equality");
        assert_eq!(MemoKey(plain.clone()), MemoKey(again.clone()));
        assert_eq!(plain.exact_hash(), again.exact_hash());
        assert_ne!(MemoKey(plain.clone()), MemoKey(hinted.clone()));
        assert_ne!(plain.exact_hash(), hinted.exact_hash());
        assert_ne!(MemoKey(plain.clone()), MemoKey(windowed.clone()));
        assert_ne!(plain.exact_hash(), windowed.exact_hash());
    }

    #[test]
    fn the_memo_key_reads_numbers_by_their_bits() {
        let zero = parse_body("let x = 0.0\nO[] = x").unwrap();
        let negative_zero = parse_body("let x = -0.0\nO[] = x").unwrap();
        assert_eq!(
            zero, negative_zero,
            "a literal compares as Python's float does"
        );
        assert_ne!(MemoKey(zero.clone()), MemoKey(negative_zero.clone()));
        assert_ne!(zero.exact_hash(), negative_zero.exact_hash());
        let nan = parse_body("init f32 acc = nan\nO[] = acc").unwrap();
        let again = parse_body("init f32 acc = nan\nO[] = acc").unwrap();
        assert_eq!(
            MemoKey(nan.clone()),
            MemoKey(again.clone()),
            "every NaN keys alike"
        );
        assert_eq!(nan.exact_hash(), again.exact_hash());
        let nan_literal = parse_body("let x = nan\nO[] = x").unwrap();
        let again = parse_body("let x = nan\nO[] = x").unwrap();
        assert_eq!(
            MemoKey(nan_literal.clone()),
            MemoKey(again),
            "a NaN literal keys like its copy"
        );
        let coefficient = |c: f64| {
            Body::new(vec![Arc::new(Statement::Assign(Assign {
                name: "v".into(),
                value: Expression::apply(
                    Operation::Multiply,
                    vec![Expression::float(c), Expression::var("x")],
                ),
                dtype: None,
            }))])
        };
        assert_eq!(
            coefficient(0.0),
            coefficient(-0.0),
            "a coefficient compares as a float"
        );
        assert_ne!(MemoKey(coefficient(0.0)), MemoKey(coefficient(-0.0)));
    }

    #[test]
    fn a_failing_walk_returns_its_error_and_builds_nothing() {
        let body =
            parse_body("x = load X[i]\nfor k in 0..4:\n  y = load Y[k]\n  O[k] = y").unwrap();
        let mut visited = 0;
        let failed = body.try_map_stmts(&mut |stmt| {
            visited += 1;
            match &**stmt {
                Statement::Load(load) if &*load.input == "Y" => Err("no Y"),
                _ => Ok(Some(stmt.clone())),
            }
        });
        assert_eq!(failed, Err("no Y"));
        assert_eq!(visited, 2, "the walk stops at the error");
        let kept = body.try_map(&mut |stmt| Ok::<_, ()>(Some(vec![stmt.clone()])));
        assert!(
            kept.unwrap().ptr_eq(&body),
            "a walk that keeps every statement keeps the body"
        );
    }
}
