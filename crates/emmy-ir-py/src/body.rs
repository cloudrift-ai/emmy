//! `Body`, `Subroutine` and `Cone` as Python classes, and the module's functions over bodies and statements.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use emmy_ir::Name;
use emmy_ir::body::{Body, Seed, StmtRef, Subroutine, exposed_defines, free_names};
use emmy_ir::expr::Expression;
use emmy_ir::normalize::{canonical_contents, with_content, with_contents};
use emmy_ir::statement::Statement;
use emmy_ir::text::{body_lines, body_text, parse_body as parse_body_text};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyList, PySet, PySlice, PyString, PyTuple, PyType};

use crate::convert::{
    IntoPyErr, PyField, Slots, cached, dtype_to_py, located, name_from_py, slots,
    statement_from_py, str_tuple, translate,
};
use crate::expression::{PyExpression, renames_from_py};
use crate::statement::{PyStatement, statement_type_of, statements_from_py, wrap_statement};

/// The wrappers a body's statements hand back, so a statement read twice is one object however many wrappers the body
/// has. The table is keyed by the body's shared allocation and lives on this side of the boundary: the crate holds no
/// Python object. An entry outlives its body only until the next purge.
type Wrappers = Arc<[OnceLock<Py<PyAny>>]>;

/// The fewest inserts between two purges of a table's dead entries.
const PURGE_EVERY: usize = 1024;

/// A table of per-object state on this side of the boundary, keyed by the shared object's address while it lives:
/// a body's statement wrappers, a subroutine's one Python object. An entry outlives its object only until the next
/// purge; the table is not bounded (a live object keeps its one wrapper). A purge walks every entry, so the next one
/// waits for as many inserts as the purge left entries alive, never fewer than `PURGE_EVERY`: an insert costs a
/// constant share of the walks whatever the table holds. (A purge due at every length that was a multiple of
/// `PURGE_EVERY` walked the whole table on every insert that took a dead object's address, which a body made and
/// dropped in a loop does every time.)
pub(crate) struct Tables<T, V> {
    entries: HashMap<usize, (std::sync::Weak<T>, V)>,
    /// Inserts since the last purge.
    inserts: usize,
    /// Inserts the next purge waits for.
    budget: usize,
}

impl<T, V> Tables<T, V> {
    fn new() -> Tables<T, V> {
        Tables {
            entries: HashMap::new(),
            inserts: 0,
            budget: PURGE_EVERY,
        }
    }

    pub(crate) fn get<R>(&mut self, object: &Arc<T>, read: impl FnOnce(&V) -> R) -> Option<R> {
        self.entries
            .get(&(Arc::as_ptr(object) as usize))
            .and_then(|(alive, value)| {
                alive
                    .upgrade()
                    .filter(|found| Arc::ptr_eq(found, object))
                    .map(|_| read(value))
            })
    }

    /// Remember `value` for `object`: the value a dead object at the same address left, for the caller to drop
    /// outside the lock, and whether the table is due for a purge.
    pub(crate) fn insert(&mut self, object: &Arc<T>, value: V) -> (Option<V>, bool) {
        let old = self
            .entries
            .insert(
                Arc::as_ptr(object) as usize,
                (Arc::downgrade(object), value),
            )
            .map(|(_, old)| old);
        self.inserts += 1;
        let due = self.inserts >= self.budget;
        if due {
            self.inserts = 0;
        }
        (old, due)
    }

    /// The values of every entry whose object is gone, removed from the table.
    fn dead(&mut self) -> Vec<V> {
        let dead = self
            .entries
            .extract_if(|_, (alive, _)| alive.strong_count() == 0)
            .map(|(_, (_, value))| value)
            .collect();
        self.budget = self.entries.len().max(PURGE_EVERY);
        dead
    }
}

/// Drop the dead entries of `tables`, outside its lock: a value may hold Python objects whose finalizers come back
/// here, and the objects it held may have kept other entries alive, so the purge runs again while it frees any.
pub(crate) fn purge<T, V>(table: &Table<T, V>) {
    loop {
        let dead = table.lock().dead();
        if dead.is_empty() {
            return;
        }
        drop(dead);
    }
}

/// A table behind its lock: what the statics hold.
pub(crate) struct Table<T, V>(Mutex<Tables<T, V>>);

impl<T, V> Table<T, V> {
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, Tables<T, V>> {
        emmy_ir::locked(&self.0)
    }
}

/// The one table under `cell`, built on first use.
pub(crate) fn tables<T: Send + Sync + 'static, V: Send + 'static>(
    cell: &'static OnceLock<Table<T, V>>,
) -> &'static Table<T, V> {
    cell.get_or_init(|| Table(Mutex::new(Tables::new())))
}

static WRAPPERS: OnceLock<Table<emmy_ir::body::BodyData, Wrappers>> = OnceLock::new();

fn wrapper_tables() -> &'static Table<emmy_ir::body::BodyData, Wrappers> {
    tables(&WRAPPERS)
}

fn wrappers(body: &Body) -> Wrappers {
    let mut tables = wrapper_tables().lock();
    if let Some(table) = tables.get(&body.0, Wrappers::clone) {
        return table;
    }
    let table: Wrappers = (0..body.len()).map(|_| OnceLock::new()).collect();
    let (old, due) = tables.insert(&body.0, table.clone());
    drop(tables);
    drop(old);
    if due {
        purge(wrapper_tables());
    }
    table
}

/// An immutable sequence of statements, built from any iterable.
#[pyclass(frozen, module = "emmy.compiler.ir.stmt", name = "Body")]
pub struct PyBody {
    pub body: Body,
}

/// What a walk that calls into Python stops at: what the call raised, or the crate's own error.
struct Raised(PyErr);

impl From<PyErr> for Raised {
    fn from(raised: PyErr) -> Raised {
        Raised(raised)
    }
}

impl From<emmy_ir::Error> for Raised {
    fn from(error: emmy_ir::Error) -> Raised {
        Raised(translate(error))
    }
}

impl PyBody {
    pub fn wrap<'py>(py: Python<'py>, body: &Body) -> PyResult<Bound<'py, PyBody>> {
        Bound::new(py, PyBody { body: body.clone() })
    }

    /// The statements of a Python iterable as a body; the wrappers given become the ones the body hands back.
    pub fn from_iterable(value: &Bound<'_, PyAny>) -> PyResult<Body> {
        if let Ok(body) = value.cast::<PyBody>() {
            return Ok(body.get().body.clone());
        }
        if value.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "Body holds non-statement member(s) ['str']; a term composes through operand edges",
            ));
        }
        let items: PyResult<Vec<Bound<'_, PyAny>>> = value.try_iter()?.collect();
        let items = items?;
        let stmts: PyResult<Vec<Arc<Statement>>> = items.iter().map(statement_from_py).collect();
        let body = Body::new(stmts?);
        let table = wrappers(&body);
        if table.len() == items.len() {
            for (slot, item) in table.iter().zip(items) {
                let _ = slot.set(item.unbind());
            }
        }
        Ok(body)
    }

    /// The statement at `index`, the same object every time.
    pub fn item<'py>(py: Python<'py>, body: &Body, index: usize) -> PyResult<Bound<'py, PyAny>> {
        let table = wrappers(body);
        match table.get(index) {
            Some(slot) => cached(py, slot, || wrap_statement(py, &body.stmts()[index])),
            None => Ok(wrap_statement(py, &body.stmts()[index])?.into_bound(py)),
        }
    }

    fn items<'py>(py: Python<'py>, body: &Body) -> PyResult<Vec<Bound<'py, PyAny>>> {
        (0..body.len())
            .map(|index| PyBody::item(py, body, index))
            .collect()
    }
}

pub fn wrap_ref<'py>(py: Python<'py>, here: &StmtRef) -> PyResult<Bound<'py, PyAny>> {
    match here.body() {
        Some(body) => PyBody::item(py, &body, here.index),
        None => Ok(wrap_statement(py, here.stmt())?.into_bound(py)),
    }
}

fn frozenset<'py>(
    py: Python<'py>,
    names: impl IntoIterator<Item = Name>,
) -> PyResult<Bound<'py, PyFrozenSet>> {
    let names: Vec<Name> = names.into_iter().collect();
    PyFrozenSet::new(py, names.iter().map(|name| PyString::new(py, name)))
}

#[pymethods]
impl PyBody {
    #[new]
    #[pyo3(signature = (stmts = None))]
    fn new(stmts: Option<&Bound<'_, PyAny>>) -> PyResult<PyBody> {
        match stmts {
            None => Ok(PyBody {
                body: Body::empty(),
            }),
            Some(value) => Ok(PyBody {
                body: PyBody::from_iterable(value)?,
            }),
        }
    }

    #[classattr]
    fn wire_tag() -> &'static str {
        "body"
    }

    /// Wrap if not already a Body.
    #[staticmethod]
    fn coerce<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
        if let Ok(body) = value.cast::<PyBody>() {
            return Ok(body.clone());
        }
        PyBody::wrap(value.py(), &PyBody::from_iterable(value)?)
    }

    fn __len__(&self) -> usize {
        self.body.len()
    }

    fn __reversed__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mut items = PyBody::items(py, &self.body)?;
        items.reverse();
        Ok(PyList::new(py, items)?.into_any().try_iter()?.into_any())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, PyBody::items(py, &self.body)?)?
            .into_any()
            .try_iter()?
            .into_any())
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(slice) = key.cast::<PySlice>() {
            let indices = slice.indices(self.body.len() as isize)?;
            let picked: Vec<Arc<Statement>> = (0..indices.slicelength)
                .map(|step| {
                    self.body.stmts()[(indices.start + step as isize * indices.step) as usize]
                        .clone()
                })
                .collect();
            return Ok(PyBody::wrap(py, &Body::new(picked))?.into_any());
        }
        let index: isize = key.extract()?;
        let len = self.body.len() as isize;
        let index = if index < 0 { index + len } else { index };
        if index < 0 || index >= len {
            return Err(PyIndexError::new_err("Body index out of range"));
        }
        PyBody::item(py, &self.body, index as usize)
    }

    fn __contains__(&self, item: &Bound<'_, PyAny>) -> bool {
        item.cast::<PyStatement>().is_ok_and(|stmt| {
            self.body
                .stmts()
                .iter()
                .any(|s| Arc::ptr_eq(s, &stmt.get().stmt) || **s == *stmt.get().stmt)
        })
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PyBody>()
            .is_ok_and(|other| other.get().body == self.body)
    }

    fn __hash__(&self) -> u64 {
        self.body.content_hash()
    }

    /// The hash of the body's exact form, size hints and windows included: what a memo keys on beside the body,
    /// since equality leaves both out.
    #[getter]
    fn exact_hash(&self) -> u64 {
        self.body.exact_hash()
    }

    /// The body's text, which `parse_body` reads back to an equal body.
    fn __str__(&self) -> PyResult<String> {
        body_text(&self.body).py()
    }

    fn __add__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let others = statements_from_py(other)?;
        PyBody::wrap(py, &self.body.concat(&others))
    }

    fn __radd__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let mut stmts = statements_from_py(other)?;
        stmts.extend(self.body.stmts().iter().cloned());
        PyBody::wrap(py, &Body::new(stmts))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (String, Contents))> {
        let module = slf.py().import("emmy.emmy_ir")?;
        let body = &slf.get().body;
        Ok((
            module.getattr("_body_from_text")?,
            (body_text(body).py()?, contents_of(body)?),
        ))
    }

    fn to_wire(&self) -> PyResult<String> {
        body_text(&self.body).py()
    }

    #[classmethod]
    #[pyo3(signature = (value, where_ = "body"))]
    fn from_wire<'py>(
        _cls: &Bound<'py, PyType>,
        value: &Bound<'py, PyAny>,
        where_: &str,
    ) -> PyResult<Bound<'py, PyBody>> {
        let Ok(text) = value.cast::<PyString>() else {
            return Err(PyValueError::new_err(format!(
                "{where_} must be a body's text"
            )));
        };
        let body = parse_body_text(text.to_str()?)
            .map_err(|err| located(value.py(), where_, translate(err)))?;
        PyBody::wrap(value.py(), &body)
    }

    fn wire_parts(&self) -> Option<()> {
        None
    }

    /// Operation, as a sequence renders.
    fn structural_form<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, PyBody::items(py, &self.body)?)
    }

    /// Pre-order iteration over this body and every nested body.
    fn iter<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .iter_refs()
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        Ok(PyList::new(py, items?)?.into_any().try_iter()?.into_any())
    }

    /// This body with every external buffer renamed through `rename`.
    fn rename_buffers<'py>(
        slf: &Bound<'py, Self>,
        rename: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let mapping = renames_from_py(rename)?;
        let result = slf.get().body.rename_buffers(&mapping);
        if result.ptr_eq(&slf.get().body) {
            return Ok(slf.clone());
        }
        PyBody::wrap(slf.py(), &result)
    }

    /// Shared SSA definitions assembled once and adjacent independent reduction loops merged.
    fn coalesce<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBody>> {
        PyBody::wrap(py, &self.body.coalesce())
    }

    /// Every SSA name produced anywhere inside this body to its defining statement.
    #[getter]
    fn definitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let mut entries: Vec<(&Name, &StmtRef)> = self.body.definitions().iter().collect();
        entries.sort_by_key(|entry| entry.0);
        for (name, here) in entries {
            out.set_item(&**name, wrap_ref(py, here)?)?;
        }
        Ok(out)
    }

    /// Accumulator and carried-state names, each once, in structural order.
    #[getter]
    fn _defined_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        str_tuple(py, self.body.defined_states())
    }

    /// Bindings at this scope, including states exported by nested statements.
    #[getter]
    fn _local_defs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        frozenset(py, self.body.local_defs().iter().cloned())
    }

    #[getter]
    fn axis_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        frozenset(py, self.body.axis_names().iter().cloned())
    }

    #[getter]
    fn ssa_uses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        frozenset(py, self.body.ssa_uses().iter().cloned())
    }

    /// Every name a statement of this body defines, at any depth.
    #[getter]
    fn defined<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        frozenset(py, self.body.defined().iter().copied())
    }

    /// Every name this body reads from the scope around it, less what it defines or binds.
    #[getter]
    fn free<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyFrozenSet>> {
        frozenset(py, self.body.free().iter().copied())
    }

    /// Each read of a name with no definition ahead of it in the scopes around the read, as ``(statement, name)``.
    fn unbound_reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for (stmt, name) in self.body.unbound_reads() {
            out.append((wrap_statement(py, &stmt)?, name.as_ref()))?;
        }
        Ok(out)
    }

    /// ``(reads, writes)``: the external buffers this body reads and writes, first use order, less its kernel-local
    /// declarations.
    #[getter]
    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let (reads, writes) = self.body.buffers();
        PyTuple::new(py, [str_tuple(py, reads)?, str_tuple(py, writes)?])
    }

    /// The element type the loads of each buffer say, in this body and in every subroutine it reaches: ``None``
    /// for a buffer a load of which says none.
    #[getter]
    fn load_types<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let said = PyDict::new(py);
        for (name, dtype) in self.body.load_types().py()? {
            let dtype = dtype.map(|dtype| dtype_to_py(py, &dtype)).transpose()?;
            said.set_item(name.as_ref(), dtype)?;
        }
        Ok(said)
    }

    /// This body cut to what ``roots`` need, nested bodies cut too; a statement that writes a buffer stays.
    fn pruned<'py>(
        &self,
        py: Python<'py>,
        roots: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let roots: PyResult<Vec<Name>> =
            roots.try_iter()?.map(|item| name_from_py(&item?)).collect();
        let result = self.body.pruned(&roots?).py()?;
        PyBody::wrap(py, &result)
    }

    /// Each SSA definition to the axes its value depends on.
    #[getter]
    fn axis_dependencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, axes) in self.body.axis_dependencies() {
            out.set_item(&*name, frozenset(py, axes)?)?;
        }
        Ok(out)
    }

    /// The backward dependence cone of `roots` over this body's immediate statements.
    fn backward_cone(&self, py: Python<'_>, roots: &Bound<'_, PyAny>) -> PyResult<PyCone> {
        let roots: PyResult<Vec<Name>> =
            roots.try_iter()?.map(|item| name_from_py(&item?)).collect();
        let (members, external) = self.body.backward_cone(&roots?);
        let members: PyResult<Vec<Bound<'_, PyAny>>> =
            members.iter().map(|here| wrap_ref(py, here)).collect();
        Ok(PyCone {
            members: PyTuple::new(py, members?)?.unbind(),
            external_reads: frozenset(py, external)?.unbind(),
        })
    }

    /// Recursive 1:N body transformer. Post-order: each block statement's nested bodies are mapped first, then
    /// `function` is applied to the children-rewritten statement, which it keeps (a statement), drops (`None`) or
    /// replaces (an iterable of statements, spliced in as they are). A statement the walk did not rebuild is handed
    /// over as the object this body hands out, and the objects `function` returns are the ones the result hands out.
    fn map<'py>(
        &self,
        py: Python<'py>,
        function: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let placed: HashMap<usize, StmtRef> = self
            .body
            .iter_refs()
            .into_iter()
            .map(|here| (Arc::as_ptr(here.stmt()) as usize, here))
            .collect();
        let mut returned: HashMap<usize, Py<PyAny>> = HashMap::new();
        let mapped = self
            .body
            .try_map(&mut |stmt| -> PyResult<Option<Vec<Arc<Statement>>>> {
                let given = match placed.get(&(Arc::as_ptr(stmt) as usize)) {
                    Some(here) => wrap_ref(py, here)?,
                    None => wrap_statement(py, stmt)?.into_bound(py),
                };
                let result = function.call1((given,))?;
                if result.is_none() {
                    return Ok(None);
                }
                let items: Vec<Bound<'py, PyAny>> = if result.is_instance_of::<PyStatement>() {
                    vec![result]
                } else {
                    result.try_iter()?.collect::<PyResult<_>>()?
                };
                let stmts: PyResult<Vec<Arc<Statement>>> =
                    items.iter().map(statement_from_py).collect();
                let stmts = stmts?;
                for (stmt, item) in stmts.iter().zip(items) {
                    returned.insert(Arc::as_ptr(stmt) as usize, item.unbind());
                }
                Ok(Some(stmts))
            })?;
        for here in mapped.iter_refs() {
            if let Some(item) = returned.get(&(Arc::as_ptr(here.stmt()) as usize))
                && let Some(holder) = here.body()
                && let Some(slot) = wrappers(&holder).get(here.index)
            {
                let _ = slot.set(item.clone_ref(py));
            }
        }
        PyBody::wrap(py, &mapped)
    }

    /// This body with every subroutine it reaches, through calls and seeds, what `function` makes of it: called once
    /// for each, after the ones it reads (`Body::map_reached`).
    fn map_reached<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        function: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBody>> {
        let body = &slf.get().body;
        let mapped = body
            .map_reached(&mut |target| -> Result<_, Raised> {
                let made = function.call1((PySubroutine::wrap(py, &target)?,))?;
                Ok(made
                    .cast::<PySubroutine>()
                    .map_err(PyErr::from)?
                    .get()
                    .sub
                    .clone())
            })
            .map_err(|raised| raised.0)?;
        match mapped.ptr_eq(body) {
            true => Ok(slf.clone()),
            false => PyBody::wrap(py, &mapped),
        }
    }

    /// Every subroutine the body reaches, through calls and seeds, each once and after the ones it reads.
    fn reached<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut found = Vec::new();
        self.body
            .map_reached(&mut |target| {
                found.push(target.clone());
                Ok::<_, emmy_ir::Error>(target)
            })
            .py()?;
        let wrapped: PyResult<Vec<_>> = found
            .iter()
            .map(|sub| PySubroutine::wrap(py, sub))
            .collect();
        PyTuple::new(py, wrapped?)
    }

    /// Matching statements in pre-order.
    #[pyo3(signature = (*types))]
    fn iter_of_type<'py>(
        &self,
        py: Python<'py>,
        types: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let mut statement_types: Vec<emmy_ir::statement::StatementType> = Vec::new();
        for item in types.iter() {
            let cls = item
                .cast::<PyType>()
                .map_err(|_| PyTypeError::new_err("iter_of_type takes statement classes"))?;
            match statement_type_of(cls) {
                Some(ty) => statement_types.push(ty),
                None if cls.is(py.get_type::<PyStatement>()) => {
                    statement_types.extend(emmy_ir::statement::StatementType::ALL.iter().copied())
                }
                None => {
                    return Err(PyTypeError::new_err(format!(
                        "{} is no statement type",
                        cls.name()?
                    )));
                }
            }
        }
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .of_types(&statement_types)
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        PyTuple::new(py, items?)
    }

    #[getter]
    fn loads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .loads()
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        PyTuple::new(py, items?)
    }

    #[getter]
    fn writes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .writes()
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        PyTuple::new(py, items?)
    }

    #[getter]
    fn accums<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .accums()
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        PyTuple::new(py, items?)
    }

    #[getter]
    fn loops<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: PyResult<Vec<Bound<'py, PyAny>>> = self
            .body
            .loops()
            .iter()
            .map(|here| wrap_ref(py, here))
            .collect();
        PyTuple::new(py, items?)
    }

    /// The identity key and the buffers in role order, under the given colors.
    #[pyo3(signature = (colors = None))]
    fn _identity<'py>(
        &self,
        py: Python<'py>,
        colors: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<(String, Bound<'py, PyTuple>)> {
        let colors: Option<HashMap<Name, String>> = colors
            .map(|dict| {
                dict.iter()
                    .map(|(k, v)| Ok((name_from_py(&k)?, v.extract::<String>()?)))
                    .collect::<PyResult<_>>()
            })
            .transpose()?;
        let identity =
            emmy_ir::identity::canonicalize_identity(&self.body, colors.as_ref()).py()?;
        Ok((identity.key.hex(), str_tuple(py, &identity.arguments)?))
    }
}

/// A dependence cone over one scope level: the members, in body order, and the names read from outside them.
#[pyclass(frozen, module = "emmy.compiler.ir.stmt", name = "Cone")]
pub struct PyCone {
    #[pyo3(get)]
    members: Py<PyTuple>,
    #[pyo3(get)]
    external_reads: Py<PyFrozenSet>,
}

#[pymethods]
impl PyCone {
    /// Every `Load` in the members, nested included, body order.
    #[getter]
    fn loads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let stmts: PyResult<Vec<Arc<Statement>>> = self
            .members
            .bind(py)
            .iter()
            .map(|item| statement_from_py(&item))
            .collect();
        let body = Body::new(stmts?);
        let items: PyResult<Vec<Bound<'py, PyAny>>> =
            body.loads().iter().map(|here| wrap_ref(py, here)).collect();
        PyTuple::new(py, items?)
    }
}

/// One shared, read-only reduction cone with explicit coordinate parameters. Compared by object.
#[pyclass(frozen, weakref, module = "emmy.compiler.ir.stmt", name = "Subroutine")]
pub struct PySubroutine {
    pub sub: Arc<Subroutine>,
    slots: Slots,
}

/// The weak reference to each subroutine's one Python object, keyed by the subroutine's address while it lives.
static SUBROUTINES: OnceLock<Table<Subroutine, Py<PyAny>>> = OnceLock::new();

fn subroutines() -> &'static Table<Subroutine, Py<PyAny>> {
    tables(&SUBROUTINES)
}

impl PySubroutine {
    /// The one Python object of `sub` while any reference to it lives.
    pub fn wrap<'py>(py: Python<'py>, sub: &Arc<Subroutine>) -> PyResult<Bound<'py, PySubroutine>> {
        let remembered = subroutines()
            .lock()
            .get(sub, |reference| reference.clone_ref(py));
        if let Some(reference) = remembered {
            let alive = reference.bind(py).call0()?;
            if let Ok(found) = alive.cast::<PySubroutine>() {
                return Ok(found.clone());
            }
        }
        let wrapper = Bound::new(
            py,
            PySubroutine {
                sub: sub.clone(),
                slots: slots(4),
            },
        )?;
        let reference = py.import("weakref")?.getattr("ref")?.call1((&wrapper,))?;
        let (old, due) = subroutines().lock().insert(sub, reference.unbind());
        drop(old);
        if due {
            purge(subroutines());
        }
        Ok(wrapper)
    }
}

#[pymethods]
impl PySubroutine {
    #[new]
    #[pyo3(signature = (name, axes, body, result, seed=None))]
    fn new(
        name: &str,
        axes: &Bound<'_, PyAny>,
        body: &Bound<'_, PyAny>,
        result: &str,
        seed: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PySubroutine> {
        let (axes, _) = <emmy_ir::field::Axes as PyField>::from_py(axes)?;
        let body = PyBody::from_iterable(body)?;
        let seed = seed.map(seed_from_py).transpose()?;
        let sub = Subroutine::new(name.into(), axes, body, result.into(), seed).py()?;
        Ok(PySubroutine {
            sub,
            slots: slots(4),
        })
    }

    /// The value before the first step, where this is a recurrence: a subroutine over the cell, or a `Literal`.
    #[getter]
    fn seed<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.sub
            .seed
            .as_ref()
            .map(|seed| match seed {
                Seed::Value(seed) => Ok(PySubroutine::wrap(py, seed)?.into_any()),
                Seed::Number(number) => Ok(Expression::literal(number.value, number.dtype)
                    .to_py(py)?
                    .into_bound(py)),
            })
            .transpose()
    }

    #[getter]
    fn name<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        cached(py, &self.slots[0], || {
            Ok(PyString::new(py, &self.sub.name).into_any().unbind())
        })
    }

    #[getter]
    fn axes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        cached(py, &self.slots[1], || self.sub.axes.to_py(py))
    }

    #[getter]
    fn body<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        cached(py, &self.slots[2], || {
            Ok(PyBody::wrap(py, &self.sub.body)?.into_any().unbind())
        })
    }

    #[getter]
    fn result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        cached(py, &self.slots[3], || {
            Ok(PyString::new(py, &self.sub.result).into_any().unbind())
        })
    }

    /// The dtype of what it returns (`emmy_ir::types::returned_type`), by name; `None` where its body does not say it.
    #[getter]
    fn dtype(&self) -> Option<&'static str> {
        emmy_ir::types::returned_type(&self.sub).map(|dtype| dtype.text())
    }

    /// The buffers the body reads, each once.
    #[getter]
    fn buffers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        str_tuple(py, &self.sub.buffers)
    }

    /// Whether this is a value of a step: it has no seed and reads a recurrence a step back, the one its call
    /// names or whose step holds its call.
    #[getter]
    fn open(&self) -> bool {
        self.sub.is_open()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        str_tuple(py, &self.sub.params())
    }

    /// One subroutine is one key, whichever Python object holds it: the one a constructor returned or the one a
    /// call hands out.
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<PySubroutine>()
            .is_ok_and(|other| Arc::ptr_eq(&other.get().sub, &self.sub))
    }

    fn __hash__(&self) -> usize {
        Arc::as_ptr(&self.sub) as usize
    }

    /// This subroutine with `body` for its own, over `axes` where they are given: itself where nothing changed.
    #[pyo3(signature = (body, axes=None))]
    fn with_body<'py>(
        &self,
        py: Python<'py>,
        body: &Bound<'py, PyAny>,
        axes: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PySubroutine>> {
        let axes = match axes {
            Some(axes) if !axes.is(&self.axes(py)?) => {
                <emmy_ir::field::Axes as PyField>::from_py(axes)?.0
            }
            _ => self.sub.axes.clone(),
        };
        let body = PyBody::from_iterable(body)?;
        let made = self
            .sub
            .with_parts(axes, body, self.sub.seed.clone())
            .py()?;
        PySubroutine::wrap(py, &made)
    }

    /// Rebind the captured buffers once for all calls sharing this definition.
    fn with_buffers<'py>(
        &self,
        py: Python<'py>,
        buffers: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PySubroutine>> {
        let (buffers, _) = <emmy_ir::field::Names as PyField>::from_py(buffers)?;
        if buffers.len() != self.sub.buffers.len() {
            return Err(PyValueError::new_err(format!(
                "{} buffers for {} captured",
                buffers.len(),
                self.sub.buffers.len()
            )));
        }
        PySubroutine::wrap(py, &self.sub.with_buffers(buffers))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let this = slf.get();
        let py = slf.py();
        let parts = [
            this.name(py)?,
            this.axes(py)?,
            this.body(py)?,
            this.result(py)?,
            this.seed(py)?.unwrap_or_else(|| py.None().into_bound(py)),
            this.sub.canonical.as_deref().into_pyobject(py)?,
        ];
        let module = py.import("emmy.emmy_ir")?;
        Ok((
            module.getattr("_subroutine_from_parts")?,
            PyTuple::new(py, parts)?,
        ))
    }

    fn __repr__(&self) -> String {
        format!("Subroutine({:?})", &*self.sub.name)
    }
}

/// A recurrence's seed from Python: a `Subroutine`, or a number.
fn seed_from_py(seed: &Bound<'_, PyAny>) -> PyResult<Seed> {
    if let Ok(value) = seed.cast::<PySubroutine>() {
        return Ok(Seed::Value(value.get().sub.clone()));
    }
    match <Expression as PyField>::from_py(seed)?.0.as_literal() {
        Some(number) => Ok(Seed::Number(number.clone())),
        None => Err(PyTypeError::new_err("a seed is a Subroutine or a Literal")),
    }
}

// --- functions ------------------------------------------------------------------------------------

/// The body `text` spells.
#[pyfunction]
pub fn parse_body<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBody>> {
    PyBody::wrap(py, &parse_body_text(text).py()?)
}

/// The canonical subroutines a body calls, by name with the content of each: what a pickle carries beside the
/// body's text, which holds their statements and not that they are canonical.
pub type Contents = Vec<(String, String)>;

pub fn contents_of(body: &Body) -> PyResult<Contents> {
    Ok(canonical_contents(body)
        .py()?
        .into_iter()
        .map(|(name, content)| (name.to_string(), content.to_string()))
        .collect())
}

/// `body`, read back from the text of a body whose canonical subroutines were `contents`, as that body.
pub fn read_back(body: &Body, contents: Contents) -> PyResult<Body> {
    let contents: Vec<(Name, Arc<str>)> = contents
        .iter()
        .map(|(name, content)| (Name::from(name.as_str()), Arc::from(content.as_str())))
        .collect();
    with_contents(body, &contents).py()
}

/// A pickled body: its text, and its canonical subroutines (`Contents`).
#[pyfunction]
pub fn _body_from_text<'py>(
    py: Python<'py>,
    text: &str,
    contents: Contents,
) -> PyResult<Bound<'py, PyBody>> {
    PyBody::wrap(py, &read_back(&parse_body_text(text).py()?, contents)?)
}

/// A pickled subroutine: its parts, each read back already, and its content where it was canonical.
#[pyfunction]
#[pyo3(signature = (name, axes, body, result, seed, content))]
pub fn _subroutine_from_parts<'py>(
    py: Python<'py>,
    name: &str,
    axes: &Bound<'py, PyAny>,
    body: &Bound<'py, PyAny>,
    result: &str,
    seed: Option<&Bound<'py, PyAny>>,
    content: Option<&str>,
) -> PyResult<Bound<'py, PySubroutine>> {
    let sub = PySubroutine::new(name, axes, body, result, seed)?.sub;
    PySubroutine::wrap(
        py,
        &match content {
            Some(content) => with_content(&sub, Arc::from(content)),
            None => sub,
        },
    )
}

/// The lines of a body's text, each starting with `indent`.
#[pyfunction]
#[pyo3(signature = (body, indent = ""))]
pub fn pretty_body(body: &Bound<'_, PyAny>, indent: &str) -> PyResult<Vec<String>> {
    let body = PyBody::from_iterable(body)?;
    let mut out = Vec::new();
    body_lines(&body, indent, &mut out).py()?;
    Ok(out)
}

/// The executable normal form of a body: the body itself when it is its own normal form.
#[pyfunction]
pub fn normalize_body<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let normal = emmy_ir::normalize::normalize_body(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&normal) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &normal),
    }
}

/// The canonical form of a subroutine: named by its content, its body in normal form.
#[pyfunction]
pub fn canonical_subroutine<'py>(
    sub: &Bound<'py, PySubroutine>,
) -> PyResult<Bound<'py, PySubroutine>> {
    let canonical = emmy_ir::normalize::canonical_subroutine(&sub.get().sub).py()?;
    PySubroutine::wrap(sub.py(), &canonical)
}

/// The optimizing half of the normal form, with the order and the names as they stand.
#[pyfunction]
pub fn optimize_body<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let optimized = emmy_ir::normalize::optimize_body(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&optimized) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &optimized),
    }
}

/// Check that a body is typed in full (`emmy_ir::types`): `buffers` maps each buffer the body reads or writes by
/// name to its element dtype. Raises `TypeError` naming the first statement that leaves a type or a conversion out.
#[pyfunction]
pub fn check_types(body: &Bound<'_, PyAny>, buffers: HashMap<String, String>) -> PyResult<()> {
    let buffers: emmy_ir::Result<HashMap<Name, emmy_ir::dtype::DType>> = buffers
        .iter()
        .map(|(name, dtype)| Ok((Name::new(name), dtype.parse()?)))
        .collect();
    emmy_ir::types::check_types(&PyBody::from_iterable(body)?, &buffers.py()?).py()
}

/// Check that a body is a code generator's input (`emmy_ir::input`): typed in full as `check_types` holds it, every
/// access of a buffer outside `paged` one flat index, and no loop left asking for unrolling. Raises naming the first
/// statement that fails.
#[pyfunction]
#[pyo3(signature = (body, buffers, paged=Vec::new()))]
pub fn check_input(
    body: &Bound<'_, PyAny>,
    buffers: HashMap<String, String>,
    paged: Vec<String>,
) -> PyResult<()> {
    let buffers: emmy_ir::Result<HashMap<Name, emmy_ir::dtype::DType>> = buffers
        .iter()
        .map(|(name, dtype)| Ok((Name::new(name), dtype.parse()?)))
        .collect();
    let paged = paged.iter().map(|name| Name::new(name)).collect();
    emmy_ir::input::check_input(&PyBody::from_iterable(body)?, &buffers.py()?, &paged).py()
}

/// A body with every subroutine computed where it is read: each call expanded and the normal form of the operations
/// taken, with no subroutine made (`emmy_ir::normalize::written_out`). The body itself when that is what it is.
#[pyfunction]
pub fn written_out<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let written = emmy_ir::normalize::written_out(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&written) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &written),
    }
}

/// The statements and loops of each scope in the order of the kernel's `stores`, a store of a buffer ahead of what
/// loads it (`emmy_ir::body::in_store_order`). `outside` maps each value the body reads that it does not compute to the
/// buffers that value loads.
#[pyfunction]
#[pyo3(signature = (body, stores, outside = None))]
pub fn in_store_order<'py>(
    body: &Bound<'py, PyAny>,
    stores: Vec<Bound<'py, PyAny>>,
    outside: Option<HashMap<String, Vec<String>>>,
) -> PyResult<Bound<'py, PyBody>> {
    let stores: Vec<_> = stores
        .iter()
        .map(statement_from_py)
        .collect::<PyResult<_>>()?;
    let stores: Vec<&Statement> = stores.iter().map(|store| &**store).collect();
    let outside = outside
        .unwrap_or_default()
        .into_iter()
        .map(|(name, buffers)| {
            (
                Name::from(name.as_str()),
                buffers
                    .iter()
                    .map(|buffer| Name::from(buffer.as_str()))
                    .collect(),
            )
        })
        .collect();
    let ordered = emmy_ir::body::in_store_order(&PyBody::from_iterable(body)?, &stores, &outside);
    PyBody::wrap(body.py(), &ordered)
}

/// A kernel with every free loop over the digits its reads say, as a reader that reasons in loops takes it
/// (`emmy_ir::normalize::loops_in_their_digits`). The body itself when that is what it is.
#[pyfunction]
pub fn loops_in_their_digits<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let read = emmy_ir::normalize::loops_in_their_digits(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&read) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &read),
    }
}

/// What a step does with the state it carries (`emmy_ir::normalize::state_step`): the cells it changes, each as the test
/// that holds there, the tests that fail there and the name of the value stored, and the names of the loads of the state
/// that find its seed. Raises `NotTold` where the kernel does not say.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn state_step<'py>(
    body: &Bound<'py, PyAny>,
    state: &str,
) -> PyResult<(
    Vec<(Bound<'py, PyAny>, Vec<Bound<'py, PyAny>>, String)>,
    Vec<String>,
)> {
    let py = body.py();
    let found = emmy_ir::normalize::state_step(&PyBody::from_iterable(body)?, state.into()).py()?;
    let changed = (found.changed.iter())
        .map(|each| {
            let failed = each.failed.iter().map(|test| PyExpression::wrap(py, test));
            Ok((
                PyExpression::wrap(py, &each.test)?,
                failed.collect::<PyResult<_>>()?,
                each.value.to_string(),
            ))
        })
        .collect::<PyResult<_>>()?;
    Ok((changed, found.seeded.iter().map(Name::to_string).collect()))
}

/// The type each buffer is declared at, read off its name.
fn declared(buffers: &HashMap<String, String>) -> PyResult<emmy_ir::fingerprint::Buffers> {
    let declared: emmy_ir::Result<_> = (buffers.iter())
        .map(|(name, dtype)| Ok((Name::new(name), dtype.parse()?)))
        .collect();
    declared.py()
}

/// The fingerprint of a kernel (`emmy_ir::fingerprint`) as 32 hex digits, the hash of what it stores: with `named`, its buffers told by their
/// names, else its key, which follows no name. With no `cells` it is taken as a key is, with every trip free;
/// `"every"` asks for the run over every cell. `buffers` maps a buffer to the dtype it is declared at: a cell is loaded at that type and a store rounds to it. A kernel the run does not
/// cover raises `NotTold`, which names what it met.
#[pyfunction]
#[pyo3(signature = (body, limit, named, cells=None, buffers=HashMap::new()))]
pub fn fingerprint(
    body: &Bound<'_, PyAny>,
    limit: u64,
    named: bool,
    cells: Option<&str>,
    buffers: HashMap<String, String>,
) -> PyResult<String> {
    use emmy_ir::fingerprint::{Cells, Kernel, by_name, fingerprint_of, key_of};
    let body = PyBody::from_iterable(body)?;
    let buffers = declared(&buffers)?;
    let told = |kernel: Kernel| match named {
        true => fingerprint_of(kernel, &by_name),
        false => key_of(kernel),
    };
    let cells = match cells {
        None => Cells::Free,
        Some("every") => Cells::Every,
        Some(other) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cells is \"every\" or None, not {other:?}"
            )));
        }
    };
    let found = told(Kernel::of(&body, &buffers, limit, cells));
    Ok(found.py()?.text())
}

/// A key as Python has it: its hash, its text, the label of each buffer, and the sizes.
type LabelledKey = (String, String, HashMap<String, Option<u64>>, Vec<String>);

/// A kernel's key (`emmy_ir::fingerprint::labelled`): its hash as `fingerprint` gives it, the text that decides where two
/// hashes are one, and what matches the kernel to another of that text: the label of each buffer by its name, `None` for one that no stored cell depends
/// on, and the named sizes in the order the key placed them. A kernel with no key raises `NotTold`.
#[pyfunction]
#[pyo3(signature = (body, limit, buffers=HashMap::new()))]
pub fn labelled_key(
    body: &Bound<'_, PyAny>,
    limit: u64,
    buffers: HashMap<String, String>,
) -> PyResult<LabelledKey> {
    use emmy_ir::fingerprint::{Cells, Kernel, labelled};
    let body = PyBody::from_iterable(body)?;
    let buffers = declared(&buffers)?;
    let found = labelled(Kernel::of(&body, &buffers, limit, Cells::Free)).py()?;
    let labels = found.buffers.iter();
    Ok((
        found.found.text(),
        found.text,
        labels
            .map(|(name, label)| (name.to_string(), *label))
            .collect(),
        found.sizes.iter().map(Name::to_string).collect(),
    ))
}

/// Where a statement stands, its name, the function it computes, and of each loop around it the name and what its
/// variable is as a function of the same parameters.
type Computed = (String, String, String, Vec<(String, String)>);

/// The kernel with its names distinct, and for each of its statements the function it computes by the key's run, with
/// what the variable of each loop around it is as a function of the same parameters
/// (`emmy_ir::fingerprint::memo::functions`): what the writer of a kernel's loops reads.
#[pyfunction]
pub fn key_functions<'py>(
    body: &Bound<'py, PyAny>,
    limit: u64,
) -> PyResult<(Bound<'py, PyBody>, Vec<Computed>)> {
    let (read, found) =
        emmy_ir::fingerprint::memo::functions(&PyBody::from_iterable(body)?, limit).py()?;
    let found = found
        .into_iter()
        .map(|(path, name, function, loops)| {
            let loops = (loops.into_iter())
                .map(|(axis, at)| (axis.to_string(), at))
                .collect();
            (path, name.to_string(), function, loops)
        })
        .collect();
    Ok((PyBody::wrap(body.py(), &read)?, found))
}

/// The fingerprints of several kernels, as a key is taken (`emmy_ir::fingerprint::alike`): what a comparison of two
/// kernels reads. With `named`, the buffers are told
/// by their names, else each kernel by its key.
#[pyfunction]
pub fn fingerprints_alike(
    bodies: Vec<Bound<'_, PyAny>>,
    limit: u64,
    named: bool,
) -> PyResult<Vec<String>> {
    use emmy_ir::fingerprint::{Kernel, alike, by_name, fingerprint_of, key_of};
    let bodies: Vec<_> = (bodies.iter())
        .map(PyBody::from_iterable)
        .collect::<PyResult<_>>()?;
    let held: Vec<&emmy_ir::body::Body> = bodies.iter().collect();
    let told = |kernel: Kernel| match named {
        true => fingerprint_of(kernel, &by_name),
        false => key_of(kernel),
    };
    let found = alike(&held, &HashMap::new(), limit, &told);
    found
        .into_iter()
        .map(|found| Ok(found.py()?.text()))
        .collect()
}

/// A kernel in normal form with the values of its steps computed where they are read, its other subroutines kept
/// (`emmy_ir::normalize::steps_written_out`). The body itself when that is what it is.
#[pyfunction]
pub fn steps_written_out<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let written = emmy_ir::normalize::steps_written_out(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&written) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &written),
    }
}

/// A kernel with every reduction a call of a subroutine, as its reader takes it
/// (`emmy_ir::normalize::reductions_outlined`): what a cut reads.
#[pyfunction]
pub fn reductions_outlined<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let outlined = emmy_ir::normalize::reductions_outlined(&PyBody::from_iterable(body)?).py()?;
    PyBody::wrap(body.py(), &outlined)
}

/// Each value `body` reaches that is some of the cells of one of `stored`, with that one and the cell of it each cell of
/// the value is, over the value's own parameters (`emmy_ir::normalize::parts_of`).
#[pyfunction]
pub fn parts_of<'py>(
    body: &Bound<'py, PyAny>,
    stored: Vec<PyRef<'py, PySubroutine>>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = body.py();
    let wholes: Vec<_> = stored.iter().map(|sub| sub.sub.clone()).collect();
    let out = PyDict::new(py);
    for (part, whole, cell) in
        emmy_ir::normalize::parts_of(&PyBody::from_iterable(body)?, &wholes).py()?
    {
        let of = (
            PySubroutine::wrap(py, &wholes[whole])?,
            emmy_ir::field::Exprs::from(cell).to_py(py)?,
        );
        out.set_item(PySubroutine::wrap(py, &part)?, of)?;
    }
    Ok(out)
}

/// The value a body stores to `output` as a subroutine over the cells it is stored at, and those cells
/// (`emmy_ir::normalize::stored_subroutine`): what fusion joins a loop of a region as. `None` where the value is no
/// subroutine.
#[pyfunction]
pub fn stored_subroutine<'py>(
    body: &Bound<'py, PyAny>,
    output: &str,
) -> PyResult<Option<(Bound<'py, PySubroutine>, Py<PyAny>)>> {
    let made =
        emmy_ir::normalize::stored_subroutine(&PyBody::from_iterable(body)?, Name::new(output))
            .py()?;
    made.map(|(target, at)| {
        Ok((
            PySubroutine::wrap(body.py(), &target)?,
            at.to_py(body.py())?,
        ))
    })
    .transpose()
}

/// Every call of a subroutine expanded, a recurrence's left a call.
#[pyfunction]
pub fn expand_calls<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let expanded = emmy_ir::normalize::expand_calls(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&expanded) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &expanded),
    }
}

#[pyfunction]
pub fn simplify_body<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    PyBody::wrap(
        body.py(),
        &emmy_ir::normalize::simplify_body(&PyBody::from_iterable(body)?).py()?,
    )
}

/// Lambda normalization: a pure body's statements in the canonical order with its names as they stand (a read of a
/// `params` name ahead of its first binding reading the parameter; an error when the statements wait on each other),
/// then every value expression in its canonical spelling under those names.
#[pyfunction]
#[pyo3(signature = (body, params=None))]
pub fn normalize_lambda_body<'py>(
    body: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBody>> {
    let params: Vec<Name> = match params {
        Some(names) => names
            .try_iter()?
            .map(|item| name_from_py(&item?))
            .collect::<PyResult<_>>()?,
        None => Vec::new(),
    };
    let py = body.py();
    let body = PyBody::from_iterable(body)?;
    let ordered = if body.len() > 1 {
        emmy_ir::normalize::fragment_order(&body, &params).py()?
    } else {
        body
    };
    PyBody::wrap(py, &emmy_ir::normalize::canonical_values(&ordered, &params))
}

/// Every name the whole subtree of `stmt` reads from its enclosing scope.
#[pyfunction]
#[pyo3(name = "free_names")]
pub fn free_names_py<'py>(
    py: Python<'py>,
    stmt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyFrozenSet>> {
    frozenset(py, free_names(&*statement_from_py(stmt)?))
}

/// SSA names `stmt` makes visible at its own scope level.
#[pyfunction]
#[pyo3(name = "exposed_defines")]
pub fn exposed_defines_py<'py>(
    py: Python<'py>,
    stmt: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PySet>> {
    let names = exposed_defines(&*statement_from_py(stmt)?);
    PySet::new(py, names.iter().map(|name| PyString::new(py, name)))
}

/// Dependency and, when requested, effect predecessors for one lexical scope.
#[pyfunction]
#[pyo3(signature = (body, *, effects))]
pub fn ordering_constraints<'py>(
    py: Python<'py>,
    body: &Bound<'py, PyAny>,
    effects: bool,
) -> PyResult<Bound<'py, PyList>> {
    let body = PyBody::from_iterable(body)?;
    let sets: PyResult<Vec<Bound<'py, PySet>>> =
        emmy_ir::order::ordering_constraints(&body, effects)
            .iter()
            .map(|sources| PySet::new(py, sources.iter()))
            .collect();
    PyList::new(py, sets?)
}

/// Promote an elementwise op's argument dtypes to one result dtype.
#[pyfunction]
pub fn dtype_promote(op_name: &str, arg_dtypes: Vec<String>) -> PyResult<String> {
    let dtypes: Vec<emmy_ir::dtype::DType> = arg_dtypes
        .iter()
        .map(|d| d.parse().py())
        .collect::<PyResult<_>>()?;
    let promoted = emmy_ir::dtype::promote(
        emmy_ir::elementwise::ElementwiseOp::new(op_name).known(),
        &dtypes,
    );
    Ok(promoted.text().to_string())
}

/// Empty the body memos (`memo::clear_all`), and drop now, not at the tables' next purge, the wrappers of the
/// bodies and subroutines only the memos kept alive.
#[pyfunction]
fn clear_memos() {
    emmy_ir::memo::clear_all();
    purge(wrapper_tables());
    purge(subroutines());
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clear_memos, m)?)?;
    m.add_class::<PyBody>()?;
    m.add_class::<PyCone>()?;
    m.add_class::<PySubroutine>()?;
    m.add_function(wrap_pyfunction!(parse_body, m)?)?;
    m.add_function(wrap_pyfunction!(_body_from_text, m)?)?;
    m.add_function(wrap_pyfunction!(_subroutine_from_parts, m)?)?;
    m.add_function(wrap_pyfunction!(pretty_body, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_body, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_subroutine, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_body, m)?)?;
    m.add_function(wrap_pyfunction!(check_types, m)?)?;
    m.add_function(wrap_pyfunction!(check_input, m)?)?;
    m.add_function(wrap_pyfunction!(expand_calls, m)?)?;
    m.add_function(wrap_pyfunction!(reductions_outlined, m)?)?;
    m.add_function(wrap_pyfunction!(parts_of, m)?)?;
    m.add_function(wrap_pyfunction!(stored_subroutine, m)?)?;
    m.add_function(wrap_pyfunction!(written_out, m)?)?;
    m.add_function(wrap_pyfunction!(steps_written_out, m)?)?;
    m.add_function(wrap_pyfunction!(loops_in_their_digits, m)?)?;
    m.add_function(wrap_pyfunction!(state_step, m)?)?;
    m.add_function(wrap_pyfunction!(fingerprint, m)?)?;
    m.add_function(wrap_pyfunction!(fingerprints_alike, m)?)?;
    m.add_function(wrap_pyfunction!(labelled_key, m)?)?;
    m.add_function(wrap_pyfunction!(key_functions, m)?)?;
    m.add_function(wrap_pyfunction!(in_store_order, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_body, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_lambda_body, m)?)?;
    m.add_function(wrap_pyfunction!(free_names_py, m)?)?;
    m.add_function(wrap_pyfunction!(exposed_defines_py, m)?)?;
    m.add_function(wrap_pyfunction!(ordering_constraints, m)?)?;
    m.add_function(wrap_pyfunction!(dtype_promote, m)?)?;
    Ok(())
}
