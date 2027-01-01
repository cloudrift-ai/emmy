//! A kernel as a schedule reads it: its loops (`emmy_ir::normalize::loops_shared`) and the indices it reads at
//! (`emmy_ir::normalize::read_where_used`).

use pyo3::prelude::*;

use crate::body::PyBody;
use crate::convert::IntoPyErr;

/// A kernel with every loop shared that may be, legality the only test: the reading the Tile lift takes a grid, a fold
/// with several states and a tile off. The body itself when that is what it is. Nothing that names a kernel reads it.
#[pyfunction]
fn loops_shared<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let read = emmy_ir::normalize::loops_shared(&PyBody::from_iterable(body)?).py()?;
    match body.cast::<PyBody>() {
        Ok(given) if given.get().body.ptr_eq(&read) => Ok(given.clone()),
        _ => PyBody::wrap(body.py(), &read),
    }
}

/// A kernel with each load of a buffer it stores at the index it has wherever the value read is used: under a mask, the
/// side of a clamp its mask takes. A choice loses the sides no use of it takes. Nothing that names a kernel reads it.
#[pyfunction]
fn read_where_used<'py>(body: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBody>> {
    let read = emmy_ir::normalize::read_where_used(&PyBody::from_iterable(body)?);
    PyBody::wrap(body.py(), &read)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(loops_shared, m)?)?;
    m.add_function(wrap_pyfunction!(read_where_used, m)?)
}
