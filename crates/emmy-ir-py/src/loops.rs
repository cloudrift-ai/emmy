//! A kernel's loops as a schedule reads them (`emmy_ir::normalize::loops_shared`).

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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(loops_shared, m)?)
}
