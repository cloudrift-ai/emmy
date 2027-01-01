//! `emmy.emmy_ir`: the compiler's statement and expression vocabulary as Python classes. Rust owns the data; a field
//! read hands back a held Python object; only basic types cross the boundary.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet};

mod body;
mod convert;
mod expression;
mod fold;
mod fragment;
mod lambda;
mod loops;
mod ptx;
mod statement;

/// The elementwise tables the Python `ElementwiseImpl` reads, each a view of the operations' properties.
fn elementwise_tables(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use emmy_ir::elementwise::{ALIASES, Operation, OperationInfo, Place};
    let py = m.py();
    fn texts(keep: fn(&OperationInfo) -> bool) -> Vec<&'static str> {
        Operation::ALL
            .iter()
            .copied()
            .filter(|op| keep(op.info()))
            .map(Operation::text)
            .collect()
    }
    m.add(
        "LOOP_OPS",
        PyFrozenSet::new(py, texts(|info| info.place == Place::Loop))?,
    )?;
    m.add(
        "COMMUTATIVE_OPS",
        PyFrozenSet::new(py, texts(|info| info.commutative))?,
    )?;
    m.add(
        "ASSOCIATIVE_OPS",
        PyFrozenSet::new(py, texts(|info| info.associative))?,
    )?;
    m.add(
        "SELECTING_OPS",
        PyFrozenSet::new(py, texts(|info| info.selecting))?,
    )?;
    // Per reduction, the operations that distribute over it.
    let distributing = PyDict::new(py);
    for plus in Operation::ALL {
        let over = |op: &&Operation| op.info().distributes_over.contains(plus);
        let products: Vec<&str> = (Operation::ALL.iter().filter(over))
            .map(|op| op.text())
            .collect();
        if !products.is_empty() {
            distributing.set_item(plus.text(), PyFrozenSet::new(py, products)?)?;
        }
    }
    m.add("OPS_DISTRIBUTING_OVER", distributing)?;
    // What a kernel seeds a reduction with: the bounded stand-in of an unbounded neutral element.
    let identity = PyDict::new(py);
    for op in Operation::ALL {
        if let Some(value) = op.seed() {
            identity.set_item(op.text(), value)?;
        }
    }
    m.add("OP_IDENTITY", identity)?;
    let aliases = PyDict::new(py);
    for (alias, canonical) in ALIASES {
        aliases.set_item(alias, canonical.text())?;
    }
    m.add("OP_ALIASES", aliases)?;
    m.add(
        "DTYPES",
        PyFrozenSet::new(py, emmy_ir::dtype::DType::ALL.iter().map(|d| d.text()))?,
    )?;
    Ok(())
}

#[pymodule(name = "emmy_ir")]
fn emmy_ir_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    expression::register(m)?;
    statement::register_statement_types(m)?;
    m.add_function(wrap_pyfunction!(statement::_statement_from_text, m)?)?;
    body::register(m)?;
    fragment::register(m)?;
    lambda::register(m)?;
    loops::register(m)?;
    fold::register(m)?;
    ptx::register(m)?;
    m.add("NotTold", m.py().get_type::<convert::NotTold>())?;
    elementwise_tables(m)?;
    Ok(())
}
