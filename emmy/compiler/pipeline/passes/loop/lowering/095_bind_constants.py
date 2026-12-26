"""State a constant's values in the body before fusion and kernel identity, where the body can state them exactly.

A kernel that loads a value knows nothing about it: a comparison of two loaded values constrains nothing, and an
index that is loaded is data. Two kinds of constant are fixed at compile time and exact to state, so a load of one
becomes a ``Let`` here, after every op is a kernel and before any two are fused:

- **A static scalar** is its literal. An FP32, FP16 or BF16 one is the value after storage rounding, not the Python
  float the trace captured: an infinity where the value is past the type's range, as a ``-1e9`` mask fill is at
  FP16, and the type's quiet NaN for a NaN. The ``Let`` carries the storage type, so a half-precision value stays
  a half-precision operand of its readers. An integer or a boolean one is the value its storage holds, where the
  trace's value is that integer and fits the type. FP64 and the 8-bit float types retain their buffer.
- **A generated constant whose values are a function of their position** is that function of the index the load
  reads it at, whatever that index is: one value; an integer sequence along one axis, ``start + step * i``; equal
  blocks of one, ``start + step * (i / block)``; a mask that holds along one axis up to, or from, a boundary that
  moves with another axis (a causal mask), ``i + offset <= j``. Along every axis its values do not depend on, the
  constant is a broadcast of the rest. ``032_fold_constant_subgraphs`` folds a static computation into such a
  constant, a static ``RangeOp`` among them; this reads the values it holds, not how they were computed, so an
  index or a mask built from a static ``arange`` reaches a kernel as its coordinates.

Three rules bound the second kind, and it holds no knob:

- **Only a source-free bind record.** A checkpoint tensor's values are bound at load, one program serves other
  weights, and a kernel must not depend on them. Runtime and externally bound constants remain loads.
- **Exact or not at all.** A form is proposed from a few values and kept only where it gives every value of the
  constant. Integers and booleans only: no float form occurs in a program, and a float stored as its bits (BF16,
  FP8) is no integer.
- **Never more work than the load.** Each form is affine in the index, a quotient of one coordinate by a literal,
  or one comparison. A table of real computation stays a buffer.
"""

from dataclasses import replace

import numpy as np

from emmy.compiler.dtype import BF16, BOOL, F16, F32, INTEGER_NAMES, decode_bf16, encode_bf16
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import ConstantOp
from emmy.compiler.ir.expression import PLACEHOLDER_PREFIX, BinaryExpression, Expression, Literal, placeholder
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Let, Load, written_out
from emmy.compiler.loader.binder import record_value
from emmy.compiler.pipeline import Match, Pattern, RuleSkipped
from emmy.compiler.pipeline.passes.loop.fusion._region import wrap_multi_output_fragment

PATTERN = [Pattern("root", LoopOp)]


def _literal(constant: ConstantOp, tensor: Tensor) -> Expression | None:
    """The stored value of a static scalar."""
    if constant.value is None or not all(dim.is_static and dim.as_static() == 1 for dim in tensor.shape):
        return None
    if constant.load_ops or constant.source_path or constant.source_parts or constant.source_graph is not None:
        return None
    if tensor.dtype in (F32, F16, BF16):
        with np.errstate(over="ignore", invalid="ignore"):
            stored = decode_bf16(encode_bf16(constant.value)) if tensor.dtype == BF16 else np.asarray(constant.value, tensor.dtype.np)
        return Literal(stored.item())
    if tensor.dtype == BOOL:
        return Literal(bool(constant.value), "bool") if constant.value in (0, 1) else None
    if tensor.dtype.name in INTEGER_NAMES and float(constant.value).is_integer():
        limits, value = np.iinfo(tensor.dtype.np), int(constant.value)
        return Literal(value, "int") if limits.min <= value <= limits.max and _fits(value) else None
    return None


def _fits(*values: int) -> bool:
    """Whether a literal holds each value: it is a signed 64-bit integer."""
    return all(-(2**63) <= value < 2**63 for value in values)


def _blocks_of_a_sequence(values: np.ndarray, axis: int) -> Expression | None:
    """Propose ``start + step * (i / block)`` from the first block and the value after it."""
    block = int(np.argmax(values != values[0]))
    start, step = int(values[0]), int(values[block]) - int(values[0])
    return (placeholder(axis) / Literal(block, "int")) * step + start if _fits(start, step) else None


def _comparison_of_coordinates(mask: np.ndarray, rows: int, cols: int) -> Expression:
    """Propose ``i + offset <= j`` or ``j <= i + offset`` from one row that holds both values."""
    held = mask.sum(axis=1)
    row = int(np.argmax((held > 0) & (held < mask.shape[1])))
    upto = bool(mask[row, 0])  # the row holds from its start up to a boundary, or from a boundary to its end
    boundary = placeholder(rows) + (int(held[row]) - 1 - row if upto else mask.shape[1] - int(held[row]) - row)
    return BinaryExpression("<=", placeholder(cols), boundary) if upto else BinaryExpression("<=", boundary, placeholder(cols))


def _of_the_position(constant: ConstantOp, tensor: Tensor) -> Expression | None:
    """The values of a generated constant, as an expression of the position they are read at."""
    if tensor.dtype != BOOL and tensor.dtype.name not in INTEGER_NAMES:
        return None
    values = record_value(constant, {})
    if values is None or values.dtype != tensor.dtype.np or not values.size:
        return None
    # Along an axis the values do not depend on, the buffer is a broadcast of the rest.
    varying = [axis for axis in range(values.ndim) if (values != values.take([0], axis=axis)).any()]
    rest = values[tuple(slice(None) if axis in varying else 0 for axis in range(values.ndim))]
    proposed = None
    if rest.ndim == 0:
        value = rest.item()
        proposed = Literal(value, "bool" if tensor.dtype == BOOL else "int") if _fits(int(value)) else None
    elif rest.ndim == 1 and rest.dtype.kind in "iu":
        proposed = _blocks_of_a_sequence(rest, varying[0])
    elif rest.ndim == 2 and rest.dtype.kind == "b":
        proposed = _comparison_of_coordinates(rest, *varying)
    if proposed is None:
        return None
    grids = np.ogrid[tuple(slice(0, extent) for extent in values.shape)]
    found = proposed.eval({f"{PLACEHOLDER_PREFIX}{axis}": grid for axis, grid in enumerate(grids)})
    return proposed if np.array_equal(np.broadcast_to(found, values.shape), values) else None


def rewrite(match: Match, root: Node) -> Graph:
    graph = match.graph
    # A choice between two constants may stand in a subroutine of the kernel, so the loads are those of its every operation.
    kernel = written_out(root.op.body)
    replacements = {}
    for load in kernel.iter_of_type(Load):
        producer = graph.producer(load.input)
        tensor = graph.buffer(load.input)
        if producer is None or not isinstance(producer.op, ConstantOp):
            continue
        if not load.is_scalar or load.carried or load.dtype not in (None, tensor.dtype):
            continue
        value = _literal(producer.op, tensor)
        if value is None and len(load.index) == len(tensor.shape):
            value = _of_the_position(producer.op, tensor)
        if value is None:
            continue
        index = {f"{PLACEHOLDER_PREFIX}{axis}": coordinate for axis, coordinate in enumerate(load.index)}
        replacements[id(load)] = Let(load.name, value.substitute(index), dtype=tensor.dtype)
    if not replacements:
        raise RuleSkipped("no load of a constant the body can state")
    body = kernel.map(lambda stmt: replacements.get(id(stmt), stmt))
    bound = replace(root.op, body=body, inputs={})
    fragment, match.output = wrap_multi_output_fragment(graph, bound, tuple(root.buffer_names()))
    return fragment
