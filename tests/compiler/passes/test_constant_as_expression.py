"""A constant the program fixes, whose values are a simple function of their position, is that function in Loop IR.

``003_constant_as_expression`` reads the values of each constant record computed from literals and ranges alone and
replaces a structured one by tensor operations over a ``RangeOp``. Each program is run on the host runner with the
constant as an expression and held to the NumPy reference, which reads the constant as the buffer the record binds.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from emmy.compiler.backend.loop import LoopBackend
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.frontend.ir import ReshapeOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import pretty_body
from emmy.compiler.ir.tensor.ir import CastOp, ElementwiseOp, RangeOp
from emmy.compiler.loader.binder import bind_constants
from emmy.compiler.pipeline import LOOP_PASSES, TENSOR_PASSES, Pipeline
from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to
from tests.compiler.helpers import inject_constants


def _sequence(record: Graph, length: int, dtype: str = "i64", name: str = "i") -> str:
    return record.add_node(RangeOp(stop=length, dtype=dtype), [], Tensor(name, (length,), dtype), node_id=name)


def _with(record: Graph, op: str, source: str, value: float, name: str, dtype: str | None = None) -> str:
    """``op(source, value)`` at ``source``'s shape, the literal broadcast to it."""
    out = record.nodes[source].output
    literal = record.add_node(ConstantOp(name=f"{name}_c", value=value), [], Tensor(f"{name}_c", (1,), out.dtype))
    operands = [source, broadcast_to(record, literal, tuple(out.shape)).id]
    return record.add_node(ElementwiseOp(op=op), operands, Tensor(name, out.shape, dtype or out.dtype), node_id=name)


def _pair(record: Graph, op: str, rows: int, cols: int, row_offset: int = 0) -> str:
    """``op(i + row_offset, j)`` over a ``rows x cols`` grid, as a causal mask is traced."""
    i = record.add_node(ReshapeOp(shape=(rows, 1)), [_sequence(record, rows, name="i")], Tensor("i_view", (rows, 1), "i64"))
    if row_offset:
        i = _with(record, "add", i, row_offset, "i_moved")
    j = record.add_node(ReshapeOp(shape=(1, cols)), [_sequence(record, cols, name="j")], Tensor("j_view", (1, cols), "i64"))
    operands = [broadcast_to(record, i, (rows, cols)).id, broadcast_to(record, j, (rows, cols)).id]
    return record.add_node(ElementwiseOp(op=op), operands, Tensor("mask", (rows, cols), "bool"), node_id="mask")


def _program(build: Callable[[Graph], str], *, load_ops: tuple = (), over: tuple[int, ...] | None = None) -> Graph:
    """A program whose constant ``c`` is the record ``build`` writes, read by an input-fed op at shape ``over``
    (the constant's own when omitted): an integer constant is added to ``x``, a mask selects ``x`` or zero."""
    record = Graph()
    record.outputs = [build(record)]
    value = record.nodes[record.outputs[0]].output
    shape = tuple(d.as_static() for d in value.shape)
    for op in load_ops:
        shape = tuple(op.infer_output_shape([shape]))
    over = over or shape
    graph = Graph()
    constant = ConstantOp(name="c", source_graph=record, source_shape=shape, source_dtype=value.dtype.name, load_ops=load_ops)
    graph.add_node(constant, [], Tensor("c", shape, value.dtype), node_id="c")
    read = broadcast_to(graph, "c", over).id
    if value.dtype.name == "bool":
        graph.add_node(InputOp(), [], Tensor("x", over, "f32"), node_id="x")
        zero = graph.add_node(ConstantOp(name="zero", value=0.0), [], Tensor("zero", (1,), "f32"), node_id="zero")
        graph.add_node(
            ElementwiseOp(op="where"), [read, "x", broadcast_to(graph, zero, over).id], Tensor("out", over, "f32"), node_id="out"
        )
    else:
        graph.add_node(InputOp(), [], Tensor("x", over, value.dtype), node_id="x")
        graph.add_node(ElementwiseOp(op="add"), ["x", read], Tensor("out", over, value.dtype), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    return graph


def _records(graph: Graph) -> list[str]:
    return [node_id for node_id, node in graph.nodes.items() if isinstance(node.op, ConstantOp) and node.op.source_graph is not None]


def _expression(graph: Graph) -> str:
    """The Loop IR text of the program's one kernel, after checking the constant left no buffer behind."""
    assert _records(Pipeline.build(TENSOR_PASSES).run(graph.copy())) == []
    lowered = Pipeline.build(LOOP_PASSES).run(graph.copy())
    assert {type(node.op) for node in lowered.nodes.values()} <= {InputOp, ConstantOp, LoopOp}
    [kernel] = [node for node in lowered.nodes.values() if isinstance(node.op, LoopOp)]
    return "\n".join(pretty_body(kernel.op.body))


def _assert_host_matches_reference(graph: Graph) -> None:
    x = graph.nodes["x"].output
    rng = np.random.default_rng(0)
    data = {"x": rng.integers(-50, 50, tuple(d.as_static() for d in x.shape)).astype(x.dtype.np)}
    reference, host = NumpyBackend(), LoopBackend()
    want = reference.run(reference.compile(graph.copy()), input_data={**data, **bind_constants(graph, {})})[0].outputs["out"]
    compiled = host.compile(graph.copy())
    bound = inject_constants({**data, **bind_constants(compiled, {})}, compiled)
    got = host.run(compiled, input_data=bound)[0].outputs["out"]
    np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64))


def test_a_strided_range_is_the_coordinate_times_its_step():
    """The nibble shifts of a packed int4 weight, ``[0, 4, ..., 28]`` along one axis of a view."""
    graph = _program(
        lambda r: _with(r, "multiply", _sequence(r, 8, "i32"), 4, "shifts"), load_ops=(ReshapeOp(shape=(1, 8, 1)),), over=(3, 8, 2)
    )
    assert "let i32 v0 = 4 * a1" in _expression(graph)
    _assert_host_matches_reference(graph)


def test_a_range_however_it_was_computed_is_a_coordinate():
    """The structure is read from the values, not from the operations that made them."""

    def counted_down(record: Graph) -> str:
        return _with(record, "add", _with(record, "multiply", _sequence(record, 6), -3, "scaled"), 20, "moved")

    graph = _program(counted_down)
    assert "let i64 v0 = -(3 * a0) + 20" in _expression(graph)
    _assert_host_matches_reference(graph)


def test_equal_blocks_of_a_range_are_a_quotient_of_the_coordinate():
    graph = _program(lambda r: _with(r, "floor_divide", _sequence(r, 22), 8, "block"))
    assert "let i64 v0 = a0 / 8" in _expression(graph)
    _assert_host_matches_reference(graph)


def test_a_constant_broadcasts_along_the_axes_its_values_do_not_depend_on():
    def rows_alike(record: Graph) -> str:
        column = record.add_node(ReshapeOp(shape=(1, 5)), [_sequence(record, 5)], Tensor("column", (1, 5), "i64"))
        moved = _with(record, "add", broadcast_to(record, column, (4, 5)).id, 7, "moved")
        return _with(record, "multiply", moved, 2, "scaled")

    graph = _program(rows_alike)
    assert "let i64 v0 = 2 * a1 + 14" in _expression(graph)
    _assert_host_matches_reference(graph)


@pytest.mark.parametrize(
    ("op", "rows", "cols", "row_offset", "row", "compared"),
    [
        ("less", 8, 8, 0, "let i32 v0 = a0 + 1", "v0 <= v1"),  # i < j: a strict upper triangle
        ("greater_equal", 8, 8, 0, "let i32 v0 = a0", "v1 <= v0"),  # j <= i: a causal mask
        ("less_equal", 6, 9, 0, "let i32 v0 = a0", "v0 <= v1"),
        ("greater", 9, 6, -2, "let i32 v0 = a0 - 3", "v1 <= v0"),  # a band moved off the diagonal
    ],
)
def test_a_mask_that_compares_two_coordinates_is_that_comparison(op, rows, cols, row_offset, row, compared):
    graph = _program(lambda r: _pair(r, op, rows, cols, row_offset))
    body = _expression(graph)
    assert row in body and "let i32 v1 = a1" in body and f"bool v2 = {compared}" in body
    _assert_host_matches_reference(graph)


def _stays_a_buffer(graph: Graph) -> None:
    assert _records(Pipeline.build(TENSOR_PASSES).run(graph.copy())) == ["c"]
    _assert_host_matches_reference(graph)


def test_values_with_no_structure_stay_a_buffer():
    def scrambled(record: Graph) -> str:
        squares = record.add_node(ElementwiseOp(op="multiply"), [_sequence(record, 16)] * 2, Tensor("squares", (16,), "i64"))
        return _with(record, "remainder", squares, 7, "scrambled")

    _stays_a_buffer(_program(scrambled))


def test_unequal_blocks_stay_a_buffer():
    """``[0, 0, 0, 0, 1, 1, 2, 3]``: a select over blocks of different lengths would cost more than the load."""

    def uneven(record: Graph) -> str:
        squares = record.add_node(ElementwiseOp(op="multiply"), [_sequence(record, 8)] * 2, Tensor("squares", (8,), "i64"))
        return _with(record, "floor_divide", squares, 16, "uneven")

    _stays_a_buffer(_program(uneven))


def test_a_mask_that_is_no_comparison_of_coordinates_stays_a_buffer():
    def checkered(record: Graph) -> str:
        i = record.add_node(ReshapeOp(shape=(6, 1)), [_sequence(record, 6, name="i")], Tensor("i_view", (6, 1), "i64"))
        j = record.add_node(ReshapeOp(shape=(1, 6)), [_sequence(record, 6, name="j")], Tensor("j_view", (1, 6), "i64"))
        operands = [broadcast_to(record, i, (6, 6)).id, broadcast_to(record, j, (6, 6)).id]
        total = record.add_node(ElementwiseOp(op="add"), operands, Tensor("total", (6, 6), "i64"), node_id="total")
        return _with(record, "equal", _with(record, "remainder", total, 2, "parity"), 0, "even", dtype="bool")

    _stays_a_buffer(_program(checkered))


def test_a_float_constant_stays_a_buffer():
    """No float form is built: ``0.1 * i`` is not the product a kernel would compute bit for bit, and a float range
    that is exact occurs in no program."""

    def tenths(record: Graph) -> str:
        floats = record.add_node(CastOp(dtype="f32"), [_sequence(record, 8, "i32")], Tensor("floats", (8,), "f32"))
        return _with(record, "multiply", floats, 0.1, "tenths")

    graph = _program(tenths)
    assert _records(Pipeline.build(TENSOR_PASSES).run(graph.copy())) == ["c"]


def test_a_checkpoint_tensor_is_never_read():
    """A constant bound at load is left alone whatever its values turn out to be, alone or as a leaf of a record:
    one program serves other weights."""
    graph = Graph()
    graph.add_node(
        ConstantOp(name="positions", source_path="m.positions", source_shape=(8,), source_dtype="i64"), [], Tensor("positions", (8,), "i64")
    )
    record = Graph()
    leaf = record.add_node(
        ConstantOp(name="base", source_path="m.base", source_shape=(8,), source_dtype="i64"), [], Tensor("base", (8,), "i64")
    )
    record.outputs = [record.add_node(ElementwiseOp(op="add"), [leaf, _sequence(record, 8)], Tensor("sum", (8,), "i64"), node_id="sum")]
    graph.add_node(
        ConstantOp(name="moved", source_graph=record, source_shape=(8,), source_dtype="i64"),
        [],
        Tensor("moved", (8,), "i64"),
        node_id="moved",
    )
    graph.outputs = ["positions", "moved"]

    assert {type(node.op) for node in Pipeline.build(TENSOR_PASSES).run(graph).nodes.values()} == {ConstantOp}
