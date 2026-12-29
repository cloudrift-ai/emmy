"""A generated constant whose values are a simple function of their position is that function in Loop IR.

``095_bind_constants`` reads the values of each source-free bind record and replaces a load of a structured one by
the expression of the index it is read at. Each program is run on the host runner with
the constant as an expression and held to the NumPy reference, which reads it as the buffer the record binds.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from emmy.compiler.backend.loop import LoopBackend
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.frontend.ir import ReshapeOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tensor.ir import CastOp, ElementwiseOp, GatherOp, RangeOp
from emmy.compiler.loader.binder import bind_constants
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to
from tests.compiler.helpers import same_computation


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


def _constant(graph: Graph, build: Callable[[Graph], str], load_ops: tuple = ()) -> Tensor:
    """Add the constant ``c`` whose record ``build`` writes, and return its tensor."""
    record = Graph()
    record.outputs = [build(record)]
    value = record.nodes[record.outputs[0]].output
    shape = tuple(d.as_static() for d in value.shape)
    for op in load_ops:
        shape = tuple(op.infer_output_shape([shape]))
    constant = ConstantOp(name="c", source_graph=record, source_shape=shape, source_dtype=value.dtype.name, load_ops=load_ops)
    graph.add_node(constant, [], Tensor("c", shape, value.dtype), node_id="c")
    return graph.nodes["c"].output


def _program(build: Callable[[Graph], str], *, load_ops: tuple = (), over: tuple[int, ...] | None = None) -> Graph:
    """A program whose constant ``c`` is read by an input-fed op at shape ``over`` (the constant's own when omitted):
    an integer constant is added to ``x``, a mask selects ``x`` or zero."""
    graph = Graph()
    c = _constant(graph, build, load_ops)
    over = over or tuple(d.as_static() for d in c.shape)
    read = broadcast_to(graph, "c", over).id
    if c.dtype.name == "bool":
        graph.add_node(InputOp(), [], Tensor("x", over, "f32"), node_id="x")
        zero = graph.add_node(ConstantOp(name="zero", value=0.0), [], Tensor("zero", (1,), "f32"), node_id="zero")
        graph.add_node(
            ElementwiseOp(op="where"), [read, "x", broadcast_to(graph, zero, over).id], Tensor("out", over, "f32"), node_id="out"
        )
    else:
        graph.add_node(InputOp(), [], Tensor("x", over, c.dtype), node_id="x")
        graph.add_node(ElementwiseOp(op="add"), ["x", read], Tensor("out", over, c.dtype), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    return graph


def _kernel(graph: Graph) -> Node:
    [kernel] = [node for node in Pipeline.build(LOOP_PASSES).run(graph.copy()).nodes.values() if isinstance(node.op, LoopOp)]
    return kernel


def _computes(graph: Graph, meant: str) -> bool:
    """Whether the program's one kernel is the computation ``meant`` spells, after checking it no longer reads the
    constant."""
    kernel = _kernel(graph)
    assert "c" not in kernel.inputs
    return same_computation(kernel.op.body, parse_body(meant))


def _assert_host_matches_reference(graph: Graph) -> None:
    x = graph.nodes["x"].output
    rng = np.random.default_rng(0)
    data = {"x": rng.integers(0, 5, tuple(d.as_static() for d in x.shape)).astype(x.dtype.np)}
    reference, host = NumpyBackend(), LoopBackend()
    want = reference.run(reference.compile(graph.copy()), input_data={**data, **bind_constants(graph, {})})[0].outputs["out"]
    compiled = host.compile(graph.copy())
    got = host.run(compiled, input_data={**data, **bind_constants(compiled, {})})[0].outputs["out"]
    np.testing.assert_array_equal(np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64))


def test_a_constant_of_one_value_is_its_literal():
    """A one-element range, or any table whose values are all one value: the body states the value."""
    graph = _program(lambda r: _with(r, "add", _sequence(r, 1), 7, "moved"), over=(5,))
    assert _computes(graph, "for i in 0..5:\n  i64 x = load x[i]\n  y = x + 7\n  out[i] = y")
    _assert_host_matches_reference(graph)


def test_a_strided_sequence_is_the_coordinate_times_its_step():
    """The nibble shifts of a packed int4 weight, ``[0, 4, ..., 28]`` along one axis of a view."""
    graph = _program(
        lambda r: _with(r, "multiply", _sequence(r, 8, "i32"), 4, "shifts"), load_ops=(ReshapeOp(shape=(1, 8, 1)),), over=(3, 8, 2)
    )
    meant = """
for i in 0..3:
  for j in 0..8:
    for k in 0..2:
      i32 x = load x[i, j, k]
      let i32 shift = 4 * j
      y = x + shift
      out[i, j, k] = y
"""
    assert _computes(graph, meant)
    assert not _computes(graph, meant.replace("4 * j", "4 * k"))
    _assert_host_matches_reference(graph)


def test_a_sequence_however_it_was_computed_is_a_coordinate():
    """The structure is read from the values, not from the operations that made them."""

    def counted_down(record: Graph) -> str:
        return _with(record, "add", _with(record, "multiply", _sequence(record, 6), -3, "scaled"), 20, "moved")

    graph = _program(counted_down)
    assert _computes(graph, "for i in 0..6:\n  i64 x = load x[i]\n  let i64 c = 20 - 3 * i\n  y = x + c\n  out[i] = y")
    _assert_host_matches_reference(graph)


def test_equal_blocks_of_a_sequence_are_a_quotient_of_the_coordinate():
    graph = _program(lambda r: _with(r, "floor_divide", _sequence(r, 22), 8, "block"))
    assert _computes(graph, "for i in 0..22:\n  i64 x = load x[i]\n  let i64 c = i / 8\n  y = x + c\n  out[i] = y")
    _assert_host_matches_reference(graph)


def test_a_constant_broadcasts_along_the_axes_its_values_do_not_depend_on():
    def rows_alike(record: Graph) -> str:
        column = record.add_node(ReshapeOp(shape=(1, 5)), [_sequence(record, 5)], Tensor("column", (1, 5), "i64"))
        moved = _with(record, "add", broadcast_to(record, column, (4, 5)).id, 7, "moved")
        return _with(record, "multiply", moved, 2, "scaled")

    graph = _program(rows_alike)
    meant = "for i in 0..4:\n  for j in 0..5:\n    i64 x = load x[i, j]\n    let i64 c = 2 * j + 14\n    y = x + c\n    out[i, j] = y"
    assert _computes(graph, meant)
    _assert_host_matches_reference(graph)


def test_a_sequence_read_at_a_loaded_index_is_computed_from_that_index():
    """A lookup in a table of ``5 + 3 * i`` needs no table: the value is a function of whatever index reads it."""
    graph = Graph()
    _constant(graph, lambda r: _with(r, "add", _with(r, "multiply", _sequence(r, 16), 3, "scaled"), 5, "moved"))
    graph.add_node(InputOp(), [], Tensor("x", (6,), "i64"), node_id="x")
    graph.add_node(GatherOp(axis=0), ["c", "x"], Tensor("out", (6,), "i64"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    assert tuple(_kernel(graph).inputs) == ("x",)
    _assert_host_matches_reference(graph)


@pytest.mark.parametrize(
    ("op", "rows", "cols", "row_offset", "test"),
    [
        ("less", 8, 8, 0, "i < j"),  # a strict upper triangle
        ("greater_equal", 8, 8, 0, "j <= i"),  # a causal mask
        ("less_equal", 6, 9, 0, "i <= j"),
        ("greater", 9, 6, -2, "j < i - 2"),  # a band moved off the diagonal
    ],
)
def test_a_mask_that_compares_two_coordinates_is_the_choice_by_that_comparison(op, rows, cols, row_offset, test):
    graph = _program(lambda r: _pair(r, op, rows, cols, row_offset))
    meant = f"""
for i in 0..{rows}:
  for j in 0..{cols}:
    f32 x = load x[i, j]
    let bool mask = {test}
    y = where(mask, x, 0.0)
    out[i, j] = y
"""
    assert _computes(graph, meant)
    assert not _computes(graph, meant.replace(test, test.translate(str.maketrans("ij", "ji"))))
    _assert_host_matches_reference(graph)


def test_a_constant_the_program_returns_is_still_bound_not_computed():
    """The kernel that reads it computes from its coordinate, and no kernel is made to write the returned buffer."""
    graph = _program(lambda r: _with(r, "multiply", _sequence(r, 8), 4, "shifts"))
    graph.outputs.append("c")
    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    assert isinstance(lowered.nodes["c"].op, ConstantOp)
    [kernel] = [node for node in lowered.nodes.values() if isinstance(node.op, LoopOp)]
    assert "c" not in kernel.inputs


def _stays_a_buffer(graph: Graph) -> None:
    assert "c" in _kernel(graph).inputs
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
    """No float form is built: ``0.1 * i`` is not the product a kernel would compute bit for bit, and a float
    sequence that is exact occurs in no program."""

    def tenths(record: Graph) -> str:
        floats = record.add_node(CastOp(dtype="f32"), [_sequence(record, 8, "i32")], Tensor("floats", (8,), "f32"))
        return _with(record, "multiply", floats, 0.1, "tenths")

    assert "c" in _kernel(_program(tenths)).inputs


def test_a_checkpoint_tensor_is_never_read():
    """A constant bound at load stays a load whatever its values turn out to be, alone or as a leaf of a record: one
    program serves other weights."""
    graph = Graph()
    graph.add_node(ConstantOp(name="base", source_path="m.base", source_shape=(8,), source_dtype="i64"), [], Tensor("base", (8,), "i64"))
    record = Graph()
    leaf = record.add_node(
        ConstantOp(name="leaf", source_path="m.leaf", source_shape=(8,), source_dtype="i64"), [], Tensor("leaf", (8,), "i64")
    )
    record.outputs = [record.add_node(ElementwiseOp(op="add"), [leaf, _sequence(record, 8)], Tensor("sum", (8,), "i64"), node_id="sum")]
    moved = ConstantOp(name="moved", source_graph=record, source_shape=(8,), source_dtype="i64")
    graph.add_node(moved, [], Tensor("moved", (8,), "i64"), node_id="moved")
    graph.add_node(InputOp(), [], Tensor("x", (8,), "i64"), node_id="x")
    graph.add_node(ElementwiseOp(op="add"), ["x", "base"], Tensor("shifted", (8,), "i64"), node_id="shifted")
    graph.add_node(ElementwiseOp(op="add"), ["shifted", "moved"], Tensor("out", (8,), "i64"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    assert {"base", "moved"} <= set(_kernel(graph).inputs)
