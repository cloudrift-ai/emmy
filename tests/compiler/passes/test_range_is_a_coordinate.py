"""A static range reaches Loop IR as a function of the loop coordinates, not as a buffer of values.

A static ``RangeOp`` folds into a generated constant like any other static computation, and the rule that binds
constants into a body states each load of it as ``start + step * index``: an index or a mask built from a range is
then something a kernel can reason about. Each program is held to the NumPy reference on the host runner.
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.backend.loop import LoopBackend
from emmy.compiler.backend.numpy import NumpyBackend
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import ConstantOp, InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Body, Load, parse_body
from emmy.compiler.ir.tensor.ir import ElementwiseOp, GatherOp, RangeOp, ScatterOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.passes.frontend.decomposition._broadcast import broadcast_to
from tests.compiler.helpers import same_computation


def lowered_body(graph: Graph, output: str = "out") -> Body:
    """The body of ``output``'s kernel, after checking the lowered program holds no constant buffer: every
    node is a program input, a scalar literal or a kernel, and every load reads one of the first two."""
    lowered = Pipeline.build(LOOP_PASSES).run(graph.copy())
    readable = set()
    for node_id, node in lowered.nodes.items():
        if isinstance(node.op, ConstantOp):
            assert node.op.value is not None, f"{node_id} is a constant buffer"
        if not isinstance(node.op, LoopOp):
            assert isinstance(node.op, (InputOp, ConstantOp)), f"{node_id} is a {type(node.op).__name__}"
            readable.add(node_id)
    for node in lowered.nodes.values():
        if isinstance(node.op, LoopOp):
            written = set(node.buffer_names())
            assert {stmt.input for stmt in node.op.body.iter() if isinstance(stmt, Load)} <= readable | written
    return lowered.nodes[output].op.body


def assert_host_matches_reference(graph: Graph, data: dict[str, np.ndarray]) -> None:
    reference, host = NumpyBackend(), LoopBackend()
    want = reference.run(reference.compile(graph.copy()), input_data=data)[0].outputs
    compiled = host.compile(graph.copy())
    got = host.run(compiled, input_data=data)[0].outputs
    for name, value in want.items():
        np.testing.assert_array_equal(np.asarray(got[name], dtype=np.float64), np.asarray(value, dtype=np.float64))


def _data(**shapes: tuple[int, ...]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}


def test_a_static_range_read_as_a_gather_index_is_a_coordinate():
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 6), "f32"), node_id="x")
    graph.add_node(RangeOp(start=1, stop=6, step=2, dtype="i64"), [], Tensor("r", (3,), "i64"), node_id="r")
    graph.add_node(GatherOp(axis=1), ["x", "r"], Tensor("out", (4, 3), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    meant = "for i in 0..4:\n  for j in 0..3:\n    f32 v = load x[i, 2 * j + 1]\n    out[i, j] = v"
    body = lowered_body(graph)
    assert same_computation(body, parse_body(meant))
    assert not same_computation(body, parse_body(meant.replace("2 * j + 1", "2 * j")))
    assert_host_matches_reference(graph, _data(x=(4, 6)))


def test_a_static_range_read_as_a_scatter_index_is_a_coordinate():
    """The scatter stays a write in place: its row is the coordinate now, where it was a loaded value."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("dest", (4, 6), "f32"), node_id="dest")
    graph.add_node(InputOp(), [], Tensor("values", (4, 3), "f32"), node_id="values")
    graph.add_node(RangeOp(stop=3, dtype="i64"), [], Tensor("r", (3,), "i64"), node_id="r")
    graph.add_node(ScatterOp(axis=1), ["dest", "r", "values"], Tensor("out", (4, 6), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["dest", "values"], ["out"]

    meant = "for i in 0..4:\n  for j in 0..3:\n    f32 v = load values[i, j]\n    out[i, j] = v"
    assert same_computation(lowered_body(graph), parse_body(meant))
    assert_host_matches_reference(graph, _data(dest=(4, 6), values=(4, 3)))


def test_a_static_range_in_a_mask_is_a_coordinate():
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4, 6), "f32"), node_id="x")
    graph.add_node(InputOp(), [], Tensor("n", (4, 1), "i64"), node_id="n")
    graph.add_node(RangeOp(stop=6, dtype="i64"), [], Tensor("r", (6,), "i64"), node_id="r")
    operands = [broadcast_to(graph, "r", (4, 6)).id, broadcast_to(graph, "n", (4, 6)).id]
    graph.add_node(ElementwiseOp(op="less"), operands, Tensor("mask", (4, 6), "bool"), node_id="mask")
    graph.add_node(ConstantOp(name="zero", value=0.0), [], Tensor("zero", (1,), "f32"), node_id="zero")
    zero = broadcast_to(graph, "zero", (4, 6)).id
    graph.add_node(ElementwiseOp(op="where"), ["mask", "x", zero], Tensor("out", (4, 6), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["x", "n"], ["out"]

    meant = """
for i in 0..4:
  for j in 0..6:
    let i64 at = j
    i64 n = load n[i, 0]
    bool mask = at < n
    f32 x = load x[i, j]
    v = where(mask, x, 0.0)
    out[i, j] = v
"""
    assert same_computation(lowered_body(graph), parse_body(meant))
    assert_host_matches_reference(graph, {**_data(x=(4, 6)), "n": np.array([[1], [6], [0], [3]], dtype=np.int64)})


@pytest.mark.parametrize(
    ("start", "stop", "step", "dtype", "spelled"),
    [
        (0, 8, 1, "i64", "i"),
        (3, 40, 4, "i32", "4 * i + 3"),
        (0, -8, -1, "i64", "0 - i"),
        (5, 6, 1, "i64", "5"),
    ],
)
def test_a_static_range_is_start_plus_step_times_the_coordinate(start, stop, step, dtype, spelled):
    length = len(range(start, stop, step))
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (length,), dtype), node_id="x")
    graph.add_node(RangeOp(start=start, stop=stop, step=step, dtype=dtype), [], Tensor("r", (length,), dtype), node_id="r")
    graph.add_node(ElementwiseOp(op="add"), ["x", "r"], Tensor("out", (length,), dtype), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]

    meant = f"for i in 0..{length}:\n  {dtype} x = load x[i]\n  let {dtype} at = {spelled}\n  v = x + at\n  out[i] = v"
    assert same_computation(lowered_body(graph), parse_body(meant))
    assert_host_matches_reference(graph, {"x": (np.arange(length) * 7).astype(np.int64 if dtype == "i64" else np.int32)})


def test_a_range_past_32_bits_is_stated_as_it_is():
    """No width is chosen here: the kernel lowering sizes each integer operation from the range of its values."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (4,), "i64"), node_id="x")
    graph.add_node(RangeOp(start=0, stop=2**33, step=2**31, dtype="i64"), [], Tensor("r", (4,), "i64"), node_id="r")
    graph.add_node(ElementwiseOp(op="add"), ["x", "r"], Tensor("out", (4,), "i64"), node_id="out")
    graph.inputs, graph.outputs = ["x"], ["out"]
    meant = "for i in 0..4:\n  i64 x = load x[i]\n  let i64 at = 2147483648 * i\n  v = x + at\n  out[i] = v"
    body = lowered_body(graph)
    assert same_computation(body, parse_body(meant))
    assert not same_computation(body, parse_body(meant.replace("let i64 at = 2147483648 * i", "let i64 at = 0"))), "cut to 32 bits"


def test_a_range_the_program_returns_stays_a_bound_constant():
    """Nothing reads it in a kernel, so no kernel is made to write it at every launch."""
    graph = Graph()
    graph.add_node(RangeOp(stop=8, dtype="i64"), [], Tensor("out", (8,), "i64"), node_id="out")
    graph.outputs = ["out"]
    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    assert [type(node.op) for node in lowered.nodes.values()] == [ConstantOp]


def test_the_native_cache_write_reads_no_range():
    """Native generation's rotary program stores a step's keys and values into the cache at ``position + arange``.
    The range was a constant buffer the kernel loaded beside the position. It is the row's coordinate now, zero for
    the one row of a decode step: the kernel reads the program's inputs alone, stays one kernel and still writes the
    caches in place. The position's load says it is ``i64``, as wide as that zero."""
    torch = pytest.importorskip("torch")
    from emmy.compiler.trace.torch import trace_module
    from emmy.serving.native.prepare import rope_module

    heads, kv, head_dim, rotary, context = 8, 4, 128, 64, 256
    cache = torch.zeros(context, kv, head_dim, dtype=torch.float8_e4m3fn)
    projections = (torch.zeros(1, width * head_dim, dtype=torch.bfloat16) for width in (heads, kv, kv))
    tables = (torch.zeros(context, rotary), torch.zeros(context, rotary))
    examples = (*projections, torch.zeros(1, dtype=torch.int64), *tables, cache, cache.clone())
    graph = trace_module(rope_module(heads, kv, head_dim, rotary, 1, cache.dtype), examples)
    assert any(isinstance(node.op, RangeOp) for node in graph.nodes.values())

    lowered = Pipeline.build(LOOP_PASSES).run(graph)
    [kernel] = [node for node in lowered.nodes.values() if isinstance(node.op, LoopOp)]
    assert set(kernel.inputs) == set(graph.inputs) == {"q", "k", "v", "position", "cosine", "sine", "keys", "values"}
    assert {t.alias for t in kernel.outputs} == {None, "keys", "values"}
    loads = [stmt for stmt in kernel.op.body.iter() if isinstance(stmt, Load)]
    assert {load.input for load in loads} == set(graph.inputs) - {"keys", "values"}, "the caches are written alone"
    assert {load.dtype.name for load in loads if load.input == "position"} == {"i64"}
