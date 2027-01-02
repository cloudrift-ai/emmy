"""Maximal loop fusion is one schedule-blind fixpoint."""

import numpy as np
import pytest

from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.frontend.ir import LinearOp
from emmy.compiler.ir.loop import Assign, Loop, LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from tests.compiler.helpers import golden_lane, reduce_axis_names, same_computation
from tests.compiler.passes.test_roll_recurrence import _SINKHORN, _delta


def _nests_reduce(loop_op: LoopOp) -> bool:
    reduce_names = reduce_axis_names(loop_op.body)

    def walk(body, inside_reduce: bool) -> bool:
        for stmt in body:
            if isinstance(stmt, Loop):
                is_reduce = stmt.axis.name in reduce_names
                if is_reduce and inside_reduce:
                    return True
                if walk(stmt.body, inside_reduce or is_reduce):
                    return True
        return False

    return walk(loop_op.body, False)


def _chained_matmuls(m=8, k0=4, k1=6, n=5) -> Graph:
    """``(x @ w0) @ w1`` — the smallest graph with nested contractions after fusion."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (m, k0)), node_id="x")
    graph.add_node(InputOp(), [], Tensor("w0", (k1, k0)), node_id="w0")
    graph.add_node(InputOp(), [], Tensor("w1", (n, k1)), node_id="w1")
    graph.add_node(LinearOp(), ["x", "w0"], Tensor("h", (m, k1)), node_id="h")
    graph.add_node(LinearOp(), ["h", "w1"], Tensor("y", (m, n)), node_id="y")
    graph.inputs, graph.outputs = ["x", "w0", "w1"], ["y"]
    return graph


def test_chained_matmuls_fuse_into_one_nested_reduction() -> None:
    result = Pipeline.build(LOOP_PASSES).run(_chained_matmuls())
    kernels = [node for node in result.nodes.values() if isinstance(node.op, LoopOp)]
    assert [node.id for node in kernels] == ["y"]
    assert _nests_reduce(kernels[0].op.written_out())


def test_nested_reduction_fusion_preserves_numerics() -> None:
    from emmy.compiler.backend.numpy import NumpyBackend

    rng = np.random.default_rng(0)
    inputs = {
        "x": rng.standard_normal((8, 4)).astype(np.float32),
        "w0": rng.standard_normal((6, 4)).astype(np.float32),
        "w1": rng.standard_normal((5, 6)).astype(np.float32),
    }
    backend = NumpyBackend()
    fused = Pipeline.build(LOOP_PASSES).run(_chained_matmuls())
    got = next(iter(backend.run(backend.compile(fused), input_data=inputs)[0].outputs.values()))
    want = (inputs["x"] @ inputs["w0"].T) @ inputs["w1"].T
    np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-5, atol=1e-5)


def _reduction_reading_at_a_symbolic_dim(kind: str) -> Graph:
    """``sum(square(rows), -1)`` over a symbolic ``num_tokens``, with ``rows`` read at an index that names
    the dim: the last row, or two reshapes composed under a leading dimension of two, whose address
    keeps a quotient by a number over a multiple of ``num_tokens``, which no range folds."""
    from emmy.compiler import dtype as dt
    from emmy.compiler.dim import Dim
    from emmy.compiler.ir.frontend.ir import ReshapeOp, SliceOp
    from emmy.compiler.ir.tensor.ir import ElementwiseOp, ReduceOp

    n = Dim("num_tokens")
    graph = Graph()
    if kind == "last_row":
        graph.add_node(InputOp(), [], Tensor("x", (n, Dim(8)), dt.F32), node_id="x")
        rows = (Dim(1), Dim(8))
        graph.add_node(SliceOp((1, 8), dim=0, start=-1), ["x"], Tensor("rows", rows, dt.F32), node_id="rows")
        graph.outputs = ["y"]
    else:
        rows = (Dim(2), n, Dim(8))
        graph.add_node(InputOp(), [], Tensor("x", rows, dt.F32), node_id="x")
        graph.add_node(ReshapeOp((2, n, 2, 4)), ["x"], Tensor("heads", (Dim(2), n, Dim(2), Dim(4)), dt.F32), node_id="heads")
        graph.add_node(ReshapeOp(rows), ["heads"], Tensor("rows", rows, dt.F32), node_id="rows")
        graph.outputs = ["heads", "y"]
    graph.add_node(ElementwiseOp("square"), ["rows"], Tensor("sq", rows, dt.F32), node_id="sq")
    graph.add_node(ReduceOp(op="sum", axis=-1), ["sq"], Tensor("y", (*rows[:-1], Dim(1)), dt.F32), node_id="y")
    graph.inputs = ["x"]
    return graph


@pytest.mark.parametrize("kind", ["last_row", "composed_reshapes"])
def test_a_reduction_reading_at_a_symbolic_dim_fuses(kind: str) -> None:
    """A symbolic dim in a load index is no coordinate: the reduction's region builds, and reads the
    rows the index names. The Loop runner binds no dim an index names, so the fused kernel runs
    with ``num_tokens`` bound."""
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.specialize import specialize_program

    x = np.random.default_rng(0).standard_normal((5, 8) if kind == "last_row" else (2, 5, 8)).astype(np.float32)
    backend = NumpyBackend()
    fused = Pipeline.build(LOOP_PASSES).run(_reduction_reading_at_a_symbolic_dim(kind))
    # The exported ``heads`` is a loop beside the reduction, so the one kernel stores both.
    (kernel,) = [node for node in fused.nodes.values() if isinstance(node.op, LoopOp)]
    assert any("num_tokens" in index.free_vars() for load in kernel.op.written_out().body.loads for index in load.index)
    bound = specialize_program(fused, {"num_tokens": x.shape[-2]})
    got = backend.run(backend.compile(bound), input_data={"x": x})[0].outputs["y"]
    want = (x[-1:] if kind == "last_row" else x) ** 2
    np.testing.assert_allclose(got, want.sum(-1, keepdims=True), rtol=1e-5, atol=1e-5)


def _chain_beside_a_sibling(stages: dict[str, LoopOp], widths: dict[str, int] | None = None) -> tuple[Graph, str]:
    """A producer feeding both ``stages`` — a chain of states, each reading the last, eight wide
    unless ``widths`` says otherwise — through a broadcast, and a plain elementwise sibling;
    ``(graph, the chain's last state)``."""
    from dataclasses import replace

    from emmy.compiler.ir.expression import Literal
    from emmy.compiler.ir.loop import Load
    from emmy.compiler.ir.stmt import written_out

    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("b0", (9,)), node_id="b0")
    producer = LoopOp(
        body=parse_body(
            """
            for i in 0..8:
                p = load b0[i]
                pv = maximum(p, 0.0)
                root[i] = pv
            """
        ),
    )
    graph.add_node(producer, ["b0"], Tensor("root", (8,)), node_id="root")
    broadcast = LoopOp(
        body=parse_body(
            """
            for i in 0..8:
                for j in 0..32:
                    v = load root[i]
                    broadcast[i, j] = v
            """
        ),
    )
    graph.add_node(broadcast, ["root"], Tensor("broadcast", (8, 32)), node_id="broadcast")
    upstream = "broadcast"
    for tag, op in stages.items():
        # Each stage reads inside the state before it.
        extent = (widths or {}).get(upstream, 8)

        def bound_load(stmt, extent=extent):
            if not isinstance(stmt, Load):
                return stmt
            index = (stmt.index[0] % Literal(extent, "int"),)
            return stmt.replace(index=(*index, Literal(0, "int")) if stmt.input == "b0" else index)

        # The loads are rebound in the kernel written out: the normal form holds them in the stored value's subroutine.
        rebound = replace(op, body=written_out(op.body).map(bound_load)).rename_buffers({"b0": "broadcast"})
        graph.add_node(rebound, [upstream], Tensor(tag, ((widths or {}).get(tag, 8),)), node_id=tag)
        upstream = tag
    sibling = LoopOp(
        body=parse_body(
            """
            for i in 0..8:
                q = load root[i]
                qv = negative(q)
                easy[i] = qv
            """
        ),
    )
    graph.add_node(sibling, ["root"], Tensor("easy", (8,)), node_id="easy")
    graph.inputs, graph.outputs = ["b0"], [upstream, "easy"]
    return graph, upstream


def test_a_recurrence_chain_rolls_and_the_rest_of_the_region_merges():
    """The maximal region contains a chain no splice can construct: each stage reads the last at
    two affine maps, so stage 0 is demanded under two to the twelfth σs. The roll replaces the
    chain by one recurrence, and it is one region and one kernel with everything else — the producer, the
    broadcast the first state reads, the plain sibling, the read of the last state the graph exports. Fusion
    never declines a region: leaving the chain unrolled and shrinking around it is what shattered DeepSeek-V4's
    post block into 433 kernels where pre-maximal fusion produced 92, and it made the kernel set
    depend on the order the producers were visited in."""
    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.loop.assembly import recurrences
    from tests.compiler.ir.loop.test_splicer import _affine_recurrence_chain

    stages, _edges, _roots = _affine_recurrence_chain(12)
    graph, last = _chain_beside_a_sibling(stages)
    backend = NumpyBackend()
    inputs = {"b0": np.linspace(-1, 1, 9, dtype=np.float32)}
    before = backend.run(backend.compile(graph), input_data=inputs)[0].outputs

    fused = Pipeline.build(["loop/fusion"]).run(graph)

    (merged,) = (node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    (rolled,) = recurrences(merged.body)
    assert rolled.seed.buffers == ("b0",), "the producer is a value of the kernel: the recurrence starts from it"
    meant = f"""
sub start(i in 0..8) -> v:
  p = load b0[i]
  r = maximum(p, 0.0)
  q = load b0[7 - i]
  s = maximum(q, 0.0)
  v = add(r, s)
sub stage(t in 0..11, i in 0..8) -> v seed start[b0]:
  x = recur(t - 1, i)
  y = recur(t - 1, 7 - i)
  v = add(x, y)
for i in 0..8:
  v = call stage[b0](10, i)
  {last}[i] = v
  p = load b0[i]
  r = maximum(p, 0.0)
  e = negative(r)
  easy[i] = e
"""
    assert same_computation(merged.body, parse_body(meant)), "every state is a step from the producer behind the broadcast"
    assert set(merged.outputs) == {"easy", last}, "the sibling and the last state the graph exports"
    after = backend.run(backend.compile(fused), input_data=inputs)[0].outputs
    for name in (last, "easy"):
        np.testing.assert_allclose(after[name], before[name])


def test_a_chain_the_roll_does_not_find_is_an_error_not_a_smaller_region():
    """Every stage of this chain scales by a number of its own, so no two are states of one recurrence
    and nothing rolls. Each state is three times as wide as the next, so every read falls inside it and the first is
    read at two to the fifteenth affine maps; the region the chain multiplies in raises where it is written out, at
    the bound. Nothing catches it — the kernel set is never a fall-through."""
    from emmy.compiler.ir.loop import UnfusableStmt

    stages: dict[str, LoopOp] = {}
    for k in range(16):
        src = "b0" if k == 0 else f"s{k - 1}"
        stages[f"s{k}"] = LoopOp(
            body=parse_body(
                f"""
                for i in 0..{8 * 3 ** (15 - k)}:
                    x{k} = load {src}[2 * i + 1]
                    y{k} = load {src}[3 * i + 1]
                    z{k} = multiply({k + 2}.5, y{k})
                    v{k} = add(x{k}, z{k})
                    s{k}[i] = v{k}
                """
            )
        )
    graph, _ = _chain_beside_a_sibling(stages, widths={f"s{k}": 8 * 3 ** (15 - k) for k in range(16)})
    with pytest.raises(UnfusableStmt, match="a recurrence the roll did not find"):
        Pipeline.build(["loop/fusion"]).run(graph)


_SIDE_BY_SIDE = """
import torch, torch.nn as nn
class M(nn.Module):
    # a projection, and a reduction of other inputs at other extents: no path joins the two
    def forward(self, x, w, y):
        return x @ w, torch.relu(y).sum(-1, keepdim=True)
m = M()
m(torch.randn(8, 64), torch.randn(64, 48), torch.randn(4, 32))
"""

_BESIDE_A_RUNNING_SUM = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, x, y):
        return torch.relu(torch.cumsum(torch.tanh(x), 0)), torch.sin(y)
m = M()
m(torch.randn(8, 4), torch.randn(6))
"""

_BESIDE_A_RECURRENCE = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, scores, y):
        x = torch.softmax(scores, dim=-1)
        for _ in range(3):
            x = x / x.sum(-1, keepdim=True)
            x = x / x.sum(-2, keepdim=True)
        return torch.tanh(x), torch.sin(y)
m = M()
m(torch.randn(2, 3, 3), torch.randn(6))
"""


def _fused_beside_eager(code: str):
    """``code`` fused, and each graph output run through the fused kernels beside eager's."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.backend.numpy import NumpyBackend

    graph, _, (module, args, _) = graph_from_code(code)
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    backend = NumpyBackend()
    inputs = {name: arg.numpy() for name, arg in zip(graph.inputs, args, strict=True)}
    got = backend.run(backend.compile(fused), input_data=inputs)[0].outputs
    return fused, [(got[name], want.numpy()) for name, want in zip(fused.outputs, module(*args), strict=True)]


def test_loops_no_path_joins_are_one_kernel() -> None:
    """Two loops that share no input and feed nothing to each other have nothing between them, so they are one
    region and one kernel, whatever their extents. A cut offers each output region back (``030_cut``)."""
    fused, outputs = _fused_beside_eager(_SIDE_BY_SIDE)
    (kernel,) = [node for node in fused.nodes.values() if isinstance(node.op, LoopOp)]
    assert set(kernel.inputs) == {"x", "w", "y"} and len(kernel.outputs) == 2
    for got, want in outputs:
        np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-4, atol=1e-5)


_DECODE_STEP = """
import math, torch, torch.nn as nn
D, H, V, T = 8, 2, 8, 3
class M(nn.Module):
    # one decode step of a one-layer decoder: the token in, its logits out, the cache passed in and handed back
    def forward(self, tok, keys, values, emb, g1, g2, wq, wk, wv, wo, wup, wdown, whead):
        norm = lambda x, g: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
        heads = lambda x: x.view(1, H, D // H).transpose(0, 1)
        x = emb[tok]
        h = norm(x, g1)
        keys = torch.cat([keys, heads(h @ wk)], 1)
        values = torch.cat([values, heads(h @ wv)], 1)
        scores = heads(h @ wq) @ keys.transpose(1, 2) / math.sqrt(D // H)
        attended = torch.softmax(scores, -1) @ values
        x = x + attended.transpose(0, 1).reshape(1, D) @ wo
        x = x + torch.nn.functional.silu(norm(x, g2) @ wup) @ wdown
        return x @ whead, keys, values
torch.manual_seed(0)
m = M()
w = lambda rows, columns: torch.randn(rows, columns) / 4
cache, gains, (wq, wk, wv, wo) = torch.randn(2, H, T, D // H), torch.rand(2, D), [w(D, D) for _ in range(4)]
m(torch.tensor([3]), cache[0], cache[1], torch.randn(V, D), gains[0], gains[1], wq, wk, wv, wo, w(D, 4 * D), w(4 * D, D), w(D, V))
"""


def test_a_decode_step_is_one_kernel_of_three_outputs() -> None:
    """A whole decode step, from the token to its logits and the cache with the new key and value, has no boundary
    of fusion in it, so it is one kernel of three outputs that reads the program's inputs alone."""
    fused, outputs = _fused_beside_eager(_DECODE_STEP)
    (kernel,) = [node for node in fused.nodes.values() if isinstance(node.op, LoopOp)]
    assert len(kernel.outputs) == 3
    assert set(kernel.inputs) == set(fused.inputs)
    for got, want in outputs:
        np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-4, atol=1e-5)


_WRITTEN_IN_PLACE_SIDE_BY_SIDE = """
import torch, torch.nn as nn
class M(nn.Module):
    # two fresh buffers, each written in place by its own scatter
    def forward(self, a, b, at, rows):
        return (a + 1.0).index_copy(0, at, rows), (b * 2.0).index_copy(0, at, rows)
m = M()
m(torch.randn(6, 4), torch.randn(6, 4), torch.tensor([1, 4]), torch.randn(2, 4))
"""


def _cut_kernels(code: str, pins: dict[str, str]) -> list:
    """The kernel nodes of ``code`` after fusion and the cut pass under ``pins``."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.context import Context
    from emmy.compiler.ir.tile import TileOp
    from emmy.compiler.pipeline.search.pins import pinned_knobs

    graph, _, _ = graph_from_code(code)
    with pinned_knobs(pins):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(graph, ctx=Context.from_target((12, 0)))
    return [node for node in cut.nodes.values() if isinstance(node.op, TileOp)]


def test_a_cut_hands_each_loop_beside_another_back_as_the_kernel_it_is_alone() -> None:
    """Fusion merges the loops no path joins, and whether one kernel pays is a measured decision: the merged kernel
    offers an output region per loop (``PLACE@store.b<n>``), and the cut leaves the kernel each loop forms alone, so
    a row measured on that kernel prices the piece."""
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
    from emmy.compiler.wire import kernel_name

    (merged,) = _cut_kernels(_SIDE_BY_SIDE, {"PLACE": "fuse"})
    regions = [seam.spelling for seam in cuttable_seams(merged.op) if seam.outputs]
    assert len(regions) == 2 and all(region.startswith("PLACE@store.b") for region in regions)
    alone = [
        *_cut_kernels("x, w = torch.randn(8, 64), torch.randn(64, 48); x @ w", {"PLACE": "fuse"}),
        *_cut_kernels("y = torch.randn(4, 32); torch.relu(y).sum(-1, keepdim=True)", {"PLACE": "fuse"}),
    ]
    pieces = _cut_kernels(_SIDE_BY_SIDE, {regions[0]: "cut"})
    assert sorted(kernel_name(node.op) for node in pieces) == sorted(kernel_name(node.op) for node in alone) and len(pieces) == 2


def test_a_cut_piece_written_in_place_still_follows_the_kernel_that_writes_its_buffer() -> None:
    """Two scatters side by side are one kernel, each stored over a buffer another kernel writes. A piece's body
    never loads the buffer it is stored over, and the piece still reads it: without that edge nothing orders the
    piece after the buffer's producer, and the producer is dropped as unread."""
    from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams

    whole = _cut_kernels(_WRITTEN_IN_PLACE_SIDE_BY_SIDE, {"PLACE": "fuse"})
    assert sorted(len(node.outputs) for node in whole) == [2, 2]
    first = {next(seam.spelling for seam in cuttable_seams(node.op) if seam.outputs): "cut" for node in whole}
    pieces = _cut_kernels(_WRITTEN_IN_PLACE_SIDE_BY_SIDE, first)
    written_over = {node.output.alias for node in pieces} - {None}
    assert len(pieces) == 4 and len(written_over) == 2
    assert written_over <= {node.id for node in pieces}
    assert all(node.output.alias is None or node.output.alias in node.inputs for node in pieces)


_TWO_STATES_WRITTEN_BACK = """
import torch, torch.nn as nn
class M(nn.Module):
    # two states of other extents, each written back at the one row both index by the same value
    def forward(self, state, state_next, history, history_next):
        at = torch.arange(1)
        return state.index_copy(0, at, state_next), history.index_copy(0, at, history_next)
m = M()
m(torch.randn(1, 6, 4), torch.randn(1, 6, 4), torch.randn(1, 10), torch.randn(1, 10))
"""


def test_two_stores_fused_whole_sweep_side_by_side_under_the_value_they_share() -> None:
    """Two write-backs no path joins are one kernel, and both index by one value. Lowered whole, each store sweeps
    its own extent beside the other: the shared value is evaluated over neither sweep, so it nests no store under
    the other's loop."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.context import Context
    from emmy.compiler.ir.stmt import Write
    from emmy.compiler.pipeline.search.pins import pinned_knobs
    from tests.compiler.helpers import compile_with_kernels, statements

    graph, _, _ = graph_from_code(_TWO_STATES_WRITTEN_BACK)
    with pinned_knobs({"PLACE": "fuse"}):
        _, kernels = compile_with_kernels(graph, ctx=Context.from_target((12, 0)))
    (kernel,) = kernels.values()
    assert len({write.output for write in statements(kernel, Write)}) == 2
    for loop in statements(kernel, Loop):
        assert len({write.output for write in loop.body.iter_of_type(Write)}) < 2, "one store's sweep holds the other's"


@pytest.mark.parametrize("code", [_BESIDE_A_RUNNING_SUM, _BESIDE_A_RECURRENCE])
def test_a_running_sum_or_a_recurrence_fuses_with_its_producer_and_its_readers(code: str) -> None:
    """A running sum and a rolled recurrence are values that read themselves, and a kernel holds one as it holds
    any value: the loop that feeds it, the loop that reads it and the loop beside them are one kernel with it. A short
    recurrence may stand written out."""
    fused, outputs = _fused_beside_eager(code)
    (kernel,) = (node.op for node in fused.nodes.values() if isinstance(node.op, LoopOp))
    assert set(kernel.inputs) == set(fused.inputs) and set(kernel.outputs) == set(fused.outputs)
    for got, want in outputs:
        np.testing.assert_allclose(got.reshape(want.shape), want, rtol=1e-4, atol=1e-5)


def test_a_loop_that_reads_nothing_is_still_a_kernel_on_the_path_to_its_reader() -> None:
    """A fill reads no buffer, and a store written over it reads only it and a graph input. The fill is the buffer
    the store lands in, so it is a stop, and the two are not loops side by side: the fill is one kernel deep, the
    store two."""
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("src", (3,)), node_id="src")
    fill = LoopOp(
        body=parse_body(
            """
            for i in 0..8:
                one = 1.0
                base[i] = one
            """
        ),
    )
    graph.add_node(fill, [], Tensor("base", (8,)), node_id="base")
    store = LoopOp(
        body=parse_body(
            """
            for i in 0..3:
                v = load src[i]
                out[i] = v
            """
        ),
    )
    graph.add_node(store, ["src", "base"], Tensor("out", (8,), alias="base"), node_id="out")
    graph.inputs, graph.outputs = ["src"], ["out"]
    fused = Pipeline.build(["loop/fusion"]).run(graph)
    assert sorted(nid for nid, node in fused.nodes.items() if isinstance(node.op, LoopOp)) == ["base", "out"]


def _copied(source: str, name: str, extent: int = 8) -> LoopOp:
    return LoopOp(body=parse_body(f"for i in 0..{extent}:\n  v = load {source}[i]\n  {name}[i] = v"))


def _behind_a_contraction(source: str) -> Graph:
    """``b`` reads row 0 of a contraction of ``source`` and ``w``. ``source`` is an input, or ``c``, a loop's copy of
    one; ``a`` copies another input."""
    graph = Graph()
    for name, shape in (("x", (8, 4)), ("w", (8, 4)), ("y", (8,))):
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    if source == "c":
        copy = LoopOp(body=parse_body("for i in 0..8:\n  for j in 0..4:\n    v = load x[i, j]\n    c[i, j] = v"))
        graph.add_node(copy, ["x"], Tensor("c", (8, 4)), node_id="c")
    else:
        graph.add_node(_copied("y", "a"), ["y"], Tensor("a", (8,)), node_id="a")
    graph.add_node(LinearOp(), [source, "w"], Tensor("h", (8, 8)), node_id="h")
    graph.add_node(LoopOp(body=parse_body("for i in 0..8:\n  v = load h[i, 0]\n  b[i] = v")), ["h"], Tensor("b", (8,)), node_id="b")
    graph.inputs, graph.outputs = ["x", "w", "y"], ["c" if source == "c" else "a", "b"]
    return graph


@pytest.mark.parametrize(("source", "kernels"), [("x", 1), ("c", 2)])
def test_loops_no_path_joins_are_one_kernel_whatever_lies_before_either(source: str, kernels: int) -> None:
    """A loop behind a contraction and a loop of another input have no path between them, so they are one kernel,
    though a node that is no loop lies before one of them. A loop the contraction reads never joins the loop that
    reads it: the contraction lies on the path between them."""
    fused = Pipeline.build(["loop/fusion"]).run(_behind_a_contraction(source))
    assert sum(isinstance(node.op, LoopOp) for node in fused.nodes.values()) == kernels


def _from_x(outputs: list[str]) -> Graph:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (8,)), node_id="x")
    graph.inputs, graph.outputs = ["x"], outputs
    return graph


def _stored_over(graph: Graph, name: str, source: str, base: str) -> None:
    """A kernel ``name`` that stores three cells of ``source`` over the buffer ``base``."""
    graph.add_node(_copied(source, name, 3), [source, base], Tensor(name, (8,), alias=base), node_id=name)


def _chains_that_would_read_each_other() -> Graph:
    """Two chains, each ending in a buffer the other chain's store is written over."""
    graph = _from_x(["out_a", "out_b"])
    for chain in "ab":
        graph.add_node(_copied("x", f"head_{chain}"), ["x"], Tensor(f"head_{chain}", (8,)), node_id=f"head_{chain}")
        graph.add_node(_copied(f"head_{chain}", f"base_{chain}"), [f"head_{chain}"], Tensor(f"base_{chain}", (8,)), node_id=f"base_{chain}")
    for chain, other in ("ab", "ba"):
        _stored_over(graph, f"out_{chain}", f"head_{chain}", f"base_{other}")
    return graph


def _one_loop_two_readers_that_clash() -> Graph:
    """A loop two kernels read: one is stored over a buffer, the other computes from that buffer's old cells."""
    graph = _from_x(["store", "sum"])
    for name in ("head", "base"):
        graph.add_node(_copied("x", name), ["x"], Tensor(name, (8,)), node_id=name)
    _stored_over(graph, "store", "head", "base")
    both = LoopOp(body=parse_body("for i in 0..8:\n  a = load head[i]\n  b = load base[i]\n  c = a + b\n  sum[i] = c"))
    graph.add_node(both, ["head", "base"], Tensor("sum", (8,)), node_id="sum")
    return graph


def _stores_side_by_side_that_clash() -> Graph:
    """Two buffers, a store over each, and a reader of the first buffer's old cells: three loops no path joins."""
    graph = _from_x(["store_a", "store_b", "old"])
    for name in ("base_a", "base_b"):
        graph.add_node(_copied("x", name), ["x"], Tensor(name, (8,)), node_id=name)
        _stored_over(graph, name.replace("base", "store"), "x", name)
    graph.add_node(_copied("base_a", "old"), ["base_a"], Tensor("old", (8,)), node_id="old")
    return graph


#: Graphs on which two legal choices exclude each other, so an order has to pick.
_CONFLICTS = (_chains_that_would_read_each_other, _one_loop_two_readers_that_clash, _stores_side_by_side_that_clash)


def _stored(fused: Graph) -> list[list[str]]:
    """The kernels of ``fused``, each by the buffers it stores."""
    return sorted(sorted(node.buffer_names()) for node in fused.nodes.values() if isinstance(node.op, LoopOp))


def test_two_regions_that_would_read_each_other_are_never_both_formed() -> None:
    """A store joins the chain it reads from, and never the one whose buffer it lands in. Either union is legal,
    and both together are two kernels that each need the other's output: the first in the order of the graph is
    taken, and the other store stays a kernel of its own."""
    fused = Pipeline.build(["loop/fusion"]).run(_chains_that_would_read_each_other())
    # The first chain with its store, the second chain, whose head its store still reads, and that store.
    assert _stored(fused) == [["base_a", "out_a"], ["base_b", "head_b"], ["out_b"]]


_REGIONS = """
from emmy.compiler.pipeline import Pipeline
from tests.compiler.passes import test_maximal_fusion as cases
for build in cases._CONFLICTS:
    print(build.__name__, cases._stored(Pipeline.build(["loop/fusion"]).run(build())))
"""


def test_two_choices_that_exclude_each_other_are_one_choice_under_five_hash_seeds(tmp_path) -> None:
    """Where two unions are each legal and not both, or two loops no path joins clash, the order of the graph
    picks, and no order a hash gives: each such graph fuses into the same kernels in five interpreters with five
    hash seeds. A loop's readers are a set, and read as one the choice followed the seed."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    def regions(seed: int):
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "CUDA_VISIBLE_DEVICES": "", "EMMY_TUNE_DB": str(tmp_path / f"{seed}.db")}
        return subprocess.Popen([sys.executable, "-c", _REGIONS], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    seen = set()
    for running in [regions(seed) for seed in range(1, 6)]:
        out, err = running.communicate(timeout=600)
        assert running.returncode == 0, err[-800:]
        seen.add(out)
    assert len(seen) == 1, "\n---\n".join(sorted(seen))
    (out,) = seen
    assert out.splitlines() == [
        "_chains_that_would_read_each_other [['base_a', 'out_a'], ['base_b', 'head_b'], ['out_b']]",
        # The reader of the old cells is met first, since a store over a buffer follows its other readers.
        "_one_loop_two_readers_that_clash [['base'], ['head', 'sum'], ['store']]",
        "_stores_side_by_side_that_clash [['base_a', 'base_b'], ['old', 'store_b'], ['store_a']]",
    ]


@pytest.mark.parametrize("code", [_delta(1, 6, 4, 2), _SINKHORN.format(iters=3, n=2, r=3, c=3), _SIDE_BY_SIDE, _BESIDE_A_RECURRENCE])
def test_the_kernel_set_does_not_depend_on_the_order_the_producers_are_visited_in(code: str) -> None:
    """Fusion decides its regions from the graph before it merges any, so the kernels are the same
    whatever order the producers are visited in. Topological order breaks ties by node id: renaming
    every node in reverse visits them in another order, and a rolled recurrence's boundary is
    where a walk from one producer or another used to disagree."""
    from emmy.emmy_ir import fingerprint

    from emmy.commands.trace import graph_from_code

    def kernels(graph) -> list[str]:
        fused = Pipeline.build(LOOP_PASSES).run(graph)
        bodies = (node.op.body for node in fused.nodes.values() if isinstance(node.op, LoopOp))
        return sorted(fingerprint(body, 2_000_000, False, "every") for body in bodies)  # by no buffer's name

    graph, _, _ = graph_from_code(code)
    renamed, _, _ = graph_from_code(code)
    for index, nid in enumerate(reversed(renamed.topological_order())):
        renamed.rename_node(nid, f"z{index}")
    assert kernels(renamed) == kernels(graph)


@pytest.mark.parametrize("code", [_SIDE_BY_SIDE, _WRITTEN_IN_PLACE_SIDE_BY_SIDE, _BESIDE_A_RUNNING_SUM, _BESIDE_A_RECURRENCE, *_CONFLICTS])
def test_every_region_is_joined_once_from_the_loops_the_lowering_wrote(code, monkeypatch) -> None:
    """Fusion decides a whole region before it joins any, the loops that only sit side by side with the ones an
    edge joins, so the kernel of every join is a kernel of the fused graph: none is a member of a later join. A
    region joined in two stages can take another form than the same region joined at once. And no legal union is
    left: the pass read again on its own result joins nothing."""
    from emmy.commands.trace import graph_from_code
    from emmy.compiler.pipeline.passes.loop.fusion import _region

    def loops(graph: Graph) -> set[str]:
        return {nid for nid, node in graph.nodes.items() if isinstance(node.op, LoopOp)}

    joins: list[set[str]] = []
    join = _region.build_merged_region

    def kept(graph: Graph, region: set[str], *rest, **how) -> LoopOp | None:
        joins.append(set(region))
        return join(graph, region, *rest, **how)

    # The pass loads its rule module afresh, so the rule imports the join that keeps its members.
    monkeypatch.setattr(_region, "build_merged_region", kept)
    lowered = Pipeline.build(LOOP_PASSES[:-1]).run(graph_from_code(code)[0]) if isinstance(code, str) else code()
    written = loops(lowered)
    fused = Pipeline.build(LOOP_PASSES[-1:]).run(lowered)
    joined = set().union(*joins)
    assert len(joins) > 0 and joined <= written and sum(map(len, joins)) == len(joined), "a join took a kernel a join made"
    assert len(loops(fused)) == len(joins) + len(written - joined)
    joins.clear()
    Pipeline.build(LOOP_PASSES[-1:]).run(fused)
    assert not joins, "fusion left a union it takes on a second reading"


def _unexplained_boundaries(graph: Graph) -> list[tuple[str, str]]:
    """Every edge between two kernels of a fused graph that no correctness boundary explains — a
    fusion gate. Derived from the op kinds alone, not from ``regions()``: the edge ``u -> v`` could
    have been one kernel when every node on a path between them is a loop, none of them writes a packed buffer, and none
    writes in place or produces the buffer a kernel writes over, and the consumer is not stored over a
    buffer the producer computes from. Such an edge is a region fusion declined, whatever the reason."""
    from emmy.compiler.pipeline.passes.loop.fusion._region import writes_in_place

    nodes = graph.nodes

    def mergeable(nid: str) -> bool:
        return isinstance(nodes[nid].op, LoopOp)

    def packed(nid: str) -> bool:
        return any((tensor := graph.buffer(buf)) is not None and tensor.dtype.logical_elems > 1 for buf in nodes[nid].buffer_names())

    aliases = {tensor.alias for node in nodes.values() for tensor in node.outputs if tensor.alias is not None}
    overwritten = {producer.id for alias in aliases if (producer := graph.producer(alias)) is not None}

    def in_place(nid: str) -> bool:
        return writes_in_place(nodes[nid]) or nid in overwritten

    def producers(nid: str) -> set[str]:
        return {producer.id for buf in nodes[nid].inputs if (producer := graph.producer(buf)) is not None}

    upstream: dict[str, set[str]] = {}
    for nid in graph.topological_order():
        upstream[nid] = set().union(*({p} | upstream[p] for p in producers(nid)))

    def overwrites(consumer: str, producer: str) -> bool:
        return any(t.alias is not None and graph.producer(t.alias).id in upstream[producer] for t in nodes[consumer].outputs)

    gates = []
    for consumer, above in upstream.items():
        for producer in producers(consumer) if mergeable(consumer) else ():
            if overwrites(consumer, producer):
                continue
            between = {nid for nid in above if producer in upstream[nid]} | {producer}
            if all(mergeable(nid) and not packed(nid) and not in_place(nid) for nid in between):
                gates.append((producer, consumer))
    return gates


_TEMPTING = {
    # a reduction over 64k elements, normalized and projected
    "long_reduction": """
import torch, torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(65536, 16, bias=False)
    def forward(self, x):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return self.proj(x)
m = M()
m(torch.randn(2, 65536))
""",
    # a projection read under a wide axis it does not depend on: the merged kernel recomputes it 4096 times
    "recompute": """
import torch, torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64, bias=False)
    def forward(self, x, table):
        h = self.proj(x)
        return (h[:, :, None] * table[None]).sum(1)
m = M()
m(torch.randn(4, 64), torch.randn(64, 4096))
""",
    # attention and its output projection: three nested contractions
    "attention": """
import torch, torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.o = nn.Linear(32, 32, bias=False)
    def forward(self, q, k, v):
        p = torch.softmax(q @ k.transpose(-1, -2) / 4.0, dim=-1)
        return self.o(p @ v)
m = M()
m(torch.randn(16, 32), torch.randn(24, 32), torch.randn(24, 32))
""",
    # sixty-four stages, long enough to trip any bound on a region's size; the pointwise stages are
    # seven different ops and every projection has a width of its own, so no two stages are steps of
    # one recurrence the roll would find
    "long_chain": """
import torch, torch.nn as nn
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.ws = nn.ParameterList([nn.Parameter(torch.randn(16 + i, 17 + i)) for i in range(8)])
    def forward(self, x):
        for w in self.ws:
            for f in (torch.tanh, torch.sigmoid, torch.sin, torch.cos, torch.relu, torch.abs, torch.neg):
                x = f(x)
            x = x @ w
        return x
m = M()
m(torch.randn(4, 16))
""",
    # a decoder MLP block with its residual, exporting two outputs
    "multi_output_block": """
import torch, torch.nn as nn
import torch.nn.functional as F
class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(32, 96, bias=False)
        self.up = nn.Linear(32, 96, bias=False)
        self.down = nn.Linear(96, 32, bias=False)
    def forward(self, x):
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x + self.down(F.silu(self.gate(h)) * self.up(h)), h
m = M()
m(torch.randn(8, 32))
""",
}


@pytest.mark.parametrize("name", sorted(_TEMPTING))
def test_a_graph_that_tempts_a_gate_is_one_kernel(name: str) -> None:
    """Each graph is a region a size, cost, recompute or recognizer bound would decline. None has a
    correctness boundary, so fusion makes each one kernel; a cut offers the pieces back later."""
    from emmy.commands.trace import graph_from_code

    graph, _, _ = graph_from_code(_TEMPTING[name])
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    assert _unexplained_boundaries(fused) == []
    assert sum(isinstance(node.op, LoopOp) for node in fused.nodes.values()) == 1


#: Programs with more traced nodes than this take 5 s to minutes each to fuse (the Qwen3.8 layers);
#: the rest still hold a layer of every other model family the goldens store, and fuse in under a
#: second.
_MAX_TRACED_NODES = 200


def _repository_goldens() -> list:
    from emmy.compiler.pipeline.search.golden.repository import repository_golden_paths

    with repository_golden_paths() as paths:
        return [pytest.param(path, id=f"{path.parent.parent.name}/{path.name}", marks=golden_lane(path)) for path in paths]


@pytest.mark.parametrize("path", _repository_goldens())
def test_every_boundary_of_a_golden_program_is_a_correctness_boundary(path) -> None:
    """The traced programs the repository goldens store are real models' layers: none of them has
    an edge between two kernels that fusion could have merged. One program per traced size — a
    golden stores the same layer at many widths."""
    from emmy.compiler.pipeline.search.golden import GoldenFile  # noqa: PLC0415

    document = GoldenFile.load(path)
    sizes: set[int] = set()
    for index in range(len(document.programs)):
        graph = document.program(index)
        if len(graph.nodes) <= _MAX_TRACED_NODES and len(graph.nodes) not in sizes:
            sizes.add(len(graph.nodes))
            assert _unexplained_boundaries(Pipeline.build(LOOP_PASSES).run(graph)) == [], f"program {index}"


def test_a_region_the_splicer_cannot_build_raises(monkeypatch) -> None:
    """No fallback shrinks a region the splice refuses: the kernel set is never a fall-through."""
    from emmy.compiler.pipeline.passes.loop.fusion import _region

    # The pass loads its rule module afresh, so the rule imports the refusing splice.
    monkeypatch.setattr(_region, "build_merged_region", lambda *_, **__: None)
    with pytest.raises(ValueError, match="fusion cannot join the region"):
        Pipeline.build(LOOP_PASSES).run(_chained_matmuls())


def test_a_kernel_written_in_place_fuses_what_it_stores_and_bounds_what_it_writes_over() -> None:
    """A scatter's output is its destination's memory with some cells restored: no reader can inline it,
    and the destination must exist for the store to land in, so the scatter and its destination's
    producer are stops (``writes_in_place``). What the scatter stores fuses into it like any producer."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class ScatterThenRead(nn.Module):
        def forward(self, x, idx, v):
            y = (x * 2).index_copy(0, idx, torch.tanh(v))
            return y + x

    graph = trace_module(ScatterThenRead(), (torch.randn(8, 4), torch.tensor([6, 1, 3]), torch.randn(3, 4)))
    fused = Pipeline.build(LOOP_PASSES).run(graph)
    kernels = {nid: node for nid, node in fused.nodes.items() if isinstance(node.op, LoopOp)}
    (scatter,) = [node for node in kernels.values() if node.output.alias is not None]
    # Three kernels: the doubling (the destination, its own kernel), the scatter with ``tanh`` fused into
    # the value it stores, and ``y + x`` reading the scatter's output.
    assert scatter.output.alias in kernels and scatter.output.alias in scatter.inputs
    assert len(kernels) == 3, sorted(kernels)
    assert any(isinstance(stmt, Assign) and "tanh" in str(stmt.value) for stmt in scatter.op.written_out().body.iter())


def test_a_kernel_stored_over_a_buffer_computes_nothing_from_it() -> None:
    """A state written over itself whose next value reads the old one at other cells (a row sum): one kernel
    computing and storing it could overwrite a cell another thread still reads. The next value is a kernel of
    its own, and the store copies it."""
    import torch
    import torch.nn as nn

    from emmy.compiler.backend.numpy import NumpyBackend
    from emmy.compiler.ir.loop import Load
    from emmy.compiler.trace.torch import trace_module

    class Step(nn.Module):
        def forward(self, state, x):
            new = state * 0.5 + state.sum(dim=1, keepdim=True) * x
            return state.index_copy(0, torch.arange(state.shape[0]), new)

    state, x = torch.randn(4, 8), torch.randn(4, 8)
    fused = Pipeline.build(LOOP_PASSES).run(trace_module(Step(), (state, x)))
    kernels = {nid: node for nid, node in fused.nodes.items() if isinstance(node.op, LoopOp)}
    (store,) = [node for node in kernels.values() if node.output.alias is not None]
    assert len(kernels) == 2, sorted(kernels)
    assert "state" not in {stmt.input for stmt in store.op.body.iter() if isinstance(stmt, Load)}
    backend = NumpyBackend()
    got = next(iter(backend.run(backend.compile(fused), input_data={"state": state.numpy(), "x": x.numpy()})[0].outputs.values()))
    np.testing.assert_allclose(got, Step()(state, x).numpy(), rtol=1e-5, atol=1e-5)


def test_a_reduction_read_behind_two_scans_joins_both_readers() -> None:
    """A sum read by two loops, each also reading a scan of its own: the readers sit behind different boundaries,
    but nothing lies between the sum and either, so fusion merges all three around the two scans."""
    import torch
    import torch.nn as nn

    from emmy.compiler.trace.torch import trace_module

    class BehindTwoScans(nn.Module):
        def forward(self, x, y):
            s = x.sum(0, keepdim=True)
            return s * torch.cumsum(torch.ones_like(y), 0), s + torch.cumsum(torch.ones_like(x), 0)

    fused = Pipeline.build(LOOP_PASSES).run(trace_module(BehindTwoScans(), (torch.randn(16), torch.randn(16))))
    assert _unexplained_boundaries(fused) == []
