"""The keep arm: a subroutine stays in the kernel that reads it, computed once per coordinate it is read at."""

from __future__ import annotations

from importlib import import_module

import numpy as np

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Node, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Match, Pipeline, Rule
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, keepable, realize
from emmy.compiler.pipeline.search.pins import pinned_knobs, spelled_arm
from tests.compiler.helpers import requires_cuda

_CTX = Context.from_target((12, 0))
_CUT = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")

# A head's statistic read by every column of the head, the heads side by side on one axis: the fused kernel sums the
# head's row once for each of its 32 columns.
_FLAT = """
for a0 in 0..64:
  for a1 in 0..256:
    for a2 in 0..32:
      in0 = load x[a0, 32 * (a1 / 32) + a2]
      v0 = in0 * in0
      acc0 <- add(acc0, v0) over a2
    v1 = rsqrt(acc0)
    in1 = load x[a0, a1]
    v2 = in1 * v1
    y[a0, a1] = v2
"""

# The same norm over a whole row: the normal form already sums the row once, ahead of the loop over its columns.
_ROW = """
for a0 in 0..64:
  for a1 in 0..256:
    for a2 in 0..256:
      in0 = load x[a0, a2]
      v0 = in0 * in0
      acc0 <- add(acc0, v0) over a2
    v1 = rsqrt(acc0)
    in1 = load x[a0, a1]
    v2 = in1 * v1
    y[a0, a1] = v2
"""


def _lifted(body: str) -> tuple[Graph, Node]:
    graph = Graph()
    graph.add_node(InputOp(), [], Tensor("x", (64, 256), "f32"), node_id="x")
    graph.add_node(LoopOp(body=parse_body(body)), ["x"], outputs=(Tensor("y", (64, 256), "f32"),), node_id="y")
    graph.inputs, graph.outputs = ["x"], ["y"]
    lifted = Pipeline.build(["tile/lift"]).run(graph, ctx=_CTX)
    (node,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    node.op = node.op.with_io(lifted, node)
    return lifted, node


def _match(graph: Graph, node: Node) -> Match:
    return Match(graph=graph, root_node_id=node.id, rule=Rule(name="test", pattern=[]))


def _kept_kernel(fragment: Graph) -> TileOp:
    (op,) = [node.op for node in fragment.nodes.values() if isinstance(node.op, TileOp)]
    return op


def test_a_value_read_at_a_quotient_is_offered_a_keep():
    graph, node = _lifted(_FLAT)
    (statistic,) = cuttable_seams(node.op)
    assert keepable(node.op, (statistic,)) == (statistic,)
    options = _CUT.rewrite(_match(graph, node), node)
    assert [option.knobs for option in options] == [{"PLACE": "fuse"}, {statistic.spelling: "cut"}, {statistic.spelling: "keep"}]


def test_a_value_computed_once_already_is_offered_no_keep():
    graph, node = _lifted(_ROW)
    assert not keepable(node.op, cuttable_seams(node.op))
    options = _CUT.rewrite(_match(graph, node), node)
    assert "keep" not in {value for option in options for value in option.knobs.values()}


def test_a_kept_value_is_one_kernel_computing_it_once_per_quotient():
    """Kept, the statistic is summed once per head, ahead of a sweep over the head's columns, and the kernel computes
    what the fused one does."""
    _, node = _lifted(_FLAT)
    fused = node.op
    kernel = _kept_kernel(realize(node, (), kept_seams=keepable(fused, cuttable_seams(fused))))
    assert [axis.extent.as_static() for axis in kernel.place.free] == [64, 8]
    assert [[axis.extent.as_static() for axis in spec.sweep] for spec in kernel.output_specs] == [[32]]
    assert not keepable(kernel, cuttable_seams(kernel)), "a kept value is not offered again"
    x = np.random.default_rng(0).standard_normal((64, 256)).astype(np.float32)
    np.testing.assert_allclose(kernel.loop.forward(x), fused.loop.forward(x), rtol=1e-6, atol=1e-6)


# A computed operand of a product: every output column reads the operand's row again.
_OPERAND = """
for a0 in 0..64:
  for a1 in 0..256:
    for a2 in 0..32:
      in0 = load x[a0, a2]
      v0 = exp(in0)
      in1 = load x[a1 % 64, a2]
      v1 = v0 * in1
      acc0 <- add(acc0, v1) over a2
    y[a0, a1] = acc0
"""


def test_a_block_with_one_reader_of_each_cell_holds_nothing():
    """A fill pays only where the block holds several readers of a cell. A block that sweeps the output columns reads
    the operand's row from each: it holds the row. A block that owns one output cell, every coordinate of the kernel
    bound by the grid, reads each cell once: nothing is held, and the shared-memory row is refused."""
    from emmy.compiler.ir.expression import Var
    from emmy.compiler.pipeline.passes.lowering.kernel._stage import kept_fill

    _, node = _lifted(_OPERAND)
    fused = node.op
    (operand,) = [seam for seam in keepable(fused, cuttable_seams(fused)) if not seam.target.body.accums]
    kernel = _kept_kernel(realize(node, (), kept_seams=(operand,)))
    assert kernel.kept_routes
    extents = {axis.name: axis.extent.as_static() for axis in kernel.axes}
    rows = frozenset(name for name in kernel.op.free_axes if extents[name] == 64)
    _, fill = kept_fill(kernel.op, kernel.axes, rows, Var("tid"), 32)
    assert fill, "a block over a row's columns holds the operand's row"
    held, fill = kept_fill(kernel.op, kernel.axes, frozenset(kernel.op.free_axes), Var("tid"), 32)
    assert held is kernel.op and not fill


def test_a_keep_pin_decides_the_fork_and_a_row_spells_the_keep_arm():
    graph, node = _lifted(_FLAT)
    (statistic,) = cuttable_seams(node.op)
    with pinned_knobs({statistic.spelling: "keep"}):
        option = _CUT.rewrite(_match(graph, node), node)
    assert option.knobs == {statistic.spelling: "keep"}
    assert len([n for n in option.materialize().nodes.values() if isinstance(n.op, TileOp)]) == 1
    options = _CUT.rewrite(_match(graph, node), node)
    arm = spelled_arm(options, {statistic.spelling: "keep"})
    assert arm is not None and arm[1] == {statistic.spelling: "keep"}
    cut = spelled_arm(options, {statistic.spelling: "cut"})
    assert cut is not None and cut[1] == {statistic.spelling: "cut"}


class _Prior:
    """A placement prior that ranks the last arm it is asked about first."""

    def mean_scores_features(self, rows):
        return [-float(at) for at in range(len(rows))]


def test_a_compile_with_no_evidence_ranks_a_keep_after_the_arms_the_prior_scores():
    """The placement prior was fit on fuse and cut arms: a keep arm has no score of its own, so a compile with no
    measured arm never picks it over them."""
    from emmy.compiler.pipeline.pipeline import Run
    from emmy.compiler.pipeline.search.policy.greedy import kernel_set_ranking

    graph, _ = _lifted(_FLAT)
    ranked = []

    def decide(fp):
        ranked.append([option.knobs for option in kernel_set_ranking(fp, _Prior(), set())])
        return fp.flat()[0]

    Run(Pipeline.build(["tile/cut"]), _CTX).resolve(graph, decide)
    (first, *_) = ranked
    assert [set(arm.values()) for arm in first] == [{"cut"}, {"fuse"}, {"keep"}]


# A head's norm of a projection: the projection is read at every column of the head, by the head's statistic and
# by its output, and the fused kernel computes it at each read.
_QK = """
for a0 in 0..2:
  for a1 in 0..8:
    for a3 in 0..16:
      for a4 in 0..64:
        in1 = load w[a4, 16 * a0 + a3]
        in2 = load x[a1, a4]
        v10 = in1 * in2
        acc2 <- add(acc2, v10) over a4
      v13 = acc2 * acc2
      acc1 <- add(acc1, v13) over a3
    v15 = rsqrt(acc1)
    for a5 in 0..16:
      for a6 in 0..64:
        in4 = load w[a6, 16 * a0 + a5]
        in5 = load x[a1, a6]
        v21 = in4 * in5
        acc3 <- add(acc3, v21) over a6
      v24 = v15 * acc3
      y[a1, 16 * a0 + a5] = v24
"""


def _kept_compile(body: str, inputs: dict, out: tuple, pins: dict, ctx: Context):
    """``body`` compiled for ``ctx`` with every keep the cut offers taken, every other placement fused, under
    ``pins``: its one Kernel IR body, its PTX and the compiled graph."""
    from emmy.compiler.ir.cuda import CudaOp
    from emmy.compiler.pipeline.search.db import SearchDB
    from emmy.compiler.pipeline.search.policy.greedy import greedy_decide
    from tests.compiler.helpers import compile_with_kernels

    graph = Graph()
    for name, shape in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(LoopOp(body=parse_body(body)), list(inputs), outputs=(Tensor("y", out, "f32"),), node_id="y")
    graph.inputs, graph.outputs = list(inputs), ["y"]
    greedy = greedy_decide(db=SearchDB())

    def decide(fork):
        arms = [(arm, set((getattr(arm, "knobs", None) or {}).values())) for arm in fork.flat()]
        if any("keep" in values or values == {"fuse"} for _, values in arms):
            return next((arm for arm, values in arms if "keep" in values), None) or next(arm for arm, values in arms if values == {"fuse"})
        return greedy(fork)

    with pinned_knobs(pins):
        compiled, kernels = compile_with_kernels(graph, ctx=ctx, decide=decide)
    ((kernel,),) = (tuple(kernels.values()),)
    (code,) = (node.op.kernel_source for node in compiled.nodes.values() if isinstance(node.op, CudaOp))
    return kernel, code, compiled


def _qk_kernel(storage: str, ctx: Context = _CTX):
    """The q norm with the projection kept, the kept value's storage pinned (:func:`_kept_compile`)."""
    pins = {"WORK": "t32", "STAGE@map.1/map.1/reduce.1/map": storage}
    return _kept_compile(_QK, {"x": (8, 64), "w": (64, 32)}, (8, 32), pins, ctx)


def _operand_kernel(ctx: Context = _CTX):
    """The computed operand kept and held in shared memory on the transposed cooperative tier: the block's output
    lanes read one fill of the row (:func:`_kept_compile`)."""
    pins = {"WORK": "t32", "REDUCE": "coop-t", "STAGE@inner.1/map": "d1/smem"}
    return _kept_compile(_OPERAND, {"x": (64, 256)}, (64, 256), pins, ctx)


def test_the_transposed_cooperative_tier_fills_a_kept_value_once_for_its_lanes():
    from emmy.compiler.ir.kernel import Smem
    from emmy.compiler.ir.stmt import Loop
    from tests.compiler.helpers import statements

    kernel, _, _ = _operand_kernel()
    (held,) = [stmt for stmt in statements(kernel, Smem) if stmt.name.startswith("_held")]
    assert [stmt for stmt in statements(kernel, Loop) if stmt.axis.name == f"{held.name}_cell"]


def test_a_value_held_in_shared_memory_is_filled_once_and_read():
    """``STAGE=d1/smem`` at a kept value: the block fills a buffer of the cells its reads reach once, the projection's
    operands read only by that fill, and both readers load the buffer. Direct, each reader computes the value."""
    from emmy.compiler.ir.kernel import Smem
    from emmy.compiler.ir.stmt import Load, Loop
    from tests.compiler.helpers import statements

    kernel, code, _ = _qk_kernel("d1/smem")
    (held,) = [stmt for stmt in statements(kernel, Smem) if stmt.name.startswith("_held")]
    assert held.extents == (16,), "the block holds its head's 16 columns, not every column"
    (fill,) = [stmt for stmt in statements(kernel, Loop) if stmt.axis.name == f"{held.name}_cell"]
    inside = {id(stmt) for stmt in fill.body.iter()}
    weights = [stmt for stmt in statements(kernel, Load) if stmt.input == "w"]
    assert weights and all(id(stmt) in inside for stmt in weights), "the projection is computed by the fill alone"
    readers = [stmt for stmt in statements(kernel, Load) if stmt.input == held.name]
    assert len(readers) == 17, "the statistic reads the head's 16 cells, the output its own"
    assert ".shared" in code

    direct, _, _ = _qk_kernel("")
    assert not [stmt for stmt in statements(direct, Smem) if stmt.name.startswith("_held")]
    assert len([stmt for stmt in statements(direct, Load) if stmt.input == "w"]) > len(weights), "direct reads recompute it"


@requires_cuda
def test_a_value_held_in_shared_memory_computes_the_fused_kernels_value_on_the_card():
    from emmy.compiler.backend.cuda.backend import CudaBackend

    rng = np.random.default_rng(0)
    x, w = rng.standard_normal((8, 64)).astype(np.float32), rng.standard_normal((64, 32)).astype(np.float32)
    q = (x @ w).reshape(8, 2, 16)
    want = (q / np.sqrt((q * q).sum(-1, keepdims=True))).reshape(8, 32)
    for storage in ("d1/smem", ""):
        _, _, compiled = _qk_kernel(storage, Context.probe())
        got = CudaBackend().run(compiled, input_data={"x": x, "w": w})[0].outputs["y"]
        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-4, atol=1e-4, err_msg=storage or "direct")
    x = rng.standard_normal((64, 256)).astype(np.float32) * 0.1
    want = np.exp(x[:, :32]) @ x[np.arange(256) % 64, :32].T
    _, _, compiled = _operand_kernel(Context.probe())
    got = CudaBackend().run(compiled, input_data={"x": x})[0].outputs["y"]
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-4, atol=1e-4, err_msg="coop-t")
