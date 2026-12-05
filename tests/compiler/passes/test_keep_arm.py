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
