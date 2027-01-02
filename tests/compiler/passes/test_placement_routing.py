"""Placement-routing acceptance tests over complete Fold trees.

A pin that names no seam of a kernel leaves it fused rather than restoring the unpinned fork.
"""

from __future__ import annotations

import pytest

from emmy.compiler.context import Context
from emmy.compiler.dim import Dim
from emmy.compiler.dtype import F16
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.frontend.ir import MatmulOp, RmsNormOp
from emmy.compiler.ir.stmt import Accum
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, LOOP_PASSES, TILE_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams
from emmy.compiler.pipeline.pipeline import Run
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import direct_classic_leaf

_CTX = Context.from_target((12, 0))


def _compile(graph: Graph, placement: dict[str, str]) -> Graph:
    with pinned_knobs(placement):
        lowered, _ = Run(Pipeline.build(CUDA_PASSES), _CTX).resolve(graph, direct_classic_leaf)
    return lowered


def _kernels(graph: Graph):
    return [node for node in graph.nodes.values() if isinstance(node.op, CudaOp)]


def _input(graph: Graph, name: str, shape: tuple[int, ...]) -> None:
    graph.add_node(InputOp(), [], Tensor(name, tuple(Dim(size) for size in shape), dtype=F16), node_id=name)


def _rms_graph(rows: int = 4, width: int = 32) -> Graph:
    graph = Graph()
    _input(graph, "x", (rows, width))
    _input(graph, "w", (width,))
    graph.add_node(RmsNormOp(), ["x", "w"], Tensor("y", (Dim(rows), Dim(width)), dtype=F16), node_id="y")
    graph.inputs, graph.outputs = ["x", "w"], ["y"]
    return graph


def _norm_linear_graph(*, keep_norm: bool = False) -> Graph:
    rows, width, intermediate = 2, 16, 16
    graph = Graph()
    _input(graph, "x", (1, rows, width))
    _input(graph, "wn", (width,))
    _input(graph, "w", (width, intermediate))
    graph.add_node(
        RmsNormOp(),
        ["x", "wn"],
        Tensor("xn", (Dim(1), Dim(rows), Dim(width)), dtype=F16),
        node_id="xn",
    )
    graph.add_node(
        MatmulOp(),
        ["xn", "w"],
        Tensor("y", (Dim(1), Dim(rows), Dim(intermediate)), dtype=F16),
        node_id="y",
    )
    graph.inputs = ["x", "wn", "w"]
    graph.outputs = ["y", "xn"] if keep_norm else ["y"]
    return graph


def _lifted(graph: Graph):
    """``graph`` lifted, and its one kernel's node."""
    lifted = Pipeline.build([*LOOP_PASSES, "tile/lift"]).run(graph, ctx=_CTX, db=None)
    (root,) = [node for node in lifted.nodes.values() if isinstance(node.op, TileOp)]
    root.op = root.op.with_io(lifted, root)
    return lifted, root


def _normalized_operand(graph: Graph) -> str:
    """The ``PLACE`` key of the matrix product's normalized operand in ``graph``'s one kernel: the seam whose
    subroutine reads the norm's weight and is no reduction."""
    _, root = _lifted(graph)
    subroutines = [seam for seam in cuttable_seams(root.op) if seam.target is not None and "wn" in seam.target.buffers]
    (operand,) = [seam for seam in subroutines if not isinstance(seam.target.body.definitions[seam.target.result], Accum)]
    return operand.spelling


def test_place_only_rows_are_kernel_set_decisions() -> None:
    """A row of nothing but placement knobs is a kernel-set decision — a routing row, never a schedule row."""
    from emmy.compiler.pipeline.search.db import is_placement_knob

    def routing(knobs: dict) -> bool:
        return bool(knobs) and all(is_placement_knob(key, value) for key, value in knobs.items())

    assert routing({"PLACE@s_0123456789ab": "cut"})
    assert routing({"REDUCE@map.1/twist": "g8k"}), "a cross-CTA split arm mints pieces like a cut"
    assert not routing({"REDUCE@map.1/twist": "g8k", "WORK": "w4x1"})
    assert not routing({"REDUCE": "coop-t"})
    assert not routing({"TILE": "f4x8", "WORK": "t16x8"})
    assert not routing({})


def test_rms_norm_fused_pin_lowers_one_kernel() -> None:
    assert len(_kernels(_compile(_rms_graph(), {"PLACE": "fuse"}))) == 1


def test_rms_norm_cut_pin_splits_statistic_and_scale() -> None:
    _, root = _lifted(_rms_graph())
    statistic, scale = [seam for seam in cuttable_seams(root.op) if seam.target is not None]
    for cut, pieces in ((statistic,), 2), ((scale,), 2), ((statistic, scale), 3):
        kernels = _kernels(_compile(_rms_graph(), {seam.spelling: "cut" for seam in cut}))
        assert len(kernels) == pieces
        assert any("__place_" in node.id for node in kernels)


def test_norm_linear_each_closed_cone_pin_lowers() -> None:
    """The pin that names the matrix product's normalized operand stores it in a piece of its own."""
    kernels = _kernels(_compile(_norm_linear_graph(), {_normalized_operand(_norm_linear_graph()): "cut"}))
    assert len(kernels) == 2
    assert any("__place_" in node.id for node in kernels)
    assert any(node.id == "y" for node in kernels)


def test_scoped_cut_preserves_every_multi_output_parent_port() -> None:
    lowered = _compile(_norm_linear_graph(keep_norm=True), {_normalized_operand(_norm_linear_graph(keep_norm=True)): "cut"})
    assert lowered.outputs == ["y", "xn"]
    assert all(lowered.buffer(name) is not None for name in lowered.outputs)
    assert len(_kernels(lowered)) == 2
    assert any("__place_" in node.id for node in _kernels(lowered))


def test_pinned_transposed_coop_band_still_refuses_without_a_free_axis() -> None:
    """An incompatible schedule restriction leaves the placed TileOp unmapped."""
    with pinned_knobs({"PLACE": "fuse", "WORK": "t256", "REDUCE": "coop-t"}):
        declined = Pipeline.build(TILE_PASSES).run(_rms_graph(rows=1), ctx=_CTX)
    tile_op = next(node.op for node in declined.nodes.values() if isinstance(node.op, TileOp))
    assert tile_op.schedule is None and not tile_op.place.is_mapped


@pytest.mark.parametrize("value", ("cut", "fuse"))
def test_a_pin_naming_no_seam_here_says_nothing_about_this_kernel(value: str) -> None:
    """A pin that names a subroutine this kernel does not hold addresses another kernel: this one takes its own
    fork, as with no pin at all."""
    from importlib import import_module  # noqa: PLC0415

    from emmy.compiler.pipeline import Match, Rule  # noqa: PLC0415

    lifted, root = _lifted(_rms_graph())
    cut = import_module("emmy.compiler.pipeline.passes.tile.cut.030_cut")
    match = Match(graph=lifted, root_node_id=root.id, rule=Rule(name="test", pattern=[]))
    with pinned_knobs({"PLACE@s_0123456789ab": value}):
        pinned = [dict(option.knobs) for option in cut.rewrite(match, root)]
    assert pinned == [dict(option.knobs) for option in cut.rewrite(match, root)] and len(pinned) > 1


def test_contraction_operand_seam_takes_the_output_dtype() -> None:
    """A seam standing in for a contraction OPERAND holds what the fused slab stored — the atom's
    16-bit element — not the f32 its cone computed in.

    RESTORED: typed f32 (an f32-computing norm over f16 keys), the materialized B could feed no
    warp atom, since only the ``a`` edge has a converting fill."""
    from emmy.compiler.ir.loop import LoopOp

    with pinned_knobs({_normalized_operand(_norm_linear_graph()): "cut"}):
        out = Pipeline.build(TILE_PASSES).run(_norm_linear_graph(), ctx=_CTX)
    workspaces = [node for node in out.nodes.values() if "_place_" in node.id and isinstance(node.op, (LoopOp, TileOp))]
    assert workspaces, [node.id for node in out.nodes.values()]
    assert any(node.output.dtype == F16 for node in workspaces), [(n.id, str(n.output.dtype)) for n in workspaces]
