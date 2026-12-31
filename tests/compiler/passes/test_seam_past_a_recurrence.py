"""``tile/cut/030_cut`` on a value that calls a recurrence: a head's sum of squares over the last state of a decay.

The sum is a seam like any other value: a piece computes it once in a launch of its own that runs what it reads, the
recurrence included. The head's RMS factor is computed from it, and the scaled cell from the factor and the state. Two
computations read the scaled cell, a group's maximum and its quotients, so it is the subroutine of the normal form, and
each call of it takes the head's sum again: repeated work, which the cut takes back. One block owns the head, so the
kernel can keep the scaled cells too; a decision that keeps them and cuts a value that reads them is none, since a kept
buffer has no reader outside its kernel."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.assembly import recurrences
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import (
    _ahead_of_a_sweep,
    arm,
    cuttable_seams,
    kernel_seams,
    outlined,
    reads_kept,
    reduction,
)
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import requires_cuda

# The state of two heads of eight decays over four steps; the factor is one head's RMS over the last state.
_VALUES = """
sub decay(p0 in 0..4, p1 in 0..2) -> v0:
  f32 in0 = load d[p0, p1]
  v0 = exp(in0)
sub state(p0 in 0..4, p1 in 0..2, p2 in 0..8) -> v3 seed 0.0:
  v0 = call decay[d](p0, p1)
  v1 = recur(p0 - 1, p1, p2)
  f32 in0 = load k[p0, p1, p2]
  v2 = v1 * v0
  v3 = v2 + in0
sub squares(p0 in 0..2) -> acc0:
  for a0 in 0..8:
    v0 = call state[d, k](3, p0, a0)
    v1 = v0 * v0
    acc0 <- add(acc0, v1) over a0
sub factor(p0 in 0..2) -> v2:
  v0 = call squares[d, k](p0)
  v1 = 0.125 * v0 + 0.000001
  v2 = rsqrt(v1)
"""
# A head's two groups, each scaled by its maximum, the head read bare: one block owns a head's factor.
_BY_HEAD = """
for a0 in 0..2:
  for a1 in 0..2:
    for a2 in 0..4:
      v0 = call factor[d, k](a0)
      v1 = call state[d, k](3, a0, 4 * a1 + a2)
      v2 = v1 * v0
      v3 = abs(v2)
      acc0 <- maximum(acc0, v3) over a2
    m[a0, a1] = acc0
    for a3 in 0..4:
      v4 = call factor[d, k](a0)
      v5 = call state[d, k](3, a0, 4 * a1 + a3)
      v6 = v5 * v4
      v7 = v6 / acc0
      out[a0, a1, a3] = v7
"""
_INPUTS = {"d": (4, 2), "k": (4, 2, 8)}
_OUTPUTS = {"m": (2, 2), "out": (2, 2, 4)}
_CTX = Context.from_target((12, 0))


def _graph() -> Graph:
    graph = Graph()
    for name, shape in _INPUTS.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, F32), node_id=name)
    outputs = tuple(Tensor(name, shape, F32) for name, shape in _OUTPUTS.items())
    op = LoopOp(body=parse_body(_VALUES + _BY_HEAD), outputs={tensor.name: tensor for tensor in outputs})
    graph.add_node(op, list(_INPUTS), outputs=outputs, node_id=outputs[0].name)
    graph.inputs, graph.outputs = list(_INPUTS), [tensor.name for tensor in outputs]
    return graph


def _root():
    """The lifted kernel's node."""
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_graph())
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    return node


def _squares(tile: TileOp):
    """The seam of the head's sum of squares: the one reduction over the heads alone."""
    (seam,) = (
        seam
        for seam in cuttable_seams(tile)
        if seam.target is not None and len(seam.target.axes) == 1 and reduction(seam.target) is not None
    )
    return seam


def _recurrence(tile: TileOp):
    (seam,) = (seam for seam in cuttable_seams(tile) if seam.target is not None and seam.target.seed is not None)
    return seam


def _arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {"d": (rng.standard_normal(_INPUTS["d"]) * 0.3).astype(np.float32), "k": rng.standard_normal(_INPUTS["k"]).astype(np.float32)}


def _eager(arrays) -> tuple[np.ndarray, np.ndarray]:
    """The last state and each head's factor, computed in float64."""
    state = np.zeros((2, 8))
    for step in range(4):
        state = state * np.exp(arrays["d"][step].astype(np.float64))[:, None] + arrays["k"][step]
    return state, 1.0 / np.sqrt(0.125 * (state * state).sum(1) + 1e-6)


def test_a_value_that_calls_a_recurrence_is_a_seam_the_cut_takes() -> None:
    """The sum of squares reads the recurrence's last step, and each call of the scaled cell computes it again for
    every cell of a group: repeated work, and a seam the cut takes."""
    tile = _root().op
    squares = _squares(tile)
    assert recurrences(squares.target.body), "the sum reads the state"
    assert squares.target in _ahead_of_a_sweep(outlined(tile))
    assert "cut" in squares.values


def test_every_arm_the_cut_offers_builds() -> None:
    """Each arm of the kernel, pinned, through the binder to a kernel's code: the sum's piece among them, which
    runs the recurrence and stores a fold of its last step."""
    from emmy.compiler.backend.cuda import ptxas  # noqa: PLC0415

    seams = kernel_seams(_root().op)
    for pins in ({"PLACE": "fuse"}, *({seam.spelling: value} for seam in seams for value in seam.values[1:])):
        with pinned_knobs({"FAST_MATH": False, **pins}):
            built = Pipeline.build(CUDA_PASSES).run(_graph(), ctx=_CTX)
        kernels = [node.op for node in built.nodes.values() if isinstance(node.op, CudaOp)]
        assert kernels, pins
        if ptxas.ptxas_path() is not None:
            for kernel in kernels:
                ptxas.compile_to_cubin(kernel.kernel_source, kernel.kernel_name)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, no-keep): kernel_seams offers no `keep` for a value of a hand-written recurrence's "
        "step, so the kernel computes it in each reader; main keeps it in a buffer"
    ),
)
def test_a_cut_that_reads_a_kept_value_is_no_decision() -> None:
    """One block owns the head, so the kernel can keep the scaled cells. A cut of a value that reads them would leave a
    piece reading a buffer of the kernel's own: no arm offers it, and a pin of it is refused with that reason."""
    root = _root()
    seams = kernel_seams(root.op)
    keeps = [seam for seam in seams if "keep" in seam.values]
    cuts = tuple(seam for seam in seams if "cut" in seam.values and seam.target is not None)
    pairs = [(kept, cut) for kept in keeps for cut in cuts if reads_kept(root.op, (cut,), (kept,))]
    assert pairs
    kept, cut = pairs[0]
    assert arm(root, {kept.spelling: "keep", cut.spelling: "cut"}) is None
    with pinned_knobs({"FAST_MATH": False, kept.spelling: "keep", cut.spelling: "cut"}), pytest.raises(ValueError, match="keeps"):
        Pipeline.build(CUDA_PASSES).run(_graph(), ctx=_CTX)


def _decisions() -> list[dict[str, str]]:
    """The sum cut, the sum cut with the recurrence (whose piece stores the last state once, so neither the sum's
    piece nor the rest runs the steps again), and the scaled cells kept."""
    tile = _root().op
    squares, recurrence = _squares(tile), _recurrence(tile)
    decisions = [{squares.spelling: "cut"}, {squares.spelling: "cut", recurrence.spelling: "cut"}]
    keeps = [seam for seam in kernel_seams(tile) if "keep" in seam.values]
    return decisions + [{seam.spelling: "keep"} for seam in keeps]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "known gap (#1710, no-keep): kernel_seams offers no `keep` for a value of a hand-written recurrence's "
        "step, so the kernel computes it in each reader; main keeps it in a buffer"
    ),
)
@requires_cuda
def test_the_sum_cut_or_the_cells_kept_matches_eager() -> None:
    from emmy.compiler.backend.cuda.program import run_program  # noqa: PLC0415
    from emmy.compiler.pipeline import LOWERING_PASSES  # noqa: PLC0415

    arrays = _arrays()
    state, factor = _eager(arrays)
    scaled = state * factor[:, None]
    groups = scaled.reshape(2, 2, 4)
    peak = np.abs(groups).max(2)
    want = {"m": peak, "out": groups / peak[:, :, None]}
    decisions = _decisions()
    assert len(decisions) == 3
    for decision in decisions:
        with pinned_knobs({"FAST_MATH": False, **decision}):
            result, _ = run_program(Pipeline.build(LOWERING_PASSES).run(_graph()), dict(arrays))
        for name, value in want.items():
            got = np.asarray(result.outputs[name]).reshape(value.shape)
            np.testing.assert_allclose(got, value, rtol=1e-4, atol=1e-5, err_msg=f"{decision} {name}")
