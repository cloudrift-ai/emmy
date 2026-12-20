"""A fold's loop is a loop: it holds any store a loop holds.

What a store in a fold's loop reads is read off the store: the carried state (a scan), the round's operands (a load, a
value of the step), or both. Each case is the one-loop form of a computation. The term the lift forms lowers back to
it, and written out it is the computation the two-loop form spells. Every schedule its sites offer lowers to PTX,
builds where ptxas takes the card, and on a card gives the two-loop form's answers."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.ir import WrittenOut
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import expand_calls, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOWERING_PASSES, Pipeline
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, has_cuda_toolchain, requires_cuda

classic_forks = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").classic_forks

CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")

# The decided form of a fold beside a store: the store reads a value of the step, never the running sum.
_PLAIN = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    v = 2 * x
    W[i, k] = v
  Y[i] = acc
"""

# A scan: the store reads the running sum, as today.
_SCAN = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    C[i, k] = acc
  Y[i] = acc
"""

# One store reads the running sum, one a value of the step.
_MIXED = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    v = 2 * x
    W[i, k] = v
    C[i, k] = acc
  Y[i] = acc
"""

# Two folds of one loop beside a store of the step.
_TWO_FOLDS = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    m <- max(m, x) over k
    v = 2 * x
    W[i, k] = v
  Y[i] = acc
  Z[i] = m
"""

# The Gated DeltaNet recurrence's state written beside its readout: one step of the delta rule, ``s_829...`` the new
# state, folded against the query and stored in the same loop. ``gdn-recurrence-state-kv`` of the corpus, its two
# sibling loops one.
_GDN_SUBS = """
sub s_15ec636a6c3b(p0 in 0..32, p1 in 0..32, p2 in 0..4) -> v0:
  f32 in0 = load g[p2, 0]
  f32 in1 = load s[p2, p1, p0]
  v0 = in0 * in1
sub s_d224bfb4f57e(p0 in 0..4, p1 in 0..32) -> v3:
  for a0 in 0..32:
    v0 = call s_15ec636a6c3b[g, s](p1, a0, p0)
    f32 in0 = load k[p0, a0]
    v1 = in0 * v0
    acc0 <- add(acc0, v1) over a0
  f32 in1 = load v[p0, p1]
  v2 = in1 - acc0
  f32 in2 = load beta[p0, 0]
  v3 = in2 * v2
sub s_829502901891(p0 in 0..32, p1 in 0..32, p2 in 0..4) -> v3:
  v0 = call s_d224bfb4f57e[g, s, k, v, beta](p2, p1)
  v1 = call s_15ec636a6c3b[g, s](p1, p0, p2)
  f32 in0 = load k[p2, p0]
  v2 = in0 * v0
  v3 = v2 + v1
"""
_GDN_STATE_KV = (
    _GDN_SUBS
    + """
for a0 in 0..4:
  for a1 in 0..32:
    for a2 in 0..32:
      v0 = call s_829502901891[g, s, k, v, beta](a2, a1, a0)
      f32 in0 = load q[a0, a2]
      v1 = in0 * v0
      acc0 <- add(acc0, v1) over a2
      add[a0, a2, a1] = v0
    sum_2[a0, a1] = acc0
"""
)
_GDN = {"g": (4, 1), "beta": (4, 1), "k": (4, 32), "v": (4, 32), "q": (4, 32), "s": (4, 32, 32)}

# name: (one-loop form, input shapes, output shapes, whether a store reads the carried state)
CASES = {
    "plain": (_PLAIN, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "scan": (_SCAN, {"S": (4, 16)}, {"C": (4, 16), "Y": (4,)}, True),
    "mixed": (_MIXED, {"S": (4, 16)}, {"W": (4, 16), "C": (4, 16), "Y": (4,)}, True),
    "two-folds": (_TWO_FOLDS, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,), "Z": (4,)}, False),
    "gdn-recurrence-state-kv": (_GDN_STATE_KV, _GDN, {"add": (4, 32, 32), "sum_2": (4, 32)}, False),
}


def _case(name: str):
    text, inputs, outputs, reads_state = CASES[name]
    return expand_calls(parse_body(text)), inputs, outputs, reads_state


def _lifted(name: str) -> tuple[TileOp, Graph]:
    """The case's one-loop form lifted as it is spelled, and a program of that one kernel over its buffers."""
    body, inputs, outputs, _ = _case(name)
    io = {"inputs": {n: Tensor(n, s) for n, s in inputs.items()}, "outputs": {n: Tensor(n, s) for n, s in outputs.items()}}
    tile = lift_loop_op(LoopOp(body=body, **io), body=body)
    graph = Graph()
    for buffer, shape in inputs.items():
        graph.add_node(InputOp(), [], Tensor(buffer, shape), node_id=buffer)
    graph.add_node(tile, list(inputs), outputs=list(io["outputs"].values()), node_id=next(iter(outputs)))
    graph.inputs, graph.outputs = list(inputs), list(outputs)
    return tile, graph


def _observers(tile: TileOp):
    """Every observer of the tile's fold tree."""
    pending, seen, found = [tile.op], set(), []
    while pending:
        fold = pending.pop()
        if id(fold) in seen:
            continue
        seen.add(id(fold))
        found.extend([fold] if fold.observe is not None else [])
        pending.extend(fold.operands)
    return found


@pytest.mark.parametrize("name", list(CASES))
def test_the_lift_reads_a_store_off_what_it_reads(name: str) -> None:
    """The stores of a fold's loop are its observer, which binds the round as the lift does: whether a store reads
    the carried state is read off its body. The term lowers back to the computation the two-loop form spells."""
    body, _, _, reads_state = _case(name)
    tile, _ = _lifted(name)
    (fold,) = _observers(tile)
    state = fold.combine.results
    assert fold.observe.params == (*fold.lift.params[: 1 + len(fold.bindings)], *state)
    read = {dep for stmt in fold.observe.body for dep in stmt.deps()}
    assert bool(read & set(state)) == reads_state
    assert WrittenOut(body=tile.loop_body).body.identity() == WrittenOut(body=body).body.identity()


def _offers(graph: Graph) -> list[dict]:
    """Every schedule the one kernel's sites offer, its seams kept, as the pins that take it."""
    with pinned_knobs({"FAST_MATH": "off"}):
        (node,) = [n for n in graph.nodes.values() if isinstance(n.op, TileOp)]
        keep = {seam.spelling: "keep" for seam in kernel_seams(node.op) if "keep" in seam.values}
    with pinned_knobs({**keep, "FAST_MATH": "off"}):
        cut = Pipeline.build(["tile/cut"]).run(graph.copy(), ctx=CTX)
        (piece,) = [n for n in cut.nodes.values() if isinstance(n.op, TileOp)]
        leaves = [dict(leaf.knobs) for leaf in iter_leaves(classic_forks(piece.op, piece.op.knobs, CTX, node=piece.id))]
    assert leaves, "the kernel offers a schedule"
    return [{**keep, "FAST_MATH": "off", **leaf} for leaf in leaves]


def _compiled(graph: Graph, pins: dict):
    with pinned_knobs(pins):
        compiled, _ = compile_with_kernels(graph.copy(), ctx=CTX, passes=LOWERING_PASSES)
    (kernel,) = [node.op for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    return compiled, kernel


@pytest.mark.parametrize("name", list(CASES))
def test_every_offered_schedule_lowers_and_builds(name: str) -> None:
    """Every schedule the kernel's sites offer lowers to one kernel's code, and ptxas assembles it where it can."""
    from emmy.compiler.backend.cuda import ptxas  # noqa: PLC0415

    _, graph = _lifted(name)
    for pins in _offers(graph):
        _, kernel = _compiled(graph, pins)
        if has_cuda_toolchain():
            ptxas.compile_to_cubin(kernel.kernel_source, kernel.kernel_name)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("name", list(CASES))
def test_every_offered_schedule_gives_the_two_loop_answers_on_the_gpu(name: str) -> None:
    """Every schedule the kernel's sites offer gives on the card what the host runner gives for the two-loop form."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    body, inputs, outputs, _ = _case(name)
    rng = np.random.default_rng(0)
    data = {buffer: rng.standard_normal(shape).astype(np.float32) for buffer, shape in inputs.items()}
    reference = LoopOp(body=body, inputs={n: Tensor(n, s) for n, s in inputs.items()}, outputs={n: Tensor(n, s) for n, s in outputs.items()})
    expected = execute_loop_op_cpp(reference, data, outputs)
    expected = dict(zip(outputs, expected if isinstance(expected, tuple) else (expected,), strict=True))
    _, graph = _lifted(name)
    for pins in _offers(graph):
        compiled, _ = _compiled(graph, pins)
        result, _ = CudaBackend().run(compiled, input_data=data)
        for buffer, want in expected.items():
            np.testing.assert_allclose(np.asarray(result.outputs[buffer]), want, rtol=1e-4, atol=1e-4, err_msg=f"{buffer} under {pins}")
