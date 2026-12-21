"""A fold's loop is a loop: it holds any store a loop holds.

What a store in a fold's loop reads is read off the store: the carried state (a scan), the round's operands (a load, a
value of the step), or both. Each case is the one-loop form of a computation. The term the lift forms lowers back to
it, and written out it is the computation the two-loop form spells. Every schedule its sites offer lowers to PTX,
builds where ptxas takes the card, and on a card gives the two-loop form's answers."""

from __future__ import annotations

from dataclasses import replace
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
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op, running_sums
from emmy.compiler.pipeline.passes.tile._row import launched
from emmy.compiler.pipeline.passes.tile._subroutine import kernel_seams
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import compile_with_kernels, host_kernel, recurrent, requires_cuda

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

# A store that reads a coordinate around the loop: a causal mask.
_MASKED = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    z = 0 * x
    v = select:
      x when k <= i
      z when k > i
    acc <- add(acc, v) over k
    W[i, k] = v
  Y[i] = acc
"""

# A store of a value computed around the loop, which nothing else in the loop reads.
_ENCLOSING = """
for i in 0..4:
  f32 c = load B[i]
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    v = c * x
    W[i, k] = v
  Y[i] = acc
"""

# A contraction beside a store of one of its operands.
_CONTRACTION = """
for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      f32 a = load A[i, k]
      f32 b = load B[k, j]
      p = a * b
      acc <- add(acc, p) over k
      W[i, j, k] = b
    Y[i, j] = acc
"""

# The forms the one fusion path writes for the corpus's Gated DeltaNet cases, a fold beside a store over one loop: the
# cut's pieces of ``gdn-recurrence-join`` (its first stores a load, its last a value of the step), the last of
# ``gdn-recurrence-join-shared-key``, and the whole kernel of ``gdn-recurrence-state-kv``, whose store reads the state
# transposed. Each of their two sibling loops is one.
_JOIN_LOAD = """
for a0 in 0..4:
  for a1 in 0..32:
    for a2 in 0..32:
      f32 in0 = load add__place_35b1fc27fd_0[a0, 0, a1, a2]
      f32 in1 = load q[a0, a2]
      v0 = in0 * in1
      acc1 <- add(acc1, v0) over a2
    v1 = acc1 * acc1
    acc0 <- add(acc0, v1) over a1
  v2 = 0.03125 * acc0 + 9.999999974752427e-07
  v3 = rsqrt(v2)
  for a3 in 0..32:
    f32 in2 = load w[a3]
    for a4 in 0..32:
      f32 in3 = load add__place_35b1fc27fd_0[a0, 0, a3, a4]
      f32 in4 = load q[a0, a4]
      v4 = in3 * in4
      acc2 <- add(acc2, v4) over a4
      add__placed[a0, a4, a3] = in3
    v5 = acc2 * v3
    v6 = in2 * v5
    mul_7__placed[a0, a3] = v6
"""
_JOIN = """
for a0 in 0..4:
  f32 in0 = load beta[a0, 0]
  f32 in1 = load g[a0, 0]
  for a1 in 0..32:
    f32 in2 = load add__place_624f2d3735_0[a0, a1]
    f32 in3 = load v[a0, a1]
    v0 = in3 - in2
    v1 = in0 * v0
    for a2 in 0..32:
      f32 in4 = load k[a0, a2]
      v2 = in4 * v1
      f32 in5 = load s[a0, a2, a1]
      v3 = in1 * in5
      v4 = v2 + v3
      f32 in6 = load q[a0, a2]
      v5 = in6 * v4
      acc1 <- add(acc1, v5) over a2
    v6 = acc1 * acc1
    acc0 <- add(acc0, v6) over a1
  v7 = 0.03125 * acc0 + 9.999999974752427e-07
  v8 = rsqrt(v7)
  for a3 in 0..32:
    f32 in7 = load add__place_624f2d3735_0[a0, a3]
    f32 in8 = load v[a0, a3]
    v9 = in8 - in7
    v10 = in0 * v9
    f32 in9 = load w[a3]
    for a4 in 0..32:
      f32 in10 = load k[a0, a4]
      v11 = in10 * v10
      f32 in11 = load s[a0, a4, a3]
      v12 = in1 * in11
      v13 = v11 + v12
      f32 in12 = load q[a0, a4]
      v14 = in12 * v13
      acc2 <- add(acc2, v14) over a4
      add__placed[a0, a4, a3] = v13
    v15 = acc2 * v8
    v16 = in9 * v15
    mul_7__placed[a0, a3] = v16
"""
_SHARED_KEY = """
for a0 in 0..4:
  for a1 in 0..32:
    f32 in0 = load k[a0, a1]
    v0 = in0 * in0
    acc0 <- add(acc0, v0) over a1
  v1 = 0.03125 * acc0 + 9.999999974752427e-07
  v2 = rsqrt(v1)
  f32 in1 = load beta[a0, 0]
  f32 in2 = load g[a0, 0]
  for a2 in 0..32:
    f32 in3 = load add_1__place_41fb91af72_0[a0, a2]
    f32 in4 = load v[a0, a2]
    v3 = in4 - in3
    v4 = in1 * v3
    for a3 in 0..32:
      f32 in5 = load k[a0, a3]
      v5 = in5 * v2
      v6 = v4 * v5
      f32 in6 = load s[a0, a3, a2]
      v7 = in2 * in6
      v8 = v6 + v7
      f32 in7 = load q[a0, a3]
      v9 = in7 * v8
      acc2 <- add(acc2, v9) over a3
    v10 = acc2 * acc2
    acc1 <- add(acc1, v10) over a2
  v11 = 0.03125 * acc1 + 9.999999974752427e-07
  v12 = rsqrt(v11)
  for a4 in 0..32:
    f32 in8 = load add_1__place_41fb91af72_0[a0, a4]
    f32 in9 = load v[a0, a4]
    v13 = in9 - in8
    v14 = in1 * v13
    f32 in10 = load w[a4]
    for a5 in 0..32:
      f32 in11 = load k[a0, a5]
      v15 = in11 * v2
      v16 = v14 * v15
      f32 in12 = load s[a0, a5, a4]
      v17 = in2 * in12
      v18 = v16 + v17
      f32 in13 = load q[a0, a5]
      v19 = in13 * v18
      acc3 <- add(acc3, v19) over a5
      add_1__placed[a0, a5, a4] = v18
    v20 = acc3 * v12
    v21 = in10 * v20
    mul_9__placed[a0, a4] = v21
"""
_STATE_KV = """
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
for a0 in 0..4:
  for a1 in 0..32:
    for a2 in 0..32:
      v0 = call s_829502901891[g, s, k, v, beta](a1, a2, a0)
      v1 = call s_829502901891[g, s, k, v, beta](a2, a1, a0)
      f32 in0 = load q[a0, a2]
      v2 = in0 * v1
      acc0 <- add(acc0, v2) over a2
      add[a0, a1, a2] = v0
    sum_2[a0, a1] = acc0
"""

# The one fusion path's form of `test_cut_forks`' composed kernel: a normalized row stored beside a sum of squares,
# the row's scale a value of the enclosing loop. Spelled in f32, as the test's buffers are.
_SCALED_ROW = """
let f32 v0 = 1.0132789611816406e-06
let f32 v1 = 16.0
for a0 in 0..16:
  for a1 in 0..16:
    f32 in0 = load q[0, a0 / 8, a0 % 8, a1]
    v2 = in0 * in0
    acc0 <- add(acc0, v2) over a1
  v3 = acc0 / v1
  v4 = v3 + v0
  v5 = rsqrt(v4)
  for a2 in 0..16:
    f32 in1 = load q[0, a0 / 8, a0 % 8, a2]
    v6 = in1 * v5
    f32 in2 = load qw[a2]
    v7 = in2 * v6
    f32 in3 = load k[0, a0 / 8, a0 % 8, a2]
    v8 = in3 * in3
    acc1 <- add(acc1, v8) over a2
    out__place_1840275973_0[a0 / 8, a0 % 8, a2] = v7
  out__place_20cf2b9a2e_0[a0 / 8, a0 % 8] = acc1
"""

# The one fusion path's form of `test_cut_pieces`' row statistic: a nested sum's result stored beside a sum over the
# same loop.
_NESTED_SUM_STORED = """
for a0 in 0..8:
  for a1 in 0..4:
    for a2 in 0..8:
      in0 = load c[a0, a2]
      in1 = load d[a2, a1]
      v0 = in0 * in1
      acc1 <- add(acc1, v0) over a2
    in2 = load s[a0, a1]
    acc0 <- add(acc0, in2) over a1
    wide__place_2e039da144_0[a0, a1] = acc1
  for a3 in 0..16:
    for a4 in 0..8:
      in3 = load a[a0, a4]
      in4 = load b[a4, a3]
      v1 = in3 * in4
      acc2 <- add(acc2, v1) over a4
    wide__place_a40ea18b93_0[a0, a3] = acc2
  wide__place_9d5ae68090_0[a0] = acc0
"""

_GDN = {"g": (4, 1), "beta": (4, 1), "k": (4, 32), "v": (4, 32), "q": (4, 32), "s": (4, 32, 32), "w": (32,)}

# A running sum, a recurrence called only at its own steps, whose loop also stores a value of the step.
_RUNNING_SUM = """
sub s_346afcc5d932(p0 in 0..2, p1 in 0..4) -> v0:
  f32 in0 = load x[p0, p1]
  v0 = exp(in0)
sub s_5b3ece1a9092(p0 in 0..4, p1 in 0..2) -> v2 seed 0.0:
  v0 = call s_346afcc5d932[x](p1, p0)
  v1 = recur(p0 - 1, p1)
  v2 = v0 + v1
for a0 in 0..2:
  for a1 in 0..4:
    v0 = call s_346afcc5d932[x](a0, a1)
    v1 = call s_5b3ece1a9092[x](a1, a0)
    neg[a0, a1] = v0
    out[a0, a1] = v1
"""

# name: (one-loop form, input shapes, output shapes, whether a store reads the carried state)
CASES = {
    "plain": (_PLAIN, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "plain-k4096": (_PLAIN.replace("0..4", "0..64").replace("0..16", "0..4096"), {"S": (64, 4096)}, {"W": (64, 4096), "Y": (64,)}, False),
    "scan": (_SCAN, {"S": (4, 16)}, {"C": (4, 16), "Y": (4,)}, True),
    "mixed": (_MIXED, {"S": (4, 16)}, {"W": (4, 16), "C": (4, 16), "Y": (4,)}, True),
    "two-folds": (_TWO_FOLDS, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,), "Z": (4,)}, False),
    "masked": (_MASKED, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "enclosing": (_ENCLOSING, {"B": (4,), "S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "contraction": (_CONTRACTION, {"A": (4, 16), "B": (16, 8)}, {"W": (4, 8, 16), "Y": (4, 8)}, False),
    "scaled-row": (
        _SCALED_ROW,
        {"q": (1, 2, 8, 16), "qw": (16,), "k": (1, 2, 8, 16)},
        {"out__place_20cf2b9a2e_0": (2, 8), "out__place_1840275973_0": (2, 8, 16)},
        False,
    ),
    "nested-sum-stored": (
        _NESTED_SUM_STORED,
        {"a": (8, 8), "b": (8, 16), "c": (8, 8), "d": (8, 4), "s": (8, 4)},
        {"wide__place_9d5ae68090_0": (8,), "wide__place_a40ea18b93_0": (8, 16), "wide__place_2e039da144_0": (8, 4)},
        False,
    ),
    "gdn-recurrence-join/a-load": (
        _JOIN_LOAD,
        {"add__place_35b1fc27fd_0": (4, 1, 32, 32), "q": (4, 32), "w": (32,)},
        {"add__placed": (4, 32, 32), "mul_7__placed": (4, 32)},
        False,
    ),
    "gdn-recurrence-join": (
        _JOIN,
        {"add__place_624f2d3735_0": (4, 32), **_GDN},
        {"add__placed": (4, 32, 32), "mul_7__placed": (4, 32)},
        False,
    ),
    "gdn-recurrence-join-shared-key": (
        _SHARED_KEY,
        {"add_1__place_41fb91af72_0": (4, 32), **_GDN},
        {"add_1__placed": (4, 32, 32), "mul_9__placed": (4, 32)},
        False,
    ),
    "gdn-recurrence-state-kv": (
        _STATE_KV,
        {name: shape for name, shape in _GDN.items() if name != "w"},
        {"add": (4, 32, 32), "sum_2": (4, 32)},
        False,
    ),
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
    assert fold.observe.params == (*fold.lift.params, *state)
    read = {dep for stmt in fold.observe.body for dep in stmt.deps()}
    assert bool(read & set(state)) == reads_state
    assert WrittenOut(body=tile.loop_body).body.identity() == WrittenOut(body=body).body.identity()


def test_a_store_under_a_loop_of_the_step_is_no_store_of_the_round() -> None:
    """A store inside a nested fold's loop is that fold's: the outer fold's round holds no cell of it."""
    body = parse_body(
        """
        for i in 0..4:
          for k in 0..8:
            for j in 0..16:
              f32 x = load S[i, k, j]
              a2 <- add(a2, x) over j
              Q[i, k, j] = a2
            acc <- add(acc, a2) over k
          Y[i] = acc
        """
    )
    with pytest.raises(ValueError, match="under a loop of its step"):
        lift_loop_op(LoopOp(body=body), body=body)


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
        if ptxas.ptxas_path() is not None:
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
    reference = LoopOp(
        body=body, inputs={n: Tensor(n, s) for n, s in inputs.items()}, outputs={n: Tensor(n, s) for n, s in outputs.items()}
    )
    expected = execute_loop_op_cpp(reference, data, outputs)
    expected = dict(zip(outputs, expected if isinstance(expected, tuple) else (expected,), strict=True))
    _, graph = _lifted(name)
    for pins in _offers(graph):
        compiled, _ = _compiled(graph, pins)
        result, _ = CudaBackend().run(compiled, input_data=data)
        for buffer, want in expected.items():
            np.testing.assert_allclose(np.asarray(result.outputs[buffer]), want, rtol=1e-4, atol=1e-4, err_msg=f"{buffer} under {pins}")


def test_a_step_launched_once_holds_a_store_beside_its_fold() -> None:
    """A recurrence launched once a step whose step sums over a loop beside a store of the step. The step is a
    subroutine, which holds no store, so the store stands in a loop of its own beside the call, on either fusion path:
    no fold of a recurrence's step holds a store. The kernel launched once a step computes what the recurrence does
    on the host runner, the store included."""
    step = """
        for t in 0..3:
          for r in 0..4:
            for k in 0..4:
              old = load S[t - 1, k]
              x = load A[t, r, k]
              p = multiply(old, x)
              acc <- add(acc, p) over k
              y = multiply(x, 2.0)
              W[t, r, k] = y
            S[t, r] = acc
            out[t, r] = acc
    """
    graph = Graph()
    for name, shape in (("A", (3, 4, 4)), ("S0", (4,))):
        graph.add_node(InputOp(), [], Tensor(name, shape, "f32"), node_id=name)
    graph.add_node(
        LoopOp(body=recurrent(step, {"S": "S0"})),
        ["A", "S0"],
        outputs=[Tensor("out", (3, 4), "f32"), Tensor("W", (3, 4, 4), "f32")],
        node_id="out",
    )
    graph.inputs, graph.outputs = ["A", "S0"], ["out", "W"]
    lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(graph)
    (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
    tile = replace(node.op, outputs=dict(zip(node.buffer_names(), node.outputs, strict=True)))
    serial = launched(tile, node.id)

    rng = np.random.default_rng(0)
    arrays = {"A": rng.standard_normal((3, 4, 4)).astype(np.float32), "S0": rng.standard_normal(4).astype(np.float32)}
    want = {"out": np.zeros((3, 4), np.float32), "W": 2 * arrays["A"]}
    state = arrays["S0"]
    for t in range(3):
        state = arrays["A"][t] @ state
        want["out"][t] = state
    (port,) = (tensor for tensor in node.outputs if tensor.name not in ("out", "W"))
    for kernel in (host_kernel(node), LoopOp(body=serial.loop_body)):
        shapes = {"out": (3, 4), "W": (3, 4, 4), port.name: tuple(dim.as_static() for dim in port.shape)}
        got = execute_loop_op_cpp(kernel, arrays, {name: shape for name, shape in shapes.items() if name in kernel.outputs})
        got = dict(zip(kernel.outputs, got if isinstance(got, tuple) else (got,), strict=True))
        for buffer, expected in want.items():
            np.testing.assert_allclose(np.asarray(got[buffer]), expected, rtol=1e-5, atol=1e-5, err_msg=buffer)


def test_a_running_sum_beside_a_store_stays_a_recurrence() -> None:
    """A running sum whose loop stores its state alone is a scan. One whose loop stores a value of the step too stays
    a recurrence: as a scan it would lose the launch once a step and the reduce schedules of its step's products."""
    inputs, outputs = {"x": (2, 4)}, {"neg": (2, 4), "out": (2, 4)}
    alone = _RUNNING_SUM.replace("    neg[a0, a1] = v0\n", "")
    for text, scan in ((_RUNNING_SUM, False), (alone, True)):
        body = expand_calls(parse_body(text))
        io = {"inputs": {n: Tensor(n, s) for n, s in inputs.items()}}
        io["outputs"] = {n: Tensor(n, s) for n, s in outputs.items() if f"{n}[" in text}
        tile = lift_loop_op(LoopOp(body=body, **io), body=body)
        assert (not tile.own_buffers, bool(_observers(tile)), bool(running_sums(body)[1])) == (scan, scan, scan)
