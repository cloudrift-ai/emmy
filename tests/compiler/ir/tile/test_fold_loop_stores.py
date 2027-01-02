"""A store of a fold's loop that reads no running state is a map beside the fold.

A kernel's key does not say whether a fold and a store share a loop, so the two spellings of one computation have one
key, and a lookup of one finds the other. Each case here is the one-loop spelling. The lift reads it as the two-loop
spelling: the same schedules are offered from either, and a schedule builds the same kernel.
Every schedule offered goes through the binder, the materializer and, where it is installed, ptxas."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from textwrap import indent

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.pure.fold import Fold
from emmy.compiler.ir.stmt import Body, Loop, expand_calls, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._free_axes import stores_beside_folds
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op, running_sums
from emmy.compiler.pipeline.passes.tile._row import launched
from tests.compiler.helpers import built_row, host_kernel, key, offered_rows, one_kernel, recurrent, requires_cuda, told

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
    z = 0.5 * x
    v = select:
      x when k < i + 1
      z when true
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
for j in 0..8:
  for i in 0..4:
    for k in 0..16:
      f32 b = load B[k, j]
      f32 a = load A[i, k]
      p = b * a
      acc <- add(acc, p) over k
      W[i, j, k] = b
    Y[i, j] = acc
"""

# Two stores of one loop.
_TWO_STORES = """
for i in 0..4:
  for k in 0..16:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    v = 2 * x
    w = exp(v)
    Z[i, k] = w
    W[i, k] = v
  Y[i] = acc
"""

# A store under a loop of the round.
_NESTED_MAP = """
for i in 0..4:
  for k in 0..8:
    f32 x = load S[i, k]
    acc <- add(acc, x) over k
    for j in 0..16:
      f32 y = load A[j]
      v = x * y
      W[i, k, j] = v
  Y[i] = acc
"""

# A scan over a product, whose store reads every round: no tile of the product realizes it.
_PRODUCT_SCAN = """
for i in 0..4:
  for j in 0..8:
    for k in 0..16:
      f32 a = load A[i, k]
      f32 b = load B[k, j]
      p = a * b
      acc <- add(acc, p) over k
      C[i, j, k] = acc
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

# The same running sum of exp(x), read by sums over its steps, one for each row of B.
_SUMS_OF_RUNNING = (
    _RUNNING_SUM[: _RUNNING_SUM.index("for a0")]
    + """for a0 in 0..2:
  for b in 0..3:
    for a1 in 0..4:
      f32 y = load B[b, a1]
      v1 = call s_5b3ece1a9092[x](a1, a0)
      w = y * v1
      acc <- add(acc, w) over a1
    out[a0, b] = acc
"""
)

# name: (one-loop spelling, input shapes, output shapes, whether a store reads the running state)
CASES = {
    "plain": (_PLAIN, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "plain-k4096": (_PLAIN.replace("0..4", "0..64").replace("0..16", "0..4096"), {"S": (64, 4096)}, {"W": (64, 4096), "Y": (64,)}, False),
    "scan": (_SCAN, {"S": (4, 16)}, {"C": (4, 16), "Y": (4,)}, True),
    "mixed": (_MIXED, {"S": (4, 16)}, {"W": (4, 16), "C": (4, 16), "Y": (4,)}, True),
    "two-folds": (_TWO_FOLDS, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,), "Z": (4,)}, False),
    "masked": (_MASKED, {"S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "enclosing": (_ENCLOSING, {"B": (4,), "S": (4, 16)}, {"W": (4, 16), "Y": (4,)}, False),
    "contraction": (_CONTRACTION, {"A": (4, 16), "B": (16, 8)}, {"W": (4, 8, 16), "Y": (4, 8)}, False),
    "two-stores": (_TWO_STORES, {"S": (4, 16)}, {"W": (4, 16), "Z": (4, 16), "Y": (4,)}, False),
    "nested-map": (_NESTED_MAP, {"S": (4, 8), "A": (16,)}, {"W": (4, 8, 16), "Y": (4,)}, False),
    "product-scan": (_PRODUCT_SCAN, {"A": (4, 16), "B": (16, 8)}, {"C": (4, 8, 16)}, True),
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


# These offer hundreds of schedules: a few of them always, all of them in eight shares (minutes each) with ``-m sweep``.
_LARGE = ("contraction", "gdn-recurrence-join/a-load", "gdn-recurrence-join", "gdn-recurrence-join-shared-key", "gdn-recurrence-state-kv")
_WALKS = [
    *(pytest.param(name, slice(None), id=name) for name in CASES if name not in _LARGE),
    *(pytest.param(name, slice(None, None, 100), id=f"{name}-some") for name in _LARGE),
    *(pytest.param(name, slice(at, None, 8), id=f"{name}-{at}", marks=pytest.mark.sweep) for name in _LARGE for at in range(8)),
]


def _bodies(name: str) -> tuple[Body, Body]:
    """The case's kernel with one loop, and with each store that reads no running state in a loop of its own. The second
    is written out as the lift takes a kernel, under other names."""
    text, _, _, scan = CASES[name]
    one = expand_calls(parse_body(text))
    two = LoopOp(body=stores_beside_folds(one)).written_out().body
    assert told(one) == told(two), "two spellings of one computation"
    assert scan or len(list(two.iter_of_type(Loop))) > len(list(one.iter_of_type(Loop))), "the store stands in a loop apart"
    return one, two


def _spellings(name: str) -> tuple[Graph, Graph]:
    """Programs of the case's kernel lifted from its one-loop spelling and from its two-loop one."""
    _, inputs, outputs, _ = CASES[name]
    one, two = _bodies(name)
    return one_kernel(one, inputs, outputs), one_kernel(two, inputs, outputs)


def _tile(graph: Graph) -> TileOp:
    (tile,) = (node.op for node in graph.nodes.values() if isinstance(node.op, TileOp))
    return tile


def _observers(tile: TileOp) -> list[Fold]:
    """Every fold of the tile's tree with an observer."""
    pending, found = [tile.op], []
    while pending:
        fold = pending.pop()
        pending.extend(fold.operands)
        if fold.observe is not None and fold not in found:
            found.append(fold)
    return found


def _instructions(kernel: CudaOp) -> Counter:
    """How often the kernel's code holds each instruction, whatever its registers and labels are named. The order is
    left out: a value both loops read stands where the first of them is written."""
    lines = (line.partition("//")[0].strip() for line in kernel.kernel_source.splitlines())
    return Counter(re.sub(r"%\w+|\bk_\w+|\bL\d+", "_", line) for line in lines if line)


@pytest.mark.parametrize("name", list(CASES))
def test_both_spellings_have_one_key(name: str) -> None:
    """A stored kernel is found by its key, so a measured row of one spelling is evidence for the other."""
    one, two = _bodies(name)
    assert key(one) == key(two)


@pytest.mark.parametrize("name", list(CASES))
def test_a_store_that_reads_no_state_stands_beside_its_fold(name: str) -> None:
    """A fold's observer is a scan's stores alone, and the term lowers back to the computation it was lifted from."""
    text, _, _, scan = CASES[name]
    one, _ = _spellings(name)
    observed = _observers(_tile(one))
    assert len(observed) == scan
    for fold in observed:
        read = {dep for stmt in fold.observe.body for dep in stmt.deps()}
        assert read & set(fold.combine.results), "an observer reads the state"
    assert told(_tile(one).loop_body) == told(parse_body(text))


@pytest.mark.parametrize("name", list(CASES))
def test_both_spellings_are_offered_the_same_schedules(name: str) -> None:
    one, two = (offered_rows(graph, CTX) for graph in _spellings(name))
    assert {frozenset(row.items()) for row in one} == {frozenset(row.items()) for row in two}


@pytest.mark.parametrize("name, some", _WALKS)
def test_every_offered_schedule_builds_the_same_kernel_from_either_spelling(name: str, some: slice) -> None:
    """Every schedule offered goes through the binder, the materializer and ptxas, from each spelling."""
    one, two = _spellings(name)
    for row in offered_rows(one, CTX)[some]:
        _, kernel = built_row(one, row, CTX)
        assert _instructions(kernel) == _instructions(built_row(two, row, CTX)[1]), row


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("name", list(CASES))
def test_the_offered_schedules_give_the_two_loop_answers_on_the_gpu(name: str) -> None:
    """About 40 of the schedules offered, spread evenly, give on the card what the host runner gives."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    _, inputs, outputs, _ = CASES[name]
    one, two = _spellings(name)
    rng = np.random.default_rng(0)
    data = {buffer: rng.standard_normal(shape).astype(np.float32) for buffer, shape in inputs.items()}
    kernel = LoopOp(body=_tile(two).loop_body)
    expected = execute_loop_op_cpp(kernel, data, outputs)
    expected = dict(zip(kernel.outputs, expected if isinstance(expected, tuple) else (expected,), strict=True))
    rows = offered_rows(one, CTX)
    for row in rows[:: max(1, len(rows) // 40)]:
        result, _ = CudaBackend().run(built_row(one, row, CTX)[0], input_data=data)
        for buffer, want in expected.items():
            np.testing.assert_allclose(np.asarray(result.outputs[buffer]), want, rtol=1e-4, atol=1e-4, err_msg=f"{buffer} under {row}")


# A row walked by threads that meet at a barrier between the reduction and the store: the store's loop waits on the
# barrier, so the two loops stay apart.
_APART_AT_A_BARRIER = ("plain-k4096",)


@pytest.mark.parametrize("name", [name for name in CASES if name not in (*_LARGE, *_APART_AT_A_BARRIER)])
def test_the_default_kernel_walks_the_row_once_from_either_spelling(name: str) -> None:
    """The lift leaves the store in a loop of its own. Where the schedule gives both loops to one thread, the default
    pick still loads each cell once, as the one-loop spelling does."""
    from emmy.compiler.ir.kernel import KernelOp
    from emmy.compiler.ir.stmt import Load
    from emmy.compiler.pipeline import TILE_LOWERING

    loads = len(list(expand_calls(parse_body(CASES[name][0])).iter_of_type(Load)))
    for graph in _spellings(name):
        built = Pipeline.build([*TILE_LOWERING, "lowering/materialize"]).run(graph, ctx=CTX)
        (kernel,) = (node.op for node in built.nodes.values() if isinstance(node.op, KernelOp))
        assert len(list(kernel.body.iter_of_type(Load))) == loads, kernel.body


def test_a_loop_that_loads_back_what_it_stored_stays_whole() -> None:
    """The rounds of a loop that stores a cell and loads it a round later keep their order: the store is a recurrence
    through memory. The same store in a loop over the cells of one step reads what another loop's round stored."""
    along = parse_body(_STEPPED.format(outer="r", folded="t"))
    assert along.loops[-1].reads_back
    assert stores_beside_folds(along) == along
    across = parse_body(_STEPPED.format(outer="t", folded="r"))
    assert not across.loops[-1].reads_back
    apart = stores_beside_folds(across)
    assert [(len(loop.body.writes), len(loop.body.accums)) for loop in apart.loops[1:]] == [(0, 1), (1, 0)]


_STEPPED = """
for {outer} in 0..4:
  for {folded} in 0..4:
    f32 old = load S[t, r]
    f32 x = load A[t, r]
    new = old * x
    S[t + 1, r] = new
    acc <- add(acc, new) over {folded}
  Y[{outer}] = acc
"""


_CHAIN = """
for r in 0..4:
  f32 seed = load Z[r]
  S[0, r] = seed
  for t in 0..8:
    f32 old = load S[t, r]
    f32 x = load A[t, r]
    new = old * x
    S[t + 1, r] = new
{sums}
  Y[r] = acc
"""


def _chain_values(body: Body) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in {"Z": (4,), "A": (8, 4), "B": (4, 8)}.items()}
    return execute_loop_op_cpp(LoopOp(body=body), {n: data[n] for n in LoopOp(body=body).inputs}, {"S": (9, 4), "Y": (4,)})


def test_a_recurrence_leaves_a_sum_it_shares_nothing_with() -> None:
    """A chain of steps and a sum over as many values share a loop where fusion or a cut leaves them one. Neither loads
    what the other stores, so each has a loop of its own, the kernel lifts, and it computes what it did."""
    body = parse_body(_CHAIN.format(sums="    f32 y = load B[r, t]\n    acc <- add(acc, y) over t"))
    apart = stores_beside_folds(body)
    steps = [loop for loop in apart.iter_of_type(Loop) if loop.axis.name == "t"]
    assert [(len(loop.body.writes), len(loop.body.accums)) for loop in steps] == [(0, 1), (1, 0)]
    for got, want in zip(_chain_values(apart), _chain_values(body), strict=True):
        np.testing.assert_array_equal(got, want)
    one_kernel(body, {"Z": (4,), "A": (8, 4), "B": (4, 8)}, {"S": (9, 4), "Y": (4,)})


def test_a_recurrence_keeps_a_sum_that_loads_its_state() -> None:
    """Two sums beside a chain, one of them over the state the chain stores: ahead of the steps that sum would read
    cells nothing has stored yet, so the loop stays whole."""
    sums = "    f32 y = load B[r, t]\n    side <- add(side, y) over t\n    total <- add(total, old) over t"
    body = parse_body(_CHAIN.format(sums=sums).replace("  Y[r] = acc", "  acc = side + total\n  Y[r] = acc"))
    assert stores_beside_folds(body) == body


@pytest.mark.parametrize(
    "store",
    ["v = n * x\nW[i, k] = v", "W[i, n] = x", "if n < 8:\n  W[i, k] = x", "y = load T[n]\nW[i, k] = y"],
    ids=["value", "index", "guard", "gather"],
)
def test_a_store_that_reads_the_state_stays_with_its_fold(store: str) -> None:
    """The state is read by the stored value, by the cell, by the guard or by a load ahead of the store."""
    loop = "for i in 0..4:\n  for k in 0..16:\n    i32 x = load S[i, k]\n    n <- add(n, x) over k\n"
    body = parse_body(loop + indent(store, "    ") + "\n  Y[i] = n")
    assert stores_beside_folds(body) == body


def test_a_scan_under_a_fold_is_refused() -> None:
    """A store inside a nested fold's loop reads that fold's state: the outer fold's round holds no cell of it."""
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
    with pytest.raises(ValueError, match="may only observe the carried state"):
        lift_loop_op(LoopOp(body=body), body=body)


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
    a recurrence: a scan's observer reads the state alone."""
    inputs, outputs = {"x": (2, 4)}, {"neg": (2, 4), "out": (2, 4)}
    alone = _RUNNING_SUM.replace("    neg[a0, a1] = v0\n", "")
    for text, scan in ((_RUNNING_SUM, False), (alone, True)):
        body = expand_calls(parse_body(text))
        io = {"inputs": {n: Tensor(n, s) for n, s in inputs.items()}}
        io["outputs"] = {n: Tensor(n, s) for n, s in outputs.items() if f"{n}[" in text}
        tile = lift_loop_op(LoopOp(body=body, **io), body=body)
        assert (not tile.own_buffers, bool(_observers(tile)), bool(running_sums(body)[1])) == (scan, scan, scan)


def test_a_running_sum_another_sum_reads_stays_a_recurrence() -> None:
    """A reduction adds up values of its own step and reads no running state of its loop, so a running sum that another
    sum reads stays a chain of steps. The kernel lifts and computes what the body says."""
    body = parse_body(_SUMS_OF_RUNNING)
    assert not running_sums(body)[1]
    shapes = {"x": (2, 4), "B": (3, 4)}
    tile = _tile(one_kernel(body, shapes, {"out": (2, 3)}))
    (own,) = tile.own_buffers
    kernel = LoopOp(body=tile.loop_body)
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in shapes.items()}
    stored = {"out": (2, 3), own: (5, 2)}
    got = execute_loop_op_cpp(kernel, data, {name: stored[name] for name in kernel.outputs})
    got = dict(zip(kernel.outputs, got, strict=True))["out"]
    np.testing.assert_allclose(got, np.cumsum(np.exp(data["x"]), axis=1) @ data["B"].T, rtol=1e-5)


def test_a_value_is_stored_along_the_axis_another_output_sums_over() -> None:
    """One output repeats a value along an axis the value does not read, the other is a maximum over that axis: the
    store has a loop of its own beside the reduction's, and the kernel stores what its body says."""
    body = parse_body(
        """
        for a in 0..2:
          for b in 0..4:
            for d in 0..8:
              f32 x = load X[a, b]
              A[a, b, d] = x
        for a in 0..2:
          for b in 0..4:
            for d in 0..8:
              f32 y = load Y[a, b, d]
              m <- maximum(m, y) over d
            B[a, b] = m
        """
    )
    inputs, outputs = {"X": (2, 4), "Y": (2, 4, 8)}, {"A": (2, 4, 8), "B": (2, 4)}
    kernel = LoopOp(body=_tile(one_kernel(body, inputs, outputs)).loop_body)
    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in inputs.items()}
    got = dict(zip(kernel.outputs, execute_loop_op_cpp(kernel, data, outputs), strict=True))
    np.testing.assert_array_equal(got["A"], np.broadcast_to(data["X"][..., None], (2, 4, 8)))
    np.testing.assert_array_equal(got["B"], data["Y"].max(axis=2))
