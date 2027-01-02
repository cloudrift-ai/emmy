"""A fold over several nested loops is one reduction, over the flat coordinate of their product.

The normal form may cut a loop into the loops of its digits, and the fold over it into one fold over all of them. The
lift reads the digits back as one coordinate: each case is a computation spelled over digit loops and over the one loop,
and both lift to one term, so the digits decide neither the kernel nor what its sites offer. An index that reads every
digit reads the coordinate, and one that reads a part of them reads its quotient or remainder."""

from __future__ import annotations

from dataclasses import replace
from textwrap import dedent, indent

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import expand_calls, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from emmy.compiler.pipeline.passes.tile._row import launched
from tests.compiler.helpers import built_row, host_kernel, key, offered_rows, one_kernel, recurrent, requires_cuda, told

CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")

_RNG = np.random.default_rng(0)


def _random(*shape: int) -> np.ndarray:
    return _RNG.standard_normal(shape).astype(np.float32)


# No operand reads the low digit: a loop of its trips all the same.
_ONE_DIGIT_READ = (
    """
    for i in 0..4:
      for a in 0..2:
        for b in 0..3 seed=false:
          f32 x = load X[i, a]
          acc <- add(acc, x) over a, b
      Y[i] = acc
    """,
    """
    for i in 0..4:
      for h in 0..6:
        f32 x = load X[i, h / 3]
        acc <- add(acc, x) over h
      Y[i] = acc
    """,
    {"X": _random(4, 2)},
    lambda X: {"Y": 3 * X.sum(1)},
)
# One operand reads both digits as one coordinate, the other each digit at a place of its own (a packed weight). The
# fold may name its loops in any order.
_TWO_DIGITS = (
    """
    for i in 0..4:
      for j in 0..8:
        for a in 0..2:
          for b in 0..16 seed=false:
            f32 x = load A[i, 16 * a + b]
            f32 w = load W[a, b, j]
            v = x * w
            acc <- add(acc, v) over b, a
        Y[i, j] = acc
    """,
    """
    for i in 0..4:
      for j in 0..8:
        for k in 0..32:
          f32 x = load A[i, k]
          f32 w = load W[k / 16, k % 16, j]
          v = x * w
          acc <- add(acc, v) over k
        Y[i, j] = acc
    """,
    {"A": _random(4, 32), "W": _random(2, 16, 8)},
    lambda A, W: {"Y": A @ W.reshape(32, 8)},
)
# Three digits, read together, two together and one alone, and a load between the loops.
_THREE_DIGITS = (
    """
    for i in 0..4:
      for j in 0..8:
        for a in 0..4:
          f32 s = load S[a, j]
          for b in 0..4 seed=false:
            for c in 0..2 seed=false:
              f32 x = load A[i, 8 * a + 2 * b + c]
              f32 w = load W[4 * a + b, j]
              f32 t = load T[c]
              v = x * w
              u = v * t
              y = u * s
              acc <- add(acc, y) over a, b, c
        Y[i, j] = acc
    """,
    """
    for i in 0..4:
      for j in 0..8:
        for k in 0..32:
          f32 s = load S[k / 8, j]
          f32 x = load A[i, k]
          f32 w = load W[k / 2, j]
          f32 t = load T[k % 2]
          v = x * w
          u = v * t
          y = u * s
          acc <- add(acc, y) over k
        Y[i, j] = acc
    """,
    {"A": _random(4, 32), "W": _random(16, 8), "T": _random(2), "S": _random(4, 8)},
    lambda A, W, T, S: {"Y": np.einsum("iabc,abj,c,aj->ij", A.reshape(4, 4, 4, 2), W.reshape(4, 4, 8), T, S)},
)
# Two folds over the same loops, a store of the round and a store of the running sum: the rounds keep their order.
_OBSERVED = (
    """
    for i in 0..4:
      for a in 0..2:
        for b in 0..8 seed=false:
          f32 x = load X[i, 8 * a + b]
          sum <- add(sum, x) over a, b
          top <- maximum(top, x) over a, b
          v = 2.0 * x
          W[i, a, b] = v
          C[i, a, b] = sum
      Y[i] = sum
      Z[i] = top
    """,
    """
    for i in 0..4:
      for k in 0..16:
        f32 x = load X[i, k]
        sum <- add(sum, x) over k
        top <- maximum(top, x) over k
        v = 2.0 * x
        W[i, k / 8, k % 8] = v
        C[i, k / 8, k % 8] = sum
      Y[i] = sum
      Z[i] = top
    """,
    {"X": _random(4, 16)},
    lambda X: {"W": 2 * X.reshape(4, 2, 8), "C": X.cumsum(1).reshape(4, 2, 8), "Y": X.sum(1), "Z": X.max(1)},
)
# The loop of the high digit holds more than the fold: a store, a fold over that digit alone, a fold with low digits of
# its own, and a value two of them read.
_SHARED_HIGH_DIGIT = (
    """
    for i in 0..4:
      for a in 0..2:
        f32 x = load X[i, a]
        v = exp(x)
        O[i, a] = v
        part <- add(part, v) over a
        for b in 0..3 seed=false:
          f32 z = load Z[3 * a + b]
          t = v * z
          acc <- add(acc, t) over a, b
        for c in 0..5 seed=false:
          f32 w = load W[a, c]
          best <- maximum(best, w) over a, c
      Y[i] = acc
      P[i] = part
      M[i] = best
    """,
    """
    for i in 0..4:
      for a in 0..2:
        f32 x = load X[i, a]
        v = exp(x)
        O[i, a] = v
        part <- add(part, v) over a
      for h in 0..6:
        f32 y = load X[i, h / 3]
        u = exp(y)
        f32 z = load Z[h]
        t = u * z
        acc <- add(acc, t) over h
      for g in 0..10:
        f32 w = load W[g / 5, g % 5]
        best <- maximum(best, w) over g
      Y[i] = acc
      P[i] = part
      M[i] = best
    """,
    {"X": _random(4, 2), "Z": _random(6), "W": _random(2, 5)},
    lambda X, Z, W: {
        "O": np.exp(X),
        "Y": np.exp(X) @ Z.reshape(2, 3).sum(1),
        "P": np.exp(X).sum(1),
        "M": np.full(4, W.max()),
    },
)
CASES = {
    "one-digit-read": _ONE_DIGIT_READ,
    "two-digits": _TWO_DIGITS,
    "three-digits": _THREE_DIGITS,
    "observed": _OBSERVED,
    "shared-high-digit": _SHARED_HIGH_DIGIT,
}


def _lifted(text: str, inputs: dict, outputs: dict) -> TileOp:
    body = expand_calls(parse_body(text))
    io = {
        side: {name: Tensor(name, array.shape) for name, array in arrays.items()}
        for side, arrays in (("inputs", inputs), ("outputs", outputs))
    }
    return lift_loop_op(LoopOp(body=body, **io), body=body)


@pytest.mark.parametrize("name", list(CASES))
def test_a_fold_over_digit_loops_lifts_as_the_fold_over_their_coordinate(name: str) -> None:
    """The digit loops and the one loop lift to kernels of one key, and both compute what the digit loops spell."""
    digits, flat, inputs, answer = CASES[name]
    want = answer(**inputs)
    tile, one = _lifted(digits, inputs, want), _lifted(flat, inputs, want)
    assert key(tile.loop_body) == key(one.loop_body)
    assert sorted(axis.extent.as_static() for axis in tile.axes) == sorted(axis.extent.as_static() for axis in one.axes)
    shapes = {buffer: array.shape for buffer, array in want.items()}
    for body in (expand_calls(parse_body(digits)), tile.loop_body):
        kernel = LoopOp(body=body, inputs=tile.inputs, outputs=tile.outputs)
        got = execute_loop_op_cpp(kernel, inputs, shapes)
        for buffer, array in zip(kernel.outputs, got if isinstance(got, tuple) else (got,), strict=True):
            np.testing.assert_allclose(array, want[buffer], rtol=1e-5, atol=1e-5, err_msg=buffer)


def _program(name: str) -> tuple[Graph, dict, dict]:
    """A program of the one kernel the case's digit loops lift to, its inputs and its answers."""
    digits, _, inputs, answer = CASES[name]
    want = answer(**inputs)
    shapes = ({buffer: array.shape for buffer, array in arrays.items()} for arrays in (inputs, want))
    return one_kernel(expand_calls(parse_body(digits)), *shapes), inputs, want


# A product offers hundreds of schedules: a few of them always, all of them (minutes) with ``-m sweep``.
_LARGE = ("two-digits", "three-digits")
_WALKS = [
    *(pytest.param(name, slice(None), id=name) for name in CASES if name not in _LARGE),
    *(pytest.param(name, slice(None, None, 20), id=f"{name}-some") for name in _LARGE),
    *(pytest.param(name, slice(None), id=name, marks=pytest.mark.sweep) for name in _LARGE),
]


@pytest.mark.parametrize("name, some", _WALKS)
def test_the_offered_schedules_build(name: str, some: slice) -> None:
    """Every schedule the kernel's sites offer lowers, and ptxas assembles it where it is installed."""
    graph, _, _ = _program(name)
    for row in offered_rows(graph, CTX)[some]:
        built_row(graph, row, CTX)


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("name", list(CASES))
def test_the_offered_schedules_give_the_answers_on_the_gpu(name: str) -> None:
    """About 40 of the schedules the kernel's sites offer, spread evenly, compute what the digit loops spell."""
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    graph, inputs, want = _program(name)
    rows = offered_rows(graph, CTX)
    for row in rows[:: max(1, len(rows) // 40)]:
        result, _ = CudaBackend().run(built_row(graph, row, CTX)[0], input_data=inputs)
        for buffer, expected in want.items():
            np.testing.assert_allclose(np.asarray(result.outputs[buffer]), expected, rtol=1e-4, atol=1e-4, err_msg=f"{buffer} under {row}")


def _recurrence(sum_: str) -> Graph:
    """The graph of ``S[t] = A[t] @ S[t - 1] + B[t]`` from ``S0``, the sum of its step spelled ``sum_``."""
    step = f"""
        for t in 0..3:
          for r in 0..6:
{indent(dedent(sum_), " " * 12)}
            f32 b = load B[t, r]
            n = add(acc, b)
            S[t, r] = n
            out[t, r] = n
    """
    graph = Graph()
    for name, shape in (("A", (3, 6, 2, 3)), ("B", (3, 6)), ("S0", (6,))):
        graph.add_node(InputOp(), [], Tensor(name, shape), node_id=name)
    graph.add_node(LoopOp(body=recurrent(step, {"S": "S0"})), ["A", "B", "S0"], outputs=[Tensor("out", (3, 6))], node_id="out")
    graph.inputs, graph.outputs = ["A", "B", "S0"], ["out"]
    return graph


def test_the_step_of_a_recurrence_folds_over_digit_loops() -> None:
    """A storing kernel is peeled as its steps in one launch, and as one step for a launch each. The fold of the step is
    one over its flat coordinate either way, and both compute the recurrence."""
    digits = """
        for a in 0..2:
          for b in 0..3 seed=false:
            f32 x = load A[t, r, a, b]
            f32 s = load S[t - 1, 3*a + b]
            p = multiply(x, s)
            acc <- add(acc, p) over a, b
    """
    flat = """
        for h in 0..6:
          f32 x = load A[t, r, h / 3, h % 3]
          f32 s = load S[t - 1, h]
          p = multiply(x, s)
          acc <- add(acc, p) over h
    """
    rng = np.random.default_rng(0)
    arrays = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in (("A", (3, 6, 2, 3)), ("B", (3, 6)), ("S0", (6,)))}
    want, state = np.zeros((3, 6), np.float32), arrays["S0"]
    for t in range(3):
        want[t] = state = arrays["A"][t].reshape(6, 6) @ state + arrays["B"][t]
    keys = []
    for spelling in (digits, flat):
        lifted = Pipeline.build(["tile/lift"], select=["lift"]).run(_recurrence(spelling))
        (node,) = (node for node in lifted.nodes.values() if isinstance(node.op, TileOp))
        tile = replace(node.op, outputs=dict(zip(node.buffer_names(), node.outputs, strict=True)))
        serial = launched(tile, node.id)
        # The state's buffer is named by the subroutine as it was written, so the kernels are compared with no
        # name: by what each stores, run over every cell, as a kernel that loads a cell it stores has no key at a free trip.
        keys.append((told(tile.loop_body, named=False), told(serial.loop_body, named=False)))
        shapes = {tensor.name: tuple(dim.as_static() for dim in tensor.shape) for tensor in node.outputs}
        for kernel in (host_kernel(node), LoopOp(body=serial.loop_body)):
            got = execute_loop_op_cpp(kernel, arrays, {name: shape for name, shape in shapes.items() if name in kernel.outputs})
            got = dict(zip(kernel.outputs, got if isinstance(got, tuple) else (got,), strict=True))
            np.testing.assert_allclose(np.asarray(got["out"]), want, rtol=1e-5, atol=1e-5)
    assert keys[0] == keys[1]


@pytest.mark.parametrize("more", ["O[i, a] = acc", "acc <- add(acc, y) over a"], ids=["read", "updated"])
def test_a_fold_is_read_and_updated_in_its_own_loops_alone(more: str) -> None:
    """A store of the high digit's loop that reads the fold's state reads a part of the sum, and an update there runs in
    some rounds of the product alone."""
    body = parse_body(
        f"""
        for i in 0..4:
          for a in 0..2:
            f32 y = load Y[a]
            for b in 0..3 seed=false:
              f32 x = load X[i, a, b]
              acc <- add(acc, x) over a, b
            {more}
          Z[i] = acc
        """
    )
    with pytest.raises(ValueError, match="read or updated apart"):
        lift_loop_op(LoopOp(body=body), body=body)
