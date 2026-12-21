"""A fold over several nested loops is one reduction, over the flat coordinate of their product.

The normal form may cut a loop into the loops of its digits, and the fold over it into one fold over all of them. The
lift reads the digits back as one coordinate: each case is a computation spelled over digit loops and over the one loop,
and both lift to one term, so the digits decide neither the kernel nor what its sites offer. An index that reads every
digit reads the coordinate, and one that reads a part of them reads its quotient or remainder."""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.graph import Tensor
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.loop.runner import execute_loop_op_cpp
from emmy.compiler.ir.stmt import expand_calls, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op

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
    """The digit loops lift to the term of the one loop, and both compute what the digit loops spell."""
    digits, flat, inputs, answer = CASES[name]
    want = answer(**inputs)
    tile, one = _lifted(digits, inputs, want), _lifted(flat, inputs, want)
    assert tile.loop_body.identity() == one.loop_body.identity()
    assert sorted(axis.extent.as_static() for axis in tile.axes) == sorted(axis.extent.as_static() for axis in one.axes)
    shapes = {buffer: array.shape for buffer, array in want.items()}
    for body in (expand_calls(parse_body(digits)), tile.loop_body):
        got = execute_loop_op_cpp(LoopOp(body=body, inputs=tile.inputs, outputs=tile.outputs), inputs, shapes)
        for (buffer, expected), array in zip(want.items(), got if isinstance(got, tuple) else (got,), strict=True):
            np.testing.assert_allclose(array, expected, rtol=1e-5, atol=1e-5, err_msg=buffer)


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
