"""The free axes of a kernel are the coordinates its output shares with an operand.

The normal form may cut a loop into the loops of its digits as soon as one operand reads a digit alone. Each case is a
computation spelled over digit loops and over the one loop. Both lift to one kernel, so where the coordinate was cut
decides neither the kernel's axes nor what its sites offer."""

from __future__ import annotations

import re
from collections import Counter
from textwrap import dedent

import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline.passes.tile._row import lift_kernel
from tests.compiler.helpers import built_row, key, offered_rows, same_computation, tile_program

CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")

# A packed weight reads its channel whole, its block scale the high digit and its shift the low one: one operand.
_PACKED = (
    """
    for i in 0..32:
      for h in 0..8:
        for n in 0..16:
          for k in 0..64:
            f32 x = load X[i, k]
            f32 w = load W[16 * h + n, k]
            f32 s = load S[h]
            f32 t = load T[n]
            a = w * s
            b = a + t
            c = x * b
            acc <- add(acc, c) over k
          Y[i, 16 * h + n] = acc
    """,
    """
    for i in 0..32:
      for n in 0..128:
        for k in 0..64:
          f32 x = load X[i, k]
          f32 w = load W[n, k]
          f32 s = load S[n / 16]
          f32 t = load T[n % 16]
          a = w * s
          b = a + t
          c = x * b
          acc <- add(acc, c) over k
        Y[i, n] = acc
    """,
    {"X": (32, 64), "W": (128, 64), "S": (8,), "T": (16,)},
    {"Y": (32, 128)},
    [32, 128],
)
# The scores of one row's attention, spelled over a key-value head's group and row, and per query head: the query and the
# output hold the head whole, the keys its group. Read as one axis, the head is a batch axis both operands read, and the
# query's side keeps no free axis of its own for a tile to be laid over, so the axes are the group and the row.
_PER_HEAD = (
    """
    for g in 0..4:
      for r in 0..6:
        for t in 0..128:
          for d in 0..64:
            f32 q = load Q[6 * g + r, d]
            f32 k = load K[t, g, d]
            v = q * k
            acc <- add(acc, v) over d
          Y[6 * g + r, t] = acc
    """,
    """
    for h in 0..24:
      for t in 0..128:
        for d in 0..64:
          f32 q = load Q[h, d]
          f32 k = load K[t, h / 6, d]
          v = q * k
          acc <- add(acc, v) over d
        Y[h, t] = acc
    """,
    {"Q": (24, 64), "K": (128, 4, 64)},
    {"Y": (24, 128)},
    [4, 6, 128],
)
# A value of the row stands between the two loops, and the output holds both digits as one coordinate.
_BETWEEN = (
    """
    for a in 0..3:
      f32 m = load M[a]
      for b in 0..6:
        for n in 0..64:
          for k in 0..64:
            f32 x = load X[6 * a + b, k]
            f32 w = load W[k, n]
            v = x * w
            acc <- add(acc, v) over k
          y = acc + m
          Y[6 * a + b, n] = y
    """,
    """
    for f in 0..18:
      for n in 0..64:
        for k in 0..64:
          f32 x = load X[f, k]
          f32 w = load W[k, n]
          v = x * w
          acc <- add(acc, v) over k
        f32 m = load M[f / 6]
        y = acc + m
        Y[f, n] = y
    """,
    {"X": (18, 64), "W": (64, 64), "M": (3,)},
    {"Y": (18, 64)},
    [18, 64],
)
# A row laid over the rows of a narrower buffer: the high digit's share stands outside the quotient.
_RESHAPED = (
    """
    for a in 0..4:
      for b in 0..15:
        for n in 0..64:
          for k in 0..256:
            f32 x = load X[(256 * b + k) / 15 + 256 * a, (256 * b + k) % 15]
            f32 w = load W[k, n]
            v = x * w
            acc <- add(acc, v) over k
          Y[15 * a + b, n] = acc
    """,
    """
    for f in 0..60:
      for n in 0..64:
        for k in 0..256:
          f32 x = load X[(256 * f + k) / 15, (256 * f + k) % 15]
          f32 w = load W[k, n]
          v = x * w
          acc <- add(acc, v) over k
        Y[f, n] = acc
    """,
    {"X": (1024, 15), "W": (256, 64)},
    {"Y": (60, 64)},
    [60, 64],
)
# No operand holds the coordinate whole: the rows and the columns of a product stored flat are an axis each.
_STORED_FLAT = (
    """
    for h in 0..32:
      for n in 0..64:
        for k in 0..64:
          f32 x = load X[h, k]
          f32 w = load W[k, n]
          v = x * w
          acc <- add(acc, v) over k
        Y[64 * h + n] = acc
    """,
    """
    for f in 0..2048:
      for k in 0..64:
        f32 x = load X[f / 64, k]
        f32 w = load W[k, f % 64]
        v = x * w
        acc <- add(acc, v) over k
      Y[f] = acc
    """,
    {"X": (32, 64), "W": (64, 64)},
    {"Y": (2048,)},
    [32, 64],
)
CASES = {
    "packed-weight": _PACKED,
    "one-row-attention": _PER_HEAD,
    "value-between": _BETWEEN,
    "reshaped-rows": _RESHAPED,
    "stored-flat": _STORED_FLAT,
}


def _buffers(shapes: dict) -> dict[str, Tensor]:
    return {name: Tensor(name, shape) for name, shape in shapes.items()}


def _kernel(text: str, inputs: dict, outputs: dict) -> TileOp:
    return lift_kernel(LoopOp(body=parse_body(dedent(text)), inputs=_buffers(inputs), outputs=_buffers(outputs)))


@pytest.mark.parametrize("case", CASES)
def test_digit_loops_and_the_whole_loop_are_one_kernel(case: str) -> None:
    digits, whole, inputs, outputs, axes = CASES[case]
    kernels = [_kernel(text, inputs, outputs) for text in (digits, whole)]
    assert [[axis.extent.as_static() for axis in kernel.place.free] for kernel in kernels] == [axes, axes]
    digits_body, whole_body = (kernel.stored_body for kernel in kernels)
    assert same_computation(digits_body, whole_body) and key(digits_body) == key(whole_body)


def _work(kernel) -> tuple:
    """The launch of a built kernel and how often its code spells each instruction that is no arithmetic of an index."""
    codes = (line.split()[0] for line in kernel.kernel_source.splitlines() if line.strip() and not line.lstrip().startswith("//"))
    return kernel.grid, kernel.block, Counter(code for code in codes if code[:3] in ("ld.", "st.") or not re.search(r"\.[sub]\d+$", code))


# Each kernel offers hundreds of schedules: a few always, all of them in eight shares (minutes each) with ``-m sweep``.
_WALKS = [
    *(pytest.param(case, slice(None, None, 400), id=case) for case in CASES),
    *(pytest.param(case, slice(at, None, 8), id=f"{case}-{at}", marks=pytest.mark.sweep) for case in CASES for at in range(8)),
]


@pytest.mark.parametrize("case, some", _WALKS)
def test_digit_loops_and_the_whole_loop_are_offered_the_same_schedules(case: str, some: slice) -> None:
    """Every schedule of one spelling is one of the other, and builds the same work from both: the names and the arithmetic
    of an index are each body's own."""
    digits, whole, inputs, outputs, _ = CASES[case]
    graphs = [tile_program(_kernel(text, inputs, outputs), _buffers(inputs), _buffers(outputs)) for text in (digits, whole)]
    offers = [offered_rows(graph, CTX) for graph in graphs]
    assert offers[0] == offers[1]
    for row in offers[0][some]:
        built = [built_row(graph, row, CTX)[1] for graph in graphs]
        assert _work(built[0]) == _work(built[1]), row


def test_an_output_of_two_coordinates_keeps_two_axes() -> None:
    """A grouped attention stores its group and its row apart, so each is an axis, though the query reads the head whole."""
    digits, _, inputs, _, _ = _PER_HEAD
    kernel = _kernel(digits.replace("Y[6 * g + r, t]", "Y[g, r, t]"), inputs, {"Y": (4, 6, 128)})
    assert [axis.extent.as_static() for axis in kernel.place.free] == [4, 6, 128]
