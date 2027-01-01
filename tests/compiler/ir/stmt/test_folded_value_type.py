"""A value that cancels to a whole number leaves a constant a kernel can be written with."""

from __future__ import annotations

from textwrap import indent

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from tests.compiler.helpers import built_row, requires_cuda, tile_program

CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")

# The copy of the step for the first cell takes the difference of one cell with itself: `x - x`.
_DIFFERENCE = """
for i in 0..64:
  for a in 0..4:
    for k in 0..4:
      {dtype} x = load X[i, k < 2 ? a : 0]
      {dtype} y = load X[i, 0]
      f32 z = load Z[i, k]
      d = x - y
      w = d * z
      e = exp(w)
      s <- add(s, e) over k
    O[i, a] = s
"""


@pytest.mark.parametrize("dtype", ["f32", "bf16", "i32"])
@pytest.mark.parametrize(
    "row",
    [{"WORK": "t64", "TILE": "", "REDUCE": "coop/v4"}, {"WORK": "t16x8", "TILE": "f1x8", "REDUCE": ""}],
    ids=["unrolled-sum", "tile"],
)
def test_a_kernel_with_the_difference_of_a_cell_with_itself_is_written(dtype: str, row: dict) -> None:
    """Nothing says a type for the zero it leaves: the normal form and the optimizer write a whole number bare."""
    body = parse_body(_DIFFERENCE.format(dtype=dtype))
    read, stored = {"X": Tensor("X", (64, 4), dtype), "Z": Tensor("Z", (64, 4))}, {"O": Tensor("O", (64, 4))}
    graph = tile_program(lift_loop_op(LoopOp(body=body, inputs=read, outputs=stored), body=body), read, stored)
    built_row(graph, {"FAST_MATH": "off", "RASTER": "", "STAGE": "", **row}, CTX)


# What reads the zero `d`, and what it computes: y is a float input, n an integer one.
_READS = {
    "exp": ("e = exp(d)\nr = e * y", lambda y, n: y),
    "divided": ("q = d + n\nr = q / 2", lambda y, n: n / 2),
    "divided-by": ("q = d + 1\nr = y / q", lambda y, n: y),
    "over-an-integer": ("q = d + 1\nr = q / n", lambda y, n: 1 / n),
    "compared": ("c = d < y\nr = where(c, y, n)", lambda y, n: np.where(y > 0, y, n)),
}


def _on_the_card(body: str, arrays: dict) -> np.ndarray:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    parsed = parse_body(body)
    read = {name: Tensor(name, array.shape, "i32" if name == "N" else "f32") for name, array in arrays.items() if f"load {name}[" in body}
    stored = {"O": Tensor("O", (64,))}
    graph = tile_program(lift_loop_op(LoopOp(body=parsed, inputs=read, outputs=stored), body=parsed), read, stored)
    return np.asarray(CudaBackend().run(built_row(graph, {}, CTX)[0], input_data={name: arrays[name] for name in read})[0].outputs["O"])


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize("reader", [*_READS, "summed"])
def test_a_folded_zero_reads_as_the_float_it_was(reader: str) -> None:
    """On the card every reader of `x - x` gives what it gives of a float zero: a `/` of integers is no whole quotient."""
    rng = np.random.default_rng(0)
    n = rng.integers(1, 9, 64).astype(np.int32)
    arrays = {"X": rng.standard_normal((64, 8)).astype(np.float32), "Y": rng.standard_normal(64).astype(np.float32), "N": n}
    if reader == "summed":
        text = "for i in 0..64:\n  for k in 0..8:\n    f32 x = load X[i, k]\n    {zero}\n    s <- add(s, d) over k\n  O[i] = s"
        expected = np.zeros(64, np.float32)
    else:
        steps, computed = _READS[reader]
        text = "for i in 0..64:\n  f32 x = load X[i, 0]\n  f32 y = load Y[i]\n  i32 n = load N[i]\n  {zero}\n"
        text += indent(steps, "  ") + "\n  O[i] = r"
        expected = computed(arrays["Y"], n).astype(np.float32)
    folded, as_float = (_on_the_card(text.format(zero=zero), arrays) for zero in ("d = x - x", "let f32 d = 0.0"))
    np.testing.assert_array_equal(folded, as_float)
    np.testing.assert_allclose(folded, expected, rtol=1e-6)
