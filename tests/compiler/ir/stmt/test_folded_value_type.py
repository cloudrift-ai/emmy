"""A value that cancels to a whole number leaves a constant a kernel can be written with."""

from __future__ import annotations

import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Tensor
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline.passes.tile._fromloop import lift_loop_op
from tests.compiler.helpers import built_row, tile_program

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
