"""Two spellings of one kernel lift to one tile.

The order of the loops and of the statements a kernel is written in is not information: the key follows neither, and
Tile IR is to be a function of what the kernel computes (the IR ``ARCHITECTURE.md``, "The boundary between Loop IR and
Tile IR"). The lift reads the grid off the first store, so loops in another order already give the same tile. Two
reductions and the operands of a product in another order do not yet, and that test is a strict expected failure.
"""

from __future__ import annotations

import pytest

from emmy import emmy_ir
from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.tensor import Tensor

_LIMIT = 2_000_000


def _tile(body: str, inputs: dict[str, tuple[int, ...]], shape: tuple[int, ...]):
    graph = Graph()
    for name, extents in inputs.items():
        graph.add_node(InputOp(), [], Tensor(name, extents, dtype=F32), node_id=name)
    graph.add_node(LoopOp(body=parse_body(body)), list(inputs), outputs=[Tensor("out", shape, dtype=F32)], node_id="out")
    graph.inputs, graph.outputs = list(inputs), ["out"]
    graph = Pipeline.build(["tile/lift"]).run(graph)
    return graph.nodes["out"].op.with_io(graph, graph.nodes["out"])


def _one_tile(one: str, other: str, inputs: dict[str, tuple[int, ...]], shape: tuple[int, ...]) -> bool:
    assert emmy_ir.fingerprint(parse_body(one), _LIMIT, True) == emmy_ir.fingerprint(parse_body(other), _LIMIT, True), "one key"
    return _tile(one, inputs, shape).identity_key() == _tile(other, inputs, shape).identity_key()


def test_loops_in_another_order_lift_to_one_tile() -> None:
    rows_outside = """
    for i in 0..32:
        f32 a = load x[i]
        e = exp(a)
        for k in 0..64:
            f32 b = load w[k]
            t = tanh(b)
            y = e * t
            out[i, k] = y
    """
    columns_outside = """
    for k in 0..64:
        f32 b = load w[k]
        t = tanh(b)
        for i in 0..32:
            f32 a = load x[i]
            e = exp(a)
            y = e * t
            out[i, k] = y
    """
    assert _one_tile(rows_outside, columns_outside, {"x": (32,), "w": (64,)}, (32, 64))


@pytest.mark.xfail(strict=True, reason="the tile's identity numbers its values in the order a product names its operands")
def test_reductions_and_operands_in_another_order_lift_to_one_tile() -> None:
    sum_first = """
    for i in 0..32:
        for k in 0..64:
            f32 a = load x[i, k]
            f32 b = load w[i, k]
            p = a * b
            s <- add(s, p) over k
            m <- maximum(m, a) over k
        y = s * m
        out[i] = y
    """
    maximum_first = """
    for i in 0..32:
        for k in 0..64:
            f32 b = load w[i, k]
            f32 a = load x[i, k]
            m <- maximum(m, a) over k
            p = b * a
            s <- add(s, p) over k
        y = m * s
        out[i] = y
    """
    assert _one_tile(sum_first, maximum_first, {"x": (32, 64), "w": (32, 64)}, (32,))
