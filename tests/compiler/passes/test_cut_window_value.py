"""A value read through a window is a seam: the cut computes each cell of it once.

A window reads a value at a sum of two loops, ``x[i + w]``, and the sum takes one number at several pairs of trips. So
the value has one coordinate where the loops around it say two, and a kernel that computes it where it is read
computes it once per tap. The cut's reading makes it a subroutine over the cells the window reaches, and a piece
stores it once per cell.
"""

from __future__ import annotations

import numpy as np
import pytest

from emmy.compiler.dtype import F32
from emmy.compiler.graph import Graph
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import Load, parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import Pipeline
from emmy.compiler.pipeline.passes.tile._subroutine import cuttable_seams, realize
from emmy.compiler.tensor import Tensor

_INPUTS = {"x": (64,), "k": (3,)}
_WINDOW = """
for i in 0..62:
    for w in 0..3:
        f32 a = load x[i + w]
        fa = exp(a)
        f32 c = load k[w]
        t = fa * c
        s <- add(s, t) over w
    out[i] = s
"""


def _program(kernels: dict[str, tuple[object, list[str], list[Tensor]]], outputs: list[str]) -> Graph:
    graph = Graph()
    for name, shape in _INPUTS.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, dtype=F32), node_id=name)
    for name, (body, reads, stores) in kernels.items():
        graph.add_node(LoopOp(body=body), reads, outputs=stores, node_id=name)
    graph.inputs, graph.outputs = list(_INPUTS), outputs
    return graph


def _whole() -> Graph:
    return _program({"out": (parse_body(_WINDOW), list(_INPUTS), [Tensor("out", (62,), dtype=F32)])}, ["out"])


def _cut():
    """The window kernel cut at its one value seam: the fragment, and its pieces."""
    lifted = Pipeline.build(["tile/lift"]).run(_whole())
    node = lifted.nodes["out"]
    node.op = node.op.with_io(lifted, node)
    (seam,) = cuttable_seams(node.op)
    fragment = realize(node, (seam,))
    return fragment, [piece for piece in fragment.nodes.values() if isinstance(piece.op, TileOp)]


def _statements(body):
    for stmt in body:
        yield stmt
        for inner in stmt.nested():
            yield from _statements(inner)


def test_the_cut_stores_a_windowed_value_once_per_cell() -> None:
    _, (value, rest) = _cut()
    assert [tuple(extent.as_static() for extent in tensor.shape) for tensor in value.outputs] == [(1, 64)], "one cell per cell of x"
    assert "exp" in str(value.op.loop.body) and "exp" not in str(rest.op.loop.body)
    loads = [stmt for stmt in _statements(rest.op.loop.body) if isinstance(stmt, Load) and stmt.input == value.id]
    assert len(loads) == 1 and len(loads[0].index[-1].free_vars()) == 2, "the rest reads it at the sum of its two loops"


def test_a_window_cut_at_its_value_stores_what_the_whole_kernel_stores() -> None:
    pytest.importorskip("cppyy")
    from emmy.compiler.backend.loop import LoopBackend

    def run(graph: Graph, data: dict) -> np.ndarray:
        backend = LoopBackend()
        (result,) = backend.run(backend.compile(graph), input_data=data)[:1]
        return next(iter(result.outputs.values())).reshape(-1)

    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float32) for name, shape in _INPUTS.items()}
    fragment, pieces = _cut()
    cut = _program({piece.id: (piece.op.loop.body, list(piece.inputs), list(piece.outputs)) for piece in pieces}, list(fragment.outputs))
    expected = np.array([sum(np.exp(data["x"][i + w]) * data["k"][w] for w in range(3)) for i in range(62)], dtype=np.float32)
    np.testing.assert_allclose(run(_whole(), data), expected, rtol=1e-5)
    np.testing.assert_array_equal(run(cut, data), run(_whole(), data))
