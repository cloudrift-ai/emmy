"""Which elements the TMA box of a sliced operand copies.

A box wider than a swizzle atom (128 bytes) is copied as whole atoms, so its start is divided by the atom. A weight read
from column 8 on would be copied from column 0, and the kernel would give the product with other columns. Such a box is
not offered. A start that is a whole number of atoms is, and so is any row to start from, which nothing divides.

A box is a whole rectangle, so an operand read at every other row has none: its box would copy the rows between too. A
weight read at every other block of columns has one where a tile lies inside a block. It has one too where the tile is
wider than the block, which is then the whole output axis of the tile: the box also holds columns the product does not
read, and the store leaves them out."""

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.cuda import CudaOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import requires_cuda, requires_sm

_ROWS, _COLUMNS, _K = 64, 256, 128
_SHAPES = {"a": (2 * _ROWS, 256), "b": (2 * _K, 512)}

_PRODUCT = """
for i in 0..64:
  for j in 0..256:
    for k in 0..128:
      x = load a[{left}, {a}]
      y = load b[{row}, {column}]
      p = x * y
      acc <- add(acc, p) over k
    out[i, j] = acc
"""

#: Where the operands are read: the rows and columns of ``a``, then those of ``b``.
_BOXED = {
    "whole": ("i", "k", "k", "j"),
    "one-atom": ("i", "k", "k", "j + 64"),
    "first-rows": ("i + 3", "k", "k + 8", "j"),
    "left-atom": ("i", "k + 64", "k", "j"),
    "every-other-block": ("i", "k", "k", "128 * (j / 128) + j"),
    "blocks-inside-a-tile": ("i", "k", "k", "64 * (j / 64) + j"),
}
_NOT_BOXED = {
    "column": ("i", "k", "k", "j + 8"),
    "half-an-atom": ("i", "k", "k", "j + 32"),
    "left-column": ("i", "k + 8", "k", "j"),
    "every-other-row": ("2 * i", "k", "k", "j"),
    "every-other-step": ("i", "k", "2 * k + 1", "j"),
}


def _graph(at: tuple[str, ...]) -> Graph:
    graph = Graph()
    for name, shape in _SHAPES.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f16"), node_id=name)
    body = parse_body(_PRODUCT.format(**dict(zip(("left", "a", "row", "column"), at, strict=True))))
    graph.add_node(LoopOp(body=body), ["a", "b"], Tensor("out", (_ROWS, _COLUMNS), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["a", "b"], ["out"]
    return graph


def _compiled(at: tuple[str, ...], stage: str, ctx=None) -> Graph:
    """The product staged by ``stage``, its boxes 128 columns and 128 steps of ``k`` wide: two atoms each."""
    tile = {"WORK": "w1x4", "TILE": "mma_m16n8k16_f16_f32/f2x4/k8"}
    with pinned_knobs({"FAST_MATH": False, "PLACE": "fuse", "REDUCE": "", "STAGE": stage, **tile}):
        return Pipeline.build(CUDA_PASSES).run(_graph(at), ctx=ctx)


@pytest.mark.parametrize("at", _BOXED.values(), ids=_BOXED)
def test_a_rectangle_that_starts_on_an_atom_is_boxed(at) -> None:
    (kernel,) = (n.op for n in _compiled(at, "d1/smem-tma", Context.from_target((12, 0))).nodes.values() if isinstance(n.op, CudaOp))
    assert len(kernel.tma_descriptors) == 2


@pytest.mark.parametrize("at", _NOT_BOXED.values(), ids=_NOT_BOXED)
def test_no_other_slice_is_boxed(at) -> None:
    with pytest.raises(ValueError, match="does not resolve"):
        _compiled(at, "d1/smem-tma", Context.from_target((12, 0)))


@requires_cuda
@requires_sm(9)
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("at", "stage"), [(at, "d1/smem-tma") for at in _BOXED.values()] + [(at, "") for at in _NOT_BOXED.values()])
def test_a_sliced_product_reads_its_own_slice(at, stage) -> None:
    """Every element the product does not read is a large number, so that one that is stored shows."""
    from emmy.compiler.backend.cuda.program import run_program

    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float16) for name, shape in _SHAPES.items()}
    names = {"i": np.arange(_ROWS), "k": np.arange(_K), "j": np.arange(_COLUMNS)}
    left, a, row, column = (eval(place.replace("/", "//"), {}, names) for place in at)  # noqa: S307 — the places above
    for name, read in (("a", np.ix_(left, a)), ("b", np.ix_(row, column))):
        unread = np.full(_SHAPES[name], 3e4, np.float16)
        unread[read] = data[name][read]
        data[name] = unread
    want = data["a"][np.ix_(left, a)].astype(np.float32) @ data["b"][np.ix_(row, column)].astype(np.float32)
    result, _ = run_program(_compiled(at, stage), data)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(_ROWS, _COLUMNS), want, rtol=1e-3, atol=1e-2)
