"""Where the TMA box of a sliced operand starts.

A box wider than a swizzle atom (128 bytes) is copied as whole atoms, so its start is divided by the atom. A weight read
from column 8 on was copied from column 0: the kernel ran and gave the product with other columns. Such a box is not
offered now. A start that is a whole number of atoms is, and so is any row to start from, which nothing divides."""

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
_SHAPES = {"a": (_ROWS, 256), "b": (256, 512)}

_PRODUCT = """
for i in 0..64:
  for j in 0..256:
    for k in 0..128:
      x = load a[i, {a}]
      y = load b[{row}, {column}]
      p = x * y
      acc <- add(acc, p) over k
    out[i, j] = acc
"""

#: Where the operands are read: the columns of ``a`` and the rows and columns of ``b``. The offsets are read off the text.
_ON_AN_ATOM = {"whole": ("k", "k", "j"), "one-atom": ("k", "k", "j + 64"), "rows": ("k", "k + 8", "j"), "left-atom": ("k + 64", "k", "j")}
_OFF_AN_ATOM = {"column": ("k", "k", "j + 8"), "half-an-atom": ("k", "k", "j + 32"), "left": ("k + 8", "k", "j")}


def _graph(at: tuple[str, str, str]) -> Graph:
    graph = Graph()
    for name, shape in _SHAPES.items():
        graph.add_node(InputOp(), [], Tensor(name, shape, "f16"), node_id=name)
    a, row, column = at
    body = parse_body(_PRODUCT.format(a=a, row=row, column=column))
    graph.add_node(LoopOp(body=body), ["a", "b"], Tensor("out", (_ROWS, _COLUMNS), "f32"), node_id="out")
    graph.inputs, graph.outputs = ["a", "b"], ["out"]
    return graph


def _compiled(at: tuple[str, str, str], stage: str, ctx=None) -> Graph:
    """The product staged by ``stage``, its boxes 128 columns and 128 steps of ``k`` wide: two atoms each."""
    tile = {"WORK": "w1x4", "TILE": "mma_m16n8k16_f16_f32/f2x4/k8"}
    with pinned_knobs({"FAST_MATH": False, "PLACE": "fuse", "STAGE": stage, **tile}):
        return Pipeline.build(CUDA_PASSES).run(_graph(at), ctx=ctx)


@pytest.mark.parametrize("at", _ON_AN_ATOM.values(), ids=_ON_AN_ATOM)
def test_a_box_that_starts_on_an_atom_is_offered(at) -> None:
    (kernel,) = (n.op for n in _compiled(at, "d1/smem-tma", Context.from_target((12, 0))).nodes.values() if isinstance(n.op, CudaOp))
    assert len(kernel.tma_descriptors) == 2


@pytest.mark.parametrize("at", _OFF_AN_ATOM.values(), ids=_OFF_AN_ATOM)
def test_a_box_that_starts_inside_an_atom_is_refused(at) -> None:
    with pytest.raises(ValueError, match="does not resolve"):
        _compiled(at, "d1/smem-tma", Context.from_target((12, 0)))


@requires_cuda
@requires_sm(9)
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("at", "stage"), [(at, "d1/smem-tma") for at in _ON_AN_ATOM.values()] + [(at, "") for at in _OFF_AN_ATOM.values()])
def test_a_sliced_product_reads_its_own_slice(at, stage) -> None:
    from emmy.compiler.backend.cuda.program import run_program

    rng = np.random.default_rng(0)
    data = {name: rng.standard_normal(shape).astype(np.float16) for name, shape in _SHAPES.items()}
    left, row, column = (int(place.partition("+")[2] or 0) for place in at)
    a = data["a"][:, left : left + _K].astype(np.float32)
    b = data["b"][row : row + _K, column : column + _COLUMNS].astype(np.float32)
    result, _ = run_program(_compiled(at, stage), data)
    np.testing.assert_allclose(np.asarray(result.outputs["out"]).reshape(_ROWS, _COLUMNS), a @ b, rtol=1e-3, atol=1e-2)
