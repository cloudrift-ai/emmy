"""What the schedule offers a kernel, the binder builds: small kernels whose every offered row binds."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from emmy.compiler.context import Context
from emmy.compiler.dtype import encode_bf16
from emmy.compiler.graph import Graph, Tensor
from emmy.compiler.ir.base import InputOp
from emmy.compiler.ir.loop import LoopOp
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.ir.tile import TileOp
from emmy.compiler.pipeline import LOOP_PASSES, Pipeline
from emmy.compiler.pipeline.fork import iter_leaves
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.helpers import binder_refusal, compile_with_kernels, requires_cuda

classic_forks = import_module("emmy.compiler.pipeline.passes.tile.schedule.040_schedule").classic_forks
CTX = Context.from_target((12, 0), gpu_name="NVIDIA GeForce RTX 5090")

# Two products of one normalized row, the first stored through a conversion of its own: a second operand of the kernel's
# projection reads the product, and the tile's cells hold it already.
_CONVERTED = (
    """for i in 0..16:
  for m in 0..64:
    bf16 a0 = load a[i, m]
    a1 = a0 * a0
    square <- add(square, a1) over m
  norm = rsqrt(square)
  for j in 0..32:
    for k in 0..64:
      bf16 a2 = load a[i, k]
      a3 = a2 * norm
      bf16 x = a3
      bf16 u = load v[k, j]
      bf16 w = load b[k, j]
      p = x * u
      q = x * w
      s <- add(s, p) over k
      t <- add(t, q) over k
    bf16 stored = s
    y[i, j] = stored
    z[i, j] = t
""",
    {"a": ((16, 64), "bf16"), "v": ((64, 32), "bf16"), "b": ((64, 32), "bf16")},
    {"y": ((16, 32), "bf16"), "z": ((16, 32), "f32")},
)
# A row's sum read by a projection that also walks the sweep of the stores: the sum stands outside that loop, so it takes
# no partition of its own.
_SWEPT = (
    """for i in 0..3:
  for k in 0..256:
    f32 x = load a[i, k]
    s <- add(s, x) over k
  for j in 0..256:
    f32 u = load a[i, j]
    for m in 0..256:
      f32 e = load a[i, m]
      bool less = e < u
      f32 one = less
      n <- add(n, one) over m
    v = u / s
    let f32 last = 8.0
    bool top = n < last
    at = where(top, n, last)
    y[i, (int)at] = v
    z[i, (int)at] = u
""",
    {"a": ((3, 256), "f32")},
    {"y": ((3, 9), "f32"), "z": ((3, 9), "f32")},
)


def _program(kernel) -> Graph:
    body, reads, stores = kernel
    inputs, outputs = ({name: Tensor(name, *each) for name, each in buffers.items()} for buffers in (reads, stores))
    graph = Graph()
    for name, tensor in inputs.items():
        graph.add_node(InputOp(), [], tensor, node_id=name)
    op = LoopOp(body=parse_body(body), inputs=inputs, outputs=outputs)
    graph.add_node(op, list(inputs), outputs=list(outputs.values()), node_id=next(iter(outputs)))
    graph.inputs, graph.outputs = list(inputs), list(outputs)
    return graph


@pytest.mark.parametrize("kernel", [_CONVERTED, _SWEPT], ids=["converted-output", "sum-above-a-sweep"])
def test_every_offered_row_binds(kernel) -> None:
    """A row stands for every row of one ``WORK``, atom, fold and transport."""
    with pinned_knobs({"PLACE": "fuse"}):
        cut = Pipeline.build([*LOOP_PASSES, "tile/lift", "tile/cut"]).run(_program(kernel), ctx=CTX)
    (root,) = [node for node in cut.nodes.values() if isinstance(node.op, TileOp)]
    seen, refused = set(), []
    with pinned_knobs({"PLACE": "fuse", "FAST_MATH": "off"}):
        for leaf in iter_leaves(classic_forks(root.op, root.op.knobs, CTX, node=root)):
            stands = tuple(sorted((name, str(value).split("/")[0]) for name, value in leaf.knobs.items() if value))
            if stands in seen:
                continue
            seen.add(stands)
            refused += [why for why in [binder_refusal(leaf, root)] if why is not None]
    assert len(seen) > 1 and refused == []


@requires_cuda
@pytest.mark.xdist_group("cuda")
@pytest.mark.parametrize(("tile", "work"), [("f2x2", "t16x8"), ("mma_m16n8k16_bf16_f32/f1x1", "w1x2")], ids=["scalar", "mma"])
def test_a_converted_output_beside_a_tiled_product_matches_on_the_gpu(tile: str, work: str) -> None:
    from emmy.compiler.backend.cuda.backend import CudaBackend  # noqa: PLC0415

    with pinned_knobs({"PLACE": "fuse", "FAST_MATH": "off", "TILE": tile, "WORK": work}):
        compiled, _ = compile_with_kernels(_program(_CONVERTED))
    assert tile in {str(node.op.knobs.get("TILE")) for node in compiled.nodes.values()}
    rng = np.random.default_rng(0)
    eighths = {name: rng.integers(-8, 9, shape).astype(np.float32) / 8 for name, (shape, _) in _CONVERTED[1].items()}
    out = CudaBackend().run(compiled, input_data={name: encode_bf16(value) for name, value in eighths.items()})[0].outputs
    row = eighths["a"] / np.sqrt((eighths["a"] ** 2).sum(-1, keepdims=True))
    np.testing.assert_allclose(out["z"], row @ eighths["b"], rtol=2e-2, atol=2e-2)
    stored = out["y"] if out["y"].dtype != np.uint16 else (out["y"].astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_allclose(stored, row @ eighths["v"], rtol=2e-2, atol=2e-2)
