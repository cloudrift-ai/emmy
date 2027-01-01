"""The fence between a block's own fills of shared memory and the ``wgmma`` that reads them.

``wgmma`` reads its slabs through the asynchronous proxy; a store and a ``cp.async`` copy write them through the
generic one, and a CTA barrier orders accesses of one proxy alone. Without ``fence.proxy.async`` between the two an
H100 product read what a slab held before its fill. The generated code on any machine.
"""

from __future__ import annotations

import re
from importlib import import_module

import pytest

from emmy.commands.trace import graph_from_code
from emmy.compiler.context import Context
from emmy.compiler.ir.cuda.ir import CudaOp
from emmy.compiler.ir.expression import Literal
from emmy.compiler.ir.kernel.ir import CpAsyncCopy, CpAsyncWait, ProxyFence, Sync, WgmmaMma
from emmy.compiler.ir.stmt import parse_body
from emmy.compiler.pipeline import CUDA_PASSES, Pipeline
from emmy.compiler.pipeline.search.pins import pinned_knobs
from tests.compiler.realization import helpers as corpus


def _ptx(code: str, tile: str, stage: str) -> str:
    """The one kernel of ``code`` under a ``wgmma`` ``tile`` whose slabs ``stage`` fills."""
    pins = {"PLACE": "fuse", "REDUCE": "", "RASTER": "", "WORK": "w4x1", "TILE": tile, "STAGE": stage}
    with pinned_knobs(pins):
        compiled = Pipeline.build(CUDA_PASSES).run(graph_from_code(code)[0], ctx=Context.from_target((9, 0)))
    (ptx,) = [node.op.kernel_source for node in compiled.nodes.values() if isinstance(node.op, CudaOp)]
    return ptx


def _unfenced(ptx: str) -> list[str]:
    """Each ``wgmma.mma_async`` of ``ptx`` that can read shared memory the block's own stores or ``cp.async`` copies wrote
    since the last ``fence.proxy.async``, or since a fence no barrier has followed. A loop is read twice over, so a round
    sees what the one before it left."""
    lines = [line.strip() for line in ptx.splitlines()]
    while loop := next(
        (
            (lines.index(f"{at[1]}:"), end)
            for end, line in enumerate(lines)
            if (at := re.search(r"bra (\w+);$", line)) and f"{at[1]}:" in lines[:end]
        ),
        None,
    ):
        first, last = loop
        lines = [*lines[:first], *lines[first + 1 : last], *lines[first + 1 : last], *lines[last + 1 :]]
    found, filled, fenced = [], False, False
    for line in lines:
        if line.startswith(("st.shared", "cp.async.wait_group")):
            filled, fenced = True, False
        elif line.startswith("fence.proxy.async"):
            fenced = True
        elif line.startswith("bar.sync"):
            filled = filled and not fenced
        elif line.startswith("wgmma.mma_async") and filled:
            found.append(line)
    return found


def _bf16(*shape: int) -> str:
    return f"torch.randn({shape}, dtype=torch.bfloat16)"


_STORED = f"torch.matmul({_bf16(256, 1024)}, {_bf16(1024, 256)})"
_COMPUTED_A = f"(lambda x, s, w: torch.matmul(x * s, w))({_bf16(64, 1024)}, {_bf16(64, 1024)}, {_bf16(1024, 256)})"
_COMPUTED_B = f"(lambda x, w, s: torch.matmul(x, w * s))({_bf16(16, 1024)}, {_bf16(1024, 256)}, {_bf16(1, 256)})"


@pytest.mark.parametrize("tile", ["wgmma_m64n64k16_bf16_f32/f1x8/k4", "wgmma_m64n256k16_bf16_f32/f1x32/k4"])
@pytest.mark.parametrize(
    ("code", "stage"),
    [
        (_STORED, "d2/smem-async"),
        (_STORED, "d3/smem-async/p2"),
        *((code, stage) for code in (_COMPUTED_A, _COMPUTED_B) for stage in ("d1/smem", "d2/smem", "d2/smem-tma")),
    ],
)
def test_a_product_reads_no_slab_ahead_of_the_fence_past_its_fill(code: str, stage: str, tile: str) -> None:
    """One fence a round, between the last write of a slab and the barrier ahead of the products: past the wait for the
    copies, and once for a computed operand beside a copied one."""
    ptx = _ptx(code, tile, stage)
    assert "wgmma.mma_async" in ptx and _unfenced(ptx) == []
    fence = "\tfence.proxy.async.shared::cta;\n"
    assert _unfenced(ptx.replace(fence, "")), "without its fence the product reads too early"
    assert ptx.count(fence) - ptx.count("mbarrier.arrive") == ptx.count("wgmma.fence"), "one for each round written out"


@pytest.mark.parametrize("stage", ["d2/smem-tma", "d4/smem-tma/p2"])
def test_a_slab_only_tma_fills_takes_no_fence_of_its_own(stage: str) -> None:
    ptx = _ptx(_STORED, "wgmma_m64n256k16_bf16_f32/f1x32/k4", stage)
    assert _unfenced(ptx) == [] and ptx.count("fence.proxy.async") == ptx.count("mbarrier.arrive")


@pytest.mark.parametrize(
    "case",
    [path for path in corpus.case_files() if "wgmma" in path.read_text()],
    ids=lambda path: path.stem,
)
def test_no_corpus_kernel_reads_a_slab_ahead_of_its_fence(case) -> None:
    loaded = corpus.load_case(case)
    graph, _ = corpus.lowered(loaded, loaded.context())
    sources = [node.op.kernel_source for node in graph.nodes.values() if isinstance(node.op, CudaOp)]
    assert any("wgmma.mma_async" in source for source in sources)
    assert [_unfenced(source) for source in sources] == [[]] * len(sources)


def test_a_product_with_no_barrier_or_no_wait_past_a_fill_is_refused() -> None:
    fenced = import_module("emmy.compiler.pipeline.passes.lowering.kernel.112_fence_wgmma_slabs")
    store = tuple(parse_body("f32 v = load x[0]\ns[0] = v"))
    copy = CpAsyncCopy(smem="s", smem_index=(Literal(0, "int"),), src="x", src_index=(Literal(0, "int"),))
    product = WgmmaMma(c_frags=tuple(f"c{cell}" for cell in range(8)), b_desc="d", a_desc="d", shape=(64, 64, 16))

    def kinds(*stmts, slabs=None):
        return [type(stmt) for stmt in fenced._fenced((*stmts, product), slabs or {"d": "s"}, fenced._Fills())[0]]

    assert kinds(*store, Sync())[-3:] == [ProxyFence, Sync, WgmmaMma]
    assert kinds(copy, CpAsyncWait(group=1), Sync())[-3:] == [ProxyFence, Sync, WgmmaMma], "a ring leaves its next chunk running"
    assert kinds(copy, slabs={"d": "other", "e": "s"}) == [CpAsyncCopy, WgmmaMma], "a slab the product does not read"
    for unready in (store, (copy,), (copy, Sync()), (copy, CpAsyncWait(group=1))):
        with pytest.raises(ValueError, match="no barrier or no wait stands between"):
            kinds(*unready)
